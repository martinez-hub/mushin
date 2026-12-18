# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Read-only logic for the mushin MCP server (transport-agnostic)."""

from __future__ import annotations

import functools
import io
import json
import math
import pickle
import statistics
import sys
import zipfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from mushin.__main__ import guide_text
from mushin._extras import require_lightning
from mushin._hydra import YamlReadError, yaml_config, yaml_data
from mushin._hydra_yaml import load_hydra_record
from mushin._resume import (
    STATUS_FILE,
    read_cell_status,
    sidecar_job_fields,
)
from mushin._sweep_io import (
    ERROR_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    SNAPSHOT_CONFIG,
    SNAPSHOT_DIR,
    SNAPSHOT_HYDRA,
    Manifest,
    _restore_nonfinite,
    cell_name,
    combo_key,
    decode_legacy,
    manifest_is_runs,
    multirun_path,
)
from mushin._utils import Experiment

# Globals an MCP-loaded metrics file may legitimately reference. Everything here
# is a pure-data container or numpy array/scalar constructor — no callable that
# could run code. Anything outside this set is refused, so a malicious *.pt under
# --root cannot execute arbitrary pickle.
_SAFE_GLOBALS = {("collections", "OrderedDict"), ("collections", "defaultdict")}
_BUILTIN_MODULES = {"builtins", "__builtin__"}
_SAFE_BUILTINS = {"list", "dict", "tuple", "set", "frozenset", "bytearray", "complex"}
_SAFE_NUMPY_NAMES = {
    "ndarray",
    "dtype",
    "float16",
    "float32",
    "float64",
    "int8",
    "int16",
    "int32",
    "int64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "bool_",
    "complex64",
    "complex128",
    "intc",
    "intp",
    "longlong",
}


def _is_safe_global(module: str, name: str) -> bool:
    if (module, name) in _SAFE_GLOBALS:
        return True
    if module in _BUILTIN_MODULES and name in _SAFE_BUILTINS:
        return True
    if module == "numpy" and name in _SAFE_NUMPY_NAMES:
        return True
    # numpy array/scalar reconstruction (data constructors, numpy 1.x and 2.x paths)
    if name in {"_reconstruct", "scalar"} and module.endswith("multiarray"):
        return True
    # numpy stores raw array bytes via codecs.encode(bytes, "latin1")
    return (module, name) == ("_codecs", "encode")


class _DataOnlyUnpickler(pickle.Unpickler):
    """Unpickler that reconstructs only pure data (safe containers + numpy)."""

    def find_class(self, module: str, name: str):
        if _is_safe_global(module, name):
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"blocked unsafe global {module}.{name}")

    def persistent_load(self, pid):
        # Persistent ids appear only for torch storages (tensors); refuse them so
        # tensor payloads are handled by the weights_only path, never here.
        raise pickle.UnpicklingError("persistent storage not allowed in data-only load")


def _data_only_load(path: Path):
    """Load a zip-format ``torch.save`` file allowing only safe, pure-data objects.

    Only the modern zip serialization is supported. A legacy (non-zip) file
    starts with torch's magic/protocol headers, so unpickling it at byte 0 would
    return that header garbage instead of the saved object, so we fail closed
    for non-zip files and let the caller skip them. Torch 2.6 to 2.15 read
    such files safely with ``torch.load(weights_only=True)`` before this
    fallback runs; torch 2.16 refuses the format there, so on it, as before
    2.6, such a file is reported unreadable.
    """
    if not zipfile.is_zipfile(path):
        raise pickle.UnpicklingError(f"{path} is not a zip-format torch.save file")
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("data.pkl")]
        if not names:
            raise pickle.UnpicklingError("no data.pkl in archive")
        raw = archive.read(names[0])
    return _DataOnlyUnpickler(io.BytesIO(raw)).load()


def _torch():
    """torch, imported at the first ``*.pt`` file: a run of JSON sidecars
    needs no `lightning` extra, and is served without it. Without torch the
    run reports the file, naming the extra (`_load_runs`)."""
    require_lightning("Reading a torch-format metrics file (*metrics*.pt)", ("torch",))
    import torch

    return torch


def _torch_at_least(major: int, minor: int) -> bool:
    parts = _torch().__version__.split("+")[0].split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (IndexError, ValueError):
        return False


@functools.cache
def _torch_weights_only_safe() -> bool:
    """torch's weights_only loader only became a real security boundary in 2.6
    (CVE-2025-32434); on older torch it can still execute pickles, so we never
    use it on untrusted files there: the data-only unpickler handles those
    safely. mushin's own torch floor is past 2.6, but the check guards a
    security boundary, so it does not lean on that floor: a torch installed
    apart from mushin's requirements (``--no-deps``; or, once torch is only
    in the `lightning` extra, one installed without the extra) is held to
    none."""
    return _torch_at_least(2, 6)


def _safe_load_pt(path: Path):
    """Best-effort safe load of a torch ``*.pt`` file.

    On torch >= 2.6, tries ``weights_only`` first (safe there) for tensor files
    and, up to torch 2.15, legacy non-zip ones; on older torch that loader is
    unsafe (CVE-2025-32434), so we skip it and use only the data-only
    unpickler, which reads zip files alone. Never executes pickled code on any
    version; raises if no safe path can read the file.
    """
    torch = _torch()
    if _torch_weights_only_safe():
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - the data-only loader below reads it or raises
            pass
    return _data_only_load(path)


def _leaves(value: Any, path: tuple = ()) -> Iterator[tuple[tuple, Any]]:
    """Each leaf of a nested payload (a run's metrics, its config) with its
    path: the keys from the top, as written. A mapping (a dict, a DictConfig)
    is walked into, and has no leaves when empty; anything else, a list
    among them, is a leaf."""
    if OmegaConf.is_dict(value):
        # resolve=False, as _to_jsonable: never evaluate an interpolation.
        value = OmegaConf.to_container(value, resolve=False)
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _leaves(v, (*path, k))
    else:
        yield path, value


def _key(path: tuple) -> str:
    """A leaf's key: its path's keys as ``str()`` gives them, joined with
    '.', nothing stripped (as `mushin.show` names a column). Two paths can
    give one key: ``("a.b",)`` and ``("a", "b")``, or ``(1,)`` and
    ``("1",)``; `_ambiguous` finds those."""
    return ".".join(str(k) for k in path)


def _ambiguous(walks: list[list[tuple[tuple, Any]]]) -> dict[str, list]:
    """``{key: [path, ...]}`` for each key that two distinct paths give,
    within one run or across the runs (each walk one run's `_leaves`).

    Such a key names no one leaf, so the tools serve it here rather than
    under ``metric_keys``, in a filtered ``per_run`` or in ``reduced``,
    where its values would read as one metric's. Refusing it would let one
    odd key fail every tool; escaping it would rename every flat key with a
    dot in it."""
    paths: dict[str, list[tuple]] = {}
    for walk in walks:
        for path, _ in walk:
            seen = paths.setdefault(_key(path), [])
            if path not in seen:
                seen.append(path)
    return {
        key: [_to_jsonable(list(path)) for path in found]
        for key, found in sorted(paths.items())
        if len(found) > 1
    }


def _clash_reason(payload: Any) -> str | None:
    """Why the tools serve ``payload`` (a run's config, or one of its
    metrics files) without some of its entries, or None when they serve it
    whole: the keys equal only as text that `_to_jsonable` leaves out, and
    where. It goes in the run's ``errors`` under the file's name, so
    ``unreadable`` (``config_error`` for a config) says so."""
    clashes: list = []
    _to_jsonable(payload, clashes)
    if not clashes:
        return None
    where = "; ".join(
        f"{', '.join(map(repr, keys))} at {_key(at) or 'its top level'}"
        for at, keys in clashes
    )
    return (
        "keys equal only as text, which JSON would make one key, are left out "
        f"(each value is still in the file): {where}"
    )[:500]


def _read_config(cfg_file: Path) -> tuple[Any, str | None]:
    """A run's config as read (None when it cannot be), and why it is
    served without it, or without some of its entries (`_clash_reason`),
    or None when it is served whole.

    OmegaConf 2.4.1 refuses to build a config whose mapping holds keys
    equal only as text (``1`` beside ``"1"``), which OmegaConf 2.3 builds,
    so Hydra 1.3 writes such a config. Read on 2.4.1, its YAML's own values
    are served instead (`_values_beside_clashing_keys`), as 2.3's config
    is: without those keys, which the reason names."""
    # Read once (`load_yaml`'s contract): the bytes OmegaConf refuses are
    # the bytes read as values.
    try:
        data = cfg_file.read_bytes()
    except OSError as error:
        return None, _reason(error)
    try:
        cfg = yaml_config(data, cfg_file)
    # A config that cannot be read (half-written, too deep, refused by
    # OmegaConf) must not make the whole experiment unqueryable; its run
    # reports the error in place of a config.
    except YamlReadError as error:
        cfg = _values_beside_clashing_keys(data, cfg_file)
        if cfg is None:
            return None, _reason(error)
    return cfg, _clash_reason(cfg)


def _values_beside_clashing_keys(data: bytes, cfg_file: Path) -> Any:
    """The values the YAML of a config OmegaConf refused holds
    (`yaml_data`), when the only reason is keys equal only as text: it
    holds such keys, and OmegaConf builds a config from the rest. Else
    None, and the file stays unreadable, for OmegaConf's reason."""
    try:
        values = yaml_data(data, cfg_file)
    except YamlReadError:
        return None
    if _clash_reason(values) is None:
        return None
    try:
        OmegaConf.create(_without_clashing_keys(values))
    except MemoryError:
        raise
    except Exception:  # noqa: BLE001 - OmegaConf refuses a config with errors of many types; the file is then unreadable, as it was
        return None
    return values


def _without_clashing_keys(value: Any) -> Any:
    """``value`` without the entries of any mapping in it whose keys are
    equal only as text, the rest as it is (keys keep their types)."""
    if isinstance(value, dict):
        texts = [str(k) for k in value]
        return {
            k: _without_clashing_keys(v)
            for k, v in value.items()
            if texts.count(str(k)) == 1
        }
    if isinstance(value, list):
        return [_without_clashing_keys(v) for v in value]
    return value


def _job_sort_key(hydra_dir: Path, root: Path | None = None):
    """Order runs by Hydra's recorded job number when available.

    Mirrors mushin's own reload path: the job number in the run's status
    sidecar when it records one (a sweep run on a mushin that writes it, and
    the sidecar is not older than the run's ``hydra.yaml``), else
    ``.hydra/hydra.yaml``'s ``hydra.job.num``. Falls back to a numeric
    directory name, then to the lexicographic name, so custom
    ``hydra.sweep.subdir`` layouts still order deterministically. Each file is
    only read (and ``hydra.yaml``'s age only checked) when it stays within
    ``root`` (resolving symlinks), so a symlinked metadata file cannot escape
    ``--root``.
    """
    hydra_yaml = hydra_dir / SNAPSHOT_HYDRA
    run_dir = hydra_dir.parent
    yaml_in_root = _within_root(hydra_yaml, root)
    if _within_root(run_dir / STATUS_FILE, root):
        try:
            fields = sidecar_job_fields(run_dir, hydra_yaml if yaml_in_root else None)
        except OSError:  # an unreadable sidecar: the run keeps its other keys
            # (the reader takes a corrupt one as no record; only finding the
            # file, as `Path.exists` does, can raise, for a permission error)
            fields = None
        if fields is not None:
            return (0, fields[0], "")
    if yaml_in_root:
        num = _recorded_job_num(hydra_yaml)
        if num is not None:
            return (0, num, "")
    name = hydra_dir.parent.name
    if name.isdigit():
        return (0, int(name), "")
    return (1, 0, name)


def _recorded_job_num(hydra_yaml: Path) -> int | None:
    """The job number a run's hydra.yaml records (``hydra.job.num``), as
    Hydra writes it: an int, not a bool, read as written (an interpolation
    is not resolved). None for a file that cannot be read or holds no
    config (`load_yaml`'s contract, which the hydra.yaml reader keeps), or
    holds no such number: the run is then ordered by its name, as one with
    no hydra.yaml is."""
    try:
        record = load_hydra_record(hydra_yaml)
    except (OSError, YamlReadError):
        return None
    if not isinstance(record, dict):
        if not OmegaConf.is_dict(record):
            return None
        record = OmegaConf.to_container(record, resolve=False)
    num: Any = record
    for key in ("hydra", "job", "num"):
        num = num.get(key) if isinstance(num, dict) else None
    return num if isinstance(num, int) and not isinstance(num, bool) else None


#: Why a file a symlink leads out of ``--root`` is not read, as a run's
#: ``errors`` (and each tool's ``unreadable``) give it: the file is named, not
#: where it leads, which is outside what the server shows.
_OUTSIDE_ROOT = (
    "a symlink leads it out of the server's root (--root), so it is not read"
)


def _reached_outside_root(names: list[str]) -> str:
    """``names`` (files of a run, or a cell dir), said to lead out of
    ``--root``: the start of a reason that goes on to say what is not
    served because of it."""
    verb = "is" if len(names) == 1 else "are"
    return (
        f"{' and '.join(names)} {verb} reached through a symlink out of the "
        "server's root (--root), so not read"
    )


def _within_root(target: Path, root: Path | None) -> bool:
    """True if ``target`` (after resolving symlinks) is inside ``root``."""
    if root is None:
        return True
    try:
        resolved = target.resolve()
    except (OSError, RuntimeError):  # a symlink loop (RuntimeError before 3.13)
        return False  # a path that cannot be resolved is not shown to be inside
    return resolved == root or root in resolved.parents


def _metrics_are_its_own(
    run_dir: Path,
    hydra_yaml: Path,
    root: Path | None = None,
    latest_run: str | None = None,
    cfg: Any = None,
) -> tuple[bool, dict | None, str | None, str | None]:
    """``(serve, record, why, note)``: whether a run dir's
    ``mushin_metrics.json`` may be served as the result of the job whose
    ``.hydra/`` snapshot is beside it, as every reader of a sweep judges its
    record (`judge_record`, with ``latest_run``, the run its sweep dir's
    multirun.yaml names); the record read; when the file is not served for a
    reason the run's ``errors`` should give, that reason; and, when it is
    served beside a config of another run, what the run's ``errors`` say of
    that config.

    The file is served when the record stands for the snapshot's job and is
    completed (the caller then checks the file is the one it wrote,
    `metrics_not_recorded`). A record that does not stand is another run's
    (an earlier run's job died before its first record, #407, or a late job
    or a copy that lost its files' times left it beside the latest run's
    snapshot), and one keyed by its record is of another cell than the
    snapshot's config (``cfg``, the run's config.yaml as read), unless that
    config holds the record's cell: neither is paired with a config of
    another cell (`_config_is_cell`). That config is another run's snapshot,
    compared on its swept values alone (comparing the rest would need it
    resolved, which the server does not do), so ``note`` says its other
    values may not be those that computed the metrics. A dir with no
    record (a plain Hydra run, or a sweep from before records) keeps its
    file. The record and hydra.yaml are read only within ``root``
    (resolving symlinks), as `_job_sort_key` reads them: one outside is not
    read, and the metrics it would vouch for are not served (#409), saying
    so."""
    from mushin._sweep_io import judge_record

    outside = [
        f.relative_to(run_dir).as_posix()
        for f in (run_dir / STATUS_FILE, hydra_yaml)
        if not _within_root(f, root)
    ]
    if outside:
        # Read, it would say whose the metrics are: unread, they are not
        # served, and the run says why.
        return (
            False,
            None,
            f"{_reached_outside_root(outside)}: it says whose these metrics "
            "are, so they are not served",
            None,
        )
    judged = judge_record(run_dir, hydra_yaml, latest_run=latest_run)
    record = judged.record
    if record is None:
        from mushin._resume import snapshot_run_stamp

        if snapshot_run_stamp(hydra_yaml) is not None:
            # A run that names itself records every cell it runs: no record
            # beside its snapshot is a job that died before its first one (or
            # a record lost since), which a reload counts as not run
            # (`_sweep_io.read_without_record`). Only a plain Hydra run, or a
            # sweep from before records, keeps its file without one.
            return (
                False,
                None,
                "no record of this run's cell is beside it (its job died before "
                "its first record, or the record was lost or cannot be read), "
                "so it is not this run's result",
                None,
            )
        return True, None, None, None
    if not judged.stands:
        return (
            False,
            record,
            "the record beside it is another run's than this run's snapshot, so "
            "it is not this run's result",
            None,
        )
    if record.get("status") != "completed":
        return False, record, None, None
    if not judged.keyed_by_record:
        return True, record, None, None
    if not _config_is_cell(cfg, record.get("combo")):
        return (
            False,
            record,
            "the record beside it is of another cell than this run's config (its "
            "job ended before its runner started), so it is not this run's result",
            None,
        )
    from mushin._resume import snapshot_run_stamp

    note = (
        f"this config is run {snapshot_run_stamp(hydra_yaml)!r}'s snapshot, while "
        f"the metrics served with it are run {record.get('run_id')!r}'s, of the "
        "same cell: its values other than the swept ones may differ from the "
        "config that computed them"
    )
    return True, record, None, note


def _config_is_cell(cfg: Any, combo: Any) -> bool:
    """Whether a run's config holds the cell ``combo`` (a record's): each of
    its swept values at its key, as the config is written (an interpolation
    is not resolved, and a config-group choice is not in the composed
    config, so either reads as another cell's, and is not paired)."""
    from mushin._resume import same_cell

    if cfg is None or not isinstance(combo, dict):
        return False
    try:
        node_of = cfg if isinstance(cfg, dict) else OmegaConf.to_container(cfg)
        values = {}
        for key in combo:
            node = node_of
            for part in str(key).split("."):
                node = node[part]
            values[key] = node
    except Exception:  # noqa: BLE001 - a key the config lacks, or a list root
        return False
    return same_cell(combo, values)


def _latest_runs(rootp: Path | None):
    """A function giving the run a sweep dir's multirun.yaml names (None
    for none, or one outside ``rootp``), each read once."""
    from mushin._sweep_io import _read_multirun, _run_stamp

    known: dict[Path, str | None] = {}

    def latest(sweep_dir: Path) -> str | None:
        if sweep_dir not in known:
            cfg = None
            if _within_root(multirun_path(sweep_dir), rootp):
                cfg = _read_multirun(sweep_dir)
            known[sweep_dir] = None if cfg is None else _run_stamp(cfg)
        return known[sweep_dir]

    return latest


def _load_runs(p: Path, root: str | Path | None = None) -> list[Experiment]:
    """Load experiment runs at ``p`` without executing pickled code.

    Job directories are ordered numerically so the ``job`` index matches Hydra
    job numbers. When ``root`` is set, each discovered config/metric/checkpoint
    is re-checked for containment (resolving symlinks) so artifacts escaping
    ``root`` are refused.

    A file of a run that cannot be read does not make the experiment
    unqueryable: the run is served without it, and its ``errors`` say which
    file and why (`_unreadable` serves them). So is a metrics file that is
    not the one its run's record wrote (`metrics_not_recorded`: a write cut
    short, a file rewritten since), which is not the run's result. A cell
    two run dirs of a sweep hold is served once (`_one_per_cell`)."""
    from mushin._sweep_io import metrics_not_recorded

    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    latest = _latest_runs(rootp)
    runs: list[Experiment] = []
    sweep_of = _sweep_roots(p, rootp)
    for hydra_dir in _one_per_cell(
        sorted(p.glob(f"**/{SNAPSHOT_DIR}")), rootp, sweep_of
    ):
        run_dir = hydra_dir.parent
        errors: dict[str, str] = {}
        cfg_file = hydra_dir / SNAPSHOT_CONFIG
        cfg = None
        if cfg_file.exists():
            if _within_root(cfg_file, rootp):
                cfg, why = _read_config(cfg_file)
                if why is not None:
                    errors[_name(cfg_file, run_dir)] = why
            else:
                errors[_name(cfg_file, run_dir)] = _OUTSIDE_ROOT
        metrics: dict = {}
        # Only MetricsCallback-style metric files; never model weights (model.pt,
        # state_dict.pt, ...), which the server must not load.
        for f in sorted(run_dir.glob("*metrics*.pt")):
            if not _within_root(f, rootp):
                errors[_name(f, run_dir)] = _OUTSIDE_ROOT
                continue
            try:
                metrics[f.stem] = _safe_load_pt(f)
            # Fail closed: never fall back to unsafe (pickle-executing)
            # loading. Unpickling bytes the server did not write can raise
            # any exception (pickle's documentation says so), as can a
            # damaged zip archive; the run reports it in place of the file.
            except Exception as error:  # noqa: BLE001 - unpickling raises any type; reported
                errors[_name(f, run_dir)] = _reason(error)
            else:
                # A JSON sidecar's keys are text already, so only a .pt
                # file's can clash.
                if (why := _clash_reason(metrics[f.stem])) is not None:
                    errors[_name(f, run_dir)] = why
        # Workflow sweeps store their metrics in a JSON sidecar, not .pt files:
        # pure JSON, so no unpickling is involved.
        sidecar = run_dir / METRICS_FILE
        serve, record, why, note = False, None, None, None
        if _within_root(sidecar, rootp):
            serve, record, why, note = _metrics_are_its_own(
                run_dir,
                hydra_dir / SNAPSHOT_HYDRA,
                rootp,
                latest(sweep_of(run_dir)),
                cfg,
            )
        else:
            why = _OUTSIDE_ROOT
        if why is not None and sidecar.exists():
            errors[_name(sidecar, run_dir)] = why
        if serve:
            try:
                text = sidecar.read_text(encoding="utf-8")
                # Read once: the text checked is the text parsed.
                not_its = metrics_not_recorded(run_dir, record, text)
                if not_its is not None:
                    errors[_name(sidecar, run_dir)] = not_its.why
                else:
                    metrics[sidecar.stem] = _restore_nonfinite(json.loads(text))
                    if note is not None:
                        # After any reason the config already has (keys equal
                        # only as text, left out): each says something of
                        # what is served, so neither may hide the other.
                        name = _name(cfg_file, run_dir)
                        errors[name] = "; ".join(
                            why for why in (errors.get(name), note) if why
                        )
            except FileNotFoundError:
                pass  # a run that wrote no metrics file
            # A file that cannot be read, or is not JSON (bytes that are not
            # UTF-8 included; RecursionError for one nested too deep). One
            # its record disowns (bytes that are not text cannot match the
            # digest it names; a task that returned None wrote no file) says
            # so instead.
            except (OSError, ValueError, RecursionError) as error:
                not_its = metrics_not_recorded(run_dir, record)
                errors[_name(sidecar, run_dir)] = (
                    _reason(error) if not_its is None else not_its.why
                )
        ckpts = []
        for c in run_dir.glob("**/*.ckpt"):
            if _within_root(c, rootp):
                ckpts.append(str(c.resolve()))
            else:
                errors[_name(c, run_dir)] = _OUTSIDE_ROOT
        runs.append(Experiment(str(run_dir), cfg, ckpts, metrics, errors))
    if not runs:
        raise FileNotFoundError(f"no experiment found at {p} (no .hydra directory)")
    return runs


#: A run's config, as its ``errors`` name it (`_load_runs` reads it there).
_CONFIG_FILE = f"{SNAPSHOT_DIR}/{SNAPSHOT_CONFIG}"


def _sweep_roots(top: Path, rootp: Path | None):
    """A function giving the sweep root of a run dir found under ``top``:
    the nearest dir above it, up to ``top``, that holds a sweep's
    multirun.yaml (within ``rootp``), so the cells of a nested
    ``hydra.sweep.subdir`` are one sweep's; else the run dir's parent (a
    run of no sweep, or a sweep whose record is gone). Each answered once."""
    known: dict[Path, Path] = {}

    def sweep_of(run_dir: Path) -> Path:
        if run_dir not in known:
            found = run_dir.parent
            here = run_dir.parent
            while True:
                record = multirun_path(here)
                if _within_root(record, rootp) and record.is_file():
                    found = here
                    break
                if here == top or top not in here.parents:
                    break
                here = here.parent
            known[run_dir] = found
        return known[run_dir]

    return sweep_of


def _one_per_cell(hydra_dirs: list[Path], rootp: Path | None, sweep_of) -> list[Path]:
    """``hydra_dirs`` (the runs' ``.hydra`` dirs), in job order
    (`_job_sort_key`), with one dir per cell of each run of a sweep: where
    two dirs of one sweep (``sweep_of`` gives a run dir's root,
    `_sweep_roots`) hold the same cell of the same run (a copy of a cell
    dir), the one every reader of the sweep reads (`one_dir_per_cell`) is
    served. The server serves every run in a reused dir, so the cells of
    different runs are each served, as before. Only a dir whose record and
    snapshot lie within --root is judged so; any other is served as it
    is."""
    from collections import defaultdict

    from mushin._sweep_io import one_dir_per_cell

    groups: dict[tuple, list[Path]] = defaultdict(list)
    records: dict[Path, dict | None] = {}
    for h in hydra_dirs:
        run_dir = h.parent
        if _within_root(run_dir / STATUS_FILE, rootp) and _within_root(
            h / SNAPSHOT_HYDRA, rootp
        ):
            record = read_cell_status(run_dir)
            records[run_dir] = record
            run = (record or {}).get("run_id")
            groups[(sweep_of(run_dir), run if isinstance(run, str) else None)].append(
                run_dir
            )
    left_out = set()
    for (sweep_dir, _), run_dirs in groups.items():
        # The manifest names the dir read for a cell two dirs hold; one a
        # symlink leads out of --root is not read, as no other file is,
        # and the dir is then chosen as for a sweep without one.
        unread = {}
        if not _within_root(sweep_dir / MANIFEST_FILE, rootp):
            unread["manifest"] = Manifest(sweep_dir, [])
        kept = one_dir_per_cell(sweep_dir, run_dirs, records=records, **unread)
        left_out.update(set(run_dirs) - set(kept))
    served = [h for h in hydra_dirs if h.parent not in left_out]
    return sorted(served, key=lambda h: _job_sort_key(h, rootp))


def _name(path: Path, run_dir: Path) -> str:
    """``path`` as a run's ``errors`` names it: relative to its run dir."""
    return path.relative_to(run_dir).as_posix()


def _reason(error: BaseException) -> str:
    """Why a file could not be read, in one line: the error's type and text."""
    text = " ".join(str(error).split())
    return f"{type(error).__name__}: {text}"[:500]


def _unreadable(exps: list[Experiment]) -> dict:
    """``{job: {file: why}}`` of the runs that have a file the server could
    not read (``job`` the run's index, as a string), for the tools'
    responses: a run served without its config or a metrics file says so,
    rather than reading as one that has none."""
    return {str(i): dict(e.errors) for i, e in enumerate(exps) if e.errors}


def _describe_experiment(path: str | Path, root: str | Path | None = None) -> dict:
    """Summarize swept params, metric keys, and run/checkpoint counts. A key
    that two distinct paths give (`_ambiguous`) is listed under
    ``ambiguous_metric_keys`` (``ambiguous_params`` for the config) with
    those paths, in place of ``metric_keys`` (``swept_params``)."""
    p = _resolve(path, root)
    exps = _load_runs(p, root)
    metric_walks = [list(_leaves(e.metrics or {})) for e in exps]
    ambiguous_metrics = _ambiguous(metric_walks)
    metric_keys = sorted(
        {_key(path) for walk in metric_walks for path, _ in walk}
        - set(ambiguous_metrics)
    )
    cfg_walks = [list(_leaves(e.cfg)) for e in exps if e.cfg is not None]
    ambiguous_params = _ambiguous(cfg_walks)
    flats = [
        {
            _key(path): _to_jsonable(leaf)
            for path, leaf in walk
            if _key(path) not in ambiguous_params
        }
        for walk in cfg_walks
    ]
    swept: dict[str, list] = {}
    if flats:
        for k in sorted(set().union(*flats)):
            uniq: list = []
            for f in flats:
                v = f.get(k)
                if v not in uniq:
                    uniq.append(v)
            if len(uniq) > 1:
                swept[k] = uniq
    out = {
        "path": str(p),
        "num_runs": len(exps),
        "metric_keys": metric_keys,
        "swept_params": swept,
        "num_checkpoints": [len(e.ckpts) for e in exps],
    }
    if ambiguous_metrics:
        out["ambiguous_metric_keys"] = ambiguous_metrics
    if ambiguous_params:
        out["ambiguous_params"] = ambiguous_params
    unreadable = _unreadable(exps)
    if unreadable:
        out["unreadable"] = unreadable
    return out


def _as_scalar(value: Any):
    """Coerce a metric leaf to one number for cross-run reduction.

    Scalars pass through; a non-empty list of numbers is summarized by its last
    element (the final-epoch value for MetricsCallback sequences). Returns None
    for anything non-numeric, so it is skipped.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return value
    if isinstance(value, list) and value:
        last = value[-1]
        if isinstance(last, (int, float)) and not isinstance(last, bool):
            return last
    return None


def _reduce_metrics(runs: list[list[tuple[tuple, Any]]], how: str) -> dict:
    """Reduce numeric metric leaves across runs by 'mean' or 'std'.

    ``runs`` holds each run's leaves as ``(path, leaf)`` (`_leaves`), none of
    an ambiguous key, so a key names one path in every run: the leaves are
    grouped by it, never by flattening again. List-valued leaves (per-epoch
    sequences from MetricsCallback) are summarized by their final element
    before reducing across runs.
    """
    if how not in {"mean", "std"}:
        raise ValueError(f"unknown reduce '{how}'; use 'mean' or 'std'")
    by_key: dict[str, list] = {}
    for walk in runs:
        for path, leaf in walk:
            s = _as_scalar(_to_jsonable(leaf))
            if s is not None:
                by_key.setdefault(_key(path), []).append(s)
    out: dict[str, float] = {}
    for k in sorted(by_key):
        vals = by_key[k]
        if how == "mean":
            out[k] = sum(vals) / len(vals)
        else:
            out[k] = statistics.pstdev(vals) if len(vals) > 1 else 0.0
    return out


def _get_metrics(
    path: str | Path,
    metrics: list[str] | None = None,
    reduce: str | None = None,
    root: str | Path | None = None,
) -> dict:
    """Return per-run metrics, optionally filtered and reduced across runs.

    ``metrics``, when provided, matches a metric leaf by its full key (e.g.
    ``"fit_metrics.accuracy"``) or by its own key (``"accuracy"``; for a
    leaf written under the key ``"val.acc"``, that is ``"val.acc"``, not
    ``"acc"``), not by ``.pt`` filename stems; ``per_run`` then holds each
    run's matching leaves by full key. A key that two distinct paths give
    (`_ambiguous`) is left out of a filtered ``per_run`` and of ``reduced``,
    and listed under ``ambiguous_metric_keys`` with its paths; an
    unfiltered ``per_run`` holds each run's metrics as written, but for
    keys equal only as text within one mapping, which `_to_jsonable` leaves
    out and ``unreadable`` names.
    """
    p = _resolve(path, root)
    exps = _load_runs(p, root)
    walks = [list(_leaves(e.metrics or {})) for e in exps]
    ambiguous = _ambiguous(walks)
    wanted = set(metrics) if metrics is not None else None
    chosen = [
        [
            (path, leaf)
            for path, leaf in walk
            if _key(path) not in ambiguous
            and (
                wanted is None
                or _key(path) in wanted
                or (bool(path) and str(path[-1]) in wanted)
            )
        ]
        for walk in walks
    ]
    if wanted is None:
        per_run = [_to_jsonable(e.metrics or {}) for e in exps]
    else:
        per_run = [
            {_key(path): _to_jsonable(leaf) for path, leaf in walk} for walk in chosen
        ]
    # Reduce over the RAW values, but cap what goes into the response:
    # thousand-point per-epoch curves would otherwise flood the caller's
    # context.
    result = {
        "path": str(p),
        "num_runs": len(exps),
        "per_run": [_cap_sequences(m) for m in per_run],
    }
    if reduce is not None:
        result["reduced"] = _reduce_metrics(chosen, reduce)
    if ambiguous:
        result["ambiguous_metric_keys"] = ambiguous
    unreadable = _unreadable(exps)
    if unreadable:
        result["unreadable"] = unreadable
    return result


def _read_traceback(path: Path) -> tuple[str | None, str]:
    """A cell's ``mushin_error.txt``, as ``(run, traceback)``: the run its
    first line names (`split_error_file`; None in a file from before the
    line was written), and the rest. Runs now write it in UTF-8 on every
    platform; earlier releases wrote it in the machine's locale encoding
    (cp1252 on Western Windows), where an accented path is not valid UTF-8.
    ``decode_legacy`` tries both, the locale's being the right guess when the
    run and this server share a machine; "replace" keeps whatever is left
    readable rather than failing the tool."""
    from mushin._sweep_io import split_error_file

    return split_error_file(decode_legacy(path.read_bytes(), errors="replace"))


def _traceback_is_the_failures(
    cell: dict, run: str | None, written: float, manifest, manifest_mtime: float
) -> bool:
    """Whether a cell's ``mushin_error.txt`` (naming ``run``, None in a file
    from before it named one, written at ``written``) is the traceback of
    the failure `get_failures` lists for ``cell`` (a `_scan` row), not
    another run's: a late job of an earlier run writes its own into a dir
    the latest run took.

    - A file that names its run: that run is the failure's (the run its
      record names, or, for a cell only the ``manifest`` calls failed, the
      manifest's run).
    - An older file (mushin 0.21 and earlier wrote no run line), by its
      age alone: the manifest is the failure's run's word (beside a failed
      record, `manifest_is_runs`; for a cell only the manifest calls failed,
      ``dated``), and the file dates between the cell's snapshot (the row's
      ``snapshot_mtime``) and the manifest. The record's and the manifest's
      run ids say nothing of the file, which names none: a resume does not
      remove an earlier run's error file, so beside a later failure of the
      same cell it is that earlier run's. A copy that did not keep the
      files' times hides it, saying so."""
    if run is not None:
        if cell["by_manifest"]:
            ours = manifest.run_id
            return run == (ours if isinstance(ours, str) else cell["run_id"])
        return run == cell["run_id"]
    if cell["by_manifest"]:
        words = cell["dated"]
    else:
        words = manifest_is_runs(
            manifest.run_id, manifest_mtime, cell["run_id"], cell["status_mtime"]
        )
    after = cell["snapshot_mtime"] or cell["status_mtime"]  # no snapshot: its record
    return bool(words) and 0 < after <= written <= manifest_mtime


def _get_failures(path: str | Path, root: str | Path | None = None) -> dict:
    """Failed sweep cells: the cells ``mushin.show`` lists as failed (the
    latest run's, by the run its ``multirun.yaml`` names: not a row it lists
    as another run's, a record a late job of an earlier run wrote in a dir
    of the latest run, which is no cell of it; but a cell of the latest run
    that no record of it stands for, which its manifest calls failed, as a
    reload takes it), each with its
    error as the run's manifest records it (when the manifest describes
    that attempt) and its on-disk traceback (``mushin_error.txt``) when
    present. A manifest that cannot be read leaves the errors out, and says
    so under ``unreadable``; the failures are the cells' own records."""

    from mushin._show import _scan

    p = _resolve(path, root)
    if not p.exists():
        # Raise like every sibling tool: an empty-but-valid {"count": 0} for a
        # mistyped path would read as "the sweep had zero failures".
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    # The same scan as `show`'s: a dir that cannot be listed raises, as one
    # that is not there does, and so does a cell dir that cannot be read.
    # Files a symlink would lead out of --root are not read, and their
    # cells are not judged: `unreadable` names them, as `show`, which reads
    # them, may list one of them failed.
    outside: list[tuple[Path, list[Path]]] = []
    cells, manifest_mtime = _scan(
        p, mtimes=True, within=lambda f: _within_root(f, rootp), outside=outside
    )
    out: dict = {"path": str(p)}
    unreadable: dict[str, str] = {}
    for d, files in outside:
        names = (
            ["the cell dir"]
            if d in files
            else [f.relative_to(d).as_posix() for f in files]
        )
        unreadable[cell_name(p, d)] = (
            f"{_reached_outside_root(names)}: whether its cell failed is not known"
        )
    # The scan read neither the sweep's multirun.yaml nor its manifest
    # through a symlink out of --root: it scoped the sweep without them.
    record = multirun_path(p)
    if not _within_root(record, rootp) and record.exists():
        unreadable[record.relative_to(p).as_posix()] = _OUTSIDE_ROOT
    manifest = Manifest(p, [])
    mf = p / MANIFEST_FILE
    if not _within_root(mf, rootp):
        if mf.exists():
            unreadable[MANIFEST_FILE] = _OUTSIDE_ROOT
    else:
        manifest = Manifest.load_or_new(p, [])
        try:
            json.loads(mf.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        # What `Manifest.load_or_new` takes for no manifest: say why the
        # errors are missing rather than leave them out in silence.
        except (OSError, ValueError, RecursionError) as error:
            unreadable[MANIFEST_FILE] = _reason(error)
    if unreadable:
        out["unreadable"] = unreadable
    failures = []
    for cell in cells:
        if cell["status"] != "failed" or cell["another_run"]:
            continue
        key, where = combo_key(cell["combo"]), cell["dir"]
        entry = manifest.cells.get(key, {})
        # The manifest's error, if it describes this attempt, as a reload
        # takes it: it lists this dir, and is the run's whose record says
        # failed (`manifest_is_runs`: a run killed before its own manifest
        # leaves an earlier one), or, for a cell only the manifest calls
        # failed (no record of it stands), the run's whose snapshot is there
        # (``dated``, `_show._manifest_row`).
        if cell["by_manifest"]:
            current = cell["dated"]
        else:
            current = entry.get("dir") == cell_name(p, where) and manifest_is_runs(
                manifest.run_id, manifest_mtime, cell["run_id"], cell["status_mtime"]
            )
        failure = {
            "combo": key,
            "dir": cell_name(p, where),
            # A completed cell whose metrics file is not its record's has no
            # result (`_scan`): its reason, as a reload's `failures` give it.
            "error": cell.get("refused") or (entry.get("error") if current else None),
        }
        tb = where / ERROR_FILE
        if cell.get("held_by_another"):
            pass  # a cell its run failed in another's dir: its files are that one's
        elif tb.exists() and not _within_root(tb, rootp):
            failure["traceback_error"] = _OUTSIDE_ROOT
        elif tb.exists():
            try:
                run, text = _read_traceback(tb)
                written = tb.stat().st_mtime
            except OSError as error:
                failure["traceback_error"] = _reason(error)
            else:
                if _traceback_is_the_failures(
                    cell, run, written, manifest, manifest_mtime
                ):
                    failure["traceback"] = text[:4000]
                elif run is None:
                    failure["traceback_error"] = (
                        "the mushin_error.txt beside it names no run (mushin "
                        "0.21.0 or earlier wrote it) and does not date between "
                        "the cell's snapshot and the run's manifest: it is another "
                        "run's, or a copy did not keep the files' times, so it "
                        "cannot be shown to be this failure's run's and is not shown"
                    )
                else:
                    failure["traceback_error"] = (
                        "the mushin_error.txt beside it is another run's (a late "
                        "job of another run wrote it), or cannot be shown to be "
                        "this failure's run's, so it is not shown"
                    )
        failures.append(failure)
    out.update(count=len(failures), failures=failures)
    return out


def _get_provenance(
    path: str | Path,
    root: str | Path | None = None,
    include_config: bool = False,
) -> dict:
    """Per-run ``mushin_provenance.json`` records (git/packages, and the
    accelerator when the cell's process imported torch). A record that
    cannot be read, or is not a JSON object, is listed under
    ``unreadable`` with why.

    The per-run config (as written: interpolations unresolved) is omitted
    unless ``include_config``; it is the bulky part and ``get_config``
    already serves it."""

    p = _resolve(path, root)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    runs: dict = {}
    unreadable: dict = {}
    for f in sorted(p.glob("**/mushin_provenance.json")):
        where = str(f.parent.relative_to(p))  # "." for the root itself
        if not _within_root(f, rootp):
            unreadable[where] = _OUTSIDE_ROOT
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        # A record that cannot be read, or is not JSON (RecursionError for
        # one nested too deep): its run is listed apart, with why, rather
        # than left out as a run that recorded none.
        except (ValueError, OSError, RecursionError) as error:
            unreadable[where] = _reason(error)
            continue
        if not isinstance(rec, dict):
            unreadable[where] = f"not a JSON object: {type(rec).__name__}"
            continue
        if not include_config:
            rec.pop("config", None)
        runs[where] = rec
    out = {"path": str(p), "num_runs": len(runs), "runs": runs}
    if unreadable:
        out["unreadable"] = unreadable
    return out


def _get_config(
    path: str | Path,
    job: int | None = None,
    root: str | Path | None = None,
) -> dict:
    """Return the Hydra config for one run (``job``) or all runs, as written:
    its interpolations are not resolved. A run whose config could not be
    read has None for it, and the reason beside it: ``config_error`` for
    one run, ``config_errors`` (by job) for all. A config holding keys equal
    only as text is served without them, and the reason names them
    (`_clash_reason`)."""
    p = _resolve(path, root)
    exps = _load_runs(p, root)
    cfgs = [_to_jsonable(e.cfg) for e in exps]
    why = [e.errors.get(_CONFIG_FILE) for e in exps]
    if job is not None:
        if not 0 <= job < len(cfgs):
            raise ValueError(
                f"job {job} out of range; experiment has {len(cfgs)} run(s) at {p}"
            )
        out = {"path": str(p), "job": job, "config": cfgs[job]}
        if why[job] is not None:
            out["config_error"] = why[job]
        return out
    if len(cfgs) == 1:
        out = {"path": str(p), "config": cfgs[0]}
        if why[0] is not None:
            out["config_error"] = why[0]
        return out
    out = {"path": str(p), "configs": cfgs}
    errors = {str(i): w for i, w in enumerate(why) if w is not None}
    if errors:
        out["config_errors"] = errors
    return out


def _read_dataset(path: str | Path, root: str | Path | None = None) -> dict:
    """Summarize a saved netCDF dataset: dims, coords, data_vars, basic stats."""
    import xarray as xr

    p = _resolve(path, root)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    with xr.open_dataset(p) as ds:
        data_vars = {}
        for name, da in ds.data_vars.items():
            entry = {
                "dims": list(da.dims),
                "shape": list(da.shape),
                "dtype": str(da.dtype),
            }
            try:
                entry["mean"] = _to_jsonable(float(da.mean().item()))
                entry["min"] = _to_jsonable(float(da.min().item()))
                entry["max"] = _to_jsonable(float(da.max().item()))
            except (TypeError, ValueError):
                pass
            data_vars[str(name)] = entry
        return {
            "path": str(p),
            "dims": {str(k): int(v) for k, v in ds.sizes.items()},
            # Long coord axes (per-step/per-epoch dims) are summarized, not
            # dumped — a 10^4-point axis would flood the caller's context.
            "coords": {
                str(k): _cap_sequences(_to_jsonable(v.values), limit=100)
                for k, v in ds.coords.items()
            },
            "data_vars": data_vars,
        }


def _server_root(root: str | Path | None) -> Path:
    """Resolve the server's confinement root, defaulting to the current dir.

    A missing ``--root`` confines the server to the current working directory
    (the documented behavior), never the whole filesystem.
    """
    return (
        Path(root).expanduser().resolve() if root is not None else Path.cwd().resolve()
    )


def _says_why(tool, tool_error: type[Exception]):
    """``tool``, raising ``tool_error`` (the SDK's ``ToolError``) with the
    reason in place of the errors a tool anticipates: a path not found, or
    outside ``--root`` (`RootError`), a job out of range, a file that is no
    dataset. The SDK sends a ``ToolError``'s text to the client, and since
    mcp 2.3 only that: any other exception reaches it as ``Error executing
    tool <name>``, with no word of why (a typo and a root refusal read
    alike), and is logged as a crash. Anything else still is one."""

    @functools.wraps(tool)  # the SDK reads the tool's signature through it
    def says_why(*args, **kwargs):
        try:
            return tool(*args, **kwargs)
        except (OSError, ValueError) as error:
            raise tool_error(_reason(error)) from error

    return says_why


#: Why the server warns: it is deprecated in 0.22 and goes in 0.23, with the
#: `mcp` extra and the `mushin-mcp` script. It is a second reader of the sweep
#: directory beside `show`, `best`, `diff` and `load_from_dir`, which an agent
#: with a shell calls directly, and its `mcp` pin is the one upper bound on a
#: runtime dependency.
DEPRECATION = (
    "mushin's MCP server (mushin-mcp, mushin.mcp.create_server) is deprecated "
    "and will be removed in mushin 0.23, with the `mcp` extra. mushin.show, "
    "mushin.best, mushin.diff and MultiRunMetricsWorkflow().load_from_dir read "
    "the same runs from Python; `python -m mushin guide` shows how."
)


def create_server(root: str | Path | None = None):
    """Build the MCP stdio server. Needs the optional ``mcp`` extra.

    Deprecated since 0.22 and removed in 0.23, with the ``mcp`` extra and the
    ``mushin-mcp`` script: read the runs with `mushin.show`, `mushin.best`,
    `mushin.diff` and ``MultiRunMetricsWorkflow().load_from_dir`` instead.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    from mushin._zen import _warn_from_caller

    _warn_from_caller(DEPRECATION, DeprecationWarning)
    from mcp.server.mcpserver import MCPServer
    from mcp.server.mcpserver.exceptions import ToolError

    def says_why(tool):
        return _says_why(tool, ToolError)

    rootp = _server_root(root)
    mcp = MCPServer(
        "mushin",
        instructions=(
            "Read-only tools over a directory of completed mushin runs: list "
            "and describe experiments, read their metrics, configs, failures "
            "and provenance, and summarize saved datasets. The `guide` prompt "
            "and the `mushin://guide` resource hold mushin's usage guide for "
            "writing experiments, matching the installed version. This server "
            "is deprecated and will be removed in mushin 0.23; mushin.show, "
            "mushin.best and mushin.diff read the same runs from Python."
        ),
    )

    @mcp.tool()
    @says_why
    def list_experiments(root_dir: str | None = None) -> dict:
        """List experiment run directories (those containing a .hydra/ child)."""
        return _list_experiments(root_dir, rootp)

    @mcp.tool()
    @says_why
    def describe_experiment(path: str) -> dict:
        """Summarize an experiment: swept params, metric keys (each leaf's
        keys joined with '.'), run/ckpt counts, and under `unreadable` any
        run file that could not be read, with why. A key two different
        paths give (`{"a.b": 1}` and `{"a": {"b": 2}}`) is listed under
        `ambiguous_metric_keys` (`ambiguous_params`) with its paths instead."""
        return _describe_experiment(path, rootp)

    @mcp.tool()
    @says_why
    def get_metrics(
        path: str,
        metrics: list[str] | None = None,
        reduce: str | None = None,
    ) -> dict:
        """Per-run metrics, optionally reduced ('mean'/'std') across runs; a
        metrics file that could not be read is listed under `unreadable`.
        `metrics` keeps the leaves whose full key, or own key, it names. A
        key under `ambiguous_metric_keys` is left out of a filtered
        `per_run` and of `reduced`."""
        return _get_metrics(path, metrics, reduce, rootp)

    @mcp.tool()
    @says_why
    def get_config(path: str, job: int | None = None) -> dict:
        """Hydra config for one run (job index) or all runs, as written:
        its interpolations are not resolved. A config that could not be read
        is null, with its reason in `config_error` (`config_errors` by job);
        keys equal only as text (1 and "1") are left out, and named there."""
        return _get_config(path, job, rootp)

    @mcp.tool()
    @says_why
    def read_dataset(path: str) -> dict:
        """Summarize a saved netCDF dataset: dims, coords, data_vars, stats."""
        return _read_dataset(path, rootp)

    @mcp.tool()
    @says_why
    def get_failures(path: str) -> dict:
        """Failed cells of the sweep's latest run, as `mushin.show` lists them
        (combo, dir, the manifest's error, traceback)."""
        return _get_failures(path, rootp)

    @mcp.tool()
    @says_why
    def get_provenance(path: str, include_config: bool = False) -> dict:
        """Per-run provenance (git SHA, package versions, accelerator when the
        cell's process imported torch)."""
        return _get_provenance(path, rootp, include_config)

    # The guide reaches an agent through the same connection it inspects runs
    # with: a prompt (a slash command in Claude Code) and a resource (an
    # @-mention). Both return what `python -m mushin guide` prints.
    @mcp.prompt("guide")
    @mcp.resource("mushin://guide", mime_type="text/markdown")
    def guide() -> str:
        """mushin's usage guide for writing experiments, matching the
        installed version (what `python -m mushin guide` prints)."""
        return guide_text()

    return mcp


def _cap_sequences(obj: Any, limit: int = 200, head: int = 10) -> Any:
    """Recursively replace lists longer than ``limit`` with a size-safe
    ``{length, first, last, truncated}`` summary; short structures pass
    through unchanged."""
    if isinstance(obj, dict):
        return {k: _cap_sequences(v, limit, head) for k, v in obj.items()}
    if isinstance(obj, list):
        if len(obj) > limit:
            return {
                "length": len(obj),
                "first": obj[:head],
                "last": obj[-head:],
                "truncated": True,
            }
        return [_cap_sequences(v, limit, head) for v in obj]
    return obj


def _to_jsonable(obj: Any, clashes: list | None = None, at: tuple = ()) -> Any:
    """Convert torch/numpy/omegaconf values into JSON-serializable Python.

    A mapping's keys become text, as JSON's are. Keys equal only as text
    (``1`` and ``"1"``, which a ``.pt`` file or a YAML config can hold) would
    become one key holding one of the two values, a wrong answer for the
    other: neither entry is kept, and each such set of keys is appended to
    ``clashes`` with ``at``, the path to the mapping (`_clash_reason` reports
    them for the run's file)."""
    # A tensor's torch is imported: one this process never imported made none.
    torch = sys.modules.get("torch")
    if torch is not None and isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu()
        return _to_jsonable(obj.item() if obj.ndim == 0 else obj.tolist(), clashes, at)
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item(), clashes, at)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist(), clashes, at)
    if OmegaConf.is_config(obj):
        # resolve=False: never evaluate interpolations (e.g. ${oc.env:SECRET})
        # in the server process — that could leak secrets across the MCP boundary.
        return _to_jsonable(OmegaConf.to_container(obj, resolve=False), clashes, at)
    if isinstance(obj, dict):
        by_text: dict[str, list] = {}
        for k in obj:
            by_text.setdefault(str(k), []).append(k)
        if clashes is not None:
            clashes.extend((at, keys) for keys in by_text.values() if len(keys) > 1)
        return {
            str(k): _to_jsonable(v, clashes, (*at, k))
            for k, v in obj.items()
            if len(by_text[str(k)]) == 1
        }
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v, clashes, (*at, i)) for i, v in enumerate(obj)]
    if isinstance(obj, bool) or obj is None or isinstance(obj, (str, int)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    return str(obj)


class RootError(ValueError):
    """Raised when a requested path escapes the configured --root."""


def _resolve(path: str | Path, root: str | Path | None) -> Path:
    """Resolve ``path`` to an absolute Path, enforcing ``root`` containment.

    With a configured ``root``, a relative ``path`` is interpreted relative to
    that root (not the server's CWD), so a rooted server doesn't depend on the
    directory it was launched from.
    """
    rootp = Path(root).expanduser().resolve() if root is not None else None
    raw = Path(path).expanduser()
    if rootp is not None and not raw.is_absolute():
        raw = rootp / raw
    p = raw.resolve()
    if rootp is not None and p != rootp and rootp not in p.parents:
        raise RootError(f"{p} is outside the configured root {rootp}")
    return p


def _list_experiments(
    base: str | Path | None = None, root: str | Path | None = None
) -> dict:
    """List run directories (those containing a ``.hydra/`` child) under ``base``.

    ``root``, when set, confines ``base``: a ``base`` outside ``root`` is rejected.
    """
    target = base if base is not None else (root if root is not None else Path.cwd())
    p = _resolve(target, root)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    runs = sorted(str(d.parent) for d in p.glob(f"**/{SNAPSHOT_DIR}"))
    return {"root": str(p), "runs": runs, "count": len(runs)}
