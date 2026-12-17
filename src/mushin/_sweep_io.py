# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""On-disk primitives for resilient/resumable sweeps: canonical combo keys and
the per-job metrics sidecar + sweep manifest (see the sweep-resilience design).

Also the names of the layout Hydra writes, which mushin reads back (and
writes itself, for a cell it settles in the driver): ``multirun.yaml`` at the
sweep root, and each job's snapshot, ``config.yaml``, ``hydra.yaml`` and
``overrides.yaml`` under its ``hydra.output_subdir`` (``.hydra`` by default).
Every other module builds those paths through `multirun_path` and
`snapshot_path`, so a later change to the layout is one module (the Hydra
inventory's step 2; ``tests/test_sweep_layout.py`` checks no other module
spells a name of it)."""

from __future__ import annotations

import json
import os
import sys
import time
import uuid
from collections.abc import Callable, Container, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

METRICS_FILE = "mushin_metrics.json"
#: A cell's provenance record (`_provenance.write_provenance`).
PROVENANCE_FILE = "mushin_provenance.json"
MANIFEST_FILE = "mushin_sweep_manifest.json"
#: A failed cell's error text (under ``on_error="nan"``), its first line
#: naming the run that wrote it (`error_file_text`).
ERROR_FILE = "mushin_error.txt"
_ERROR_RUN = "mushin run: "

#: The sweep's record at its root, which Hydra's sweeper writes before the
#: first job: the sweep's config, its ``hydra`` node and the run it names.
MULTIRUN_FILE = "multirun.yaml"
#: Hydra's default ``hydra.output_subdir``: the folder under a job's dir that
#: holds its snapshot. A sweep run with ``hydra.output_subdir=null`` has none.
SNAPSHOT_DIR = ".hydra"
#: In a job's snapshot: its composed config, unresolved.
SNAPSHOT_CONFIG = "config.yaml"
#: In a job's snapshot: its ``hydra`` node (job number and id, group choices,
#: the overrides it ran with, the run it belongs to).
SNAPSHOT_HYDRA = "hydra.yaml"
#: In a job's snapshot: the task overrides it ran with, as a list.
SNAPSHOT_OVERRIDES = "overrides.yaml"


def multirun_path(root) -> Path:
    """The sweep record (`MULTIRUN_FILE`) at the sweep root ``root``."""
    return Path(root) / MULTIRUN_FILE


def read_multirun(root) -> Any:
    """``root``'s `MULTIRUN_FILE`, read by `mushin._hydra.load_yaml`, which
    raises what it raises (an OSError, FileNotFoundError included, or a
    YamlReadError), and a YamlReadError too for one that reads as YAML but
    is not the whole file Hydra wrote (`_refuse_part_written`). Every
    reader of a sweep reads its record here, and takes a missing or
    damaged one as it takes one that does not read at all."""
    from ._hydra import load_yaml

    cfg = load_yaml(multirun_path(root))
    _refuse_part_written(cfg, root)
    return cfg


#: The key run() names each launch's run by in its jobs' config, and in
#: the sweep record, which it sets by an override of Hydra's own:
#: ``++hydra.job.mushin_run_id='<id>'``.
_RUN_KEY = "hydra.job.mushin_run_id"


def _refuse_part_written(cfg: Any, root) -> None:
    """Raise `mushin._hydra.YamlReadError` for a sweep record ``cfg``
    (of sweep root ``root``) that names no run, or another, at
    ``hydra.job.mushin_run_id`` while its ``hydra.overrides.hydra`` holds
    the override run() set it by: only part of the file Hydra wrote.

    Hydra's sweeper writes the record in place, before the first job of a
    run (a resume's in a dir that holds the run before it), so a reader
    may meet the start of it, which reads as YAML as often as not: the
    ``hydra`` node's keys in the order Hydra writes them, ``overrides``
    (run()'s override among them, then the task's) before ``job``, and
    the run's name, ``job.mushin_run_id``, after both, the last
    line of either cut short. Taken whole, such a start named no run, and
    the views and a reload scoped the sweep as one from before runs were
    named, a reload over the axes the start held (a swept ``seed`` cut to
    ``+seed=ch`` read as a fixed text): a dataset of the wrong grid, with
    no word. Read again once the run has started, the record is whole."""
    from omegaconf import OmegaConf

    from ._hydra_yaml import hydra_run_stamp

    hydra = cfg.get("hydra") if OmegaConf.is_dict(cfg) else None
    if not OmegaConf.is_dict(hydra):
        return  # names no run: said by its readers (`multirun_output_subdir`)
    overrides = OmegaConf.select(hydra, "overrides.hydra", default=None)
    if not OmegaConf.is_list(overrides):
        return
    named = None
    for text in OmegaConf.to_container(overrides, resolve=False):
        key, _, value = str(text).partition("=")
        if key.lstrip("+~") == _RUN_KEY:
            named = value.strip().strip("'\"")
    if named is not None and hydra_run_stamp(cfg) != named:
        raise _not_a_sweep_record(
            root,
            f"names no run at {_RUN_KEY} while its hydra.overrides.hydra sets "
            f"it to {named!r}, so it holds only part of what Hydra wrote",
        )


def _not_a_sweep_record(root, what: str) -> Exception:
    """The `mushin._hydra.YamlReadError` a reader of the sweep record at
    the sweep root ``root`` raises for one that reads as YAML but does not
    say ``what`` it needs of it: not the file Hydra's sweeper writes, edited
    since, or one read while Hydra wrote it (in place, before the first
    job), whose cut-short text can read as a smaller config."""
    from ._hydra import YamlReadError

    return YamlReadError(
        f"{str(multirun_path(root))!r} {what}, which every reader of the sweep "
        "reads there: it is not the multirun.yaml Hydra writes for a sweep, was "
        "edited since, or was read while Hydra wrote it (read it again once "
        "the run has started)."
    )


def _hydra_node(cfg: Any, root) -> Any:
    """The ``hydra`` node of the sweep record ``cfg`` (`read_multirun` of
    sweep root ``root``), or `_not_a_sweep_record`'s error."""
    from omegaconf import OmegaConf

    hydra = cfg.get("hydra") if OmegaConf.is_dict(cfg) else None
    if not OmegaConf.is_dict(hydra):
        raise _not_a_sweep_record(root, "holds no `hydra` node")
    return hydra


def multirun_output_subdir(cfg: Any, root) -> str | None:
    """The folder below each job's dir that holds its Hydra snapshot, as
    the sweep record ``cfg`` (`read_multirun` of sweep root ``root``) names
    it: its ``hydra.output_subdir``, Hydra's default `SNAPSHOT_DIR` where the
    ``hydra`` node has none, None for ``null``. The one reading every reader
    of a sweep's cells takes (a reload, `_show._latest_run`), so they look
    for the same snapshots.

    Raises `mushin._hydra.YamlReadError`, naming the file and why, for a
    record that holds no ``hydra`` node, or whose ``output_subdir`` does not
    resolve there: an interpolation of what only each job's config holds
    (``.cfg_${hydra.job.num}``, which gave each job a folder of its own, and
    which run() now refuses before any job runs:
    `mushin._hydra.refuse_interpolated_output_subdir`). Before, the readers
    raised OmegaConf's error, naming no file."""
    hydra = _hydra_node(cfg, root)
    if "output_subdir" not in hydra:
        return SNAPSHOT_DIR
    try:
        value = hydra.output_subdir
    # OmegaConf's error, or whatever a resolver raises: said, not swallowed.
    except Exception as error:
        raise _not_a_sweep_record(
            root,
            "names the folder of each job's Hydra snapshot by "
            "hydra.output_subdir, which does not resolve there "
            f"({type(error).__name__}: {str(error).splitlines()[0]})",
        ) from error
    return None if value is None else str(value)


def multirun_task(cfg: Any, root) -> Any:
    """The overrides the sweep record ``cfg`` (`read_multirun` of sweep root
    ``root``) gives its sweeper, ``hydra.overrides.task``: what a reload
    reads the grid from. Raises `mushin._hydra.YamlReadError`, naming the
    file and why, for a record that holds no ``hydra`` node, or no list of
    overrides there that Hydra's parser takes (one cut short while Hydra
    wrote it ends in an override cut short too): before, the reload raised
    OmegaConf's or Hydra's own error, naming no file."""
    from hydra.errors import OverrideParseException
    from omegaconf import OmegaConf

    task = OmegaConf.select(_hydra_node(cfg, root), "overrides.task", default=None)
    if not OmegaConf.is_list(task):
        raise _not_a_sweep_record(root, "holds no list at hydra.overrides.task")
    try:
        _check_override_texts(OmegaConf.to_container(task, resolve=False))
    except (ValueError, OverrideParseException) as error:
        raise _not_a_sweep_record(
            root,
            "holds an override at hydra.overrides.task that Hydra's parser does "
            f"not take ({type(error).__name__}: {str(error).splitlines()[0]})",
        ) from error
    return task


def snapshot_job_dirs(root, output_subdir: Any = SNAPSHOT_DIR) -> list[Path]:
    """The job dirs below the sweep root ``root``, at any depth (a nested
    ``hydra.sweep.subdir`` puts them deeper): the `cell_dirs` that hold the
    snapshot folder ``output_subdir``, in their order. None when
    ``output_subdir`` is None: no job kept a snapshot to find it by."""
    if output_subdir is None:
        return []
    return [
        d for d in cell_dirs(root, output_subdir) if (d / str(output_subdir)).is_dir()
    ]


def cell_dirs(root, output_subdir: Any = SNAPSHOT_DIR) -> list[Path]:
    """The dirs under the sweep root ``root`` that may hold a cell, at any
    depth (a nested ``hydra.sweep.subdir`` puts them deeper): each that holds
    a status record or the snapshot folder ``output_subdir``, and each
    direct child of ``root`` besides (one with neither holds a cell of a
    sweep from before records, which only its manifest names, or none: its
    reader judges it). Sorted by `cell_name`, numbers in number order
    (`cell_sort_key`). Every reader of a sweep's cells takes them from here,
    so none finds a cell another misses.

    One walk, which never descends into a cell's dir (what lies inside it is
    its job's output: a Hydra app the task runs writes a snapshot there
    too), into the root's ``.mushin`` or ``mushin_jobs``, nor through a
    symlink to a dir (one is still read as a cell where it stands). At
    depth 1 it reads what a listing of the root does, and deeper only the
    dirs above the cells. So a cell dir inside another cell's dir is not
    found: one swept value a path prefix of another (``data=/x`` and
    ``data=/x/y`` under ``${hydra:job.override_dirname}``). A root that
    cannot be listed raises what listing it raises; a dir below it that
    cannot be is passed over."""
    from ._jobs import JOBS_DIR
    from ._resume import STATUS_FILE

    root = Path(root)
    skipped = {DISPLACED_DIR[0], JOBS_DIR}

    def holds_a_cell(d: Path) -> bool:
        if (d / STATUS_FILE).is_file():
            return True
        return output_subdir is not None and (d / str(output_subdir)).is_dir()

    found: list[Path] = []
    pending = [root]
    while pending:
        here = pending.pop()
        try:
            with os.scandir(here) as listing:
                entries = list(listing)
        except OSError:
            if here == root:
                raise
            continue
        for entry in entries:
            if here == root and entry.name in skipped:
                continue
            try:
                if not entry.is_dir():  # through a symlink too
                    continue
                linked = entry.is_symlink()
            except OSError:
                continue
            d = Path(entry.path)
            cell = holds_a_cell(d)
            if cell or here == root:
                found.append(d)
            if not cell and not linked:
                pending.append(d)
    return sorted(found, key=lambda d: cell_sort_key(cell_name(root, d)))


def cell_name(root, cell_dir) -> str:
    """A cell dir's name in its sweep: its path below the sweep root
    ``root``, parts joined by ``/`` (``3``; ``a_1/b_2`` under a nested
    ``hydra.sweep.subdir``). The sweep manifest names a cell's dir by it,
    and readers compare dirs by it: under a nested subdir, cells of
    different parents can share their last part. Compared as given, then
    absolute, then with symlinks resolved; a dir under none of those forms
    of ``root`` is named by its last part."""
    cell_dir, root = Path(cell_dir), Path(root)
    for here, top in (
        (cell_dir, root),
        (cell_dir.absolute(), root.absolute()),
        (cell_dir.resolve(), root.resolve()),
    ):
        try:
            return here.relative_to(top).as_posix()
        except ValueError:
            continue
    return cell_dir.name


def cell_sort_key(name: str) -> tuple:
    """A sort key for a `cell_name`, part by part: numeric parts first and
    in number order (``2`` before ``10``), then by the text itself (``0``
    before ``00``)."""
    return tuple(
        (0, int(part), part) if part.isascii() and part.isdigit() else (1, 0, part)
        for part in name.split("/")
    )


def snapshot_path(
    job_dir, name: str | None = None, output_subdir: Any = SNAPSHOT_DIR
) -> Path | None:
    """The folder of the Hydra snapshot of the job in ``job_dir``, under
    its ``hydra.output_subdir`` (``output_subdir``), or, given ``name``
    (`SNAPSHOT_CONFIG`, `SNAPSHOT_HYDRA`, `SNAPSHOT_OVERRIDES`), that file
    in it. None when ``output_subdir`` is None: the job wrote no snapshot."""
    if output_subdir is None:
        return None
    folder = Path(job_dir) / str(output_subdir)
    return folder if name is None else folder / name


def error_file_text(run_id: str | None, text: str) -> str:
    """What a run writes to a cell's `ERROR_FILE`: a first line naming the
    run (``run_id``; none for a runner from before runs were named), then
    ``text``. A late job of another run can write the file into a dir the
    run took, so only the file's own word says whose error it holds
    (`split_error_file`)."""
    return text if run_id is None else f"{_ERROR_RUN}{run_id}\n{text}"


def split_error_file(text: str) -> tuple[str | None, str]:
    """``(run, error)`` of an `ERROR_FILE`'s text: the run its first line
    names (`error_file_text`), and the error after it; ``(None, text)`` for
    a file from before the line was written."""
    first, sep, rest = text.partition("\n")
    if sep and first.startswith(_ERROR_RUN):
        run = first[len(_ERROR_RUN) :].strip()
        if run:
            return run, rest
    return None, text


def decode_legacy(
    data: bytes, *, encoding: str = "utf-8", errors: str = "strict"
) -> str:
    """Text from a file that mushin, a user or an earlier mushin release
    wrote: ``encoding`` first (UTF-8, which mushin now writes on every
    platform), then the machine's locale encoding, which earlier releases
    wrote and which Windows tools write by default (cp1252 on Western
    systems). ``errors`` applies to that fallback only.

    The locale encoding is ``locale.getencoding()``, not
    ``getpreferredencoding()``: in UTF-8 mode (``PYTHONUTF8=1``, which the
    agent guide recommends on Windows, and the default from Python 3.15) the
    latter says "utf-8", so a cp1252 file would fail UTF-8 twice."""
    import locale

    try:
        return data.decode(encoding)
    except UnicodeDecodeError:
        return data.decode(locale.getencoding(), errors)


def _esc(s: Any) -> str:
    """Escape the ``combo_key`` delimiters in a key or value so the join is
    injective: a value literally containing ``,`` or ``=`` cannot be confused
    with a separator. Clean values are unchanged (backward compatible)."""
    return str(s).replace("%", "%25").replace("=", "%3D").replace(",", "%2C")


def combo_key(combo: dict[str, Any]) -> str:
    """Canonical, order-stable, injective key for a swept-parameter combination.

    Delimiters inside keys/values are percent-escaped so that, e.g.,
    ``{'a': '1,b=2'}`` and ``{'a': 1, 'b': 2}`` do not collide.
    """
    return ",".join(f"{_esc(k)}={_esc(_scalar(combo[k]))}" for k in sorted(combo))


def type_defines(v: Any, method: str) -> bool:
    """Whether the type of ``v`` defines ``method`` (numpy's and torch's
    arrays and scalars define ``item`` and ``tolist``), looked up on the
    type, never the instance: a mapping that answers attribute access with
    its keys (an OmegaConf DictConfig, addict, Box, EasyDict) holding a key
    so named is no array, and calling that key's value raised, or read it
    as the array's. Never a Mapping."""
    return not isinstance(v, Mapping) and callable(getattr(type(v), method, None))


def array_scalar(v: Any) -> bool:
    """Whether ``v`` is a 0-d numpy or torch value (its type defines
    ``item``, and its ``ndim`` is 0), whose ``.item()`` is its Python value
    (`type_defines`)."""
    return type_defines(v, "item") and getattr(v, "ndim", None) == 0


def array_like(v: Any) -> bool:
    """Whether ``v``'s type defines ``tolist`` (a numpy array or scalar, a
    torch tensor, an ``array.array``), whose ``.tolist()`` is its values as
    Python's (`type_defines`)."""
    return type_defines(v, "tolist")


def _scalar(v: Any) -> Any:
    """Best-effort convert numpy/torch scalars & arrays to JSON-native values.

    A dict's keys become their text, as a cell's record holds them (JSON
    keys are text): the job keyed a swept ``{1: "a"}`` by its live value
    and the resume's map of the prior cells by its record's ``{"1": "a"}``,
    so the two never met and a resume ran every such cell again."""
    if array_like(v):  # numpy scalar/array, torch tensor
        return v.tolist()
    if isinstance(v, (list, tuple)):
        return [_scalar(x) for x in v]
    if isinstance(v, Mapping):
        return {str(k): _scalar(x) for k, x in v.items()}
    return v


# Strict-JSON encoding of ±Inf (json's own Infinity literal is non-standard).
# NaN keeps its legacy ``null`` encoding so pre-existing sidecars read the same.
_NONFINITE_TAG = "__mushin_nonfinite__"
_NONFINITE_VALUES = {"inf": float("inf"), "-inf": float("-inf")}


def _is_list_config(v: Any) -> bool:
    from omegaconf import ListConfig

    return isinstance(v, ListConfig)


def _json_normalize(
    v: Any, as_text: list | None = None, *, tag_nan: bool = False
) -> Any:
    """Recursively normalize a metric value to strict-JSON-native types.

    Handles the full metric shape (nested dicts and lists), converts
    numpy/torch scalars and arrays, maps NaN to ``None`` and ±Inf to a tagged
    marker so the file is valid JSON (``read_metrics_sidecar`` restores them
    to NaN / signed Inf), and stringifies any other type rather than letting an
    otherwise-successful task's sidecar write crash the sweep. A genuine
    ``None`` metric value also encodes as ``null``, so it reads back as NaN,
    the one remaining lossy case. ``as_text``, when given, collects the type
    of each value (and dict key) written as its text instead of as itself.
    ``tag_nan`` tags a NaN too, as a cell's combo is stored, where a ``null``
    is a swept None (#355).
    """
    import math

    if array_scalar(v):  # 0-d np/torch scalar
        v = v.item()
    elif array_like(v):  # numpy/torch array
        return _json_normalize(v.tolist(), as_text, tag_nan=tag_nan)
    if isinstance(v, Mapping):  # a UserDict or DictConfig too (#369)
        if as_text is not None:
            as_text.extend(type(k).__name__ for k in v if not isinstance(k, str))
        return {
            str(k): _json_normalize(x, as_text, tag_nan=tag_nan) for k, x in v.items()
        }
    if isinstance(v, (list, tuple)) or _is_list_config(v):
        # A ListConfig too (#369), as a list. Not any Sequence: a UserString
        # is one whose items are UserStrings again.
        return [_json_normalize(x, as_text, tag_nan=tag_nan) for x in v]
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, float):
        if math.isfinite(v):
            return v
        if math.isnan(v):
            return {_NONFINITE_TAG: "nan"} if tag_nan else None
        return {_NONFINITE_TAG: "inf" if v > 0 else "-inf"}
    if isinstance(v, (int, str)):
        return v
    if as_text is not None:
        as_text.append(type(v).__name__)
    return str(v)  # datetime, Path, arbitrary objects -> stringify, never crash


#: A dict whose keys are not all strings, as `exact_json` keeps it: JSON
#: writes a key only as its text, so ``{0: 'cat'}`` would read back as
#: ``{'0': 'cat'}``.
_ITEMS_TAG = "__mushin_items__"


def exact_json(v: Any) -> Any:
    """``v`` as `_json_normalize` writes it, each NaN tagged, except that a
    dict with a key other than a string (an ``int``, ``bool`` or finite
    ``float``, as a YAML config holds ``id2label: {0: cat}``) is kept as
    its tagged list of ``[key, value]`` items, which `restore_exact` reads
    back as that dict. A key of another type is written as its text, as
    `_json_normalize` writes it. A dict whose only key is a tag mushin
    writes is kept as its items too, so no dict of the user's reads back as
    another value."""
    import math

    def key(k: Any) -> Any:
        if array_scalar(k):
            k = k.item()
        if isinstance(k, (str, bool, int)) or (
            isinstance(k, float) and math.isfinite(k)
        ):
            return k
        return str(k)

    if array_scalar(v):
        v = v.item()
    elif array_like(v):
        return exact_json(v.tolist())
    if isinstance(v, Mapping):
        keys = list(v)
        if all(isinstance(k, str) for k in keys) and keys not in (
            [_ITEMS_TAG],
            [_NONFINITE_TAG],
        ):
            return {k: exact_json(x) for k, x in v.items()}
        return {_ITEMS_TAG: [[key(k), exact_json(x)] for k, x in v.items()]}
    if isinstance(v, (list, tuple)) or _is_list_config(v):
        return [exact_json(x) for x in v]
    return _json_normalize(v, tag_nan=True)


def restore_exact(v: Any) -> Any:
    """The value `exact_json` wrote, read back from JSON: each tagged list
    of items as its dict, each tagged NaN or infinity as its float."""
    tags = {**_NONFINITE_VALUES, "nan": float("nan")}
    if isinstance(v, dict):
        items = v.get(_ITEMS_TAG)
        if set(v) == {_ITEMS_TAG} and isinstance(items, list):
            try:
                return {k: restore_exact(x) for k, x in items}
            except (TypeError, ValueError):
                pass  # not the items mushin writes: a value as it reads
        tag = v.get(_NONFINITE_TAG)
        if set(v) == {_NONFINITE_TAG} and isinstance(tag, str) and tag in tags:
            return tags[tag]
        return {k: restore_exact(x) for k, x in v.items()}
    if isinstance(v, list):
        return [restore_exact(x) for x in v]
    return v


def _restore_nonfinite(v: Any) -> Any:
    """Inverse of the non-finite mapping in ``_json_normalize``: a ``None``
    in a metrics payload marks a value that was NaN on write (restored to NaN so
    metric columns stay float rather than object dtype on resume), and a tagged
    ``{"__mushin_nonfinite__": "inf"|"-inf"}`` marker restores to signed Inf."""
    if isinstance(v, dict):
        # Decode ONLY the exact marker we write; a user dict that merely shares
        # the tag key (any other value) round-trips unchanged.
        if set(v) == {_NONFINITE_TAG} and v[_NONFINITE_TAG] in _NONFINITE_VALUES:
            return _NONFINITE_VALUES[v[_NONFINITE_TAG]]
        return {k: _restore_nonfinite(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_restore_nonfinite(x) for x in v]
    return float("nan") if v is None else v


# A cell's combo tags a NaN too (`_json_normalize(tag_nan=True)`); metrics
# files keep NaN as null, so this table is the combo's alone.
_COMBO_NONFINITE = {**_NONFINITE_VALUES, "nan": float("nan")}


def restore_combo_value(v: Any) -> Any:
    """One value of a cell's stored combo as it was swept: a tagged NaN or
    infinity restored, a ``null`` left None (a swept None; a record from
    before NaN was tagged stored a NaN so too)."""
    if isinstance(v, dict):
        tag = v.get(_NONFINITE_TAG)
        # Only a tag mushin writes (a string): a list or dict there is a
        # value of the user's, and not hashable (#382).
        if (
            set(v) == {_NONFINITE_TAG}
            and isinstance(tag, str)
            and tag in _COMBO_NONFINITE
        ):
            return _COMBO_NONFINITE[tag]
        return {k: restore_combo_value(x) for k, x in v.items()}
    if isinstance(v, list):
        return [restore_combo_value(x) for x in v]
    return v


def combo_text(combo: Any) -> str:
    """A combo as a record stores it, as canonical text: two combos are the
    same cell's when their texts are equal. A NaN equals a NaN, and differs
    from None; 1, 1.0 and True differ, as their `combo_key` does."""
    return json.dumps(
        _json_normalize(combo, tag_nan=True), sort_keys=True, allow_nan=False
    )


def write_metrics_sidecar(job_dir, metrics: dict[str, Any]) -> str | None:
    """Write a cell's metrics file, and return a digest of what it wrote when
    no value had to be written as its text (an object with no JSON form,
    say), else None. A launcher that loses a job's result takes the file for
    it only when it still holds what the cell's record says it wrote (#345)."""
    as_text: list[str] = []
    text = _atomic_write_json(Path(job_dir) / METRICS_FILE, metrics, as_text)
    return None if as_text else _digest(text)


def as_recorded(metrics: dict[str, Any]) -> dict:
    """``metrics`` as a cell's metrics file holds them, read back as every
    reader of that file reads it (`read_metrics_sidecar`): a copy that
    shares no object with ``metrics``, each array, tensor or tuple a list,
    each NumPy or torch scalar a Python number, each key its text, None a
    NaN and any other value its text (`_json_normalize`).

    A cell's result as run() holds it: a reused or cached cell's result
    and a reload of the sweep come from the file, so a computed cell's,
    taken as the task returned it, could differ from what its file holds.
    A length-1 array kept a dimension a list loses, a float32 stayed
    float32, and a result the task kept mutating (a tracker's live summary)
    held what a later cell made of it."""
    return _restore_nonfinite(
        json.loads(json.dumps(_json_normalize(metrics), allow_nan=False))
    )


def read_metrics_sidecar_written(job_dir, digest: str) -> dict | None:
    """The metrics file of ``job_dir`` when it is the one whose digest
    `write_metrics_sidecar` returned, else None; read once, so what is
    checked is what is parsed."""
    try:
        text = (Path(job_dir) / METRICS_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    if _digest(text) != digest:
        return None
    try:
        return _restore_nonfinite(json.loads(text))
    except (ValueError, RecursionError):
        return None


def metrics_sidecar_differs(job_dir, digest: Any) -> bool:
    """Whether ``job_dir`` holds a metrics file other than the one whose
    digest `write_metrics_sidecar` returned: another job's, in a dir two
    cells share, which that job's own record will name (#406). False when
    the file is missing or unreadable, or ``digest`` is not a digest (the
    record does not claim the file), so the caller removes the file as
    every other failure path does."""
    if not isinstance(digest, str):
        return False
    try:
        text = (Path(job_dir) / METRICS_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return False
    return _digest(text) != digest


@dataclass(frozen=True)
class NotRecorded:
    """Why the metrics file in a cell dir is not the result of the record
    beside it (`metrics_not_recorded`): ``why``, the reason each reader
    words its own message around, and ``refused``. True: the record names
    another file (its digest), so the cell has no result. False: the record
    says its task returned None and wrote no file, so the record's own
    result, none, stands, and the file is only ignored."""

    why: str
    refused: bool


def metrics_not_recorded(
    cell_dir, record: Any, text: str | None = None
) -> NotRecorded | None:
    """Why the metrics file in ``cell_dir`` (``mushin_metrics.json``) is not
    the result of ``record``, the cell's status record there, or None when
    nothing says so. The one rule every reader of a cell's result takes
    (`read_recorded_metrics`, `load_metrics`, the MCP server, a resume's
    reuse), so none reads such a file as the cell's result:

    - refused: a completed record names the file it wrote (its ``metrics``,
      the digest `write_metrics_sidecar` returned), and the file there is
      another, so the cell has no result. A cell's metrics file and its
      record are written one after the other, so a kill between them (as a
      ``cache_dir`` hit in 0.21.0 and earlier could leave in a dir that held
      another cell's record), a copy of part of a dir, or a hand edit can
      leave another result, or a write cut short, beside a record. A file
      whose bytes are not UTF-8 text is not one the record wrote;
    - ignored: a completed record of one writer per attempt (its ``format``,
      `_resume.RECORD_FORMAT`) says its task returned None, and there is a
      file: no task of that attempt wrote it, so the cell completed with no
      metrics, and the file is not its result.

    None for a record that names neither (one from before the fields, a
    result with a value written as its text, a record that is not
    completed): such a record is read as it was. So is one that says its
    task returned None and has no format: in 0.20.0 and 0.21.0 every task of
    a job of several wrote its own record, so it can stand beside the
    metrics file its first task wrote, which is the cell's result (#374).
    None as well when there is no file (a lost file is reported as before),
    or, for a digest, when it cannot be read for another reason than its
    bytes (no permission: the reader's own read fails the same way).
    ``text`` is the file's text, for a caller that has read it; else it is
    read here. Only mushin's own metrics file is judged: a file a task
    writes itself (``metrics.pt``) is not the record's to vouch for."""
    if text is None:
        return _judge_file(cell_dir, record, *_read_text(cell_dir))
    return _judge_file(cell_dir, record, text, None)


def _read_text(cell_dir) -> tuple[str | None, BaseException | None]:
    """The text of ``cell_dir``'s metrics file, or the error reading it
    raised (`ValueError` for bytes that are not UTF-8 text)."""
    try:
        return (Path(cell_dir) / METRICS_FILE).read_text(encoding="utf-8"), None
    except (OSError, ValueError) as error:
        return None, error


def _judge_file(
    cell_dir, record: Any, text: str | None, error: BaseException | None
) -> NotRecorded | None:
    """`metrics_not_recorded`'s rule over the file's ``text``, or, when it
    could not be read, the ``error`` reading it raised."""
    from ._resume import record_format, wrote_no_metrics

    if isinstance(error, FileNotFoundError):
        return None
    if wrote_no_metrics(record) and (record_format(record) or 0) >= 1:
        return NotRecorded(_ignored(cell_dir), refused=False)  # whatever it holds
    if not _names_its_metrics(record):
        return None
    if text is None:
        # Bytes that are not UTF-8 text are no file mushin wrote; another
        # error leaves it unchecked, and the reader's own read fails alike.
        if isinstance(error, ValueError):
            return NotRecorded(_not_recorded(cell_dir), refused=True)
        return None
    if _digest(text) == record["metrics"]:
        return None
    return NotRecorded(_not_recorded(cell_dir), refused=True)


def _names_its_metrics(record: Any) -> bool:
    """Whether ``record`` is a completed one that names the metrics file it
    wrote by its digest (`metrics_not_recorded`)."""
    return (
        isinstance(record, dict)
        and record.get("status") == "completed"
        and isinstance(record.get("metrics"), str)
    )


def _not_recorded(cell_dir) -> str:
    """`metrics_not_recorded`'s reason for a file it refuses."""
    return (
        f"the metrics file beside its record in {str(cell_dir)!r} is not the "
        "one the record wrote (rewritten since, or a write cut short), so it "
        "is not the cell's result"
    )


def _ignored(cell_dir) -> str:
    """`metrics_not_recorded`'s reason for a file it ignores."""
    return (
        f"the metrics file beside its record in {str(cell_dir)!r} is not the "
        "cell's: the record says its task returned None and wrote none, so "
        "the file is ignored"
    )


def judged_metrics_text(cell_dir, record: Any) -> tuple[str | None, NotRecorded | None]:
    """``(text, why)``: the text of ``cell_dir``'s metrics file, read once
    (None where there is none, or it cannot be read), and
    `metrics_not_recorded`'s judgement of that text against ``record``. A
    reader parses this text, not the file read again, so what it judged is
    what it parses: a file rewritten between two reads (a resume's next
    attempt) was judged the record's and parsed as another
    (`read_recorded_metrics`, `load_metrics`)."""
    text, error = _read_text(cell_dir)
    return text, _judge_file(cell_dir, record, text, error)


def vouches_for_metrics(record: Any) -> bool:
    """Whether ``record`` is a completed one that names the metrics file it
    wrote by its digest, so a file `metrics_not_recorded` does not refuse
    beside it is, byte for byte, the one it wrote."""
    return _names_its_metrics(record)


def read_recorded_metrics(
    cell_dir, record: Any
) -> tuple[dict | None, NotRecorded | None]:
    """The metrics file of ``cell_dir`` as the result of ``record``, its
    status record: ``(metrics, None)``, the file as `read_metrics_sidecar`
    reads it (None when there is none, or it cannot be read or parsed), or
    ``(None, why)`` when it is not the record's result
    (`metrics_not_recorded`). The file is read once, so what is checked is
    what is parsed (`judged_metrics_text`)."""
    text, why = judged_metrics_text(cell_dir, record)
    if why is not None or text is None:
        return None, why
    try:
        return _restore_nonfinite(json.loads(text)), None
    except (ValueError, RecursionError):
        return None, None


def _digest(text: str) -> str:
    import hashlib

    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def read_metrics_sidecar(job_dir) -> dict | None:
    p = Path(job_dir) / METRICS_FILE
    if not p.exists():
        return None
    # A corrupt/unreadable sidecar is treated like a missing one (return None ->
    # the cell re-runs) rather than aborting an otherwise-resumable sweep.
    # ValueError, not just JSONDecodeError: an int past the parser's digit limit
    # raises a plain ValueError, and RecursionError guards a deeply nested file.
    try:
        return _restore_nonfinite(json.loads(p.read_text(encoding="utf-8")))
    except (ValueError, OSError, RecursionError):
        return None


def _atomic_write_text(path: Path, text: str, *, mkdir: bool = True) -> None:
    if mkdir:
        path.parent.mkdir(parents=True, exist_ok=True)
    # Unique temp name: a fixed `<path>.tmp` would let two concurrent writers
    # (e.g. two resume runs on the same working_dir) truncate each other
    # mid-write and rename half-written content over the target.
    tmp = path.with_suffix(f"{path.suffix}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        _while_held(lambda: tmp.replace(path))  # atomic on POSIX/Windows
    finally:
        # No residue if the replace raced or failed; a delete that fails here
        # must not mask the replace's own error.
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


#: How long, in seconds, each retry waits on Windows while another process
#: holds a sidecar (#357): about two seconds in all.
_HELD_WAITS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.5, 0.7)

#: On Windows a file another process has open cannot be replaced or deleted:
#: Python opens files without sharing them for deletion.
_WINDOWS = sys.platform == "win32"


def _while_held(operation: Callable[[], object]) -> None:
    """Run ``operation``, a replace or a delete of a sidecar, retrying it on
    Windows while another process has the file open (#357): it raises
    ``PermissionError`` there, so `mushin.show` on a running sweep, or a test
    polling the status files, would fail the cell whose record it read.
    mushin's own readers hold a file only while they read it. A process that
    holds one longer (a sync client, an antivirus scan) still fails the write
    after about two seconds. A Windows share mounted from another system
    (WSL's /mnt/c, SMB) is not seen as Windows: there it fails at once, as
    before."""
    if not _WINDOWS:
        operation()
        return
    for wait in _HELD_WAITS:
        try:
            operation()
            return
        except PermissionError:
            time.sleep(wait)
    operation()


def remove_sidecar(path: Path) -> bool:
    """Delete a sidecar if it is there, waiting on Windows while another
    process has it open (#357); best-effort, as every caller wants it:
    returns whether it is gone, and never raises an ``OSError``."""
    try:
        _while_held(lambda: Path(path).unlink(missing_ok=True))
    except OSError:
        return False
    return True


def carry_provenance(source, dest) -> None:
    """Make the provenance record in ``dest`` the one in ``source``: a copy
    of it, or none when ``source`` holds none (or none that reads).

    A cell reused from another dir (by a resume) or from a ``cache_dir``
    entry carries the record of the run that computed its result, as a cell
    that computes holds its own; and the cell's result going into the cache
    takes its record with it. ``dest`` may hold another cell's record (a dir
    the grid moved to it) or an earlier computation's (a reused
    ``working_dir``): left there, it would describe a computation that is not
    the result's. A copy that cannot be written leaves no record rather than
    that one, and one that cannot be removed either is named in a warning.
    Never raises an ``OSError``: a record of where a result came from is not
    worth the result."""
    src = Path(source) / PROVENANCE_FILE
    try:
        if os.path.samefile(src.parent, dest):
            return  # reused in its own dir, where its record is
    except OSError:
        pass  # one of the two is gone: not the same dir
    place_provenance(dest, read_provenance_text(source))


def read_provenance_text(cell_dir) -> str | None:
    """The text of ``cell_dir``'s provenance record, or None when it holds
    none (or none that reads)."""
    try:
        return (Path(cell_dir) / PROVENANCE_FILE).read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None


def place_provenance(dest, text: str | None) -> None:
    """Make ``dest``'s provenance record ``text``, or none when it is None
    (`carry_provenance`, from a record already read). Never raises an
    ``OSError``."""
    dst = Path(dest) / PROVENANCE_FILE
    if text is not None:
        try:
            _atomic_write_text(dst, text, mkdir=False)
            return
        except OSError:
            pass
    if not remove_sidecar(dst):
        from ._console import warn_best_effort

        warn_best_effort(
            f"provenance: {dst} could be neither replaced nor removed; it may "
            "describe a computation other than the one whose result is "
            "reused there."
        )


def publish_cache_entry(entry, metrics: dict[str, Any], record: str | None) -> None:
    """Publish a ``cache_dir`` entry at ``entry``: the metrics a cell computed
    and the text of its provenance record (None: the cell has none), whole.

    Both files are written into a dir staged beside ``entry``, which is then
    renamed to it, so no reader finds one file without the other, nor one
    computation's metrics beside another's record: two cells of the same key
    (concurrent sweeps on one ``cache_dir``) each wrote both files in place,
    and the entry could end up with the metrics of one and the record of the
    other. An entry already published (one holding its metrics) is kept:
    either computation's result is the key's, and readers may be reading it.
    One without metrics (one whose cell failed after it was written, or a
    computation killed mid-write before this) is set aside and replaced.
    Raises an ``OSError`` when the entry cannot be published."""
    import shutil

    entry = Path(entry)
    entry.parent.mkdir(parents=True, exist_ok=True)
    tag = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
    stage = entry.with_name(f".{entry.name}.{tag}.tmp")
    stage.mkdir()
    try:
        if record is not None:
            _atomic_write_text(stage / PROVENANCE_FILE, record, mkdir=False)
        write_metrics_sidecar(stage, metrics)
        # Each pass that finds a broken entry sets it aside; a writer that
        # publishes in between wins, and the next pass keeps its entry.
        for _ in range(3):
            try:
                _while_held(lambda: os.rename(stage, entry))
                return
            except OSError:
                if not entry.exists():
                    raise  # not a taken name: the rename's own error
            if read_metrics_sidecar(entry) is not None:
                return  # published by another cell of this key: kept
            aside = entry.with_name(f".{entry.name}.{tag}.old")
            try:
                _while_held(lambda aside=aside: os.rename(entry, aside))
            except FileNotFoundError:
                continue  # another writer set it aside first
            shutil.rmtree(aside, ignore_errors=True)
        raise OSError(f"cache entry {entry} kept changing while it was published")
    finally:
        shutil.rmtree(stage, ignore_errors=True)


def read_cache_entry(entry) -> tuple[dict, str | None] | None:
    """The metrics of the ``cache_dir`` entry ``entry`` and the text of its
    provenance record (None: it has none), read as a pair; None when it
    holds no metrics that read.

    An entry is published whole (`publish_cache_entry`) and never written in
    place, so its two files are one computation's while the path names the
    same entry: the entry's identity is checked before and after both are
    read, and a pass that saw it replaced reads it again. Taken once, so the
    record placed in a cell is the one read with its metrics."""
    entry = Path(entry)
    for _ in range(3):
        try:
            before = os.stat(entry)
        except OSError:
            return None
        metrics = read_metrics_sidecar(entry)
        if metrics is None:
            return None
        record = read_provenance_text(entry)
        try:
            after = os.stat(entry)
        except OSError:
            return None
        if (after.st_dev, after.st_ino) == (before.st_dev, before.st_ino):
            return metrics, record
    return None


def _atomic_write_json(path: Path, payload: Any, as_text: list | None = None) -> str:
    # Normalize every sidecar to strict-JSON-native values (nested numpy,
    # non-finite floats -> None, non-native -> str) so a write never emits
    # the invalid `NaN`/`Infinity` literals nor crashes on an exotic value.
    # `as_text` collects what had to be written as its text. Returns the text.
    text = json.dumps(_json_normalize(payload, as_text), indent=2, allow_nan=False)
    _atomic_write_text(path, text)
    return text


def _strings(value: Any) -> list[str] | None:
    """``value`` when it is a list of strings, as a manifest's ``params``
    and ``tags`` are written; else None."""
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return value
    return None


def _cell_entry(value: Any) -> dict:
    """A manifest's cell entry as mushin writes it (`Manifest.mark`,
    `Manifest.from_cell_status`), field by field: a ``dir`` that is not a
    non-empty string, a ``status`` or ``error`` that is not a string, and
    ``others`` that are not non-empty strings each read as absent. An entry
    that is not a mapping is an entry none of whose fields can be read
    (``{}``), not an absent one: the manifest still lists its cell, so a
    reader that scopes a sweep to the cells its manifest lists keeps it, and
    finds its dir from its own record, as a resume does for a cell with no
    dir to read."""
    if not isinstance(value, dict):
        return {}
    entry = dict(value)
    for field, fits in (
        ("dir", lambda v: isinstance(v, str) and bool(v)),
        ("status", lambda v: isinstance(v, str)),
        ("error", lambda v: isinstance(v, str)),
        ("others", lambda v: _strings(v) is not None and all(v)),
    ):
        if field in entry and not fits(entry[field]):
            del entry[field]
    return entry


class Manifest:
    """Tracks each requested grid cell's status in <working_dir>/mushin_sweep_manifest.json."""

    SCHEMA = 1

    def __init__(
        self,
        root: Path,
        params: list[str],
        cells: dict | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
        interpolated: dict | None = None,
        run_id: str | None = None,
    ):
        self.root = Path(root)
        self.params = list(params)
        self.cells: dict[str, dict] = cells or {}
        # Free-form sweep-level lineage annotations (see run(notes=, tags=)).
        self.notes = notes
        self.tags = list(tags) if tags else []
        # The coordinates the run gave each swept axis whose override holds
        # an interpolation, with the run's id (#353): {"run_id", "coords"}.
        self.interpolated = interpolated
        # The run that wrote this manifest (`hydra.job.mushin_run_id`), so a
        # reader can tell whether the latest run (the one multirun.yaml
        # names) has finished, or the file is an earlier run's: a run that
        # raises, or is killed, writes none and leaves the last one in place.
        # None for a manifest from before it was recorded.
        self.run_id = run_id

    @classmethod
    def load_or_new(cls, root, params: list[str]) -> Manifest:
        p = Path(root) / MANIFEST_FILE
        if p.exists():
            # A manifest truncated by a mid-write kill is treated like a
            # missing one (same policy as the metrics sidecar): the per-cell
            # status sidecars remain the durable source of truth, so resume
            # reconstructs from them instead of aborting the whole sweep.
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
            # ValueError, not just JSONDecodeError: bytes that are not
            # UTF-8 raise UnicodeDecodeError, a corrupt file all the same;
            # RecursionError a file nested too deep, as for the sidecars.
            except (ValueError, OSError, RecursionError):
                return cls(root, params)
            # A valid-JSON manifest of the wrong SHAPE (list payload, non-dict
            # cells) degrades like a corrupt one instead of crashing callers.
            if not isinstance(d, dict):
                return cls(root, params)
            # Each field is checked on its own, as mushin writes it: a field
            # of another type (a hand edit, another tool's file) reads as
            # absent, as a damaged file does, rather than reaching a reader
            # that would iterate, hash or `list()` it (a string `tags` read
            # as its characters), or take a number for a dir's name (a
            # resume would raise for the whole sweep). A cell's entry too.
            cells = d.get("cells")
            cells = (
                {k: _cell_entry(v) for k, v in cells.items()}
                if isinstance(cells, dict)
                else {}
            )
            read_params = _strings(d.get("params"))
            return cls(
                root,
                params if read_params is None else read_params,
                cells,
                notes=d["notes"] if isinstance(d.get("notes"), str) else None,
                tags=_strings(d.get("tags")),
                interpolated=(
                    d["interpolated"]
                    if isinstance(d.get("interpolated"), dict)
                    else None
                ),
                run_id=d["run_id"] if isinstance(d.get("run_id"), str) else None,
            )
        return cls(root, params)

    @classmethod
    def from_cell_status(
        cls,
        root,
        params: list[str],
        output_subdir: Any = SNAPSHOT_DIR,
        lost: list | None = None,
    ) -> Manifest:
        """Reconstruct a manifest, kill-durably, by scanning per-cell status
        sidecars in the sweep's cell dirs (`cell_dirs`, at any depth, by
        snapshot folder ``output_subdir``; each written from inside its own
        job, so a mid-sweep process kill cannot lose completed cells), and the
        completed cells a resume set aside (`displaced_records`), which a
        resume that was killed or raised may have left there, and those a
        resume that saved its manifest kept as what may be a result's only
        copy (`clear_displaced`).

        Backward compatible: seeds from the legacy end-of-run manifest first,
        so a sweep dir created before per-cell sidecars existed still resumes;
        per-cell sidecars (when present) are authoritative and overlay the
        seed, and a seeded entry whose dir now holds another cell's record
        is dropped: a later run took that dir (a run that raised, or was
        killed, saves no manifest of its own), so the seed no longer
        describes it.

        A cell can be recorded completed more than once: a reused
        working_dir holds earlier runs' dirs, and a resume's set-aside
        entries. Its entry names every such record, newest first (by the
        record file's time, ties by dir name, numeric names first, so the
        order never depends on how the filesystem lists the dirs): ``dir``
        the newest, ``others`` the rest, each by its `cell_name`. A resume's job reuses the first
        whose fingerprints match its own (`_TaskRunner._settle`): only the
        job can take them. A cell with no completed record takes its newest
        record's status.

        Only a manifest of a sweep from before runs were named seeds a
        completed cell whose dir holds no record. One that names its run was
        written by a mushin that records every cell, so such a cell lost its
        record since (`lost_records`), and the metrics file beside it is no
        result any reader takes: the resume runs it again, unless another
        record names it completed. ``lost``, when given, collects ``(key,
        dir)`` of each such cell that none does, for the resume to name."""
        from ._resume import read_cell_status

        root = Path(root)
        # Seed from the legacy manifest (empty if none) -> pre-upgrade sweeps still
        # resume their completed cells.
        m = cls.load_or_new(root, params)
        if not root.exists():
            return m
        found: dict[str, list[tuple[tuple, str, str]]] = {}
        held: dict[str, str] = {}  # dir's cell_name -> the key of its record
        for d in cell_dirs(root, output_subdir):
            s = read_cell_status(d)
            # Skip missing/wrong-shape sidecars (read_cell_status already drops
            # non-dict payloads); combo must be a mapping for combo_key.
            if s is None or not isinstance(s.get("combo"), dict):
                continue
            key = combo_key(s["combo"])
            name = cell_name(root, d)
            held[name] = key
            status = s.get("status", "pending")
            found.setdefault(key, []).append((_newest_first(d, root), name, status))
        for key, entry in list(m.cells.items()):
            if held.get(str(entry.get("dir")), key) != key:
                del m.cells[key]
        # A completed cell of a run that names itself, whose dir holds no
        # record of a cell that reads: not a sweep from before records, whose
        # manifest alone says where a cell completed. A record of the cell
        # elsewhere (an earlier run's dir, an entry set aside) still names it
        # below. An entry whose dir holds a record of it that reads is not.
        gone = lost_records(
            m,
            m.run_id,
            known={k for k, e in m.cells.items() if str(e.get("dir")) in held},
        )
        for key, _ in gone:
            del m.cells[key]
        store = _displaced_root(root)
        for key, wheres in displaced_records(root).items():
            for where in wheres:
                entry = store / Path(where).name
                found.setdefault(key, []).append(
                    (_newest_first(entry, root), where, "completed")
                )
        for key, records in found.items():
            records.sort()
            completed = [where for _, where, status in records if status == "completed"]
            if completed:
                m.cells[key] = {"dir": completed[0], "status": "completed"}
                if len(completed) > 1:
                    m.cells[key]["others"] = completed[1:]
            else:
                _, where, status = records[0]
                m.cells[key] = {"dir": where, "status": status}
        if lost is not None:
            # Only those no other record names completed: one that does (an
            # earlier run's dir in a reused working_dir) is reused from it.
            lost.extend(
                (key, where)
                for key, where in gone
                if m.cells.get(key, {}).get("status") != "completed"
            )
        return m

    def mark(
        self, combo: dict, *, dir: str, status: str, error: str | None = None
    ) -> None:
        entry = {"dir": str(dir), "status": status}
        if error is not None:
            entry["error"] = error
        self.cells[combo_key(combo)] = entry  # replace in place

    def is_complete(self) -> bool:
        return all(v.get("status") == "completed" for v in self.cells.values())

    def save(self) -> None:
        payload = {"schema": self.SCHEMA, "params": self.params, "cells": self.cells}
        # Only emit lineage keys when set, so a manifest without notes/tags is
        # unchanged from prior behavior.
        if self.notes is not None:
            payload["notes"] = self.notes
        if self.tags:
            payload["tags"] = self.tags
        if self.interpolated:
            payload["interpolated"] = self.interpolated
        if self.run_id is not None:
            payload["run_id"] = self.run_id
        _atomic_write_json(self.root / MANIFEST_FILE, payload)


#: Where a resume sets aside the completed cells it may reuse, under the
#: sweep root: `<root>/.mushin/displaced/<entry>/`, each entry one cell's
#: status record and metrics file. Two levels down, with no `.hydra`, so no
#: reader of a sweep's cell dirs (`root/*/`, `**/.hydra`) takes an entry for
#: a cell.
DISPLACED_DIR = (".mushin", "displaced")


def _newest_first(cell_dir: Path, root) -> tuple:
    """A sort key that puts a cell's newest record first: its record file's
    time (ns), then its dir's name in the sweep at ``root`` (`cell_name`,
    by `cell_sort_key`: numeric parts first and in number order, then by the
    text itself, ``0`` before ``00``), so records of the same tick (a coarse
    clock) sort the same way however the filesystem lists them. A record
    whose time cannot be read sorts last."""
    from ._resume import STATUS_FILE

    try:
        written = (cell_dir / STATUS_FILE).stat().st_mtime_ns
    except OSError:
        written = -1
    return (-written, cell_sort_key(cell_name(root, cell_dir)))


def _displaced_root(root) -> Path:
    return Path(root).joinpath(*DISPLACED_DIR)


def is_displaced(where: str) -> bool:
    """Whether a prior cell's ``dir`` (relative to the sweep root) is an
    entry `set_aside` made, not a cell dir."""
    return Path(where).parts[: len(DISPLACED_DIR)] == DISPLACED_DIR


def set_aside(root, key: str, where: str) -> str:
    """Set aside the completed cell ``key`` whose record is in ``root /
    where``, before a resume launches any job: its status record, metrics
    file and provenance record, as they are now, go into an entry of their
    own, whose path (relative to ``root``) the resume then reads the cell
    from.

    A resume runs its cells in grid order, each job writing its own dir
    first; a completed cell the grid moved (a value prepended to an axis)
    would otherwise find its dir rewritten by the job that now takes it, and
    be re-run, or, without a fingerprint to tell, take the other cell's
    result for its own. The files are hard links where the filesystem
    allows (no copy of the data; mushin replaces a record or metrics file
    by renaming a new one over it, and removes one by unlinking it, so the
    entry keeps the file as it was), else copies. The dir keeps its files:
    the job that takes it reads them to mark the checkpoints there as
    another cell's (#355). The entry also holds the cell's key, for a cell
    from a sweep from before records, which has none to read it from. It is
    made under a temporary name and renamed into place, so an entry a kill
    cut short is never read (`displaced_records`).

    An entry holds one record as it was: one already set aside for this
    cell and dir that holds the same files (left by a resume that was
    killed, or kept as what may be a result's only copy, `clear_displaced`)
    is returned as it is, and one that holds other files (the dir was
    written since) stays beside the new one, never replaced: it may be the
    only copy of an earlier result of the cell (another config's, which a
    later resume may match). Raises ``OSError`` when it cannot be made."""
    import hashlib
    import shutil

    from ._resume import STATUS_FILE

    source = Path(root) / where
    store = _displaced_root(root)
    # One entry per record set aside: a cell recorded completed in more than
    # one dir has an entry for each (`Manifest.from_cell_status`), named by
    # the cell and the dir, then numbered in the order they were set aside,
    # so entries of one time sort the same way on every listing, the
    # earlier first (`_newest_first`).
    prefix = hashlib.sha256(f"{key}\0{where}".encode()).hexdigest()[:32]
    # The provenance record too, which a resume that reuses the cell from
    # the entry carries into the cell's dir (`carry_provenance`).
    files = [
        f for f in (METRICS_FILE, STATUS_FILE, PROVENANCE_FILE) if (source / f).exists()
    ]
    numbers = [-1]
    for entry in sorted(store.glob(f"{prefix}-*")) if store.exists() else ():
        number = entry.name[len(prefix) + 1 :]
        if not number.isdigit():
            continue  # one a kill cut short, under its temporary name
        if _holds_the_same(entry, source, files):
            return Path(*DISPLACED_DIR, entry.name).as_posix()
        numbers.append(int(number))
    name = f"{prefix}-{max(numbers) + 1:04d}"
    tmp = store / f"{name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
    tmp.mkdir(parents=True)
    try:
        for file in files:
            try:
                os.link(source / file, tmp / file)
            except OSError:
                shutil.copy2(source / file, tmp / file)
        (tmp / _DISPLACED_KEY).write_text(key, encoding="utf-8")
        tmp.rename(store / name)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    return Path(*DISPLACED_DIR, name).as_posix()


def _holds_the_same(entry: Path, source: Path, files: list[str]) -> bool:
    """Whether the set-aside ``entry`` holds exactly ``files`` of
    ``source``, each the same file (a hard link) or the same bytes (a
    copy)."""
    import filecmp

    from ._resume import STATUS_FILE

    # An entry made before the provenance record was set aside holds none,
    # and is not the same as one that does: the new one is made beside it.
    held = [
        f for f in (METRICS_FILE, STATUS_FILE, PROVENANCE_FILE) if (entry / f).exists()
    ]
    if held != files:
        return False
    try:
        return all(
            os.path.samefile(entry / f, source / f)
            or filecmp.cmp(entry / f, source / f, shallow=False)
            for f in files
        )
    except OSError:  # one went meanwhile: not known to be the same
        return False


#: The file of a set-aside entry that names its cell's key (`set_aside`).
_DISPLACED_KEY = "mushin_displaced_key.txt"


def displaced_records(root) -> dict[str, list[str]]:
    """``{combo_key: [entry, ...]}`` of the completed cells set aside in
    ``root`` (`set_aside`), each entry relative to ``root``, in name order
    (`Manifest.from_cell_status` orders them by time): an entry whose record
    reads and says completed, keyed by the combo it holds; or, with no
    record (a cell from a sweep from before records, set aside as its
    manifest said it completed), by the key the entry names. Empty when
    there is none."""
    found: dict[str, list[str]] = {}
    for key, where, _ in _displaced_entries(root):
        found.setdefault(key, []).append(where)
    return found


def _displaced_entries(root) -> list[tuple[str, str, dict | None]]:
    """``(combo_key, entry, combo)`` of each completed cell set aside in
    ``root``, as `displaced_records` lists them: ``combo`` is the one its
    record holds, or None for an entry with no record, which only its key
    names."""
    from ._resume import STATUS_FILE, read_cell_status

    store = _displaced_root(root)
    found: list[tuple[str, str, dict | None]] = []
    try:
        entries = sorted(store.iterdir())
    except OSError:  # none set aside (or unreadable: as none)
        return found
    for entry in entries:
        if entry.suffix == ".tmp" or not entry.is_dir():
            continue
        where = Path(*DISPLACED_DIR, entry.name).as_posix()
        record = read_cell_status(entry)
        if record is None:
            if (entry / STATUS_FILE).exists():
                continue  # a record that cannot be read: no cell's
            try:
                key = (entry / _DISPLACED_KEY).read_text(encoding="utf-8")
            except (OSError, ValueError):
                continue  # not an entry `set_aside` made
            found.append((key, where, None))
            continue
        if record.get("status") == "completed" and isinstance(
            record.get("combo"), dict
        ):
            found.append((combo_key(record["combo"]), where, record["combo"]))
    return found


def unclaimed_displaced(root) -> dict[str, list[str]]:
    """``{combo_key: [entry, ...]}`` of the entries a resume set aside in
    ``root`` (`displaced_records`) whose cell no cell dir records completed
    with its result, as a resume reads the dirs (`Manifest.from_cell_status`)
    and every reader takes a result (`metrics_not_recorded`: a completed
    record beside a metrics file it did not write holds none). Each may be
    the only copy of its cell's result: `clear_displaced` keeps them, a later
    resume reuses them, and `show` counts them.

    A cell is matched as a resume matches it, by its combo as a record
    stores it (`combo_text`), not by its key: ``x=1`` and ``x="1"`` share a
    key, and a resume over the strings would otherwise count the int cells'
    entries claimed, and let them go. An entry with no record, which only
    its key names, is matched by that key."""
    from ._resume import read_cell_status

    held = _displaced_entries(root)
    if not held:
        return {}
    recorded, recorded_keys = set(), set()
    for d in cell_dirs(root):
        record = read_cell_status(d)
        if not (
            record is not None
            and record.get("status") == "completed"
            and isinstance(record.get("combo"), dict)
        ):
            continue
        not_its = metrics_not_recorded(d, record)
        if not_its is None or not not_its.refused:  # an ignored file: its result
            recorded_keys.add(combo_key(record["combo"]))
            text = _stored_text(record["combo"])
            if text is not None:
                recorded.add(text)
    unclaimed: dict[str, list[str]] = {}
    for key, where, combo in held:
        if combo is None:
            claimed = key in recorded_keys
        else:
            text = _stored_text(combo)
            claimed = text is not None and text in recorded
        if not claimed:
            unclaimed.setdefault(key, []).append(where)
    return unclaimed


def _stored_text(combo: dict) -> str | None:
    """A record's combo as `combo_text` writes it, the text `same_cell`
    compares, or None for one it cannot write (which is no cell's)."""
    try:
        return combo_text(combo)
    except Exception:  # noqa: BLE001 - no cell's, as for same_cell
        return None


def clear_displaced(root) -> None:
    """Remove the entries a resume set aside in ``root`` whose cells are
    recorded completed in a cell dir again, with their results, once the run
    has saved its manifest: each cell the run reused, or ran again (under
    another config), and each its grid left out whose dir still holds its
    record. An entry is kept while it may be the only copy of its cell's
    result (`unclaimed_displaced`): a job that ended before its runner
    started, under ``on_error="nan"``, is recorded failed over that result
    in the cell's dir (`_record_dead_cell`), as is a job of several tasks one
    of which died after the first reused it; a cell the grid left out may
    have had its dir taken by another cell's job; and a completed record
    beside a metrics file it did not write holds no result. A later resume
    reuses the result from the entry, after comparing its config and code; a
    later run that records the cell completed in a dir lets it go. Deleting
    the entries by hand while no run is under way loses nothing but those
    results, which a later resume then computes again. Entries are never
    removed while a run is under way, so every task of a job of several, and
    every cell, reads the same ones (`_TaskRunner._settle`); until the save,
    a resume that raised or was killed leaves every entry for the next one
    (`Manifest.from_cell_status`). An entry that cannot be removed is warned
    about: it stays harmless, but holds copies of results the user may think
    gone."""
    import shutil

    store = _displaced_root(root)
    if not store.exists():
        return
    kept = {
        Path(where).name
        for wheres in unclaimed_displaced(root).values()
        for where in wheres
    }
    if kept:
        try:
            entries = list(store.iterdir())
        except OSError:
            entries = []
        for entry in entries:
            if entry.name not in kept:
                shutil.rmtree(entry, ignore_errors=True)
        stays = [e for e in entries if e.name not in kept and e.exists()]
    else:
        shutil.rmtree(store, ignore_errors=True)
        try:
            store.parent.rmdir()  # `.mushin`, when nothing else is in it
        except OSError:
            pass  # something else is there, or it is gone: either way, done
        stays = [store] if store.exists() else []
    if stays:
        from ._console import warn_best_effort

        warn_best_effort(
            f"mushin could not remove {str(stays[0])!r}"
            + (f" and {len(stays) - 1} more" if len(stays) > 1 else "")
            + ", where a resume set aside the completed cells it could reuse; a "
            "later resume may still reuse those results (after comparing their "
            "config and code), so delete it if the results should go.",
            stacklevel=3,
        )


#: `latest_run_dirs`'s ``run_id`` when the caller has not read multirun.yaml.
_READ_IT = object()


@dataclass(frozen=True)
class RecordJudgement:
    """How every reader of a sweep takes a cell dir's status record
    (`judge_record`): ``record`` (None when it has none, or none that
    reads), ``stands``, ``keyed_by_record`` and ``late``."""

    record: dict | None
    stands: bool
    keyed_by_record: bool
    late: bool = False


def judge_record(
    cell_dir,
    snapshot: Path | None,
    record: Any = _READ_IT,
    *,
    latest_run: str | None = None,
) -> RecordJudgement:
    """The one judgement of a cell dir's status record beside its Hydra
    snapshot (``<dir>/<output_subdir>/hydra.yaml``; None when the dir has
    none to judge it by), which `_show._scan`, `load_from_dir` and
    `one_dir_per_cell` all take, so they cannot diverge. ``latest_run`` is
    the run the sweep's multirun.yaml names (None when it names none, or the
    caller does not know it):

    - ``stands`` is False when the record is another run's than the
      snapshot's (`record_of_another_run`) and older than the snapshot: the
      job died after Hydra's snapshot and before its first record, so the
      record is an earlier run's, not the dir's cell, which has no record
      (#355). It is False too, whatever the two files' ages, for a record
      that names another run than ``latest_run``, or none, beside a
      snapshot that names ``latest_run``: no record of the latest run's
      cell is there (a late job of an earlier run wrote over it, or a copy
      that did not keep the files' times, ``cp -r``, made the dead job's
      earlier record look the newer). A record that names no run is an
      earlier mushin's, or a hand's: a run that stamps its snapshots stamps
      every record it writes. Such a record newer than the snapshot is
      ``late``: `show` lists it as a row of another run than the latest;
    - ``keyed_by_record`` is True when the record stands, names a run and
      the snapshot names another, whichever run is ``latest_run``: the
      record's job wrote no snapshot of its own there, so the snapshot is
      another run's, of whatever cell that run put in the dir, and the cell
      is the one the record names, not the snapshot's config's. A driver
      that recorded a job that ended before its runner started, and could
      not replace an earlier run's snapshot, leaves such a pair; so does a
      run with ``hydra.output_subdir=null`` (its jobs write no snapshot) in
      a dir where an earlier run left one. A run after either changes
      neither file, so it cannot change whose cell the dir holds. A reader
      of the latest run's cells never takes such a dir when neither file
      names ``latest_run`` (`latest_run_dirs` leaves it out); the MCP
      server, which serves every run in a reused dir, does.

    A snapshot that names no run (from before the stamp) says nothing, nor,
    beside one that names another run than ``latest_run``, does a record
    that names none, beyond its age. The record's age is taken before its content
    (`record_predates`), so a record replaced in between is judged in its
    newer state; ``record`` is the record, for a caller that has read it."""
    from ._resume import (
        read_cell_status,
        record_of_another_run,
        record_predates,
        snapshot_run_stamp,
    )

    older = snapshot is not None and record_predates(cell_dir, snapshot)
    if record is _READ_IT:
        record = read_cell_status(cell_dir)
    if snapshot is None or not isinstance(record, dict):
        return RecordJudgement(record, True, False)
    stamp = snapshot_run_stamp(snapshot)
    if older and record_of_another_run(record, stamp):
        return RecordJudgement(record, False, False)
    run = record.get("run_id")
    if isinstance(latest_run, str) and stamp == latest_run and run != latest_run:
        return RecordJudgement(record, False, False, late=True)
    keyed = (
        isinstance(record.get("combo"), dict)
        and isinstance(run, str)
        and isinstance(stamp, str)
        and stamp != run
    )
    return RecordJudgement(record, True, keyed)


def job_override_texts(
    snapshot_dir, within: Callable[[Path], bool] | None = None
) -> tuple[list[str] | None, list]:
    """The overrides a job's Hydra snapshot (``snapshot_dir``, its
    ``<output_subdir>``) says it ran with, as written, and why not: its
    ``overrides.yaml``, else the same list in its ``hydra.yaml``
    (``hydra.overrides.task``), as a list of strings Hydra's override parser
    takes. ``(None, errors)``, one per file, when neither gives one: the
    snapshot does not say which cell the dir ran. The one reading of a dir
    no record of which stands that a reload keys its cell by and the views
    list it by, so a dir whose snapshot cannot say names no cell in any.

    A file is read only when it is a regular file, and, given ``within``
    (the MCP server's ``--root``), only when ``within`` takes it: one that
    is not, or that a symlink leads out of the root, is not read, as one
    that cannot be. A ``snapshot_dir`` of None (``hydra.output_subdir=null``:
    the job kept no snapshot) gives neither file."""
    from hydra.errors import OverrideParseException
    from omegaconf import OmegaConf

    from ._hydra import YamlReadError, load_yaml
    from ._hydra_yaml import load_hydra_record

    if snapshot_dir is None:
        kept_none = "the job kept no Hydra snapshot (hydra.output_subdir=null)"
        return None, [FileNotFoundError(kept_none), FileNotFoundError(kept_none)]
    snapshot_dir = Path(snapshot_dir)

    def readable(path: Path) -> Path:
        # A FIFO would block the read forever and a device (/dev/zero) never
        # end it; a file a symlink leads out of --root is not the server's to
        # read, nor to quote in a warning.
        # The reason first: a warning quotes only the start of an error.
        if within is not None and not within(path):
            raise OSError(f"outside the root it is read within: {str(path)!r}")
        if path.exists() and not path.is_file():
            raise OSError(f"not a regular file: {str(path)!r}")
        return path

    def from_overrides_yaml():
        return OmegaConf.to_container(
            load_yaml(readable(snapshot_dir / SNAPSHOT_OVERRIDES)), resolve=False
        )

    def from_hydra_yaml():
        record = load_hydra_record(readable(snapshot_dir / SNAPSHOT_HYDRA))
        if not isinstance(record, dict):
            record = OmegaConf.to_container(record, resolve=False)
        return record["hydra"]["overrides"]["task"]

    errors: list = []
    for read in (from_overrides_yaml, from_hydra_yaml):
        try:
            texts = read()
            _check_override_texts(texts)
            return texts, errors
        # What a damaged file gives: one that cannot be read, or what it
        # holds is not a config (`load_yaml`'s contract), not this shape (a
        # KeyError, TypeError or ValueError), or overrides Hydra does not
        # parse.
        except (
            OSError,
            YamlReadError,
            KeyError,
            TypeError,
            ValueError,
            OverrideParseException,
        ) as error:
            errors.append(error)
    return None, errors


def _check_override_texts(texts: Any) -> None:
    """Raise unless ``texts`` is a list of overrides Hydra's parser takes:
    a ValueError for any other shape, what the parser raises for an
    override it does not parse."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    if not (isinstance(texts, list) and all(isinstance(t, str) for t in texts)):
        raise ValueError(f"not a list of overrides: {texts!r:.80}")
    OverridesParser.create().parse_overrides(overrides=texts)


def recorded_override_texts(record: Any) -> list[str] | None:
    """The job's own overrides a cell's status ``record`` holds
    (``write_cell_status``'s ``overrides``), or None where it holds none
    that Hydra's parser takes: a record from before they were recorded, or
    a damaged one. The witness `job_override_texts` is for a dir whose
    snapshot is lost, or was never written (#465)."""
    from hydra.errors import OverrideParseException

    texts = record.get("overrides") if isinstance(record, dict) else None
    if texts is None:
        return None
    try:
        _check_override_texts(texts)
    except (ValueError, OverrideParseException):
        return None
    return list(texts)


def manifest_entry_of(
    manifest: Manifest, cell_dir, *, key: str | None = None
) -> tuple[str, dict] | None:
    """``(key, entry)`` of the one entry of the sweep ``manifest`` that
    names ``cell_dir`` as its dir (by its `cell_name` under the manifest's
    root); ``key``, for a caller that knows the dir's cell (a reload, from
    its config), must be that entry's. None when no entry names the dir, or
    several do: a damaged manifest that gives one dir to two cells says
    nothing of either."""
    cells = manifest.cells
    name = cell_name(manifest.root, cell_dir)
    named = [(k, e) for k, e in cells.items() if e.get("dir") == name]
    if len(named) != 1 or (key is not None and key != named[0][0]):
        return None
    return named[0]


def manifest_is_runs(
    manifest_run: str | None, manifest_mtime: float, run: Any, written: float
) -> bool:
    """Whether a sweep manifest (written by run ``manifest_run``, at
    ``manifest_mtime``) is the word of run ``run`` on a cell whose file that
    run wrote at ``written`` (a record, or a Hydra snapshot): the same run
    when both are named. Only when either names no run (from before runs
    were named) is it told by age: not older than that file, as a run
    writes its manifest last (one that raises, or is killed, writes none).
    By age alone, a copy that did not keep the files' times (``cp -r``), or
    a coarse clock, makes an earlier run's manifest look a later run's."""
    if isinstance(manifest_run, str) and isinstance(run, str):
        return manifest_run == run
    return 0 < written <= manifest_mtime


def manifest_is_snapshots(
    manifest_run: str | None, manifest_mtime: float, snapshot: Path
) -> bool:
    """Whether a sweep manifest (written by run ``manifest_run``, at
    ``manifest_mtime``) is the word of the run whose Hydra ``snapshot`` is in
    a cell dir: the run it names is the one the snapshot names. Only when
    either names no run (from before runs were named) is it told by age: not
    older than the snapshot, as the run that wrote the snapshot writes its
    manifest after it (one that raises, or is killed, writes none). By age
    alone, a copy that did not keep the files' times (``cp -r``), or a
    coarse clock, makes an earlier run's manifest look this run's."""
    from ._resume import snapshot_run_stamp

    try:
        written = Path(snapshot).stat().st_mtime
    except OSError:  # no snapshot to date it by: not shown to be this run's
        return False
    return manifest_is_runs(
        manifest_run, manifest_mtime, snapshot_run_stamp(snapshot), written
    )


def run_failed_cell(
    manifest: Manifest,
    manifest_mtime: float,
    cell_dir,
    snapshot: Path | None,
    *,
    key: str | None = None,
) -> tuple[str, dict] | None:
    """The sweep manifest's verdict that ``cell_dir`` holds a failed cell of
    the run whose Hydra ``snapshot`` (``<dir>/<output_subdir>/hydra.yaml``;
    None when the run writes none) is there, for a dir with no record of
    that cell that stands (`judge_record`): its job died after Hydra's
    snapshot and before its first record, or a late job of an earlier run
    wrote over its record. The one rule a reload, `show` and its siblings,
    and the MCP server's ``get_failures`` take, so each lists the cell
    failed, or none does.

    ``(key, entry)`` of the ``manifest``'s entry (written at
    ``manifest_mtime``) when it is the one entry that names this dir
    (`manifest_entry_of`; ``key``, for a caller that knows the dir's cell,
    must be that entry's), it says failed, and the manifest is that run's
    word (`manifest_is_snapshots`). None otherwise: no verdict on the cell,
    which has not run as far as anything recorded says."""
    if snapshot is None:
        return None
    found = manifest_entry_of(manifest, cell_dir, key=key)
    if found is None or found[1].get("status") != "failed":
        return None
    return (
        found
        if manifest_is_snapshots(manifest.run_id, manifest_mtime, snapshot)
        else None
    )


@dataclass(frozen=True)
class Recordless:
    """How every reader takes a cell dir with no status record that reads
    (`read_without_record`): ``status`` (``"failed"``, ``"not run"``, or the
    status a manifest of a sweep from before records gives the dir), the
    manifest's ``key`` and ``entry`` for the dir (None for ``not run``), and
    ``dated``: the manifest is the word of the run whose snapshot is in the
    dir (`manifest_is_snapshots`), so its error describes that attempt."""

    status: str
    key: str | None = None
    entry: dict | None = None
    dated: bool = False


def read_without_record(
    manifest: Manifest,
    manifest_mtime: float,
    cell_dir,
    snapshot: Path | None,
    *,
    key: str | None = None,
) -> Recordless | None:
    """The one reading of a cell dir with no status record that reads,
    which a reload (`load_from_dir`), `show` and its siblings and the MCP
    server's ``get_failures`` take, so they agree on it:

    - its run's manifest calls its cell failed (`run_failed_cell`): failed;
    - else, its Hydra ``snapshot`` names a run, which records every cell it
      runs: its job died after Hydra's snapshot and before its first
      record, and nothing says how it ended: ``not run``;
    - else it is a cell of a sweep from before records, whose manifest
      entry naming the dir (`manifest_entry_of`; ``key`` as there) gives its
      status, as a reload has always read it.

    None when there is no snapshot to tell by (``hydra.output_subdir=null``),
    or a dir of a sweep from before records that no manifest entry names: a
    reload reads it as a completed cell (its metrics file is its result),
    and a view has no combo to list it by."""
    from ._resume import snapshot_run_stamp

    if snapshot is None:
        return None
    failed = run_failed_cell(manifest, manifest_mtime, cell_dir, snapshot, key=key)
    if failed is not None:
        return Recordless("failed", failed[0], failed[1], dated=True)
    if snapshot_run_stamp(snapshot) is not None:
        return Recordless("not run")
    found = manifest_entry_of(manifest, cell_dir, key=key)
    if found is None:
        return None
    status = found[1].get("status")
    return Recordless(
        status if isinstance(status, str) else "pending",
        found[0],
        found[1],
        dated=manifest_is_snapshots(manifest.run_id, manifest_mtime, snapshot),
    )


def lost_records(
    manifest: Manifest, run_id: Any, *, within=None, known: Container[str] = ()
) -> list[tuple[str, str]]:
    """``(key, dir)`` of each cell the sweep ``manifest`` lists completed
    whose dir holds no status record of a cell that can be read (or is
    gone), when the manifest is run ``run_id``'s. A run that names itself
    records every cell it runs in the cell's dir before it writes its
    manifest, so a completed cell with no such record there has lost it
    since: removed by hand, left out of a copy or a sync, cut short or
    emptied by one (an interrupted ``rsync``, a full disk), or a write that
    failed. No reader takes a metrics file no record vouches for
    (`read_without_record`, `latest_run_dirs`), nor a record that does not
    read (`read_cell_status`), or reads as no cell's (no ``combo``): the
    cell counts as not run, and a resume runs it again. Each reader says
    so, naming the cells (`lost_records_text`), rather than drop a
    completed cell in silence.

    Empty when the manifest names no run (a sweep from before runs were
    named, whose cells may have no record) or another than ``run_id``. A
    record ``within`` fails (the MCP server's ``--root``) is not looked
    for, nor is a cell in ``known``, the keys of the cells the caller has a
    verdict of (read from a record elsewhere), whose records are not read
    again."""
    from ._resume import STATUS_FILE, read_cell_status

    if not isinstance(run_id, str) or manifest.run_id != run_id:
        return []
    lost = []
    for key, entry in manifest.cells.items():
        where = entry.get("dir")
        if (
            key in known
            or entry.get("status") != "completed"
            or not isinstance(where, str)
            or is_displaced(where)
        ):
            continue
        record = Path(manifest.root) / where / STATUS_FILE
        if within is not None and not within(record):
            continue
        # A record that is there but does not read as a cell's (a dangling
        # link among them) is passed over by every reader as a missing one
        # is: it was dropped in silence, and still counted completed.
        if not os.path.lexists(record) or not isinstance(
            (read_cell_status(record.parent) or {}).get("combo"), dict
        ):
            lost.append((key, where))
    return lost


def failed_in_anothers_dir(
    manifest: Manifest, run_id: Any, held: Mapping[str, str]
) -> dict[str, dict]:
    """``{key: entry}`` of each cell that run ``run_id``'s ``manifest``
    lists failed in a dir another cell holds: ``held`` maps each dir a
    reader read a cell of the run in, by its `cell_name`, to that cell's
    key. A job that finds its dir claimed by an earlier job of its run
    (`workflows._claim_cell_dir`, for a layout run() could not check before
    the launch) fails without running its cell and writes nothing there,
    so as not to write over the holder's record and result: the manifest is
    the only word of that failure, and every reader lists the cell failed,
    with the manifest's error, as the run did. Before, `show` had no row
    of it, and a reload counted it not run. Only the run's own manifest
    says it: none of an earlier run, nor one that names no run."""
    if not (isinstance(run_id, str) and manifest.run_id == run_id):
        return {}
    return {
        key: entry
        for key, entry in manifest.cells.items()
        if isinstance(entry, dict)
        and entry.get("status") == "failed"
        and isinstance(entry.get("dir"), str)
        and held.get(entry["dir"]) not in (None, key)
    }


def lost_records_text(root, lost: list[tuple[str, str]]) -> str:
    """The start of a reader's warning of the cells `lost_records` found in
    the sweep at ``root``: how many, and the first five, each by its key and
    dir. The reader says what it does with them."""
    from ._resume import STATUS_FILE

    named = "; ".join(
        f"cell {key!r} in {str(Path(root) / where)!r}" for key, where in lost[:5]
    )
    return (
        f"{len(lost)} cell(s) the run in {str(root)!r} completed, by its "
        f"manifest, have no status record ({STATUS_FILE}) in their dir, or one "
        f"that cannot be read: {named}"
        + (" ..." if len(lost) > 5 else "")
        + ". No record vouches for a metrics file there"
    )


def latest_run_dirs(
    root,
    dirs,
    *,
    output_subdir: str | None = SNAPSHOT_DIR,
    run_id: Any = _READ_IT,
    multirun_cfg: Any = _READ_IT,
    manifest: Any = _READ_IT,
) -> list[Path]:
    """The dirs among ``dirs`` (cell dirs under sweep root ``root``, in the
    caller's order, which is kept) that hold cells of the latest run in
    ``root``: the one ``root/multirun.yaml`` names (``hydra.job.mushin_run_id``,
    which ``run()`` sets; the sweeper writes the file before its first job).
    A reused working_dir holds earlier runs' dirs too (a narrower grid, or
    one whose cells came out in other dirs), and they are not the latest
    run's cells, whatever combo they hold. `load_from_dir` scopes a sweep by
    this rule, and so do the views of a sweep dir (`_show._scan`),
    so the two cannot disagree on which dirs are the sweep.

    - multirun.yaml names a run: a dir is that run's when its status record
      names it (``run_id``), or its Hydra snapshot does
      (``<dir>/<output_subdir>/hydra.yaml``): a job that died after Hydra's
      snapshot and before its first record, whose dir then holds an earlier
      run's record (`record_of_another_run` judges that record). A dir that
      names no run (an earlier mushin's) is not the latest run's.
    - It names none (a sweep from before runs were named): when the sweep
      manifest lists cells, the dirs it lists, each for the combo its record
      holds (any combo, for a dir with no record, from before records); a
      cell it lists with no dir to read (a damaged entry) is in the dir whose
      record holds its combo;
    - else, when the grid's size can be counted (`_collect.grid_size`), the
      dirs whose job number (their record's ``job_num``, else their
      snapshot's) is below it, and those whose number is unknown;
    - else every dir. A sweep another sweeper than Hydra's basic one ran
      has no grid to count (that sweeper decides its own cells), so this
      step is skipped for it, as `collect` checks such a run only for gaps
      among the cells its launch files name. A multirun.yaml that is there
      but cannot be read, or holds no grid that can be counted (no sweeper
      named, no task overrides, overrides that do not parse), is damaged:
      as `collect` refuses it, this warns, naming it and why, before taking
      every dir, never in silence.

    Then one dir per cell (`one_dir_per_cell`): where two dirs hold the
    same cell (a hand copy of a cell dir), one is read for it, by one rule
    every reader shares, and the others are left out, with a warning.

    ``run_id`` is the run multirun.yaml names (None for none), and
    ``multirun_cfg`` the file as `load_yaml` reads it (None when there is
    none to read), for a caller that has read it; else it is read here
    (`_read_multirun`): a file that is not there names no run, and one that
    cannot be read names none either, with a warning naming it. ``manifest``
    is the sweep manifest (`Manifest`), for a caller that has read it, or
    has not read it on purpose (the MCP server, where a symlink leads it out
    of ``--root``: ``Manifest(root, [])``); else it is read here when it is
    needed. Reads each dir's status record, its snapshot only when the
    record does not settle it, and never a metrics file. A snapshot that
    cannot be read for a job number leaves its dir's number unknown (kept),
    with one warning naming every such snapshot and why."""
    from ._resume import read_cell_status, snapshot_run_stamp

    root = Path(root)
    dirs = list(dirs)
    if run_id is _READ_IT:
        if multirun_cfg is _READ_IT:
            multirun_cfg = _read_multirun(root)
        run_id = None if multirun_cfg is None else _run_stamp(multirun_cfg)
    records = {d: read_cell_status(d) for d in dirs}

    def snapshot(d: Path) -> Path | None:
        return snapshot_path(d, SNAPSHOT_HYDRA, output_subdir)

    def per_cell(kept: list[Path]) -> list[Path]:
        return one_dir_per_cell(
            root,
            kept,
            records=records,
            output_subdir=output_subdir,
            latest_run=run_id if isinstance(run_id, str) else None,
            manifest=manifest,
        )

    if isinstance(run_id, str):
        kept = []
        for d in dirs:
            record = records[d] or {}
            if record.get("run_id") == run_id:
                kept.append(d)
                continue
            yaml = snapshot(d)
            if yaml is not None and snapshot_run_stamp(yaml) == run_id:
                kept.append(d)
        return per_cell(kept)

    if manifest is _READ_IT:
        manifest = Manifest.load_or_new(root, [])
    cells = manifest.cells
    if cells:
        listed = {e["dir"] for e in cells.values() if "dir" in e}
        kept = []
        for d in dirs:
            combo = (records[d] or {}).get("combo")
            if isinstance(combo, dict):
                entry = cells.get(combo_key(combo))
                # A cell listed with no dir to read (a damaged entry) is
                # found from its own record: this dir holds it. Leaving it
                # out would hide a cell the manifest lists.
                name = cell_name(root, d)
                if entry is not None and entry.get("dir", name) == name:
                    kept.append(d)
            elif records[d] is None and cell_name(root, d) in listed:
                kept.append(d)
        return per_cell(kept)

    if multirun_cfg is _READ_IT:
        multirun_cfg = _read_multirun(root)
    if multirun_cfg is None:  # none, or warned about: no grid to count
        return per_cell(dirs)
    from ._collect import _grid

    grid = _grid(multirun_cfg)
    if grid.cells is None:
        if not grid.another_sweeper:
            from ._console import warn_best_effort

            warn_best_effort(
                f"{str(multirun_path(root))!r} holds no grid that can be "
                f"counted ({grid.why}), so which dirs are this sweep's cannot "
                "be told by their job numbers: every dir is taken.",
                stacklevel=None,
            )
        return per_cell(dirs)
    size = grid.cells
    kept = []
    unread: list[str] = []
    for d in dirs:
        num = (records[d] or {}).get("job_num")
        if not (isinstance(num, int) and not isinstance(num, bool)):
            num = _snapshot_job_num(snapshot(d), unread)
        if num is None or num < size:
            kept.append(d)
    if unread:
        from ._console import warn_best_effort

        warn_best_effort(
            f"the job number of {len(unread)} cell dir(s) of the sweep in "
            f"{str(root)!r} could not be read from its Hydra snapshot, so each "
            "is taken for a cell of the sweep's grid: "
            + "; ".join(unread[:5])
            + (" ..." if len(unread) > 5 else ""),
            stacklevel=None,
        )
    return per_cell(kept)


def one_dir_per_cell(
    root,
    dirs,
    *,
    records: dict | None = None,
    output_subdir: str | None = SNAPSHOT_DIR,
    latest_run: str | None = None,
    manifest: Any = _READ_IT,
) -> list[Path]:
    """``dirs`` (cell dirs under sweep root ``root``, in the caller's
    order, which is kept) with one dir per cell. Where two or more hold a
    record of the same cell (its combo and job number, which a hand copy of
    a cell dir copies; two cells of an interpolated axis can share a combo,
    never a job number),
    the one read for it is the dir the sweep manifest lists for that cell
    when it is one of them, else the one whose record is newest (its
    file's mtime_ns), ties by dir name, numeric names first in number order
    (`_newest_first`, the order a resume tries a cell's records in); the
    others are left out, with one warning naming them. Every reader of a
    sweep's cells takes its dirs through `latest_run_dirs`, which applies
    this, so `show` and its siblings, a reload and the MCP server read the
    same dir for a cell.

    A dir with no record (a sweep from before records) holds no cell here
    and is kept, and so is one whose record does not stand for it
    (`judge_record`, the judgement every reader takes, with
    ``latest_run``, the run the sweep's multirun.yaml names).
    ``records`` maps each dir to its status record, for a caller that has
    read them, and ``manifest`` is the sweep manifest, as for
    `latest_run_dirs`: else it is read here, only when two dirs hold a cell."""
    root = Path(root)
    dirs = list(dirs)
    if records is None:
        records = {}
    by_cell: dict[tuple, list[Path]] = {}
    for d in dirs:
        snapshot = snapshot_path(d, SNAPSHOT_HYDRA, output_subdir)
        judged = judge_record(
            d, snapshot, records.get(d, _READ_IT), latest_run=latest_run
        )
        record = judged.record
        if not judged.stands or not (
            isinstance(record, dict) and isinstance(record.get("combo"), dict)
        ):
            continue
        # The job number too: two elements of an interpolated axis can
        # resolve to one value (#386), two cells with one combo in their
        # records; a copy of a dir copies its record's job number.
        num = record.get("job_num")
        num = num if isinstance(num, int) and not isinstance(num, bool) else None
        by_cell.setdefault((combo_key(record["combo"]), num), []).append(d)
    held = {key: ds for key, ds in by_cell.items() if len(ds) > 1}
    if not held:
        return dirs
    if manifest is _READ_IT:
        manifest = Manifest.load_or_new(root, [])
    left_out: set[Path] = set()
    notes = []
    for (key, _), ds in held.items():
        listed = manifest.cells.get(key, {}).get("dir")
        chosen = next((d for d in ds if cell_name(root, d) == listed), None)
        if chosen is None:
            chosen = min(ds, key=lambda d: _newest_first(d, root))
        rest = sorted(
            (d for d in ds if d != chosen),
            key=lambda d: cell_sort_key(cell_name(root, d)),
        )
        left_out.update(rest)
        notes.append(
            f"{cell_name(root, chosen)!r} over "
            + ", ".join(repr(cell_name(root, d)) for d in rest)
        )
    from ._console import warn_best_effort

    warn_best_effort(
        f"{len(held)} cell(s) of the sweep in {str(root)!r} are held by more "
        "than one dir (a copy of a cell dir?); each is read from one, the dir "
        "the manifest lists for it, else the one with the newest record: "
        + "; ".join(notes[:5])
        + (" ..." if len(notes) > 5 else "")
        + ". The others are left out.",
        stacklevel=None,
    )
    return [d for d in dirs if d not in left_out]


def _read_multirun(root: Path):
    """``root/multirun.yaml`` as `load_yaml` reads it, or None when there is
    none (no run is then named, as for a sweep from before runs were named).
    One that is there and cannot be read (no permission, cut short,
    damaged: `load_yaml`'s OSError or YamlReadError) names no run either,
    with a warning naming it and why: the sweep is then scoped as one from
    before runs were named, which may not be what it is."""
    from ._console import warn_best_effort
    from ._hydra import YamlReadError

    path = multirun_path(root)
    try:
        return read_multirun(root)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, YamlReadError) as error:
        warn_best_effort(
            f"{str(path)!r} could not be read ({type(error).__name__}: {error}), "
            "so the latest run in this sweep dir is unknown: its dirs are taken "
            "as a sweep from before runs were named.",
            stacklevel=None,
        )
        return None


def _run_stamp(multirun_cfg) -> str | None:
    from ._hydra_yaml import hydra_run_stamp

    return hydra_run_stamp(multirun_cfg)


def _snapshot_job_num(yaml: Path | None, unread: list[str]) -> int | None:
    """The job number a cell's hydra.yaml records, as Hydra writes it (an
    int, not a bool), or None: no snapshot (none written, or
    ``hydra.output_subdir=null``), or one that gives no such number, which
    is added to ``unread`` with why. Unreadable means what the hydra.yaml
    reader's contract raises (OSError, YamlReadError, a missing or
    unresolvable number included); anything else is a bug, and propagates."""
    from ._hydra import YamlReadError
    from ._hydra_yaml import read_hydra_job

    if yaml is None:
        return None
    try:
        num, _ = read_hydra_job(yaml)
    except (FileNotFoundError, NotADirectoryError):
        return None
    except (OSError, YamlReadError) as error:
        unread.append(f"{str(yaml)!r} ({type(error).__name__}: {error})")
        return None
    if isinstance(num, int) and not isinstance(num, bool):
        return num
    unread.append(f"{str(yaml)!r} (its job number is {num!r}, not an int)")
    return None
