# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""Read-only logic for the mushin MCP server (transport-agnostic)."""

from __future__ import annotations

import io
import json
import math
import pickle
import statistics
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import torch
from omegaconf import OmegaConf

from mushin.__main__ import guide_text
from mushin._hydra import load_yaml as load_from_yaml
from mushin._hydra_yaml import read_hydra_job
from mushin._resume import (
    STATUS_FILE,
    read_cell_status,
    record_of_another_run,
    record_predates,
    sidecar_job_fields,
    snapshot_run_stamp,
)
from mushin._sweep_io import (
    MANIFEST_FILE,
    METRICS_FILE,
    decode_legacy,
    read_metrics_sidecar,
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
    for non-zip files and let the caller skip them. On torch >= 2.6 such files
    are already read safely by ``torch.load(weights_only=True)`` before this
    fallback runs.
    """
    if not zipfile.is_zipfile(path):
        raise pickle.UnpicklingError(f"{path} is not a zip-format torch.save file")
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.endswith("data.pkl")]
        if not names:
            raise pickle.UnpicklingError("no data.pkl in archive")
        raw = archive.read(names[0])
    return _DataOnlyUnpickler(io.BytesIO(raw)).load()


def _torch_at_least(major: int, minor: int) -> bool:
    parts = torch.__version__.split("+")[0].split(".")
    try:
        return (int(parts[0]), int(parts[1])) >= (major, minor)
    except (IndexError, ValueError):
        return False


# torch's weights_only loader only became a real security boundary in 2.6
# (CVE-2025-32434); on older torch it can still execute pickles, so we never use
# it on untrusted files there — the data-only unpickler handles those safely.
_TORCH_WEIGHTS_ONLY_SAFE = _torch_at_least(2, 6)


def _safe_load_pt(path: Path):
    """Best-effort safe load of a torch ``*.pt`` file.

    On torch >= 2.6, tries ``weights_only`` first (safe there) for tensor files;
    on older torch that loader is unsafe (CVE-2025-32434), so we skip it and use
    only the data-only unpickler. Never executes pickled code on any version;
    raises if no safe path can read the file.
    """
    if _TORCH_WEIGHTS_ONLY_SAFE:
        try:
            return torch.load(path, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - the data-only loader below reads it or raises
            pass
    return _data_only_load(path)


def _flatten(value: Any, prefix: str = "") -> dict:
    """Flatten a nested (already JSON-able) dict into dotted keys."""
    out: dict[str, Any] = {}
    if isinstance(value, dict):
        for k, v in value.items():
            out.update(_flatten(v, f"{prefix}{k}."))
    else:
        out[prefix.rstrip(".")] = value
    return out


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
    hydra_yaml = hydra_dir / "hydra.yaml"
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
        try:
            num, _ = read_hydra_job(hydra_yaml)
            return (0, int(num), "")
        # A file the server did not write: PyYAML and OmegaConf raise outside
        # their own error types on some malformed YAML (`!!int` alone gives
        # IndexError, `!!timestamp` AttributeError, a quoted top-level string
        # AssertionError), and the run is then ordered by its name below.
        except Exception:  # noqa: BLE001 - malformed YAML raises any type
            pass
    name = hydra_dir.parent.name
    if name.isdigit():
        return (0, int(name), "")
    return (1, 0, name)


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
    run_dir: Path, hydra_yaml: Path, root: Path | None = None
) -> bool:
    """Whether a run dir's ``mushin_metrics.json`` is the result of the job
    whose ``.hydra/`` snapshot is beside it, as a reload judges it: its
    record is completed, and is that job's run's, not an earlier run's left
    when the job died before its first record (#407). A dir with no record
    (a plain Hydra run, or a sweep from before records) keeps its file.
    The record and hydra.yaml are read only within ``root`` (resolving
    symlinks), as `_job_sort_key` reads them: one outside is not read, and
    the metrics it would vouch for are not served (#409)."""
    if not (
        _within_root(run_dir / STATUS_FILE, root) and _within_root(hydra_yaml, root)
    ):
        return False
    record = read_cell_status(run_dir)
    if record is None:
        return True
    if record.get("status") != "completed":
        return False
    return not (
        record_predates(run_dir, hydra_yaml)
        and record_of_another_run(record, snapshot_run_stamp(hydra_yaml))
    )


def _load_runs(p: Path, root: str | Path | None = None) -> list[Experiment]:
    """Load experiment runs at ``p`` without executing pickled code.

    Job directories are ordered numerically so the ``job`` index matches Hydra
    job numbers. When ``root`` is set, each discovered config/metric/checkpoint
    is re-checked for containment (resolving symlinks) so artifacts escaping
    ``root`` are refused.
    """
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    runs: list[Experiment] = []
    for hydra_dir in sorted(p.glob("**/.hydra"), key=lambda h: _job_sort_key(h, rootp)):
        run_dir = hydra_dir.parent
        cfg_file = hydra_dir / "config.yaml"
        cfg = None
        if cfg_file.exists() and _within_root(cfg_file, rootp):
            try:
                cfg = load_from_yaml(cfg_file)
            # A half-written config (killed job) must not make the whole
            # experiment unqueryable; the run just reports no config. The
            # catch is broad because the readers raise outside their own
            # error types on some malformed YAML (see `_job_sort_key`).
            except Exception:  # noqa: BLE001 - malformed YAML raises any type
                cfg = None
        metrics: dict = {}
        # Only MetricsCallback-style metric files; never model weights (model.pt,
        # state_dict.pt, ...), which the server must not load.
        for f in sorted(run_dir.glob("*metrics*.pt")):
            if not _within_root(f, rootp):
                continue
            try:
                metrics[f.stem] = _safe_load_pt(f)
            # Fail closed: never fall back to unsafe (pickle-executing)
            # loading; just skip metrics we cannot safely read. Unpickling
            # bytes the server did not write can raise any exception (pickle's
            # documentation says so), as can a damaged zip archive.
            except Exception:  # noqa: BLE001 - unpickling raises any type
                continue
        # Workflow sweeps store their metrics in a JSON sidecar, not .pt files;
        # read_metrics_sidecar is corrupt-guarded (returns None) and pure JSON,
        # so no unpickling is involved.
        if _within_root(run_dir / METRICS_FILE, rootp) and _metrics_are_its_own(
            run_dir, hydra_dir / "hydra.yaml", rootp
        ):
            sidecar = read_metrics_sidecar(run_dir)
            if sidecar is not None:
                metrics[Path(METRICS_FILE).stem] = sidecar
        ckpts = [
            str(c.resolve())
            for c in run_dir.glob("**/*.ckpt")
            if _within_root(c, rootp)
        ]
        runs.append(Experiment(str(run_dir.parent), cfg, ckpts, metrics))
    if not runs:
        raise FileNotFoundError(f"no experiment found at {p} (no .hydra directory)")
    return runs


def _describe_experiment(path: str | Path, root: str | Path | None = None) -> dict:
    """Summarize swept params, metric keys, and run/checkpoint counts."""
    p = _resolve(path, root)
    exps = _load_runs(p, root)
    metric_keys = sorted(
        {k for e in exps for k in _flatten(_to_jsonable(e.metrics or {}))}
    )
    flats = [_flatten(_to_jsonable(e.cfg)) for e in exps if e.cfg is not None]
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
    return {
        "path": str(p),
        "num_runs": len(exps),
        "metric_keys": metric_keys,
        "swept_params": swept,
        "num_checkpoints": [len(e.ckpts) for e in exps],
    }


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


def _reduce_metrics(per_run: list[dict], how: str) -> dict:
    """Reduce numeric metric leaves across runs by 'mean' or 'std'.

    List-valued leaves (per-epoch sequences from MetricsCallback) are summarized
    by their final element before reducing across runs.
    """
    if how not in {"mean", "std"}:
        raise ValueError(f"unknown reduce '{how}'; use 'mean' or 'std'")
    flats = [_flatten(r) for r in per_run]
    out: dict[str, float] = {}
    for k in sorted(set().union(*flats)):
        vals = [s for f in flats if (s := _as_scalar(f.get(k))) is not None]
        if not vals:
            continue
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

    ``metrics``, when provided, matches flattened metric leaves by full dotted
    path (e.g. ``"metrics.accuracy"``) or trailing leaf name (e.g.
    ``"accuracy"``), not by ``.pt`` filename stems.
    """
    p = _resolve(path, root)
    exps = _load_runs(p, root)
    per_run = []
    wanted = set(metrics) if metrics is not None else None
    for e in exps:
        m = _to_jsonable(e.metrics or {})
        if wanted is not None:
            flat = _flatten(m)
            m = {
                k: v
                for k, v in flat.items()
                if k in wanted or k.rsplit(".", 1)[-1] in wanted
            }
        per_run.append(m)
    # Reduce over the RAW values, but cap what goes into the response:
    # thousand-point per-epoch curves would otherwise flood the caller's
    # context.
    result = {
        "path": str(p),
        "num_runs": len(exps),
        "per_run": [_cap_sequences(m) for m in per_run],
    }
    if reduce is not None:
        result["reduced"] = _reduce_metrics(per_run, reduce)
    return result


def _read_traceback(path: Path) -> str:
    """A cell's ``mushin_error.txt``. Runs now write it in UTF-8 on every
    platform; earlier releases wrote it in the machine's locale encoding
    (cp1252 on Western Windows), where an accented path is not valid UTF-8.
    ``decode_legacy`` tries both, the locale's being the right guess when the
    run and this server share a machine; "replace" keeps whatever is left
    readable rather than failing the tool."""

    return decode_legacy(path.read_bytes(), errors="replace")


def _get_failures(path: str | Path, root: str | Path | None = None) -> dict:
    """Failed sweep cells from the manifest, with each cell's on-disk
    traceback (``mushin_error.txt``) when present."""

    p = _resolve(path, root)
    if not p.exists():
        # Raise like every sibling tool: an empty-but-valid {"count": 0} for a
        # mistyped path would read as "the sweep had zero failures".
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    failures = []
    mf = p / MANIFEST_FILE
    cells: dict = {}
    if mf.exists() and _within_root(mf, rootp):
        try:
            loaded = json.loads(mf.read_text(encoding="utf-8"))
            raw = loaded.get("cells", {}) if isinstance(loaded, dict) else {}
            cells = raw if isinstance(raw, dict) else {}
        except (ValueError, OSError):
            cells = {}
    for key, v in cells.items():
        if not isinstance(v, dict) or v.get("status") != "failed":
            continue
        entry = {"combo": key, "dir": v.get("dir"), "error": v.get("error")}
        tb = p / str(v.get("dir") or "") / "mushin_error.txt"
        if v.get("dir") and tb.exists() and _within_root(tb, rootp):
            try:
                entry["traceback"] = _read_traceback(tb)[:4000]
            except OSError:
                pass
        failures.append(entry)
    return {"path": str(p), "count": len(failures), "failures": failures}


def _get_provenance(
    path: str | Path,
    root: str | Path | None = None,
    include_config: bool = False,
) -> dict:
    """Per-run ``mushin_provenance.json`` records (git/packages, and the
    accelerator when the cell's process imported torch).

    The per-run config (as written: interpolations unresolved) is omitted
    unless ``include_config``; it is the bulky part and ``get_config``
    already serves it."""

    p = _resolve(path, root)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found")
    rootp = Path(root).expanduser().resolve() if root is not None else None
    runs: dict = {}
    for f in sorted(p.glob("**/mushin_provenance.json")):
        if not _within_root(f, rootp):
            continue
        try:
            rec = json.loads(f.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            continue
        if not isinstance(rec, dict):
            continue  # a wrong-shape record is skipped, not crashed on
        if not include_config:
            rec.pop("config", None)
        runs[str(f.parent.relative_to(p))] = rec  # "." for the root itself
    return {"path": str(p), "num_runs": len(runs), "runs": runs}


def _get_config(
    path: str | Path,
    job: int | None = None,
    root: str | Path | None = None,
) -> dict:
    """Return the Hydra config for one run (``job``) or all runs, as written:
    its interpolations are not resolved."""
    p = _resolve(path, root)
    cfgs = [_to_jsonable(e.cfg) for e in _load_runs(p, root)]
    if job is not None:
        if not 0 <= job < len(cfgs):
            raise ValueError(
                f"job {job} out of range; experiment has {len(cfgs)} run(s) at {p}"
            )
        return {"path": str(p), "job": job, "config": cfgs[job]}
    if len(cfgs) == 1:
        return {"path": str(p), "config": cfgs[0]}
    return {"path": str(p), "configs": cfgs}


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


def create_server(root: str | Path | None = None):
    """Build the MCP stdio server. Needs the optional ``mcp`` extra."""
    from mcp.server.mcpserver import MCPServer

    rootp = _server_root(root)
    mcp = MCPServer(
        "mushin",
        instructions=(
            "Read-only tools over a directory of completed mushin runs: list "
            "and describe experiments, read their metrics, configs, failures "
            "and provenance, and summarize saved datasets. The `guide` prompt "
            "and the `mushin://guide` resource hold mushin's usage guide for "
            "writing experiments, matching the installed version."
        ),
    )

    @mcp.tool()
    def list_experiments(root_dir: str | None = None) -> dict:
        """List experiment run directories (those containing a .hydra/ child)."""
        return _list_experiments(root_dir, rootp)

    @mcp.tool()
    def describe_experiment(path: str) -> dict:
        """Summarize an experiment: swept params, metric keys, run/ckpt counts."""
        return _describe_experiment(path, rootp)

    @mcp.tool()
    def get_metrics(
        path: str,
        metrics: list[str] | None = None,
        reduce: str | None = None,
    ) -> dict:
        """Per-run metrics, optionally reduced ('mean'/'std') across runs."""
        return _get_metrics(path, metrics, reduce, rootp)

    @mcp.tool()
    def get_config(path: str, job: int | None = None) -> dict:
        """Hydra config for one run (job index) or all runs, as written:
        its interpolations are not resolved."""
        return _get_config(path, job, rootp)

    @mcp.tool()
    def read_dataset(path: str) -> dict:
        """Summarize a saved netCDF dataset: dims, coords, data_vars, stats."""
        return _read_dataset(path, rootp)

    @mcp.tool()
    def get_failures(path: str) -> dict:
        """Failed sweep cells (combo, dir, error, traceback) from the manifest."""
        return _get_failures(path, rootp)

    @mcp.tool()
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


def _to_jsonable(obj: Any) -> Any:
    """Convert torch/numpy/omegaconf values into JSON-serializable Python."""
    if isinstance(obj, torch.Tensor):
        obj = obj.detach().cpu()
        return _to_jsonable(obj.item() if obj.ndim == 0 else obj.tolist())
    if isinstance(obj, np.generic):
        return _to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if OmegaConf.is_config(obj):
        # resolve=False: never evaluate interpolations (e.g. ${oc.env:SECRET})
        # in the server process — that could leak secrets across the MCP boundary.
        return _to_jsonable(OmegaConf.to_container(obj, resolve=False))
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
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
    runs = sorted(str(d.parent) for d in p.glob("**/.hydra"))
    return {"root": str(p), "runs": runs, "count": len(runs)}
