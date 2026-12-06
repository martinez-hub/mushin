# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Per-run provenance capture (git, versions, config); graceful without git."""

from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from ._sweep_io import _atomic_write_text

_PKGS = ("mushin-py", "torch", "numpy", "pytorch-lightning", "hydra-core", "hydra-zen")

_REDACTED = "***REDACTED***"
# Config keys whose values are secrets (redacted regardless of their content).
_REDACT_KEY_RE = re.compile(
    r"(?i)(api[_-]?key|secret|token|password|passwd|credential|auth)"
)
# Secret-shaped values that may hide under an innocent key (provider tokens).
_REDACT_VALUE_RE = re.compile(
    r"(?:sk-|hf_|ghp_|gho_|xox[baprs]-|AKIA)[A-Za-z0-9_-]{8,}"
)


def _git() -> dict:
    # git writes ref names and paths in UTF-8 whatever the locale: decoding
    # them in the locale's encoding recorded a non-ASCII branch as mojibake on
    # Windows, or as None where the decode raised. "replace" keeps a stray
    # byte from losing the field.
    utf8 = {"encoding": "utf-8", "errors": "replace"}

    def run(*a):
        try:
            return (
                subprocess.run(a, capture_output=True, timeout=5, **utf8).stdout.strip()
                or None
            )
        # No git on PATH (FileNotFoundError) or one that cannot run (another
        # OSError), or a call past its timeout (TimeoutExpired): no answer.
        except (OSError, subprocess.SubprocessError):
            return None

    sha = run("git", "rev-parse", "HEAD")
    if sha is None:
        return {"sha": None, "dirty": None, "branch": None}
    # `dirty` must distinguish "verified clean" (False) from "could not verify"
    # (None): the shared `run` helper maps a failure AND clean-empty output to
    # None, which would record a confident dirty=False for a status call that
    # timed out (plausible on a large repo / slow cluster filesystem).
    try:
        st = subprocess.run(
            ("git", "status", "--porcelain"), capture_output=True, timeout=5, **utf8
        )
        dirty = bool(st.stdout.strip()) if st.returncode == 0 else None
    # The failures `run` reads as no answer (a git that cannot run, or a
    # status past its timeout): unknown, never "clean". Any other error is a
    # bug, and propagates.
    except (OSError, subprocess.SubprocessError):
        dirty = None
    return {
        "sha": sha,
        "dirty": dirty,
        "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
    }


def _versions() -> dict:
    out = {}
    for p in _PKGS:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def _apple_chip() -> str | None:
    """The Apple Silicon chip name (e.g. 'Apple M5'), or None off-macOS / on
    failure / on a non-Apple CPU (Intel Macs can expose MPS via a Metal GPU;
    their x86 brand string must not be recorded as the chip). The caller
    records the CPU architecture instead, as its docstring says."""
    try:
        r = subprocess.run(
            ("sysctl", "-n", "machdep.cpu.brand_string"),
            capture_output=True,
            text=True,
            timeout=5,
        )
    # No sysctl off macOS (FileNotFoundError), or one that cannot run or
    # answer in time: no chip name.
    except (OSError, subprocess.SubprocessError):
        return None
    s = r.stdout.strip()
    return s if r.returncode == 0 and s.startswith("Apple") else None


_NO_ACCELERATOR: dict = {"cuda": None, "cudnn": None, "device": None}


def _loaded_torch():
    """``sys.modules["torch"]`` once torch has run, else None. A torch that
    ``importlib.util.LazyLoader`` made (``lazy_loader.load``) runs its file on
    its first attribute read, so until then it is not imported, and is not
    read (the record's own rule, ``_unloaded_lazy``)."""
    from ._resume import _unloaded_lazy

    torch = sys.modules.get("torch")
    return None if _unloaded_lazy(torch) else torch


def _reason(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}"


def _accelerator() -> dict | None:
    """Accelerator identity: the part of GPU numerics the torch wheel version
    alone cannot reconstruct: CUDA/cuDNN build + device name on NVIDIA, the MPS
    device on Apple Silicon. ``None`` (not recorded) in a process that has not
    imported torch. With torch loaded, ``cuda`` is the wheel's build (None on
    a CPU-only build), and ``cudnn`` and ``device`` are None until the task
    initializes CUDA (``device`` names MPS when it is available). Makes no
    ``torch.cuda`` call, directly or through torch, unless the task already
    initialized CUDA: such a call before the task fixes the process's visible
    devices, so ``pin_gpu_round_robin`` at the top of the task raises.

    A query that raises leaves its field None and adds ``error``, naming
    each field that failed and why (``"cudnn: RuntimeError: ..."``), so a
    failed query does not read as a CPU-only build or a missing device."""
    torch = _loaded_torch()
    if torch is None:
        # Never import torch here. Importing it is the dominant cost of a
        # provenance capture, and a process that has not loaded torch has no
        # accelerator numerics to record: a sweep that never uses torch (a
        # scikit-learn comparison, say) would pay the import to record None.
        # Each cell's record is taken from the process that ran it, after its
        # task returned (`record_accelerator`), when a task that uses torch has
        # imported it, wherever the import statement sits.
        return None
    out = dict(_NO_ACCELERATOR)
    errors = []

    def cudnn():
        # Not before the task has initialized CUDA, as for the device below:
        # a recent torch's `cudnn.version()` first checks the compute
        # capability of every visible device (`torch.cuda.is_available()`,
        # then `get_device_capability`), which initializes CUDA. The record
        # written before the task did so on any GPU node, so
        # `pin_gpu_round_robin` at the top of the task raised in every job.
        if not _cuda_initialized(torch):
            return None
        backend = torch.backends.cudnn
        # The version is the library's: a mismatch between the cuDNN torch was
        # built with and the one loaded raises RuntimeError here.
        return backend.version() if backend.is_available() else None

    def device():
        # No torch.cuda call before the task has initialized CUDA itself:
        # is_available() alone initializes the driver and fixes the visible
        # devices, so the next cell's pin_gpu_round_robin in a reused worker
        # would pass its is_initialized() guard and silently pin nothing,
        # and get_device_name would create a context (hundreds of MB).
        # Device 0: the pinned GPU under pin_gpu_round_robin, and the same
        # answer on every rank of a node (current_device differs per rank,
        # and per cell in a reused worker).
        if _cuda_initialized(torch):
            return torch.cuda.get_device_name(0)
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            # MPS: record the backend + the real Apple chip when known, or
            # the CPU architecture otherwise — never a hardcoded "Apple
            # Silicon" claim (Intel Macs can expose MPS via a Metal GPU).
            return f"mps ({_apple_chip() or platform.machine()})"
        return None

    for field, query in (("cuda", lambda: torch.version.cuda), ("cudnn", cudnn)):
        try:
            out[field] = query()
        # Any error: a torch that another thread of a threaded launcher is
        # still importing lacks attributes (AttributeError), a CUDA or cuDNN
        # that cannot answer raises RuntimeError, and the record is rewritten
        # in the runner's `finally`, where a raise would replace the task's
        # own outcome. Recorded, not dropped.
        except Exception as exc:  # noqa: BLE001 - recorded in the record's `error`
            errors.append(f"{field}: {_reason(exc)}")
    try:
        out["device"] = device()
    except Exception as exc:  # noqa: BLE001 - recorded in the record's `error`, as above
        errors.append(f"device: {_reason(exc)}")
    if errors:
        out["error"] = "; ".join(errors)
    return out


def _cuda_initialized(torch) -> bool:
    """Whether this process has initialized CUDA. Raises AttributeError for a
    torch that has no ``cuda`` yet: one that another thread is still
    importing."""
    return bool(torch.cuda.is_initialized())


# This process's accelerator, per CUDA state (False: before any task
# initialized CUDA, when no device is named; True: after). Each answer is
# queried once: the MPS branch spawns a sysctl subprocess (about 10 ms, see
# _apple_chip), which a 1000-cell sweep would otherwise pay per cell.
_ACCELERATOR_SEEN: dict[bool, dict] = {}


def _seen_accelerator() -> dict | None:
    """This process's accelerator, from the cache for its current CUDA state;
    ``None`` when torch is not loaded. A record that carries an ``error`` is
    not cached: the query failed, and the next cell asks again."""
    torch = _loaded_torch()
    if torch is None:
        return None
    try:
        state = _cuda_initialized(torch)
    except AttributeError as exc:
        # A torch another thread is still importing: no state to cache by.
        return {**_NO_ACCELERATOR, "error": f"device: {_reason(exc)}"}
    seen = _ACCELERATOR_SEEN.get(state)
    if seen is None:
        seen = _accelerator()
        if "error" not in seen:
            _ACCELERATOR_SEEN[state] = seen
    # A copy: the record is the caller's to change, the cache is not.
    return dict(seen)


NOT_WRITTEN = object()  # record_accelerator: the record's first write failed


def record_accelerator(job_dir, written: Any) -> None:
    """Rewrite the ``accelerator`` of a cell's provenance record from the
    process that ran the cell, once its task has returned or raised.

    ``capture_base`` runs in the process that called ``run()``, before the
    first cell. That process is a login node under submitit, and has not
    imported torch when the task does so inside its body (as the GPU-packing
    example does), so its record can miss the device the cell ran on, or name
    one the cell never used. The cell's own process, after its task, knows: a
    process that has not imported torch by then did not use it, and leaves the
    record as written. ``written`` is the accelerator ``write_provenance``
    put in the record before the task: when it is already the answer there is
    nothing to read back, and when that write failed (``NOT_WRITTEN``) there
    is nothing of this cell's to patch, only perhaps a prior sweep's record in
    a reused directory.

    A record that cannot be read back or rewritten (gone, not JSON, a disk
    that refuses the write) is left as it is, with a warning naming it: it
    then holds the view from before the task. Never raises for one, since
    the runner calls this in a ``finally``, where a raise would replace the
    task's own outcome."""
    seen = _seen_accelerator()
    if seen is None or written is NOT_WRITTEN or written == seen:
        return
    path = Path(job_dir) / "mushin_provenance.json"
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            raise ValueError(f"it holds a {type(record).__name__}, not a record")
        if record.get("accelerator") == seen:
            return
        record["accelerator"] = seen
        _atomic_write_text(path, json.dumps(record, indent=2), mkdir=False)
    # OSError: the read or the write; ValueError: text that is not a JSON
    # record (UnicodeDecodeError and JSONDecodeError are ValueErrors).
    except (OSError, ValueError) as exc:
        from ._console import warn_best_effort

        warn_best_effort(
            f"provenance: could not record the accelerator the cell's process "
            f"saw in {path} ({_reason(exc)}); the record keeps the one from "
            "before the task, which can miss the device the cell ran on or "
            "name one it never used."
        )


def representative_record(paths) -> dict | None:
    """The record that stands for a sweep (``wf.provenance``, ``show``,
    ``diff``): the first readable one that has an accelerator, since a first
    cell that failed before its task imported torch has none, else the first
    readable one. The search for a readable record is not bounded (a sampled
    or budget-skipped sweep has no record in the cells it did not run); the
    look for one with an accelerator reads a few more records at most, so a
    sweep without torch is not read whole for a record it does not have."""
    first = None
    readable = 0
    for p in paths:
        try:
            data = json.loads(Path(p).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("accelerator"), dict):
            return data
        if first is None:
            first = data
        readable += 1
        if readable >= 8:
            break
    return first


def capture_base() -> dict:
    """The sweep-constant part of a provenance record: python/platform plus the
    git state and package versions, which are identical for every cell in a
    sweep but expensive to compute (``_git()`` spawns three git subprocesses),
    so a sweep captures it ONCE and reuses it for all cells rather than paying
    it per cell (3N git subprocesses for an N-cell sweep). The accelerator is
    not part of it: it belongs to the process that runs the cell (``capture``,
    then ``record_accelerator`` once the task has run)."""
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git": _git(),
        "packages": _versions(),
    }


def capture(config: Any = None, base: dict | None = None) -> dict:
    """A full provenance record. ``base`` is the sweep-constant part from
    ``capture_base()``; when omitted it is computed fresh (so a standalone call
    still works). ``timestamp``, ``config`` and the accelerator vary per cell:
    the accelerator is this process's view, never another process's (a base
    from before 0.17 may carry one; it is replaced). A config that cannot be
    read as one is recorded as None, and ``error`` says why
    (``"config: ValueError: ..."``)."""
    if base is None:
        base = capture_base()
    record = {
        "timestamp": datetime.now(UTC).isoformat(),
        **base,
        "accelerator": _seen_accelerator(),
        "config": None,
    }
    plain = _to_plain(config) if config is not None else None
    if isinstance(plain, UnreadableConfig):
        record["error"] = f"config: {plain.reason}"
    else:
        record["config"] = plain
    return record


def write_provenance(job_dir, config: Any = None, base: dict | None = None) -> Any:
    """Write the cell's record and return the accelerator it holds, for
    ``record_accelerator`` to compare against after the task."""
    record = capture(config, base)
    # Atomic: under an external multi-rank launch every rank writes the same
    # cell's record, and a reader (show, the MCP server, record_accelerator)
    # must never see a torn file. Plain json.dumps, not the metrics
    # normalizer: a config value of inf stays `Infinity`, as it always was. A
    # value json cannot write (a Path) is written as its text, rather than
    # costing the cell its record (#383). No mkdir: the cell directory
    # exists, and a write to one that does not raises into the runner's
    # best-effort guard rather than inventing it.
    _atomic_write_text(
        Path(job_dir) / "mushin_provenance.json",
        json.dumps(record, indent=2, default=str),
        mkdir=False,
    )
    return record["accelerator"]


def _redact_config(obj: Any) -> Any:
    """Redact secret-shaped config values before they are written to disk.

    A value under a secret-named key (``api_key``, ``token``, ...) is redacted
    wholesale; a provider-token-shaped string (``sk-...``, ``hf_...``) is
    redacted even under an innocent key. Structure and non-secret values are
    preserved so the record stays useful. A value json cannot write (a Path)
    is taken as its text, and redacted as a string is (#398).
    """
    if isinstance(obj, dict):
        return {
            k: (_REDACTED if _REDACT_KEY_RE.search(str(k)) else _redact_config(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_config(v) for v in obj]
    if obj is None or isinstance(obj, (bool, int, float)):
        return obj
    text = obj if isinstance(obj, str) else str(obj)
    return _REDACTED if _REDACT_VALUE_RE.search(text) else text


class UnreadableConfig:
    """What `authored_config` gives for a config it cannot read: the reason,
    for the record's ``error``. Not a config, so a record cannot mistake it
    for one (a ``{"_unreadable": ...}`` mapping would read as a config with
    that key)."""

    __slots__ = ("reason",)

    def __init__(self, reason: str):
        self.reason = reason

    def __repr__(self) -> str:
        return f"UnreadableConfig({self.reason!r})"


def authored_config(cfg):
    """``cfg`` as written, as plain containers, or an `UnreadableConfig`
    naming why it cannot be read (its record then holds None, and says why).
    Its interpolations are never evaluated (e.g. `${oc.env:SECRET}`, which
    would bake a resolved secret into the on-disk record), and an Enum is its
    name (json cannot write the Enum, and the record would be lost). The
    runner takes it before the task's wrapper runs: ``zen`` (mushin's by
    default, or hydra-zen's) resolves the job's config in place, so a config
    read after it holds every resolved value (#383)."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    try:
        return OmegaConf.to_container(cfg, resolve=False, enum_to_str=True)
    # What `to_container` raises: ValueError for an object that is not a
    # config, OmegaConf's own errors for a node it cannot read. The runner
    # calls this before the guard around the provenance write, so a raise
    # would fail the cell over its record; the reason goes into the record.
    except (ValueError, OmegaConfBaseException) as exc:
        return UnreadableConfig(_reason(exc))


def _to_plain(cfg):
    """The config a record holds: ``cfg`` as written (`authored_config`; a
    dict or list is taken as `authored_config`'s output, plain containers
    throughout), its literal secret values redacted; an `UnreadableConfig`
    as it is."""
    if isinstance(cfg, UnreadableConfig):
        return cfg
    plain = cfg if isinstance(cfg, (dict, list)) else authored_config(cfg)
    return plain if isinstance(plain, UnreadableConfig) else _redact_config(plain)
