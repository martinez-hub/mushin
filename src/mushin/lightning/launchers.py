# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import atexit
import errno
import hashlib
import inspect
import json
import logging
import os
import socket
import subprocess
import sys
import threading
import uuid
import weakref
from collections.abc import Callable
from datetime import timedelta
from pathlib import Path
from time import monotonic, sleep
from typing import Any, TextIO, TypeVar

from lightning_fabric.plugins.environments import LightningEnvironment
from omegaconf.errors import ConfigAttributeError
from pytorch_lightning import Callback, Trainer
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.strategies.fsdp import FSDPStrategy
from pytorch_lightning.strategies.launchers.subprocess_script import (
    _SubprocessScriptLauncher,
)
from torch import distributed
from torch.distributed.constants import default_pg_timeout

from .._hydra import (
    NODE_LIMIT_ENV,
    YAML_MAX_NESTING,
    YAML_READ_NODE_LIMIT,
    YamlReadError,
    job_context,
)
from .._hydra import load_yaml as load_from_yaml
from .._sweep_io import SNAPSHOT_CONFIG
from ..workflows import _hydra_quoted
from ._cluster import SEED_PER_RANK_ENV

R = TypeVar("R")

# Env vars mushin itself set (single-node subprocess launcher). Under an external
# launcher (SLURM/torchrun) these are scheduler-owned and mushin sets none, so
# teardown leaves them alone.
_MUSHIN_SET_ENV: set[str] = set()
# The value each of those held before mushin first set it, for the teardown
# to put back: a MASTER_PORT the user exported (a port a firewall opens) is
# the one Lightning's environment reads, and would hold for a sweep's first
# cell alone if the teardown dropped it.
_EARLIER_ENV: dict[str, str] = {}

# How long the rank that started the others waits, once its stage has
# returned (every rank past the stage's closing step, its end hooks run),
# for them to exit before it kills those still running
# (`_HydraReattachLauncher._reap_children`). A rank it starts runs that one
# stage and exits, so all it has left is its own end hooks, teardown and
# torch's (CUDA's takes seconds); generous, so that a hook of the user's
# that no collective ties to rank 0 is not cut short.
_RANK_EXIT_TIMEOUT = 60.0
# How long it then waits for a rank it killed to be gone. SIGKILL cannot be
# caught, but a process blocked in the kernel (a hung driver or file-system
# call) ends only when that call returns, which may be never.
_KILLED_RANK_TIMEOUT = 5.0
# How long past the reap rank 0 waits for its process group's destroy, which
# runs alongside the reap (`_HydraReattachLauncher._reap_children`).
_DESTROY_TIMEOUT = 10.0
# How often mushin's observer looks at the ranks rank 0 started
# (`_RankObserver`), and rank 0, at a stage's closing step, at their keys.
_OBSERVER_PERIOD = 0.5
_CLOSING_POLL = 0.1
# How long rank 0, at the closing step, waits for the key of a child that
# exited cleanly without it there: the key is the last a child sends the
# store, with no reply awaited (it may not read the store once rank 0 can
# see its key, `_end_stage_together`), so the store may not have taken it
# yet when its process has already exited.
_KEY_GRACE = 2.0
# A child rank's wait for rank 0 at the stage's closing step: no bound in
# practice. It errors at once if rank 0's process, which serves the store,
# dies (its connection closes); one that died before the child connected is
# seen by the child's connect loop (`_store_client_while_rank_0_lives`).
_UNBOUNDED = timedelta(days=3650)
# How long a child rank's store client tries to connect (at the closing
# step, and to report its stage failed). A connect to rank 0's live store
# takes milliseconds; one to a store that is gone (rank 0 destroyed its
# group, or died) fails only at this bound, which torch tries twice, so a
# longer one kept the child alive for it: up to twice the strategy's
# `timeout` with nothing to wait for, or past the bound of rank 0's reap.
_CONNECT_TIMEOUT = timedelta(seconds=2)
# How long rank 0's hold on its stage's port (`_serve_store`) gives its own
# client to reach the server it just started on the loopback address: that
# takes milliseconds, so the bound only keeps a host whose loopback is
# broken from waiting torch's default five minutes, twice.
_HOLD_TIMEOUT = timedelta(seconds=30)
# How many free ports a stage picks before it gives up holding one
# (`_serve_free_store`): a pick is lost only to a process that binds that
# very port in the moment between the pick and the serve, so a second loss
# in a row is already rare, and eight mean something else binds every port.
_FREE_PORT_TRIES = 8


def _set_env(name: str, value: str) -> None:
    if name not in _MUSHIN_SET_ENV:
        # What the variable holds as mushin first sets it, and nothing more:
        # an earlier record of a variable mushin has not set is not this
        # launch's. One a test left (it cleared the set alone) was put back
        # by the next teardown: a NODE_RANK of 1, between a Trainer's two
        # stages, and the second started its ranks as node 1 of a one-node
        # run (`_check_node_rank` now refuses such a stage).
        if name in os.environ:
            _EARLIER_ENV[name] = os.environ[name]
        else:
            _EARLIER_ENV.pop(name, None)
    os.environ[name] = value
    _MUSHIN_SET_ENV.add(name)


def _setup_environment() -> None:
    if distributed.is_initialized():
        distributed.destroy_process_group()


def _destroy_launched_process_group(cluster_environment: Any) -> None:
    """Destroy the default process group if this rank launched the others
    (the single-node subprocess path). Those ranks run one stage and exit,
    so once the stage is over the group's peers are gone, while this
    process goes on: in a sweep whose launcher runs jobs in the driver's
    process, it is the driver. Lightning leaves the group in place, and a
    later collective there (the torchmetrics sync in `compare`) failed on
    the dead peer ("Connection closed by peer" over gloo).
    `_setup_environment` destroys a stale group when rank 0's next stage
    starts; this does it when the stage ends. Only rank 0 of that path
    comes here (from its `_HydraReattachLauncher`'s reap); the check of the
    cluster environment is a backstop. An externally launched rank (SLURM,
    torchrun) keeps its group across its stages and destroys it as its
    process exits (`_destroy_group_at_exit`). From torch 2.8 (the floor)
    the destroy lets go of the GIL while it joins the group's threads, so
    one that waits (a worker that needs the GIL to free a tensor,
    `_destroy_rank_group`) holds up only the thread it runs in: an older
    torch held the GIL there, and a worker that needed it deadlocked the
    destroy, and with it every thread of the driver."""
    if cluster_environment is not None and (
        cluster_environment.creates_processes_externally
    ):
        return
    if distributed.is_available() and distributed.is_initialized():
        distributed.destroy_process_group()


def _destroy_rank_group() -> None:
    """Destroy a child rank's process groups once its stage has returned,
    before its process exits (`_pl_main.task`): the shutdown torch asks of
    every rank. One that exits with its group alive can fail after its
    stage ended on every rank. A group's worker thread (gloo's) that
    releases a finished collective whose tensor's Python object C++ then
    owns (Python dropped the tensor while the collective held it) takes the
    GIL to free that object, and one that gets it once the interpreter has
    begun to shut down is ended by Python (3.13 and earlier) inside a C++
    destructor: the rank aborts ("terminate called without an active
    exception", exit code -6), or, on torch 2.10 to 2.13, never exits,
    until rank 0's reap kills it at its bound. Either fails the stage. The
    destroy joins those threads while the interpreter still runs, letting
    go of the GIL as it waits, from torch 2.8 (the floor; an older torch
    held it, and deadlocked on such a worker). Over NCCL it is the graceful
    shutdown, which lets an end hook's last collective (returned once
    queued) finish, where an abort could leave rank 0 waiting on its half.
    It destroys every group, the user's own too, in the order torch gives
    every rank.

    Only after a stage that returned: one that raised has failed the stage
    already (its failed key, its exit code), and a destroy then could wait
    out a collective that a dead peer never finishes (gloo's join of its
    worker), keeping the rank from the exit by which rank 0 learns of the
    failure. Over NCCL, Lightning (2.3 and later) destroys the group at the
    process's exit in any case, from an `atexit` hook of its own; after a
    failure rank 0 kills the ranks it started at once, so such a wait costs
    nothing there."""
    if distributed.is_available() and distributed.is_initialized():
        distributed.destroy_process_group()


# The process that registered `_destroy_group_at_exit`, so that a process
# registers it once and a fork of it, which inherits the hook, leaves the
# group to its parent.
_AT_EXIT_PID: int | None = None


def _destroy_group_at_exit() -> None:
    """Destroy an externally launched rank's process group (torchrun, SLURM's
    tasks, those of the `submitit_slurm` launcher among them) as its process
    exits, from an `atexit` hook, which runs while the interpreter is still
    whole: the shutdown `_destroy_rank_group` gives a rank mushin starts,
    for a rank whose task (and the user's code after the stage) runs to the
    process's end. Its group may still be in use until then, so the stage
    cannot destroy it. Left to the interpreter's shutdown, a gloo group's
    worker can abort the rank or keep it from exiting (Python 3.13 and
    earlier, torch before 2.15). Lightning destroys an NCCL group at exit
    the same way.

    Registered once per process, as the strategy first sets up on such a
    rank (`_HydraReattachMixin.setup_environment`), so a hook the user
    registers later runs first, with the group whole; one registered before
    the first stage runs after it, and finds the group gone. Not in a fork
    of the process that registered it.

    After a stage that raised too, unlike a rank mushin starts (whose
    failure rank 0 has already taken, and whose process it kills): such a
    rank's exit code is what its launcher reports, and a task that caught
    the stage's error and ended still aborted at exit with its group alive
    (torchrun over gloo at the floors). The destroy waits only on a
    collective still in flight, which ends as its peers' processes do
    (their sockets close), or at the group's timeout."""
    if os.getpid() != _AT_EXIT_PID:
        return
    if distributed.is_available() and distributed.is_initialized():
        distributed.destroy_process_group()


def _register_group_destroy_at_exit() -> None:
    """Register `_destroy_group_at_exit`, once per process."""
    global _AT_EXIT_PID
    if _AT_EXIT_PID == os.getpid():
        return
    _AT_EXIT_PID = os.getpid()
    atexit.register(_destroy_group_at_exit)


def _hydra_run_dir_override(cwd) -> str:
    """The ``hydra.run.dir=`` override value for a re-launched rank: quoted as
    Hydra's own writer quotes (``workflows._hydra_quoted``: a dir name may hold
    ``=``, a space or a quote), with forward slashes (#321). Not
    ``workflows._quoted``, whose ``${`` form doubles every backslash: an
    escaped ``\\${`` in a directory's name would become a live
    interpolation. A ``${`` a resolved directory's name holds is still read
    by OmegaConf as one, as before."""
    from pathlib import PurePath

    p = cwd if isinstance(cwd, PurePath) else Path(cwd)
    return _hydra_quoted(p.as_posix())


def _interrank_delay() -> float:
    """Seconds to stagger between spawning child ranks (avoids dataloader
    startup contention). Override with ``MUSHIN_DDP_LAUNCH_DELAY``, e.g. ``0``
    for short jobs in large sweeps, where the default 1s/rank compounds.
    Negative values clamp to 0; unparsable values fall back to the default."""
    raw = os.environ.get("MUSHIN_DDP_LAUNCH_DELAY", "1")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 1.0


def _validate_external_world_size(
    num_nodes, num_processes, cluster_environment
) -> None:
    """Under an external launcher (SLURM/torchrun), fail fast if the number of
    launched processes doesn't match num_nodes x devices-per-node: the #1
    multi-node footgun (a mismatch otherwise hangs at rendezvous, OOMs, or
    silently runs single-GPU). No-op for the single-node subprocess path."""
    if (
        cluster_environment is None
        or not cluster_environment.creates_processes_externally
    ):
        return
    expected = int(num_nodes) * int(num_processes)
    actual = int(cluster_environment.world_size())
    if actual != expected:
        raise RuntimeError(
            f"distributed world size mismatch: the launcher started {actual} process(es), "
            f"but the Trainer expects num_nodes={num_nodes} x devices={num_processes} "
            f"= {expected}. For DDP, set the launcher's tasks-per-node equal to "
            f"GPUs-per-node (== Trainer `devices`). See the multi-node guide."
        )


def _teardown() -> None:
    # Remove only the env vars mushin set itself, so consecutive multirun jobs
    # start fresh without stomping scheduler-owned vars under SLURM/torchrun;
    # one that held a value before mushin set it gets that value back.
    for name in list(_MUSHIN_SET_ENV):
        if name in _EARLIER_ENV:
            os.environ[name] = _EARLIER_ENV[name]
        else:
            os.environ.pop(name, None)
    _MUSHIN_SET_ENV.clear()
    _EARLIER_ENV.clear()
    # PL_GLOBAL_SEED is Lightning's, not scheduler-owned; safe to reset each job.
    # With it goes the `seed_everything_per_rank` call that set it, which
    # the ranks a later stage starts would otherwise repeat.
    os.environ.pop("PL_GLOBAL_SEED", None)
    os.environ.pop(SEED_PER_RANK_ENV, None)


def _global_rank(node_rank: int, num_processes: int, local_rank: int) -> int:
    """Global rank = node_rank * (GPUs per node) + local_rank."""
    return int(node_rank) * int(num_processes) + int(local_rank)


# The environment variables in which a child rank gets the checkpoint its
# stage restores and the stage's `weights_only` (`_pl_main.task`), so that
# every rank restores what rank 0 does (`_stage_checkpoint`). A path is not
# config: an override would pass it through OmegaConf, which takes a `${` in
# it for an interpolation, where the environment hands it over as written.
CKPT_PATH_ENV = "MUSHIN_PL_CKPT_PATH"
WEIGHTS_ONLY_ENV = "MUSHIN_PL_WEIGHTS_ONLY"
# Set, to its global rank, in the environment of a child rank HydraDDP or
# HydraFSDP starts: such a rank meets rank 0 at its stage's closing step
# (`_HydraReattachMixin._end_stage_together`), which a rank an external launcher
# started (torchrun, SLURM, whose LOCAL_RANK it shares) does not.
CHILD_RANK_ENV = "MUSHIN_PL_CHILD_RANK"
# Set, to a token of the stage, in the same environment: the stage's keys
# in the c10d store (`_HydraReattachMixin._end_stage_together`) carry it.
STAGE_ENV = "MUSHIN_PL_STAGE"
# Set, to rank 0's pid, in the same environment: on Windows a child watches
# that process (`_rank_0_watch`), since its own parent is not always rank 0.
RANK_0_PID_ENV = "MUSHIN_PL_RANK_0_PID"
# Set, to rank 0's sys.path (`_sys_path_env`), in the same environment:
# the child's prelude (`_CHILD_PRELUDE`) sets it as the child's own before
# anything else is imported.
SYS_PATH_ENV = "MUSHIN_PL_SYS_PATH"
# The longest value `_sys_path_env` puts in the environment, ASCII: within
# one variable's limit on every platform (32,767 characters on Windows,
# 128 KiB on Linux). A longer sys.path (a Bazel bootstrap's, one entry per
# dependency) goes in a file the variable names.
_SYS_PATH_ENV_LIMIT = 32_000
# What a child rank runs, as `python -P -c _CHILD_PRELUDE <Hydra's args>`:
# it sets rank 0's sys.path (`SYS_PATH_ENV`, the value or the file it names)
# before anything else is imported, then runs `_pl_main` by name, as `-m`
# does. Not `-m mushin.lightning._pl_main`, which imports the
# `mushin.lightning` package (Lightning, torch, Hydra, mushin itself) from
# the child's own sys.path first. Not `_pl_main.py` as a file either: a
# mushin installed without sources (.pyc only) or imported from a zip has
# none, and a spawn worker of the rank (a DataLoader's) re-ran the file,
# where by name it re-imports the module, keeping the rank's live sys.path
# (`_pl_main` itself leaves sys.path alone). `-P` keeps the child's cwd, rank
# 0's, off sys.path while the prelude imports the stdlib. One
# line, with no `"` or backslash: on Windows, subprocess quotes it whole and
# the child reads it back as it is.
_CHILD_PRELUDE = (
    "import json, os, pathlib, runpy, sys; "
    f"v = json.loads(os.environ.get({SYS_PATH_ENV!r}) or 'null'); "
    "v = json.loads(pathlib.Path(v).read_text(encoding='utf-8')) "
    "if isinstance(v, str) else v; "
    "sys.path[:] = sys.path if v is None else v; "
    "runpy.run_module('mushin.lightning._pl_main', run_name='__main__', "
    "alter_sys=True)"
)


def _rank_0_watch() -> Callable[[], bool]:
    """Made as a child rank starts: a check of whether rank 0's process,
    which started it, still lives, for the child's connect at the stage's
    closing step (`_store_client_while_rank_0_lives`).

    On POSIX, the parent pid recorded now: rank 0 started this process, and
    once rank 0 has died this process is re-parented (to init, or a
    subreaper), so ``os.getppid()`` changes. On Windows it never changes
    (the pid may even be reused), and a venv's ``python.exe`` starts the
    interpreter as a child of its own, so the parent is not rank 0: rank
    0's own process, by the pid it gave (`RANK_0_PID_ENV`), is watched
    (`_windows_process_watch`)."""
    if sys.platform != "win32":
        parent = os.getppid()
        return lambda: os.getppid() == parent
    return _windows_process_watch(int(os.environ.get(RANK_0_PID_ENV) or os.getppid()))


# kernel32's access right to wait on a process, and what a wait that has not
# seen the process end returns.
_SYNCHRONIZE = 0x00100000
_WAIT_TIMEOUT = 0x00000102


def _windows_process_watch(pid: int) -> Callable[[], bool]:
    """Whether process ``pid`` still runs, on Windows, through kernel32 (a
    public API, by ctypes): a handle to the process, opened now with
    ``OpenProcess(SYNCHRONIZE, False, pid)``, which keeps the pid from being
    reused while it is held; ``WaitForSingleObject(handle, 0)``, which
    returns at once, polled; ``CloseHandle`` once the watch is collected.
    Each function's argument and return types are declared (``HANDLE``,
    ``DWORD``): ctypes' default, a C int, would cut a 64-bit handle. A
    process already gone (no handle) has ended, and so has one whose wait
    fails (``WAIT_FAILED``): a child cannot watch it, and would otherwise
    try a store it cannot reach for ever."""
    import ctypes
    import weakref
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    kernel32.OpenProcess.restype = wintypes.HANDLE
    kernel32.WaitForSingleObject.argtypes = (wintypes.HANDLE, wintypes.DWORD)
    kernel32.WaitForSingleObject.restype = wintypes.DWORD
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.OpenProcess(_SYNCHRONIZE, False, pid)
    if not handle:
        return lambda: False

    def lives() -> bool:
        return kernel32.WaitForSingleObject(handle, 0) == _WAIT_TIMEOUT

    weakref.finalize(lives, kernel32.CloseHandle, handle)
    return lives


# kernel32's access right to add to the end of a file, and to nothing else
# in it, and the one to read its attributes (Python's `fstat` of the stream,
# which grants no writing); the sharing every other opener of the job's log
# needs (the other ranks, a viewer, a cleanup that deletes it); and "open
# it, or make it".
_FILE_APPEND_DATA = 0x0004
_FILE_READ_ATTRIBUTES = 0x0080
_FILE_SHARE_READ_WRITE_DELETE = 0x0001 | 0x0002 | 0x0004
_OPEN_ALWAYS = 4
_FILE_ATTRIBUTE_NORMAL = 0x80
# The streams `_reopen_root_file_handlers` opened, which it leaves as they
# are when a later stage calls it again; and the warnings it has given.
_APPEND_ONLY_STREAMS: weakref.WeakSet = weakref.WeakSet()
_WARNED_APPEND: set[str] = set()


def _append_atomically() -> None:
    """On Windows, reopen the job's log on this rank so that each record
    goes to the end of the file in one step (`_append_only_stream`); a no-op
    elsewhere.

    Every rank writes the job's log, each through a ``logging.FileHandler``
    of its own on the root logger (where Hydra's job logging puts it),
    opened with mode ``"a"``. On Linux and macOS, ``"a"`` is ``O_APPEND``,
    and each write lands at the end of the file in one step. On Windows,
    Python's ``"a"`` goes through the C runtime, which appends by seeking to
    the end, then writing: two ranks that log at the same moment could both
    write at the same offset, and the log kept one of the two lines. Rank 0
    calls this before it starts the other ranks, and each other rank once
    Hydra has configured its logging (`_pl_main`)."""
    if sys.platform == "win32":
        _reopen_root_file_handlers(_append_only_stream)


def _reopen_root_file_handlers(
    open_stream: Callable[[str, str | None, str | None], TextIO],
) -> None:
    """Give each ``logging.FileHandler`` on the root logger a stream
    ``open_stream(path, encoding, errors)`` opens on its file, in place of
    its own, which is closed. The swap happens under the handler's lock, so
    no record is half written to either stream. One this has reopened
    already is left as it is. A handler that opens its file itself (a
    ``RotatingFileHandler``, which reopens it on each rollover), one that
    has not opened it yet (``delay=True``), and one whose reopen fails are
    left as they are, with a warning, once per kind and reason; a failed
    reopen never fails the stage."""
    for handler in list(logging.getLogger().handlers):
        if not isinstance(handler, logging.FileHandler):
            continue
        if handler.stream in _APPEND_ONLY_STREAMS:
            continue
        kind = type(handler).__name__
        if type(handler) is not logging.FileHandler:
            reason = f"a {kind} opens its file itself"
        elif handler.stream is None:
            reason = "it has not opened its file yet"
        else:
            try:
                stream = open_stream(
                    handler.baseFilename, handler.encoding, handler.errors
                )
            except Exception as error:  # noqa: BLE001 - whatever the platform's call raises (ctypes, msvcrt, open), the log stays as it was, with a warning
                reason = f"it could not be reopened: {error!r}"
            else:
                reason = _swap_stream(handler, stream)
                if reason is None:
                    continue
        key = f"{kind}: {reason.split(':')[0]}"
        if key not in _WARNED_APPEND:
            _WARNED_APPEND.add(key)
            from .._console import warn_best_effort

            warn_best_effort(
                f"HydraDDP/HydraFSDP: the root logger's {kind} for "
                f"{handler.baseFilename} is left as it is ({reason}), so two "
                "ranks that log to it at the same moment can lose one of the "
                "lines (on Windows, where Python appends to a file by "
                "seeking to its end, then writing)."
            )


def _swap_stream(handler: logging.FileHandler, stream: TextIO) -> str | None:
    """Give ``handler`` ``stream`` in place of its own, under its lock, and
    close its own; None once done, else why not. ``setStream`` flushes the
    handler's stream first, which raises where a record it holds cannot be
    written (a full disk): the handler then keeps that stream, as logging
    keeps it after a failed write, and ``stream`` is closed, so neither the
    stage nor the handle is lost to it. Once swapped, the old stream holds
    nothing (it was just flushed), so a failure to close it costs only its
    handle, which is said."""
    handler.acquire()
    try:
        try:
            old = handler.setStream(stream)
        except (OSError, ValueError) as error:
            stream.close()
            return f"it could not be reopened: flushing its stream raised {error!r}"
        _APPEND_ONLY_STREAMS.add(stream)
        if old is not None:
            try:
                old.close()
            except (OSError, ValueError) as error:
                from .._console import warn_best_effort

                warn_best_effort(
                    "HydraDDP/HydraFSDP: the job's log was reopened to append "
                    f"in one step, but closing its earlier stream raised {error!r}"
                )
        return None
    finally:
        handler.release()


def _append_only_stream(path: str, encoding: str | None, errors: str | None) -> TextIO:
    """A text stream that appends to ``path``, on Windows, through a handle
    kernel32 opens with ``FILE_APPEND_DATA`` and without ``FILE_WRITE_DATA``
    (``CreateFileW``, a public API, by ctypes): every ``WriteFile`` through
    it then lands at the end of the file in one step, whatever the file
    pointer, so a record cannot overwrite another process's. Python's
    stream flushes each record in one write, of any length, and the
    descriptor is binary (``O_BINARY``), so the C runtime does not split it.
    The types of ``CreateFileW`` and ``CloseHandle`` are declared, as in
    `_windows_process_watch`. The stream is opened as a ``FileHandler``
    opens its own (``"a"``, the handler's encoding and errors)."""
    import ctypes
    import msvcrt
    from ctypes import wintypes

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.argtypes = (
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    )
    kernel32.CreateFileW.restype = wintypes.HANDLE
    kernel32.CloseHandle.argtypes = (wintypes.HANDLE,)
    kernel32.CloseHandle.restype = wintypes.BOOL
    handle = kernel32.CreateFileW(
        path,
        _FILE_APPEND_DATA | _FILE_READ_ATTRIBUTES | _SYNCHRONIZE,
        _FILE_SHARE_READ_WRITE_DELETE,
        None,
        _OPEN_ALWAYS,
        _FILE_ATTRIBUTE_NORMAL,
        None,
    )
    if handle is None or handle == wintypes.HANDLE(-1).value:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        fd = msvcrt.open_osfhandle(handle, os.O_APPEND | os.O_WRONLY | os.O_BINARY)
    except BaseException:
        kernel32.CloseHandle(handle)
        raise
    try:
        return open(fd, "a", encoding=encoding, errors=errors)
    except BaseException:
        os.close(fd)
        raise


# torch names each process group from a count it keeps, which
# `init_process_group` advances before its rendezvous and does not give back
# when the rendezvous fails (a rank that never joined): this process's next
# group (a sweep's next job, run in the driver's process) then took the next
# name, while the ranks it started, fresh processes, took the first, so the
# group never formed, and every later job failed at the strategy's
# `timeout`. mushin puts the count back (in the strategies'
# `setup_environment`), through these helpers alone: the count is torch's
# private `distributed_c10d._world.group_count`, listed with why in
# tests/test_upstream_internals.py. A contract test pins torch's behavior
# (`test_torch_leaks_a_group_name_on_a_failed_rendezvous`), and fails once
# torch gives the count back itself, when this can go.
_WARNED_NO_GROUP_COUNT = False


def _group_count() -> int | None:
    """torch's count of the process groups this process has named, or None
    where the installed torch keeps none where mushin reads it."""
    from torch.distributed import distributed_c10d

    count = getattr(getattr(distributed_c10d, "_world", None), "group_count", None)
    return count if isinstance(count, int) else None


def _put_back_group_count(count: int | None) -> None:
    """Once a rendezvous failed and formed no group: set torch's count of
    process groups back to ``count``, read before it (`_group_count`); where
    the installed torch has none to read or set, say so once instead."""
    global _WARNED_NO_GROUP_COUNT
    if count is not None and _group_count() is not None:
        from torch.distributed import distributed_c10d

        distributed_c10d._world.group_count = count
        return
    if _WARNED_NO_GROUP_COUNT:
        return
    _WARNED_NO_GROUP_COUNT = True
    from .._console import warn_best_effort

    warn_best_effort(
        "HydraDDP/HydraFSDP: this rank's process group did not form, and the "
        "installed torch keeps its count of process groups where mushin "
        "cannot set it back (`torch.distributed.distributed_c10d._world"
        ".group_count`): a later HydraDDP or HydraFSDP job in this process (a "
        "sweep's next cell, run in it) may not form its group either, and "
        "fail at the strategy's `timeout`. Run such a sweep under a submitit "
        "launcher, where each cell is a process of its own; please report the "
        "torch version to mushin."
    )


def _libuv_only() -> bool:
    """Whether the installed torch serves a c10d store on libuv alone: from
    2.16, where every build has libuv and ``use_libuv=False`` is ignored,
    with a FutureWarning. Read from the release number, so a pre-release
    of 2.16 counts."""
    import torch

    major, minor = (int(part) for part in torch.__version__.split(".")[:2])
    return (major, minor) >= (2, 16)


def _libuv_option(use: bool) -> dict[str, bool]:
    """TCPStore's ``use_libuv`` argument, as ``use``; none where torch has
    no other backend (`_libuv_only`), which would only warn that it ignores
    it."""
    return {} if _libuv_only() else {"use_libuv": use}


def _store_client(environment: Any, timeout: timedelta) -> "distributed.TCPStore":
    """A client of the process group's c10d store, which rank 0 serves at
    the cluster's main address and port.

    Before torch 2.16 it is opened with ``use_libuv=False``, on every
    platform. A client starts no server: for one, the flag only makes torch
    check that it was built with libuv, and it connects to either kind of
    server, and speaks to it, the same way. torch's Windows builds had no
    libuv then, so the default (``True``) raised there ("use_libuv was
    requested but PyTorch was built without libuv support") and every stage
    failed. From 2.16, which has only libuv and warns that it ignores
    ``False``, it takes the default (`_libuv_option`). The server is the
    one rank 0 holds for the stage (`_hold_main_port`), from which torch's
    rendezvous serves the process group; this client works with either kind."""
    return distributed.TCPStore(
        host_name=environment.main_address,
        port=environment.main_port,
        is_master=False,
        timeout=timeout,
        **_libuv_option(False),
    )


def _users_port(port: int) -> str | None:
    """The variable by which the user chose ``port``, a stage's process
    group's port, or None where mushin or Lightning chose it: a MASTER_PORT
    exported before mushin set one, or a STANDALONE_PORT that Lightning's
    pick took. `find_free_network_port` returns STANDALONE_PORT in place of
    a free port from Lightning 2.6; 2.4 and 2.5 ignore it and pick a free
    port, which is Lightning's choice and one a stage may move off, so the
    variable alone does not say the port is the user's."""
    if "MASTER_PORT" in _MUSHIN_SET_ENV:
        if "MASTER_PORT" in _EARLIER_ENV:
            return "MASTER_PORT"
    elif "MASTER_PORT" in os.environ:
        return "MASTER_PORT"
    try:
        standalone = int(os.environ["STANDALONE_PORT"])
    except (KeyError, ValueError):  # unset, or no port Lightning could take
        return None
    return "STANDALONE_PORT" if standalone == port else None


def _serve_store(port: int) -> "distributed.TCPStore":
    """A c10d store server at ``port``, started as torch's env:// rendezvous
    starts rank 0's, multi-tenant: that rendezvous, run later in this
    process for the same port, then serves the process group from this
    server instead of binding the port again. It counts as no rank (no
    world size, ``wait_for_workers=False``). Before torch 2.16, with libuv
    or without, as that rendezvous chooses by default (``USE_LIBUV``, off
    on Windows, whose torch builds had no libuv then); from 2.16 on libuv,
    torch's only backend.

    The port is named, never 0 (`_serve_free_store` picks one). torch finds
    a multi-tenant server by its port in a table of the servers this
    process started, and enters a server there only when no entry holds
    its port: one a since-closed server left is replaced only by a server
    started at that port by name. A server started at port 0, given the
    port of a server this process closed earlier, kept that entry, and the
    rendezvous, finding it closed, bound the port again: "address already
    in use", and the stage failed.

    The server listens on a socket mushin binds (`_bind_store_port`),
    which fails, raising `DistNetworkError`, where another socket holds the
    port. From torch 2.16, whose store binds with libuv alone, torch binds
    it without the exclusive use Windows needs (SO_EXCLUSIVEADDRUSE, which
    torch set before), and falls back to IPv4 where the IPv6 bind fails:
    bound by torch, a stage's store on Windows bound a port another cell's
    store was serving at, so the stage held "its" port and its ranks could
    reach the other cell's store.

    The server listens on every interface whatever the address; the
    address names where the server's own client connects, here the
    loopback one (Lightning's default address), so a MASTER_ADDR this
    host is known by elsewhere costs no wait on a route to it."""
    if port <= 0:
        raise ValueError(f"a store is served at a named port, not {port}")
    default = "0" if sys.platform == "win32" else "1"
    # The server owns the socket from here, and closes it, also when it
    # fails to start: Python must not close it again.
    listening = _bind_store_port(port).detach()
    return distributed.TCPStore(
        host_name="127.0.0.1",
        port=port,
        is_master=True,
        wait_for_workers=False,
        timeout=_HOLD_TIMEOUT,
        multi_tenant=True,
        master_listen_fd=listening,
        **_libuv_option(os.environ.get("USE_LIBUV", default) == "1"),
    )


def _errnos(*names: str) -> frozenset[int]:
    """The codes of ``names`` in `errno`, and of their Windows sockets
    twins (``WSA`` + name), which Windows reports for a socket's errors."""
    codes = (
        getattr(errno, prefix + name, None) for name in names for prefix in ("", "WSA")
    )
    return frozenset(code for code in codes if code is not None)


# A bind of a store's port that fails with one of these finds no such
# address on this host (no IPv6 stack, or no IPv6 address): the next
# address family is tried. Any other failure leaves the port unheld.
_NO_SUCH_ADDRESS = _errnos("EAFNOSUPPORT", "EADDRNOTAVAIL", "EPROTONOSUPPORT")


def _bind_store_port(port: int) -> socket.socket:
    """A socket listening at ``port`` on every interface, as torch's store
    server binds one: IPv6 with IPv4 on the same socket (dual-stack), or
    IPv4 alone on a host with no IPv6. Raises `DistNetworkError` where it
    cannot be bound, above all where another socket holds the port.

    It listens at once, as torch's server does once bound: on Linux two
    sockets with SO_REUSEADDR can both bind a port no socket listens at,
    and the second's listen would fail only later, in torch.

    Unlike torch's server, it never falls back to IPv4 from an IPv6 port
    another socket holds, and on Windows it binds with exclusive use
    (SO_EXCLUSIVEADDRUSE), as torch did before 2.16: without it Windows
    lets a second socket bind a port the first left to it. Elsewhere it
    binds with SO_REUSEADDR, as torch does, so that connections an earlier
    server left waiting to close (TIME_WAIT) do not hold the port; no two
    servers can listen on one port that way."""
    families = [(socket.AF_INET, "0.0.0.0")]
    if socket.has_ipv6:
        families.insert(0, (socket.AF_INET6, "::"))
    unbound = []
    for family, everywhere in families:
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except OSError as exc:
            if not _no_such_address(exc):
                raise distributed.DistNetworkError(
                    f"no socket for port {port}: {exc}"
                ) from exc
            unbound.append(exc)
            continue
        try:
            if family == socket.AF_INET6:
                sock.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
            if sys.platform == "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            else:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((everywhere, port))
            sock.listen()
        except OSError as exc:
            sock.close()
            if not _no_such_address(exc):
                raise distributed.DistNetworkError(
                    f"could not bind port {port}: {exc}"
                ) from exc
            unbound.append(exc)
            continue
        return sock
    raise distributed.DistNetworkError(
        f"could not bind port {port} on any address family: "
        + "; ".join(str(exc) for exc in unbound)
    )


def _no_such_address(exc: OSError) -> bool:
    """Whether ``exc``, from opening or binding a socket, says this host
    has no address of that family (`_NO_SUCH_ADDRESS`)."""
    return (
        exc.errno in _NO_SUCH_ADDRESS
        or getattr(exc, "winerror", None) in _NO_SUCH_ADDRESS
    )


def _free_port() -> int:
    """A port the system picks as free, as Lightning's
    `find_free_network_port` picks one (bind port 0, close), without the
    STANDALONE_PORT that it returns in place of a pick from Lightning 2.6.

    Picked on the loopback address alone: the probe is never reachable
    from another host, even for the moment it is open. The store served
    there next binds every interface, and a port another address holds
    only fails that serve, which picks again (`_serve_free_store`)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _serve_free_store() -> "distributed.TCPStore":
    """A store server (`_serve_store`) at a port the system picks.

    The port is picked and then served by name, which `_serve_store`
    needs; another process can bind it in between, which only fails the
    serve, so a fresh port is picked then, up to `_FREE_PORT_TRIES` in all."""
    for _ in range(_FREE_PORT_TRIES - 1):
        try:
            return _serve_store(_free_port())
        except distributed.DistNetworkError:
            continue  # bound by another process since the pick
    try:
        return _serve_store(_free_port())
    except distributed.DistNetworkError as exc:
        raise RuntimeError(
            "HydraDDP/HydraFSDP: this stage's process group could not hold a "
            f"free port: another process bound each of the {_FREE_PORT_TRIES} "
            f"the system offered before the stage could ({exc}). No rank was "
            "started."
        ) from exc


def _check_node_rank(environment: Any, num_nodes: int) -> None:
    """Refuse a stage whose node rank is not one of the Trainer's nodes
    (``0 <= node_rank < num_nodes``), before any rank starts.

    The ranks of such a node have global ranks past the world size, and
    node 0, which serves the group's store, is not this host: no group can
    form, and each rank waited out the strategy's ``timeout`` (30 minutes
    by default) before it failed. Lightning's environment reads the node
    rank from NODE_RANK, else GROUP_RANK, as a multi-node launch sets one
    on each node, so a value left exported from another run hung a run on
    one node."""
    node_rank = environment.node_rank()
    if 0 <= node_rank < num_nodes:
        return
    if isinstance(environment, LightningEnvironment):
        source = (
            "Lightning's environment reads it from NODE_RANK, else GROUP_RANK: "
            "unset the one left from another run"
        )
    else:
        source = f"It is the one its {type(environment).__name__} gives"
    raise RuntimeError(
        f"HydraDDP/HydraFSDP: this node's rank is {node_rank}, but the Trainer "
        f"runs on num_nodes={num_nodes}, whose ranks are 0 to {num_nodes - 1}: "
        "its ranks could not form a process group, and would wait out the "
        f"strategy's timeout. No rank was started. {source}, or set the "
        "Trainer's num_nodes to the number of nodes."
    )


def _hold_main_port(environment: Any) -> "distributed.TCPStore | None":
    """Serve the c10d store of a stage's process group at the cluster
    environment's main port, on the node that serves it (node 0), before
    rank 0 starts any other rank
    (`_HydraReattachLauncher._call_children_scripts`); the store is held
    until the ranks it started are reaped. Another node holds nothing: its
    ranks reach node 0's store.

    Lightning picks that port by binding port 0 and closing it
    (`find_free_network_port`), and the store used to be bound only as rank
    0's group formed, after the other ranks had started: two stages that
    started at once on one host (a sweep's cells under joblib or
    submitit_local) could draw one port, and a rank of one, connecting to
    whichever store served it first, joined the other's group and trained
    in it. Held from here, the port is no other process's to draw or bind,
    and the ranks this one starts can reach no store but their stage's.

    A port another process already holds is not taken. Where mushin chose
    it (Lightning's pick, or the one an earlier stage on the Trainer held),
    the stage holds one the system picks instead, and the environment is
    pointed at it. Where the user chose it (`_users_port`), or the cluster
    environment is not Lightning's own, which mushin cannot point elsewhere,
    the stage fails, before any other rank starts."""
    if environment.node_rank() != 0:
        return None
    port = environment.main_port
    try:
        return _serve_store(port)
    except distributed.DistNetworkError as exc:
        variable = _users_port(port)
        if variable is not None:
            whose = f"the {variable} set before the run"
        elif not isinstance(environment, LightningEnvironment):
            whose = f"the one its {type(environment).__name__} gives"
        else:
            whose = None
        if whose is not None:
            raise RuntimeError(
                f"HydraDDP/HydraFSDP: this stage's process group could not hold "
                f"port {port}, {whose}: another process holds it ({exc}), as "
                "a second run's stage does when two run at once on one host "
                "with the same port. No rank was started. Leave the port "
                "unset, so that each stage holds a free one, or run such "
                "stages one at a time on a host."
            ) from exc
    store = _serve_free_store()
    # Lightning keeps the port it picked for the environment's life and has
    # no setter for it (tests/test_upstream_internals.py lists the attribute).
    environment._main_port = store.port
    if environment.main_port != store.port:
        # A Lightning that no longer reads it: the ranks would be given the
        # held port, where they could join the other process's group.
        raise RuntimeError(
            f"HydraDDP/HydraFSDP: another process holds port {port}, which "
            "Lightning picked for this stage's process group, and this "
            "Lightning release cannot be pointed at another. No rank was "
            "started. Set MASTER_PORT to a free port for the run."
        )
    return store


def _key_lands(store: Any, key: str) -> bool:
    """Whether ``key`` is in ``store`` within `_KEY_GRACE` seconds."""
    deadline = monotonic() + _KEY_GRACE
    while not store.check([key]):
        if monotonic() >= deadline:
            return False
        sleep(_CLOSING_POLL)
    return True


def _stage_end_key(stage: str, rank: int) -> str:
    """The c10d store key a rank sets once it has ended stage ``stage``."""
    return f"mushin/stage/{stage}/ended/{rank}"


def _stage_failed_key(stage: str, rank: int) -> str:
    """The c10d store key a child rank sets, to its error, when its part of
    stage ``stage`` fails (`_ReportStageFailure`)."""
    return f"mushin/stage/{stage}/failed/{rank}"


class _ReportStageFailure(Callback):
    """In a child rank (`_pl_main` puts it first among the Trainer's
    callbacks): say, under a key in the c10d store, that this rank's stage
    failed, before any other callback's `on_exception` runs. One of those
    can wait in a collective rank 0 is not in (Lightning's
    `OnExceptionCheckpoint` ends in a barrier) until the strategy's
    ``timeout``: rank 0, at the stage's closing step, sees the key, fails
    the stage at once, and kills this rank.

    Not once this rank has set its own key at the closing step: rank 0 has
    then seen it, may have destroyed its group, and the store with it, and
    learns of a later failure from this rank's exit code when it reaps it.
    A connect to that gone store kept this rank alive for its timeout, past
    the bound of rank 0's reap. The connect is short (`_CONNECT_TIMEOUT`)."""

    def on_exception(self, trainer, pl_module, exception) -> None:
        strategy = trainer.strategy
        if isinstance(strategy, _HydraReattachMixin) and strategy._stage_end_set:
            return
        try:
            environment = trainer.strategy.cluster_environment
            store = _store_client(environment, _CONNECT_TIMEOUT)
            stage = os.environ.get(STAGE_ENV, "")
            error = f"{type(exception).__name__}: {exception}"
            store.set(_stage_failed_key(stage, trainer.global_rank), error[:500])
        except Exception:  # noqa: BLE001 - rank 0 learns of it from the exit
            pass


# The `ckpt_path` values Lightning resolves from a Trainer's own state, or
# (none) by whether a module was passed: as given, a child rank, whose
# Trainer holds no checkpoint callback state and is always passed a module,
# would restore another checkpoint, or none. A path, or a model registry's
# name, resolves alike on every rank, so it goes to them as given.
_RESOLVED_ON_RANK_0 = ("best", "last", "hpc")


def _stage_checkpoint(trainer, function, args, kwargs) -> tuple[Any, bool | None]:
    """The checkpoint the stage ``function`` (a Trainer's `_fit_impl`,
    `_test_impl`, ...) is to restore on this rank, as Lightning resolves it
    for the stage, and the stage's ``weights_only``: (None, None) where it
    takes neither (``weights_only`` is newer than Lightning 2.4).

    Lightning resolves a stage's ``ckpt_path`` inside the function this
    launcher calls, after it has started the other ranks, and restores it
    on this rank only; the other ranks run their stage from `_pl_main`. DDP
    then broadcasts rank 0's module states, so an evaluation stage gave
    every rank the checkpoint's weights, but a resumed fit restored the
    loops, optimizers and schedulers on rank 0 alone (its ranks ran
    different numbers of steps, and rank 1 waited in a collective rank 0
    never joined), and FSDP, which restores after it wraps the module,
    through collectives, had rank 0 enter them alone. So the path is
    resolved here, by Lightning's own resolution (the one call it makes in
    each stage), and handed to every rank."""
    try:
        given = inspect.signature(function).bind_partial(*args, **kwargs).arguments
    except (TypeError, ValueError):
        return None, None  # the stage raises its own error for its arguments
    ckpt_path, weights_only = given.get("ckpt_path"), given.get("weights_only")
    special = ckpt_path is None or (
        isinstance(ckpt_path, str) and ckpt_path in _RESOLVED_ON_RANK_0
    )
    if trainer is None or not special:
        return _local_absolute(ckpt_path), weights_only
    try:
        select = trainer._checkpoint_connector._select_ckpt_path
    except AttributeError:
        _missing_lifecycle_helper(
            "Trainer._checkpoint_connector._select_ckpt_path",
            'a stage\'s `ckpt_path` of "best", "last", "hpc" or none is not '
            "resolved for the other ranks: they restore no checkpoint",
        )
        return None, weights_only
    resolved = select(
        trainer.state.fn,
        ckpt_path,
        model_provided=given.get("model") is not None,
        model_connected=trainer.lightning_module is not None,
    )
    return _local_absolute(resolved), weights_only


def _local_absolute(path: Any) -> Any:
    """``path`` made absolute where it is relative and names a file or dir
    that exists from this rank's working directory; anything else as given.

    The child ranks start in this rank's working directory
    (`_subprocess_call`), so a relative path, given or resolved (a
    Trainer's ``default_root_dir="runs"`` makes its "best" one), names the
    same file there; handed on absolute, it names that file whatever
    directory a child is in when its stage restores it. A path that does
    not exist here (a URL, a model registry's name, a file that is not
    there) goes as given: Lightning on this rank reports it."""
    if path is None:
        return None
    try:
        text = os.fspath(path)
    except TypeError:
        return path
    if isinstance(text, str) and not os.path.isabs(text) and os.path.exists(text):
        return os.path.abspath(text)
    return path


def _sys_path_env(launch_dir: str, beside: str) -> str:
    """The value of `SYS_PATH_ENV` for a child rank: this rank's sys.path,
    whole and in its order, as JSON, which the child's prelude
    (`_CHILD_PRELUDE`) sets as its own before anything else is imported.

    The child is an interpreter of its own (with no working dir on its
    path, `_CHILD_PRELUDE`), so its own sys.path held
    neither rank 0's script dir nor what rank 0's task or kernel added: a
    module in a file next to the user's script or notebook, which rank 0
    imports, could not be imported there, and the child failed before it
    joined the process group (rank 0 then waits in its rendezvous up to the
    strategy's ``timeout``). Every entry is handed on, in rank 0's order,
    rather than those judged the user's: a notebook's dir, which IPython
    puts after the stdlib so that a file there named like a stdlib module
    (``random.py``) shadows nothing, stays after it; a project under the
    interpreter's prefix (``/usr/src/app``) is not taken for the
    interpreter's; and no path is compared, through a symlink or otherwise.

    ``""`` (the working dir, as ``python -c``, IPython and a notebook's
    kernel give it) and a relative entry are resolved against
    ``launch_dir``, the dir the job was launched from (Hydra's
    ``runtime.cwd``), from which rank 0 imported through them, not the
    job's output dir rank 0 is in under `run()`. A relative entry that
    names nothing there goes as it is: it may be a path hook's mark rather
    than a dir, which the hook knows only by its text (setuptools' editable
    installs put one on sys.path for their namespace packages,
    ``__editable__.<name>.finder.__path_hook__``). An entry that is not a
    string, which imports skip, is left out. PYTHONPATH is left as it is:
    another Python a rank starts (a tool, an evaluation venv) gets the
    user's own, not rank 0's interpreter dirs.

    JSON holds any path, ``os.pathsep`` in it included, in ASCII. Past
    `_SYS_PATH_ENV_LIMIT` characters, the list goes in a file in ``beside``
    (the job's saved config dir), and the value is that file's path, a JSON
    string. The file is named by what it holds, so the next rank a stage
    starts finds it written and does not rewrite it while an earlier one
    reads it."""

    def resolved(path: str) -> str:
        if os.path.isabs(path):
            return path
        joined = os.path.normpath(os.path.join(launch_dir, path))
        return joined if not path or os.path.exists(joined) else path

    entries = [resolved(path) for path in sys.path if isinstance(path, str)]
    value = json.dumps(entries)
    if len(value) <= _SYS_PATH_ENV_LIMIT:
        return value
    digest = hashlib.sha256(value.encode("ascii")).hexdigest()[:16]
    file = os.path.abspath(os.path.join(beside, f"sys_path_{digest}.json"))
    if not os.path.exists(file):
        # Written whole before its name exists: a rank never reads a part.
        partial = f"{file}.{os.getpid()}.partial"
        with open(partial, "w", encoding="utf-8") as out:
            out.write(value)
        os.replace(partial, file)
    return json.dumps(file)


def _seed_per_rank_call() -> str | None:
    """The `seed_everything_per_rank` call this process made
    (`SEED_PER_RANK_ENV`), while the seed it set is still Lightning's
    (``PL_GLOBAL_SEED``), else None."""
    raw = os.environ.get(SEED_PER_RANK_ENV)
    if raw is None:
        return None
    try:
        seed = json.loads(raw)["seed"]
    except (ValueError, TypeError, KeyError):
        return None
    return raw if os.environ.get("PL_GLOBAL_SEED") == str(seed) else None


def _seed_per_rank_base() -> int | None:
    """The ``base`` of the `seed_everything_per_rank` call this process
    made, while the seed it set is still Lightning's (`_seed_per_rank_call`),
    else None."""
    raw = _seed_per_rank_call()
    if raw is None:
        return None
    try:
        return int(json.loads(raw)["base"])
    except (ValueError, TypeError, KeyError):
        return None


def _subprocess_call(
    local_rank: int,
    global_rank: int,
    testing: bool,
    predicting: bool,
    validating: bool = False,
    ckpt_path: Any = None,
    weights_only: bool | None = None,
    stage: str | None = None,
) -> subprocess.Popen:
    env_copy = os.environ.copy()
    env_copy["LOCAL_RANK"] = f"{local_rank}"
    # The checkpoint this stage restores on rank 0 and its `weights_only`
    # (`_stage_checkpoint`), for the child to restore the same; unset where
    # the stage restores none, whatever this process inherited.
    env_copy.pop(CKPT_PATH_ENV, None)
    env_copy.pop(WEIGHTS_ONLY_ENV, None)
    if ckpt_path is not None:
        env_copy[CKPT_PATH_ENV] = os.fspath(ckpt_path)
    if weights_only is not None:
        env_copy[WEIGHTS_ONLY_ENV] = "true" if weights_only else "false"
    env_copy[CHILD_RANK_ENV] = str(global_rank)
    env_copy[RANK_0_PID_ENV] = str(os.getpid())
    # A `seed_everything_per_rank` call this rank made (in the task, which
    # the child does not run), for the child to make too, with its own rank
    # (`_pl_main.main`); without it, the child would take this rank's seed
    # from the PL_GLOBAL_SEED it inherits. Only while that call's seed still
    # holds: a later `seed_everything` of the user's gives every rank its
    # seed, as Lightning does.
    env_copy.pop(SEED_PER_RANK_ENV, None)
    per_rank = _seed_per_rank_call()
    if per_rank is not None:
        env_copy[SEED_PER_RANK_ENV] = per_rank
    env_copy.pop(STAGE_ENV, None)
    if stage is not None:
        env_copy[STAGE_ENV] = stage
    # The child reads config.yaml through Hydra's own loader, which on
    # OmegaConf 2.4.1 refuses a file past 10,000 nodes; this rank read it
    # with mushin's limit (`load_yaml`), so a config holding a long list
    # would pass here and fail in every other rank, leaving this one waiting
    # at the rendezvous. A limit the user set stands.
    env_copy.setdefault(NODE_LIMIT_ENV, str(YAML_READ_NODE_LIMIT))
    job = job_context()
    if job is None:
        raise RuntimeError(
            "HydraDDP starts each rank past the first from its Hydra job's "
            "saved config, and this process runs no Hydra job: train under "
            "mushin.run() or in a @hydra.main app."
        )
    # The job's output directory (== its working directory when chdir is on).
    # Read from the job rather than os.getcwd(): under version_base >= 1.2
    # Hydra no longer chdirs into the job dir, so the CWD may still be
    # wherever the app was launched from. The child's Hydra writes there
    # (`hydra.run.dir`), and reads the job's saved config from there.
    cwd = job.output_dir
    os_cwd = _hydra_run_dir_override(cwd)

    hydra_output = (
        os.path.join(cwd, job.output_subdir) if job.output_subdir is not None else cwd
    )

    # Validate that minimal configuration requirements
    config = Path(hydra_output) / SNAPSHOT_CONFIG
    if not config.exists():
        raise FileNotFoundError(
            f"{config} not found; HydraDDP re-launches each rank from the "
            "job's saved Hydra config and cannot proceed without it."
        )
    try:
        cfg = load_from_yaml(config)
    # `load_yaml`'s contract: OSError when the file cannot be read,
    # YamlReadError when what it holds is no config. Either way no rank can
    # start from it, so none is started: a rank that did would fail, and
    # leave this one waiting at the rendezvous.
    except (OSError, YamlReadError) as exc:
        raise RuntimeError(
            "HydraDDP starts each rank past the first from the job's saved "
            f"config, {config}, which cannot be read back ({type(exc).__name__}: "
            f"{exc}), so no other rank was started. Hydra wrote it at the "
            "job's start: a file cut short (a full disk, say) is fixed by "
            "running the job again; a config nested more than "
            f"{YAML_MAX_NESTING} levels deep cannot be read back by any rank, "
            "and must be flattened."
        ) from exc
    if "trainer" not in cfg or "module" not in cfg:
        raise ConfigAttributeError(
            "Missing configurations `trainer` and `module` are required for use with HydraDDP.  See documentation for further details."
        )
    env_copy[SYS_PATH_ENV] = _sys_path_env(
        job.original_cwd or os.getcwd(), hydra_output
    )

    command = [
        sys.executable,
        # The UTF-8 mode: a PYTHONUTF8 the child is given decides it, as
        # Python reads one (set and not empty), one set in os.environ once
        # this rank runs (in a notebook) included, as it always has. Without
        # one, the child takes this rank's mode, on or off, which it would
        # not have had: started `python -X utf8`, a line holding a character
        # the locale lacks reached the job's log, which every rank writes,
        # from this rank alone; started `-X utf8=0` on Python 3.15, where
        # the mode is the default, this rank had children in it. A `-X`
        # flag would outrank the PYTHONUTF8 that decides.
        *([] if env_copy.get("PYTHONUTF8") else ["-X", f"utf8={sys.flags.utf8_mode}"]),
        "-P",
        "-c",
        _CHILD_PRELUDE,
        "-cp",
        hydra_output,
        "-cn",
        SNAPSHOT_CONFIG,
        # Which Trainer entry point `_pl_main` runs on the child rank (fit
        # is the default when all are false).
        f"++pl_testing={'true' if testing else 'false'}",
        f"++pl_predicting={'true' if predicting else 'false'}",
        f"++pl_validating={'true' if validating else 'false'}",
        f"++pl_local_rank={local_rank}",
        f"hydra.run.dir={os_cwd}",
        f"hydra.output_subdir=.pl_hydra_rank_{global_rank}",
        # A job name from `run(job_name=...)` may hold `=`, `,` or a quote.
        f"hydra.job.name={_hydra_quoted(str(job.name))}",
    ]
    # Started in this rank's working directory, not the job's output dir:
    # a relative path in the config (a dataset's root) then names the same
    # place on every rank. They differ where Hydra does not change into the
    # job's dir (a plain app under version_base 1.2 or later; `run()` has
    # it do so), and there the other ranks read, or downloaded, another
    # dir's data.
    return subprocess.Popen(command, env=env_copy, cwd=os.getcwd())


# A private Lightning helper mirrored from the base launcher's lifecycle:
# the thread cap stops N ranks from each spawning cpu_count() OMP/torch
# threads. Imported under a guard so that a Lightning release that moves it
# still imports mushin.lightning; the launcher then warns at launch
# (`_missing_lifecycle_helper`), and tests/test_lightning_launchers.py fails
# on that release, so the latest-deps job sees the move. Lightning's process
# observer is not used: it SIGKILLs this process, the sweep's driver, when a
# rank fails (`_RankObserver` replaces it).
try:
    from lightning_fabric.utilities.distributed import (
        _set_num_threads_if_needed,
    )
except ImportError:
    _set_num_threads_if_needed = None

# The lifecycle helpers this process has already warned are missing.
_WARNED_MISSING: set[str] = set()


def _missing_lifecycle_helper(name: str, consequence: str) -> None:
    """Warn, once per process, that the installed Lightning has no ``name``
    where mushin imports it from, so the launcher runs without it."""
    if name in _WARNED_MISSING:
        return
    _WARNED_MISSING.add(name)
    from .._console import warn_best_effort

    warn_best_effort(
        f"HydraDDP/HydraFSDP: the installed Lightning has no `{name}` where "
        f"mushin imports it from, so {consequence}. Training goes on; please "
        "report the Lightning version to mushin."
    )


class _HydraReattachMixin:
    """Hydra-aware launcher behavior shared by ``HydraDDP`` and ``HydraFSDP``:
    reattach each rank via the job's saved ``config.yaml`` (not ``sys.argv``,
    which in a Hydra sweep would re-run the wrong job), fail fast on an external
    world-size mismatch, and scope env-var teardown to what mushin set so
    consecutive multirun jobs start clean without stomping scheduler-owned vars.
    """

    # Why a later stage on the same Trainer is refused (`HydraFSDP`), or None
    # where each stage starts its own ranks (`HydraDDP`).
    _later_stage_refusal: str | None = None
    # Whether this rank's current stage left by an exception: Lightning
    # calls `on_exception` on every rank before it tears the strategy down.
    _stage_failed: bool = False
    # A child rank's: whether it has set its key at the stage's closing step
    # (`_ReportStageFailure` then says nothing), and its check of whether
    # rank 0's process lives, made as its stage starts (`_rank_0_watch`).
    _stage_end_set: bool = False
    _rank_0_lives: Callable[[], bool] | None = None

    def setup_environment(self) -> None:
        if CHILD_RANK_ENV in os.environ:
            self._rank_0_lives = _rank_0_watch()
        # A rank the launcher (torchrun, SLURM) started, not one of the
        # single-node path's: its group is destroyed as its process exits.
        # It keeps a group an earlier stage formed, as Lightning does
        # (`_init_dist_connection` returns early): the launcher started this
        # process into one world, so that group is this stage's too.
        # Destroyed and formed again, the new group ran its rendezvous over
        # the keys the old one left in the store (torch gives it the old
        # group's name, and the store prefix with it; torchrun's agent store
        # outlives every group), and a rank could take the old group's
        # addresses: the second stage failed, at random, with gloo's
        # "Connection reset by peer" or "Connection refused".
        external = not self._ends_stage_with_rank_0()
        if not external:
            _setup_environment()
        # Validate BEFORE super().setup_environment(): that is where Lightning
        # initializes the process group / rendezvous, which is exactly what
        # hangs when the launcher started the wrong number of ranks. Failing
        # fast here turns a hang into a legible error.
        _validate_external_world_size(
            self.num_nodes, self.num_processes, self.cluster_environment
        )
        self._before_process_group()
        count = _group_count()
        try:
            super().setup_environment()
        except BaseException:
            # A rendezvous that failed (a rank that never joined) formed no
            # group but left torch's count of them advanced: put it back,
            # or this process's next group is named apart from its ranks'.
            if not (distributed.is_available() and distributed.is_initialized()):
                _put_back_group_count(count)
            raise
        if external:
            _register_group_destroy_at_exit()

    def _before_process_group(self) -> None:
        """What the strategy settles once this rank's place in the world is
        known to hold (after the external world-size check: a rank past the
        Trainer's devices has no device of its own) and before the process
        group forms. Nothing here; `HydraFSDP` decides how ranks share rank
        0's module."""

    def on_exception(self, exception: BaseException) -> None:
        self._stage_failed = True
        super().on_exception(exception)

    def _end_stage_together(self, ours: "_HydraReattachLauncher | None") -> None:
        """The stage's closing step on the single-node path: each rank says,
        under a key of its own in the process group's c10d store (served by
        rank 0, at the cluster's main address and port, through a public
        `TCPStore` client), that it has ended the stage. A child rank waits
        for the key of the rank that started it, with no bound, then sets
        its own: once rank 0 has seen every child's key it may destroy its
        group, and the store with it, so a child that set its key first
        could find the store gone at its wait, and fail a stage that ended
        on every rank. The wait errors at once if rank 0's process, which
        serves the store, dies, and so does the child's connect (a short
        one, tried again while that process lives), and a rank 0 that ends
        its stage late (a long rank-zero-only hook) no longer times it out.
        Rank 0 sets its key, then waits for each child's, within the
        strategy's ``timeout``, and fails the stage when one has exited
        without setting it (at once for an exit with an error; within
        `_KEY_GRACE` for a clean one, whose last, unanswered message to the
        store may not have been taken yet), or when mushin's observer saw
        one fail (`_RankObserver`). Named keys,
        unlike a barrier, are not completed by another collective (a
        barrier in a failing rank's ``on_exception``)."""
        if ours is not None and not ours._in_stage:
            return  # no rank of this stage to meet (none started, or reaped)
        environment = self.cluster_environment
        timeout = self._timeout or default_pg_timeout
        if ours is None:
            stage = os.environ.get(STAGE_ENV, "")
            launched_by = self.global_rank - self.local_rank
            store = self._store_client_while_rank_0_lives(environment)
            store.wait([_stage_end_key(stage, launched_by)], _UNBOUNDED)
            store.set(_stage_end_key(stage, self.global_rank), "ended")
            self._stage_end_set = True
            return
        store = _store_client(environment, timeout)
        store.set(_stage_end_key(ours._stage, self.global_rank), "ended")
        children = list(ours._in_stage)
        ended = {
            proc: _stage_end_key(ours._stage, ours._rank_of[proc]) for proc in children
        }
        failed = {
            proc: _stage_failed_key(ours._stage, ours._rank_of[proc])
            for proc in children
        }
        deadline = monotonic() + timeout.total_seconds()
        while True:
            pending = [proc for proc in children if not store.check([ended[proc]])]
            if not pending:
                break
            reported = {
                proc: store.get(failed[proc]).decode("utf-8", "replace")
                for proc in pending
                if store.check([failed[proc]])
            }
            exited = [proc for proc in pending if proc.poll() is not None]
            # One that set its key just before it exited did end the stage;
            # one that exited cleanly gets `_KEY_GRACE` for its key to land,
            # and one that exited with an error none.
            gone = [
                proc
                for proc in exited
                if not store.check([ended[proc]])
                and (proc.returncode != 0 or not _key_lands(store, ended[proc]))
            ]
            ours._fail_if_a_rank_failed(gone, reported)
            if monotonic() >= deadline:
                ranks = ", ".join(str(ours._rank_of[proc]) for proc in pending)
                raise RuntimeError(
                    f"HydraDDP/HydraFSDP: rank(s) {ranks} had not ended the "
                    f"stage {timeout.total_seconds():g} s after rank 0 did (the "
                    "strategy's `timeout`): the stage failed. Raise `timeout` "
                    "for a stage whose ranks end it that far apart."
                )
            ours._failed.wait(_CLOSING_POLL)
        ours._detach_children()

    def _store_client_while_rank_0_lives(
        self, environment: Any
    ) -> "distributed.TCPStore":
        """A child rank's client of rank 0's store, for the closing step:
        connected with a short timeout (`_CONNECT_TIMEOUT`), again while
        rank 0's process lives, and given up on, raising, once it has died.
        A connect with the strategy's ``timeout`` to the store of a rank 0
        that had died kept the child, and its GPU, for twice that."""
        lives = self._rank_0_lives or _rank_0_watch()
        while True:
            try:
                return _store_client(environment, _CONNECT_TIMEOUT)
            except distributed.DistNetworkError as exc:
                if not lives():
                    raise RuntimeError(
                        "HydraDDP/HydraFSDP: rank 0's process, which started "
                        "this rank, has exited, so this rank cannot end its "
                        "stage with it: the stage failed."
                    ) from exc

    @property
    def distributed_sampler_kwargs(self) -> dict[str, Any]:
        # Lightning seeds the DistributedSampler it injects with
        # PL_GLOBAL_SEED, which `seed_everything_per_rank` sets to base +
        # rank, and which must stay so: DDP's and FSDP's setup re-seed each
        # rank from it. Seeded by rank, each rank shuffled the dataset by a
        # permutation of its own and took its share of that one, so an
        # epoch gave some examples to two ranks and others to none
        # (torch's sampler needs one seed on every rank). While that call's
        # seed holds, the sampler takes its base, the same on every rank.
        kwargs = dict(super().distributed_sampler_kwargs)
        base = _seed_per_rank_base()
        if base is not None:
            kwargs.setdefault("seed", base)
        return kwargs

    def _ends_stage_with_rank_0(self) -> bool:
        """Whether this rank is on the single-node path, where rank 0
        started the others (`_HydraReattachLauncher`): rank 0 itself, or a
        rank it started (`CHILD_RANK_ENV`)."""
        return isinstance(self.launcher, _HydraReattachLauncher) or (
            CHILD_RANK_ENV in os.environ
        )

    def _configure_launcher(self) -> None:
        if self.cluster_environment is None:
            raise TypeError(f"{type(self).__name__}.cluster_environment is None")
        if not self.cluster_environment.creates_processes_externally:
            self._launcher = _HydraReattachLauncher(
                self.cluster_environment,
                self.num_processes,
                self.num_nodes,
                later_stage_refusal=self._later_stage_refusal,
                timeout=self._timeout or default_pg_timeout,
            )

    def teardown(self) -> None:
        """Additional teardown so consecutive Hydra multirun jobs start fresh.

        On the single-node path, a stage that ended normally ends together:
        each rank meets the others here, at the closing step
        (`_end_stage_together`: keys in the c10d store), before Lightning
        runs the stage's end hooks (``on_fit_end``, ``teardown(stage)``)
        with the process group still whole, and rank 0 reaps the ranks it
        started, and destroys the group, only once its stage function has
        returned (`_HydraReattachLauncher.launch`). Rank 0 ending its own
        stage is not the stage's end: a rank with more to predict, or a
        slower shard, can still be at work. Rank 0 waits for the others
        within the strategy's ``timeout`` (Lightning's default is 30
        minutes), which so bounds how far behind it another rank may end
        its stage (raise it for a long, uneven predict); they wait for rank
        0 with no bound while its process lives.

        mushin's observer (`_RankObserver`) watches the ranks rank 0 started
        until the closing step, and on one's failure kills the others and
        aborts an NCCL group, never rank 0's process: rank 0 fails the stage
        at its next collective, or at the closing step, which also fails at
        once on a rank that says its stage failed, or exited with an error
        without ending it (one that exited cleanly gets `_KEY_GRACE` seconds
        for its key to land). A rank that fails before it joins the process group leaves rank
        0 in the group's rendezvous until the strategy's ``timeout``, which
        nothing cuts short: the observer says so at once. Once every rank
        has passed the closing step, rank 0 takes the ranks back from the
        observer, so how long its own end hooks take decides nothing: a
        rank that then does not end cleanly (an end hook that fails, a crash
        at exit, a hang) fails the stage when rank 0 reaps it. A stage that
        failed here has no such end: rank 0 kills the ranks it started at
        once, reaps them, and destroys the group."""
        launcher = self.launcher
        ours = launcher if isinstance(launcher, _HydraReattachLauncher) else None
        failed = self._stage_failed or (ours is not None and ours._stage_failed)
        try:
            if not failed and self._ends_stage_with_rank_0():
                self._end_stage_together(ours)
            super().teardown()
            _teardown()
            if failed and ours is not None:
                ours._reap_children(at_once=True)
        finally:
            self._stage_failed = False


class HydraDDP(_HydraReattachMixin, DDPStrategy):
    """DDP Strategy that supports Hydra run and multirun jobs.

    This strategy assumes the Trainer's stages (`fit`, `validate`, `test`,
    `predict`) run in a Hydra job.  On a single node, each stage starts the
    other ranks anew, from the job's saved config, for that stage alone; as
    the stage sets up, Lightning gives them rank 0's module states (DDP's
    wrapper for `fit`, a broadcast for the others), so a task can fit and
    then test one Trainer, as in plain Lightning. The stage ends on every
    rank together, at a closing step, before its end hooks run, and rank 0
    reaps the ranks it started once the stage has returned: a rank that
    does not end cleanly (fails, crashes at exit, does not exit) fails the
    stage, and mushin kills rank 0's process (a sweep's driver) for no
    rank's failure. A rank that fails before it joins the process group
    leaves rank 0 in the group's rendezvous until the strategy's `timeout`
    (rank 0 says so at once); the other ranks take rank 0's sys.path, whole
    and in its order, before they import anything else, so they import what
    it imports. A `PYTHONUTF8` in the environment they inherit decides their
    UTF-8 mode; where there is none, they run in rank 0's, on or off.
    The strategy's `timeout` (Lightning's default is 30 minutes) bounds how
    far behind rank 0 another rank may end its stage, not the other way
    round: raise it for a long, uneven predict, whose ranks get unequal
    shares. What
    the module's state dict does not hold (an attribute the task set on rank
    0's module) is not shared: the other ranks build theirs from the config.
    A stage's `ckpt_path` (`"best"`, `"last"`, a path) is resolved on rank 0
    and restored on every rank, so `fit(ckpt_path=...)` resumes them all.
    The other ranks start in rank 0's working directory, so a relative path
    in the config (a dataset's root) names the same place on every rank.
    It requires that Hydra saves a `config.yaml` in the job's
    output directory (``hydra.runtime.output_dir``, under ``hydra.output_subdir``)
    with the following keys/properties set::

       ├── Config
       │    ├── trainer: A `pytorch_lightning.Trainer` configuration
       │    ├── module: A `pytorch_lightning.LightningModule` configuration
       │    ├── datamodule: [OPTIONAL] A `pytorch_lightning.LightningDataModule` configuration

    This strategy will launch a child subprocesses for additional GPU beyond the first using the following base command (``-X utf8=`` rank 0's UTF-8 mode, 1 or 0, only where the environment sets no ``PYTHONUTF8``)::

       python [-X utf8=<0 or 1>] -P -c <prelude> -cp <path to config.yaml> -cn config.yaml

    where the prelude sets rank 0's sys.path, then runs
    `mushin.lightning._pl_main` by name.

    Examples
    --------

    First define a Hydra configuration using hydra-zen:

    >>> import pytorch_lightning as pl
    ... from hydra_zen import builds, make_config
    ... from mushin import HydraDDP
    ... from mushin.testing.lightning import SimpleLightningModule
    ...
    ... TrainerConfig = builds(
    ...     pl.Trainer,
    ...     accelerator="gpu",
    ...     devices=2,
    ...     max_epochs=1,
    ...     fast_dev_run=True,
    ...     strategy=builds(HydraDDP),
    ...     populate_full_signature=True
    ... )
    ...
    ... ModuleConfig = builds(SimpleLightningModule)
    ...
    ... Config = make_config(
    ...     trainer=TrainerConfig,
    ...     module=ModuleConfig
    ... )

    Next, define a task function to execute the Hydra job:

    >>> from hydra_zen import instantiate
    >>> def task_function(cfg):
    ...     obj = instantiate(cfg)
    ...     obj.trainer.fit(obj.module)

    Launch the Hydra+Lightning DDP job

    >>> from hydra_zen import launch
    >>> job = launch(Config, task_function)

    ``HydraDDP`` also supports ``LightningDataModule`` configuration.

    >>> DataModuleConfig = ... # A LightningDataModule config
    >>> Config = make_config(
    ...     trainer=TrainerConfig,
    ...     module=ModuleConfig,
    ...     datamodule=DataModuleConfig,
    ... )

    Next define a task function to execute the Hydra job:

    >>> from hydra_zen import instantiate
    >>> def task_function(cfg):
    ...     obj = instantiate(cfg)
    ...     obj.trainer.fit(obj.module, datamodule=obj.datamodule)

    Launch the Hydra+Lightning DDP job:

    >>> from hydra_zen import launch
    >>> job = launch(Config, task_function)
    """


class HydraFSDP(_HydraReattachMixin, FSDPStrategy):
    """Fully-Sharded Data Parallel strategy that works under Hydra ``--multirun``.

    Like ``HydraDDP``, but for sharded training: it replaces Lightning's
    stock ``FSDPStrategy`` subprocess launcher (which re-execs the script with
    ``sys.argv`` and, in a sweep, spawns the wrong job) with mushin's launcher,
    which reattaches each rank via the job's saved ``config.yaml``. FSDP shards
    parameters/gradients/optimizer state across ranks; mushin's results and
    significance analysis are unchanged from a single-GPU run.

    Requires Hydra to save a ``config.yaml`` (with ``trainer`` and ``module``
    keys) in the job's output dir: the same contract as ``HydraDDP``.
    Configure it with hydra-zen, e.g. ``strategy=builds(HydraFSDP)`` on a
    ``builds(pl.Trainer, ...)`` config.

    Every rank shards rank 0's module: FSDP broadcasts its states from rank 0
    as it wraps the module (``sync_module_states=True``, unless you pass
    ``sync_module_states`` yourself), so the task may load a checkpoint into
    its module, or initialize or change it, before the stage. The other
    ranks build their own module (from the job's config on a single node,
    with a seed of their own under ``seed_everything_per_rank``), and FSDP
    would otherwise shard those copies as they are, without a word. torch
    broadcasts a module's states only from a GPU, so on any device but CUDA
    a run of more than one rank raises a ``RuntimeError`` as its stage
    starts; ``HydraDDP`` shares rank 0's module states on any device.

    A stage's ``ckpt_path`` (``"best"``, ``"last"``, a path) is resolved on
    rank 0 and restored on every rank: FSDP restores a checkpoint after it
    wraps the module, through collectives every rank must enter. A stage
    ends as under ``HydraDDP``: every rank together, at a closing step at
    which rank 0's wait for the others is bounded by the strategy's
    ``timeout`` (Lightning's default is 30 minutes), and a rank that does
    not end cleanly fails it, without killing rank 0's process.

    On a single node, a Trainer runs one stage: a second (``fit`` then
    ``test``) raises a ``RuntimeError`` before it starts any rank. After the
    first, rank 0's module is wrapped already, so the ranks started anew for
    the second would wait for states rank 0 does not send. Run each later
    stage in a job of its own, given the checkpoint the fit saved
    (``ckpt_path=``), or start every rank yourself (SLURM, torchrun), where
    each runs the whole task.
    """

    _later_stage_refusal = (
        "HydraFSDP starts the other ranks of a single-node job anew for each "
        "stage, from the job's saved config, and they take rank 0's module "
        "states as FSDP wraps the module. After this Trainer's earlier stage, "
        "rank 0's module is wrapped already (Lightning does not wrap it again, "
        "or FSDP leaves its wrapped parameters out), so the new ranks would "
        "wait for states rank 0 does not send. A Trainer under HydraFSDP runs "
        "one stage, so no rank was started for this one. Run each later stage "
        "in a job of its own, given the checkpoint the fit saved (`ckpt_path=`, "
        "which every rank restores), or start every rank yourself (submitit's "
        "SLURM launcher, torchrun), where each rank runs the whole task."
    )

    def _before_process_group(self) -> None:
        # Every rank of either launch path runs this as its stage starts:
        # mushin's, where rank 0 starts the others, and an external
        # launcher's (SLURM, torchrun). After the world-size check, not when
        # the Trainer is built: a rank past the Trainer's devices (more
        # tasks per node than devices) has no root device to read, and the
        # check says why.
        self._share_rank_0_states()

    def _share_rank_0_states(self) -> None:
        """Have FSDP broadcast rank 0's module states to every rank as it
        wraps the module (``sync_module_states``), unless the user set it,
        either way. On mushin's single-node path only rank 0 runs the task:
        the other ranks build the module from the job's config. Under an
        external launcher each rank runs it, with a seed of its own under
        `seed_everything_per_rank`. Whatever rank 0's task did to its module
        after building it (a checkpoint load, a custom init) is then missing
        on the others, and FSDP shards each rank's copy as it is, so the
        model trained is pieced together from modules that disagree, with no
        error. DDP needs none of this: its wrapper broadcasts rank 0's states.

        Only for a module on a CUDA device: torch refuses
        ``sync_module_states`` for parameters or buffers on the CPU
        (``_check_module_states_for_sync_module_states``), and Lightning
        passes FSDP ``device_id=root_device.index``, which has it move the
        module to that GPU before it broadcasts. Elsewhere a run of more
        than one rank is refused here, before the process group forms,
        rather than shard disagreeing modules; one rank has nothing to
        share."""
        if self.root_device.type == "cuda":
            self.kwargs.setdefault("sync_module_states", True)
        elif self.num_nodes * self.num_processes > 1:
            raise RuntimeError(
                "HydraFSDP has FSDP broadcast rank 0's module states to every "
                "rank as it wraps the module (`sync_module_states`), so that "
                "each rank shards the module rank 0's task built, loaded or "
                "changed, not a copy of its own; torch does that only from a "
                f"CUDA device, and this run's {self.num_nodes * self.num_processes} "
                f"ranks are on {self.root_device.type!r} devices. Run them on "
                "CUDA GPUs, or train data-parallel with HydraDDP, which shares "
                "rank 0's module states on any device."
            )


def _nccl_group_abort() -> Callable[[], None] | None:
    """The public abort of this rank's process group when it is an NCCL one
    (`ProcessGroup.abort`). None over another backend, or with no group."""
    if not (distributed.is_available() and distributed.is_initialized()):
        return None
    if distributed.get_backend() != "nccl":
        return None
    return distributed.group.WORLD.abort


def _abort_rank_0_group() -> None:
    """Abort this rank's NCCL communicators, so that a collective it waits
    in for a rank that has died raises at once instead of waiting out
    NCCL's timeout, through the public `ProcessGroup.abort`. Not over gloo,
    whose `abort` interrupts nothing pending: there a peer's death fails a
    collective by itself, at once over gloo's TCP transport (Linux), and at
    the strategy's ``timeout`` over its libuv one (Windows, macOS)."""
    abort = _nccl_group_abort()
    if abort is not None:
        abort()


class _RankObserver(threading.Thread):
    """mushin's own observer of the child ranks rank 0 started, in place of
    Lightning's, which SIGKILLs every rank, rank 0 included, when one exits
    with an error: in a sweep run in the driver's process (Hydra's basic
    launcher), the driver, with nothing recorded and no later cell run.

    It watches the children through the stage, until the closing step takes
    them back (`_HydraReattachLauncher._detach_children`) or they are reaped.
    When one exits with an error, it records which (`_failure`), kills the
    others (they cannot end a stage a rank left), aborts rank 0's NCCL
    communicators (`_abort_rank_0_group`), and wakes rank 0's closing step:
    rank 0 then fails the stage, at its next collective or at the closing
    step, and the job is recorded failed while a sweep goes on. A rank that
    exited before rank 0's process group exists holds rank 0 in the group's
    rendezvous until the strategy's ``timeout``, which it says at once
    (`_HydraReattachLauncher._record_failure`)."""

    def __init__(self, launcher: "_HydraReattachLauncher") -> None:
        super().__init__(daemon=True, name="mushin-rank-observer")
        self._launcher = launcher
        self._stopped = threading.Event()

    def stop(self) -> None:
        self._stopped.set()

    def run(self) -> None:
        while not self._stopped.wait(_OBSERVER_PERIOD):
            if self.look():
                return

    def look(self) -> bool:
        """One look at the children still watched: whether one had failed
        (and was acted on)."""
        launcher = self._launcher
        for proc in list(launcher._in_stage):
            code = proc.poll()
            if code:  # None while it runs, 0 for a clean exit
                launcher._record_failure(proc, code)
                return True
        return False


def _starts_ranks_from_config(trainer: Any) -> bool:
    """Whether ``trainer``'s stages start its other ranks from the job's
    saved config (HydraDDP or HydraFSDP on one node, over more than one
    device): those ranks build a Trainer and module of their own and do not
    run the task, so what the task sets on its objects stays on rank 0."""
    launcher = getattr(getattr(trainer, "strategy", None), "launcher", None)
    return isinstance(launcher, _HydraReattachLauncher) and launcher.num_processes > 1


class _HydraReattachLauncher(_SubprocessScriptLauncher):
    # The child ranks not yet reaped, in the list handed to Lightning's
    # process observer (`procs` stays whole: Lightning's `kill` and its
    # once-only spawn check read it); each child's global rank; and whether
    # the stage left this rank by an exception.
    _in_stage: list[subprocess.Popen]
    # The child ranks taken back from the observer at the stage's closing
    # step, not yet reaped.
    _to_reap: list[subprocess.Popen]
    _rank_of: dict[subprocess.Popen, int]
    _stage_failed: bool
    # The strategy's `_later_stage_refusal`.
    _later_stage_refusal: str | None
    # The stage's token (`STAGE_ENV`), mushin's observer of its children,
    # the child failure it recorded (rank, pid, exit code), and the event
    # that wakes the closing step on one.
    _stage: str
    _observer: "_RankObserver | None"
    _failure: tuple[int, int, int] | None
    _failure_raised: bool
    _failed: threading.Event
    # The strategy's `timeout`, which bounds rank 0's wait in its process
    # group's rendezvous (`_record_failure` names it).
    _timeout: timedelta
    # The store server holding the stage's port (`_hold_main_port`), from
    # before the other ranks start until they are reaped.
    _port_held: "distributed.TCPStore | None"

    def __init__(
        self,
        *args: Any,
        later_stage_refusal: str | None = None,
        timeout: timedelta = default_pg_timeout,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._timeout = timeout
        self._in_stage = []
        self._to_reap = []
        self._rank_of = {}
        self._stage_failed = False
        self._later_stage_refusal = later_stage_refusal
        self._stage = ""
        self._observer = None
        self._failure = None
        self._failure_raised = False
        self._failed = threading.Event()
        self._port_held = None

    @property
    def is_interactive_compatible(self) -> bool:
        return True

    def launch(
        self,
        function: Callable[..., R],
        *args: Any,
        trainer: Trainer,
        **kwargs: Any,
    ) -> R:
        """Creates new processes, then calls the given function.

        Parameters
        ----------
        function : Callable[[...], ReturnType]
            A callback function to execute after all processes have been created.
            It is up to the implementation of this function to synchronize the processes, e.g., with barriers.

        *args : Any
            Optional positional arguments to be passed to the given function.

        trainer : pytorch_lightning.Trainer
            Optional reference to the pytorch_lightning.Trainer`.

        **kwargs : Any
            Optional keyword arguments to be passed to the given function.

        Returns
        -------
        ReturnType
        """
        self._stage_failed = False
        try:
            if not self.cluster_environment.creates_processes_externally:
                # Map PL's per-entry-point impl name to the child-rank mode. A
                # missing branch (validate) must NOT fall through to fit, or the
                # child ranks train while rank 0 validates -> collective hang.
                testing = function.__name__ == "_test_impl"
                predicting = function.__name__ == "_predict_impl"
                validating = function.__name__ == "_validate_impl"
                # The checkpoint the stage restores, for every rank to restore.
                ckpt_path, weights_only = _stage_checkpoint(
                    trainer, function, args, kwargs
                )
                self._call_children_scripts(
                    testing=testing,
                    predicting=predicting,
                    validating=validating,
                    ckpt_path=ckpt_path,
                    weights_only=weights_only,
                )
                # mushin's observer, not Lightning's (which SIGKILLs this
                # process, a sweep's driver): it watches the children until
                # the closing step takes them back or they are reaped.
                self._observer = _RankObserver(self)
                self._observer.start()
            # Cap intra-op threads so N ranks don't each spawn cpu_count()
            # thread pools (mirrors the base launcher).
            if _set_num_threads_if_needed is not None:
                _set_num_threads_if_needed(num_processes=self.num_processes)
            else:
                _missing_lifecycle_helper(
                    "_set_num_threads_if_needed",
                    "each rank's thread pools are not capped: every rank can "
                    "start as many threads as the machine has CPUs",
                )

            result = function(*args, **kwargs)
        except BaseException:
            # The stage left this rank by an exception (a failed spawn
            # included), so the ranks it started cannot end it: the
            # strategy's teardown, which Lightning runs after this, stops
            # them at once rather than wait for them to exit.
            self._stage_failed = True
            raise
        # The stage ended on every rank (they passed its closing step, in
        # the strategy's teardown) and its end hooks have run: only now are
        # the ranks this one started reaped, and their group destroyed. One
        # that did not end cleanly fails the stage (`_reap_children` raises,
        # once the group is gone): Lightning tears it down as a failed one.
        try:
            self._reap_children(at_once=False)
        except BaseException:
            self._stage_failed = True
            raise
        return result

    def _detach_children(self) -> None:
        """Take the child ranks back from mushin's observer, once every rank
        has passed the stage's closing step, to be reaped when the stage
        returns: a child that does not end cleanly from then on (a failing
        end hook, a crash at exit) fails the stage at the reap, whatever
        this rank's own end hooks do meanwhile."""
        if self._observer is not None:
            self._observer.stop()
        self._to_reap.extend(self._in_stage)
        self._in_stage.clear()

    def _record_failure(self, proc: subprocess.Popen, code: int) -> None:
        """A child exited with an error mid-stage (`_RankObserver`): record
        it, kill the others, abort this rank's NCCL communicators, and wake
        the closing step. One that exited before this rank's process group
        exists is said at once: nothing can release this rank from the
        group's rendezvous, which waits for every rank up to the strategy's
        ``timeout`` (Lightning's default is 30 minutes) before it fails."""
        if self._failure is None:
            self._failure = (self._rank_of[proc], proc.pid, code)
        if not (distributed.is_available() and distributed.is_initialized()):
            from .._console import warn_best_effort

            warn_best_effort(
                f"HydraDDP/HydraFSDP: rank {self._rank_of[proc]} (pid "
                f"{proc.pid}) exited with code {code} before it joined the "
                "process group, so rank 0 waits for it in the group's "
                f"rendezvous until the strategy's `timeout` "
                f"({self._timeout.total_seconds():g} s), then fails the "
                "stage. Its own output says why (a module it cannot import, "
                "say)."
            )
        for other in list(self._in_stage):
            if other is not proc and other.poll() is None:
                other.kill()
        try:
            _abort_rank_0_group()
        except Exception as exc:  # noqa: BLE001 - the stage fails regardless
            from .._console import warn_best_effort

            warn_best_effort(
                "HydraDDP/HydraFSDP: aborting this rank's NCCL communicators "
                f"after a rank failed raised {type(exc).__name__}: {exc}"
            )
        self._failed.set()

    def _fail_if_a_rank_failed(
        self, gone: list[subprocess.Popen], reported: dict[subprocess.Popen, str]
    ) -> None:
        """At the closing step: raise if a child said its stage failed
        (``reported``, its error, `_ReportStageFailure`), exited without
        ending the stage (``gone``, with any code: it cannot end it now), or
        if mushin's observer saw one fail."""
        if reported:
            proc, error = next(iter(reported.items()))
            self._failure_raised = True
            raise RuntimeError(
                f"HydraDDP/HydraFSDP: rank {self._rank_of[proc]} (pid {proc.pid}) "
                f"failed before it ended the stage ({error}): the stage failed. "
                "Its own output says more."
            )
        if gone and self._failure is None:
            proc = gone[0]
            self._failure = (self._rank_of[proc], proc.pid, proc.returncode)
        if self._failure is not None:
            rank, pid, code = self._failure
            self._failure_raised = True
            raise RuntimeError(
                f"HydraDDP/HydraFSDP: rank {rank} (pid {pid}) exited with code "
                f"{code} before it ended the stage: the stage failed. Its own "
                "output says why."
            )

    def _reap_children(self, at_once: bool) -> None:
        """Wait for the child ranks this launcher started, so that each has
        exited and been reaped when the stage returns on this rank (or, for
        a stage that failed, when the strategy's teardown does), and destroy
        their process group. Nothing else waited on them but Lightning's
        observer, which polls every 5 s: a child that had exited stayed a
        zombie until then, the next job of a sweep run in the driver's
        process started beside it, and a process that ended first warned
        "subprocess N is still running" (a ResourceWarning).

        The group's destroy runs in a thread of its own alongside the reap,
        then is joined within `_DESTROY_TIMEOUT` past it: over NCCL a child's
        destroy, as its stage returns (`_destroy_rank_group`), can wait for
        rank 0's, which waiting for the child first would never start, and
        destroying first would wait for a child that has not begun its own.
        A destroy still running then is named as a stuck rank is; it holds
        no GIL as it waits (`_destroy_launched_process_group`), so the join's
        bound holds.

        After a stage that ended (every rank passed its closing step and
        ran its end hooks), the children get `_RANK_EXIT_TIMEOUT` seconds in
        all to exit; after one that failed (``at_once``), none, since they
        cannot end a stage this rank left. One still running then is killed
        with SIGKILL, as Lightning's observer kills (SIGTERM does not stop a
        rank waiting in a collective), and reaped.

        After a stage that ended, a child that did not end cleanly (exited
        with an error, or was killed at the bound) fails the stage: this
        raises a ``RuntimeError`` naming each such rank and its pid, once
        every child is reaped, so the job is recorded failed, whatever rank
        0's own end hooks did meanwhile. After a stage that failed, killing
        its ranks is the expected end, and the failure has its own
        exception: only a rank still running after it was killed, which may
        hold its GPU memory, is named, in a warning (`warn_best_effort`)."""
        from .._console import warn_best_effort

        if self._observer is not None:
            self._observer.stop()
        children = self._to_reap + self._in_stage
        self._to_reap = []
        self._in_stage.clear()
        destroy = threading.Thread(
            target=_destroy_launched_process_group,
            args=(self.cluster_environment,),
            daemon=True,
            name="mushin-group-destroy",
        )
        destroy.start()
        failed = at_once
        if failed and self._failure is not None and not self._failure_raised:
            rank, pid, code = self._failure
            warn_best_effort(
                f"HydraDDP/HydraFSDP: rank {rank} (pid {pid}) exited with code "
                f"{code} during the stage; its own output says why."
            )
        bound = 0.0 if failed else _RANK_EXIT_TIMEOUT
        deadline = monotonic() + bound
        unclean = []
        for proc in children:
            who = f"rank {self._rank_of[proc]} (pid {proc.pid})"
            try:
                # What is left of the bound, never more: read off a clock
                # that has not moved since (Windows' monotonic clock ticks
                # every 15.6 ms before Python 3.13), `(t + bound) - t` can
                # round to a hair above `bound`.
                left = min(bound, max(0.0, deadline - monotonic()))
                code = proc.wait(timeout=left)
            except subprocess.TimeoutExpired:
                why = (
                    "the stage it was started for failed"
                    if failed
                    else f"it had not exited {_RANK_EXIT_TIMEOUT:g} s after the "
                    "stage it was started for ended"
                )
                proc.kill()
                try:
                    proc.wait(timeout=_KILLED_RANK_TIMEOUT)
                except subprocess.TimeoutExpired:
                    stuck = (
                        f"{who} was killed ({why}), and had still not exited "
                        f"{_KILLED_RANK_TIMEOUT:g} s later: it may hold its GPU "
                        "memory until it does"
                    )
                    if failed:
                        warn_best_effort(f"HydraDDP/HydraFSDP: {stuck}.")
                    else:
                        unclean.append(stuck)
                    continue
                if not failed:
                    unclean.append(f"{who} was killed: {why}")
                continue
            if code != 0 and not failed:
                unclean.append(f"{who} exited with code {code}")
        destroy.join(_DESTROY_TIMEOUT)
        # The ranks it started are gone, so none can reach the port once it
        # is free: let go of the stage's store, which stops once the group's
        # own (its destroy may still be running) lets go of it too.
        self._port_held = None
        if destroy.is_alive():
            stuck = (
                "rank 0's process group was still being destroyed "
                f"{_DESTROY_TIMEOUT:g} s after its ranks were reaped"
            )
            if failed:
                warn_best_effort(f"HydraDDP/HydraFSDP: {stuck}.")
            else:
                unclean.append(stuck)
        if unclean:
            raise RuntimeError(
                "HydraDDP/HydraFSDP: the stage ended on rank 0, but not "
                f"cleanly on every rank it started: {'; '.join(unclean)}. "
                "Each rank's own output says why; the stage failed."
            )

    def _call_children_scripts(
        self,
        testing: bool,
        predicting: bool,
        validating: bool = False,
        ckpt_path: Any = None,
        weights_only: bool | None = None,
    ):
        _check_node_rank(self.cluster_environment, self.num_nodes)
        # A child rank runs one stage and exits (`_pl_main`), so each stage
        # on this Trainer starts its own: those of an earlier one were reaped
        # as it ended, and their handles go (Lightning's launcher, whose
        # children run the whole script, starts them once and refuses more).
        # One not reaped (`_in_stage`, `_to_reap`) is left for Lightning's
        # check below.
        if self.procs and not (self._in_stage or self._to_reap):
            if self._later_stage_refusal is not None:
                raise RuntimeError(self._later_stage_refusal)
            self.procs = []
        # bookkeeping of spawned processes
        self._check_can_spawn_children()
        # Track the children like the base class: kill()/signal forwarding
        # iterate self.procs. The process observer watches `_in_stage`, the
        # same children, until the teardown reaps them.
        self.procs = []
        self._in_stage = []
        self._to_reap = []
        self._rank_of = {}
        self._stage = uuid.uuid4().hex
        self._failure = None
        self._failure_raised = False
        self._failed = threading.Event()

        # The stage's port, held before any other rank starts, so they can
        # reach no store but this stage's (an earlier stage's goes first).
        self._port_held = None
        self._port_held = _hold_main_port(self.cluster_environment)

        # DDP Environment variables (tracked so _teardown clears only these)
        _set_env("MASTER_ADDR", self.cluster_environment.main_address)
        _set_env("MASTER_PORT", str(self.cluster_environment.main_port))
        _set_env("NODE_RANK", str(self.cluster_environment.node_rank()))
        _set_env("LOCAL_RANK", str(self.cluster_environment.local_rank()))
        _set_env("WORLD_SIZE", f"{self.num_processes * self.num_nodes}")

        # Before any other rank writes the job's log: on Windows, from here
        # this rank's records go to its end in one step, as theirs do.
        _append_atomically()
        node_rank = self.cluster_environment.node_rank()
        for local_rank in range(1, self.num_processes):
            rank = _global_rank(node_rank, self.num_processes, local_rank)
            proc = _subprocess_call(
                local_rank,
                rank,
                testing,
                predicting,
                validating,
                ckpt_path=ckpt_path,
                weights_only=weights_only,
                stage=self._stage,
            )
            self.procs.append(proc)
            self._in_stage.append(proc)
            self._rank_of[proc] = rank

            # Stagger rank startup (dataloader contention); tunable
            # via MUSHIN_DDP_LAUNCH_DELAY -- the old random 1-5s per rank
            # compounded into hours across a large multi-GPU sweep.
            sleep(_interrank_delay())
