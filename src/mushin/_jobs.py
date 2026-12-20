# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The launch files of mushin's submitit launchers (#345).

A cell's record exists only once its job has started, so nothing in a cell's
dir tells a job still in the scheduler's queue. Each submission therefore
writes one file, ``<working_dir>/mushin_jobs/<run id>.<first job number>.json``,
naming the jobs it sent, and its driver removes the file once it has waited on
them. `mushin.show` reads these files to list queued cells.

A driver writes only its own files and never rewrites one: there is no
read-modify-write anywhere, so the files need no lock even when two drivers
share one ``working_dir``. A file is written once, by `_atomic_write_json` (a
temporary file, then a rename), so its mtime is the submission time on the
filesystem clock that also stamps the cells' records. While it waits on a
local launch's jobs, a driver also holds a lock on a marker beside the file
(`waiting_on`), which tells a reader the launch is not a killed driver's
once its jobs have all exited.

`mushin.cancel` reads the same files to cancel the jobs a sweep left queued
or running (a driver killed mid-sweep leaves its files behind), and `run()`
reads them to refuse a ``working_dir`` whose earlier jobs may still run
(`refuse_live_launches`): two drivers would each submit the sweep's cells,
and two jobs would then write one cell. A driver that is still running
says so with a lock instead (`driving`): `run()` and `mushin.collect` hold
``mushin_jobs/driver.lock`` locked from before they first read the dir
until they return, which covers what no launch file does (before the first
launch, between two, and while a driver records the cells of jobs that
have all exited). The system releases it when the driver's process ends,
so only a running driver refuses another.

A run submitted with ``wait=False`` leaves its files for `mushin.collect`,
which finishes the run once its jobs have ended: such a launch is
``detached``, and its file also holds what collect needs to wait on the jobs
as the driver would have (each cell's overrides, the cells the driver
settled without a job, submitit's folder, and the sweep dir as the driver
resolved it).

Standard library only: the launcher imports this module in the driver, `show`
on a login node, and `import mushin` loads it for `cancel`.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import warnings
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import Any, NamedTuple

from ._slurm import _SCONTROL_TIMEOUT_S

try:
    import fcntl
except ImportError:  # Windows, where submitit's local executor does not run
    fcntl = None
try:
    import msvcrt  # Windows: the driver lock (`driving`) locks a byte instead
except ImportError:
    msvcrt = None

log = logging.getLogger(__name__)

#: How long a lock call on a launch's marker may take (`_flock_within`).
#: On a network filesystem a lock is a request to its lock server, which may
#: not answer (a lock daemon that died), whatever ``LOCK_NB`` says.
_LOCK_TIMEOUT_S = 10

#: The markers this process holds locked (`waiting_on`), by the identity of
#: the file, ``(st_dev, st_ino)``, with this process's id. A check from this
#: process (`_driver_waits`) reads this, not the lock: where `flock` is
#: emulated with POSIX locks (Linux's NFS and CIFS clients), a lock is the
#: process's, so its own check finds it free, and the check's closing of
#: the marker then lets go of the lock for every other process too.
_HELD: dict[tuple[int, int], int] = {}

# How `cancel` finds and runs SLURM's commands: seams the tests replace, so
# no test needs SLURM or ever reaches a real one.
_which = shutil.which
_run = subprocess.run

#: The dir under a sweep's ``working_dir`` that holds its launch files. It has
#: no status record, so whatever walks the sweep root for cells skips it.
JOBS_DIR = "mushin_jobs"

#: The launch file format; a reader ignores any other.
SCHEMA = 1

# A launch file's name; a writer's temporary sibling (``<name>.<pid>.<hex>.tmp``)
# does not match, and is not read.
_NAME = re.compile(r"(?P<run_id>[0-9a-f]{32})\.\d+\.json")
# A sending record's name (`record_sending`), beside its launch file's.
_SENDING_NAME = re.compile(r"(?P<run_id>[0-9a-f]{32})\.\d+\.sending")
# A SLURM job id (``<array>_<index>`` for an array task) or a local process
# id: digits only, so an id never reaches a command line as anything else.
_JOB_ID = re.compile(r"\d+(?:_\d+)?")
_EXECUTORS = frozenset({"slurm", "local"})


@dataclass(frozen=True)
class LaunchCell:
    """One cell a launch submitted: the cell's Hydra job number ``num``, the
    scheduler's ``job_id`` of the job that runs it, and ``combo``, the
    cell's swept params as its overrides give them (for display; a record's
    combo may differ, as a typed field converts a value). A job that runs
    several cells in turn names one ``job_id`` for each of them, so the
    cells, not the ids, are one per entry. A detached launch also keeps the
    cell's Hydra ``overrides``, which collect composes the cell from. A
    local launch records the ``start`` of each job's controller, as
    `starts_of` read it at submission, which tells the controller from a
    process the system has since given its pid (None where it could not be
    read, and in a file an older mushin wrote)."""

    num: int
    job_id: str
    combo: dict
    overrides: tuple[str, ...] | None = None
    start: str | None = None


#: What the driver settled a cell with, for collect to give it as the
#: driver's return did: left out by ``sample=`` (``"skipped"``), reused or
#: cached with the metrics now in its dir (``"metrics"``), or reused from a
#: cell whose task returned None (``"none"``).
SETTLED_VALUES = frozenset({"skipped", "metrics", "none"})


@dataclass(frozen=True)
class SettledCell:
    """A cell of a detached launch that the driver settled without a job
    (#345): its Hydra job number ``num``, its Hydra ``overrides``, and what
    it was settled with, one of `SETTLED_VALUES`."""

    num: int
    overrides: tuple[str, ...]
    value: str


@dataclass(frozen=True)
class Launch:
    """A launch file as read: ``path``, the ``run_id`` of the ``run()`` that
    submitted it, its submitit ``executor`` (``"slurm"`` or ``"local"``),
    submitit's id-independent log ``folder``, the SLURM ``clusters`` the
    jobs were sent to (None for the default one), the driver's ``host``, the
    ``depth`` of the cells' dirs below the sweep root (`hydra.sweep.subdir`'s
    parts), the file's ``mtime_ns``, its ``cells``, and the ``tasks`` of each
    job (1 for a file from before the field). A launch of ``run(wait=False)``
    is ``detached``, and also names submitit's ``submitit_folder`` (the
    template its jobs' paths come from, ``%j`` and all), the cells the
    driver ``settled`` without a job (one whose cells all settled names no
    job: ``cells`` is empty), and the ``sweep_dir`` the driver resolved
    ``hydra.sweep.dir`` to, absolute, in which collect records the cells
    (None for a file from before the field)."""

    path: Path
    run_id: str
    executor: str
    folder: str
    clusters: str | None
    host: str
    depth: int
    mtime_ns: int
    cells: tuple[LaunchCell, ...]
    tasks: int = 1
    detached: bool = False
    submitit_folder: str | None = None
    settled: tuple[SettledCell, ...] = ()
    sweep_dir: str | None = None


def record_launch(
    root,
    *,
    run_id: str,
    executor: str,
    folder: str,
    clusters: str | None,
    host: str,
    depth: int,
    cells: Iterable[LaunchCell],
    tasks: int = 1,
    detached: bool = False,
    submitit_folder: str | None = None,
    settled: Iterable[SettledCell] = (),
    sweep_dir: str | None = None,
) -> Path:
    """Write the launch file for ``cells``, the jobs one submission sent, in
    submission order, and return its path. Named by the first job's number
    (the first settled cell's, for a detached launch that sent none): Hydra
    numbers each job once per run, so no two launches of a run share a
    name."""
    from ._sweep_io import _atomic_write_json, _json_normalize

    cells, settled = list(cells), list(settled)
    payload = {
        "schema": SCHEMA,
        "run_id": run_id,
        "executor": executor,
        "folder": folder,
        "clusters": clusters,
        "host": host,
        "depth": depth,
        "tasks": tasks,
        "cells": [
            {
                "num": cell.num,
                "job_id": cell.job_id,
                # As a record stores its combo: a NaN tagged, as a null is
                # a swept None.
                "combo": _json_normalize(cell.combo, tag_nan=True),
                **(
                    {}
                    if cell.overrides is None
                    else {"overrides": list(cell.overrides)}
                ),
                **({} if cell.start is None else {"start": cell.start}),
            }
            for cell in cells
        ],
        "detached": detached,
    }
    if submitit_folder is not None:
        payload["submitit_folder"] = submitit_folder
    if settled:
        payload["settled"] = [
            {"num": c.num, "overrides": list(c.overrides), "value": c.value}
            for c in settled
        ]
    if sweep_dir is not None:
        payload["sweep_dir"] = sweep_dir
    first = cells[0].num if cells else settled[0].num
    path = launch_path(root, run_id, first)
    _atomic_write_json(path, payload)
    _note_launch(path.parent)
    return path


def launch_path(root, run_id: str, first: int) -> Path:
    """The launch file of run ``run_id``'s launch whose first job is number
    ``first``, under sweep root ``root`` (`record_launch`): known before
    the launch's jobs are sent, so its marker (`waiting_on`) and sending
    record (`record_sending`) can be made first."""
    return Path(root) / JOBS_DIR / f"{run_id}.{first}.json"


def forget_launch(path) -> None:
    """Remove a launch file, if it is still there, and its marker
    (`waiting_path`). Its driver does once it has waited on the launch's
    jobs; a failure is logged, since a sweep must not fail over a view of
    its queue."""
    from ._sweep_io import _while_held

    try:
        # On Windows, a `show` with the file open makes the unlink raise
        # PermissionError for a moment; retried as for a sidecar (#357).
        _while_held(lambda: Path(path).unlink(missing_ok=True))
    except OSError as exc:
        log.warning(
            f"mushin could not remove the launch file {path} ({exc!r}); "
            "`mushin.show` may list its cells as queued."
        )
    # The marker a killed driver left (`waiting_on`): unlocked, it says
    # nothing, so one that stays is only clutter.
    _unlink_marker(waiting_path(path))
    # A sending record its driver had no time to remove once it wrote the
    # launch file (`record_sending`): it named no more than the launch
    # file, but alone it would stop every later run.
    forget_sending(sending_path(path))


@dataclass(frozen=True)
class Sending:
    """A sending record (`record_sending`): the run ``run_id`` was sending
    the jobs of cells ``nums`` with ``executor`` from ``host``, their files
    under submitit's ``folder``."""

    path: Path
    run_id: str
    executor: str
    folder: str
    host: str
    nums: tuple[int, ...]


def sending_path(path) -> Path:
    """The sending record of launch file ``path`` (`record_sending`):
    ``<run id>.<first job number>.sending``, a name `read_launches` does
    not read."""
    return Path(path).with_suffix(".sending")


def record_sending(
    path, *, run_id: str, executor: str, folder: str, host: str, nums: Iterable[int]
) -> Path:
    """Record, before a launch's jobs are sent, that they are: the cells
    ``nums``, beside where the launch file ``path`` will name their jobs
    (`launch_path`). Return the record's path. Its driver removes it once
    the launch file is written (`forget_sending`), or the submission has
    failed having sent nothing.

    A driver stopped between sending its jobs and recording them (killed,
    or Ctrl-C while ``sbatch`` ran) leaves jobs that no file names: they
    may be queued or running, and would write the cells of a run started
    next. The record left behind says so (`read_sendings`): `run()` and
    `mushin.collect` refuse the dir until it is deleted, and `mushin.show`
    and `mushin.cancel` warn."""
    from ._sweep_io import _atomic_write_json

    record = sending_path(path)
    _atomic_write_json(
        record,
        {
            "schema": SCHEMA,
            "run_id": run_id,
            "executor": executor,
            "folder": folder,
            "host": host,
            "nums": list(nums),
        },
    )
    return record


def forget_sending(path) -> None:
    """Remove a sending record (`record_sending`), if it is still there.
    One that stays stops every later run in the dir, so a failure is
    logged, with the file to delete."""
    from ._sweep_io import _while_held

    try:
        _while_held(lambda: Path(path).unlink(missing_ok=True))
    except OSError as exc:
        log.warning(
            f"mushin could not remove {str(path)!r} ({exc!r}), which says a run "
            "was sending jobs: a later run() in this dir refuses to start until "
            "it is deleted."
        )


def read_sendings(root) -> tuple[list[Sending], list[Path]]:
    """The sending records under sweep root ``root`` that no launch file
    stands beside (`record_sending`), and the paths of those that cannot be
    read. One beside its launch file says no more than the file: its driver
    had sent the jobs and named them."""
    folder = Path(root) / JOBS_DIR
    try:
        paths = sorted(p for p in folder.iterdir() if _SENDING_NAME.fullmatch(p.name))
    except OSError:  # no launch was ever recorded here
        return [], []
    records, bad = [], []
    for path in paths:
        if path.with_suffix(".json").exists():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:  # removed by its driver meanwhile
            continue
        except (OSError, ValueError, RecursionError):
            bad.append(path)
            continue
        record = _sending(path, data)
        if record is None:
            bad.append(path)
        else:
            records.append(record)
    return records, bad


def _sending(path: Path, data: Any) -> Sending | None:
    """``data`` as a Sending, or None when it is not one as written."""
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    nums = data.get("nums")
    fields = (data.get(k) for k in ("run_id", "executor", "folder", "host"))
    run_id, executor, folder, host = fields
    if not (
        isinstance(run_id, str)
        and executor in _EXECUTORS
        and isinstance(folder, str)
        and isinstance(host, str)
        and isinstance(nums, list)
        and all(isinstance(n, int) and not isinstance(n, bool) for n in nums)
    ):
        return None
    return Sending(path, run_id, executor, folder, host, tuple(nums))


def sending_lines(records: Iterable[Sending], bad: Iterable[Path]) -> list[str]:
    """A line per sending record (`read_sendings`), for a message that
    says what to look for before deleting it."""
    lines = []
    for record in records:
        cells = (
            f"cell {record.nums[0]}"
            if len(record.nums) == 1
            else f"{len(record.nums)} cells from number {min(record.nums, default=0)}"
        )
        if record.executor == "slurm":
            where = (
                f"sent to SLURM from host {record.host!r}: look for them with "
                "`squeue --me`, those whose logs are under "
                f"{record.folder!r} (`scontrol show job <id>` names them), and "
                "cancel them with `scancel <id>`"
            )
        else:
            where = (
                f"run as processes on host {record.host!r}: look there for "
                f"submitit's controllers on {record.folder!r} "
                f"(`ps -ef | grep {record.folder}`), and stop them"
            )
        lines.append(f"{record.path} (run {record.run_id}, {cells}): {where}")
    lines.extend(f"{path} (cannot be read)" for path in bad)
    return lines


def waiting_path(path) -> Path:
    """The marker beside launch file ``path`` that its driver holds locked
    while it waits on the launch's jobs (`waiting_on`):
    ``<run id>.<first job number>.waiting``, a name `read_launches` does
    not read."""
    return Path(path).with_suffix(".waiting")


@contextmanager
def waiting_on(path) -> Iterator[None]:
    """Hold an exclusive lock on the marker of launch file ``path``
    (`waiting_path`) while the body, the driver's wait on the launch's jobs,
    runs; remove the marker after it, however it ends (Ctrl-C included).

    A local job's id is its controller's pid, so once every one of a
    launch's controllers has exited, `ended_locally` would take the launch
    for a killed driver's, though its driver, still in its wait, may not
    yet have recorded the end of a job that died before its cell began:
    `show` would then drop that cell, or list an earlier run's record for
    it. The lock says the driver still waits. The system releases it when
    the driver's process ends, however it ends (SIGKILL included), so a
    killed driver's marker never reads as a live one's, as a pid the system
    has since given another process would.

    This process knows its own markers (`_HELD`): a check from it, or a
    thread of it, does not ask the lock, which on a filesystem that emulates
    `flock` with POSIX locks it could not read.

    The launcher takes the lock before it sends the jobs and writes the
    file, so no reader finds the file before the lock that goes with it.

    Nothing is held when ``path`` is None (a plain Hydra task's launch,
    which gets no launch file), or
    when the marker cannot be made or locked (no `fcntl`, as on Windows, a
    filesystem without locks, or a lock server that does not answer within
    `_LOCK_TIMEOUT_S`): the launch is then read by its jobs alone, as before
    the marker."""
    marker = None if path is None else waiting_path(path)
    fd = None if marker is None else _lock_marker(marker)
    held = None
    if fd is not None:
        info = os.fstat(fd)
        held = (info.st_dev, info.st_ino)
        _HELD[held] = os.getpid()
    try:
        yield
    finally:
        if fd is not None:
            # Removed before the lock is released: a reader that opens it in
            # between finds it locked, and the driver does still wait until
            # this returns. Forgotten first: a file made later may take its
            # inode.
            _HELD.pop(held, None)
            _unlink_marker(marker)
            os.close(fd)


def _flock_within(fd: int, operation: int) -> bool | None:
    """``fcntl.flock(fd, operation)``, waited on for at most
    `_LOCK_TIMEOUT_S`: True once it holds the lock (``fd`` stays the
    caller's), False when it was refused (`BlockingIOError`, under
    ``LOCK_NB``), None when it has not returned by then. Any other error it
    raises is raised here.

    The call runs in a thread of its own, since on a network filesystem it
    can block whatever ``LOCK_NB`` says. Unless it holds the lock, ``fd`` is
    closed: at once, or by that thread once the call returns, when it has not
    returned in time or the wait is interrupted (Ctrl-C), so a lock it takes
    late goes with it."""
    result: list = []
    gave_up = threading.Event()
    guard = threading.Lock()

    def call() -> None:
        try:
            fcntl.flock(fd, operation)
            got: Any = True
        except BlockingIOError:
            got = False
        except BaseException as exc:  # noqa: BLE001 - raised in the waiting thread
            got = exc
        with guard:
            result.append(got)
            late = gave_up.is_set()
        if late or got is not True:
            os.close(fd)

    thread = threading.Thread(target=call, name="mushin-marker-lock", daemon=True)
    thread.start()
    try:
        thread.join(_LOCK_TIMEOUT_S)
    except BaseException:
        with guard:
            if not result:
                gave_up.set()
            elif result[0] is True:
                os.close(fd)
        raise
    with guard:
        if not result:
            gave_up.set()
            return None
    got = result[0]
    if isinstance(got, BaseException):
        raise got
    return got


def _lock_marker(marker: Path) -> int | None:
    """An open descriptor of ``marker``, made if missing, holding an
    exclusive lock on it; None when it cannot be made or locked."""
    if fcntl is None:
        return None
    try:
        fd = os.open(marker, os.O_RDWR | os.O_CREAT, 0o644)
    except OSError as exc:
        log.debug(f"mushin could not make the marker {marker} ({exc!r})")
        return None
    try:
        # `flock`, not `lockf`: its lock belongs to this open descriptor, so
        # another descriptor of the file in this same process (a `show`
        # called while the driver waits) finds it held too, where `flock` is
        # the system's own (`waiting_on` covers where it is emulated).
        locked = _flock_within(fd, fcntl.LOCK_EX)
    except BaseException as exc:  # Ctrl-C included: nothing is left behind
        # Unlocked, it would say nothing: no marker, as on Windows.
        _unlink_marker(marker)
        if not isinstance(exc, OSError):
            raise
        log.debug(f"mushin could not lock the marker {marker} ({exc!r})")
        return None
    if not locked:
        _unlink_marker(marker)
        log.debug(
            f"mushin could not lock the marker {marker} within "
            f"{_LOCK_TIMEOUT_S} s: its filesystem's lock server did not answer"
        )
        return None
    return fd


def _unlink_marker(marker: Path) -> None:
    try:
        marker.unlink(missing_ok=True)
    except OSError as exc:  # left in place, unlocked, it says nothing
        log.debug(f"mushin could not remove the marker {marker} ({exc!r})")


def _driver_waits(launch: Launch) -> bool:
    """Whether a driver holds the marker of ``launch`` locked: it is still
    in its wait on the launch's jobs (`waiting_on`). False with no marker
    (none was made, it is removed, or the launch is from before the
    marker), with an unlocked one (its driver was killed), and where the
    lock cannot be read. A marker this process holds is known here
    (`_HELD`), without asking its lock. True when the lock does not answer
    within `_LOCK_TIMEOUT_S` (a network filesystem's lock server that does
    not answer): the driver may still wait."""
    if fcntl is None:
        return False
    marker = waiting_path(launch.path)
    try:
        info = os.stat(marker)
    except OSError:
        return False
    if _HELD.get((info.st_dev, info.st_ino)) == os.getpid():
        return True
    try:
        fd = os.open(marker, os.O_RDONLY)
    except OSError:
        return False
    try:
        # A shared lock, released at once: taken only to see whether the
        # driver's exclusive one is held.
        locked = _flock_within(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except OSError:
        return False
    if locked:
        os.close(fd)
        return False
    return True


#: The file under `JOBS_DIR` that a driver (`run()`, `mushin.collect`) holds
#: locked for as long as it runs (`driving`).
DRIVER_LOCK = "driver.lock"

#: How often a driver tries for the lock (`_take_driver_lock`) when the file
#: it locked was removed meanwhile by the driver that held it.
_LOCK_ATTEMPTS = 5

#: Where on Windows, which locks a byte range and refuses a read of a locked
#: one, the driver lock is taken: past what the file holds (who holds it).
_WINDOWS_LOCK_AT = 1 << 20


@dataclass
class _Driving:
    """A driver lock this process holds: its descriptor, what holds it, and
    whether a launch file was recorded beside it (`record_launch`), whose
    dir then stays as it did before the lock (`_release_driver_lock`)."""

    fd: int
    who: str
    launched: bool = False


#: The driver locks this process holds (`driving`), by the identity of the
#: file, ``(st_dev, st_ino)``. A second driver in this process is refused
#: from here, without opening the file: where `flock` is emulated with
#: POSIX locks, closing any descriptor of the file would let go of the
#: first driver's lock.
_DRIVING: dict[tuple[int, int], _Driving] = {}
_DRIVING_GUARD = threading.Lock()


def _forget_driver_locks_in_child() -> None:
    """In a child forked while this process held driver locks (a task's
    worker under multiprocessing's fork start method, or `os.fork`): close
    the child's copies of their descriptors, and forget them.

    A `flock` lock belongs to the open file, which a forked child shares,
    and holds until the last descriptor of it is closed: a worker that
    outlived its killed driver kept the dir locked, and every later run
    refused, until the worker ended. Only closed here: unlocked, it would be
    let go for the parent too, and its file stays the parent's to remove.
    A child that runs a driver of the same dir is then refused by the
    parent's lock, as another process is. Where `flock` is emulated with
    POSIX locks, a child holds none of its parent's, and closing its copy
    changes nothing. A child of `fork` and `exec` (`subprocess`) has no
    copy: the descriptor is not inheritable."""
    global _DRIVING_GUARD
    # Another thread of the parent may have held the guard at the fork: in
    # the child, nothing would ever release that copy.
    _DRIVING_GUARD = threading.Lock()
    for driving in _DRIVING.values():
        try:
            os.close(driving.fd)
        except OSError:  # closed already
            pass
    _DRIVING.clear()


if hasattr(os, "register_at_fork"):  # not on Windows, which does not fork
    os.register_at_fork(after_in_child=_forget_driver_locks_in_child)


class _DriverLock(NamedTuple):
    fd: int
    identity: tuple[int, int]
    path: Path
    # The dirs taking it made (the lock's own, the working dir, ...),
    # deepest first: removed with it while empty.
    made: tuple[Path, ...]


def driving(working_dir, who: str) -> _Driver:
    """Hold the driver lock of ``working_dir`` (`DRIVER_LOCK`) while the
    body runs, a driver that writes the cells of the sweep there: ``who``
    (`run()`, or `mushin.collect`). Raise a ValueError when another driver
    holds it.

    Two drivers on one sweep each write the cells they find unfinished, so
    two jobs, or a job and a driver recording a dead job's cell, write one
    cell. A driver's launch files (`refuse_live_launches`) say so only while
    it waits on a launch's jobs that still run: not before its first launch
    is recorded, between two launches (a sweeper that launches in batches),
    nor while it records the cells of jobs that have all exited, which a
    driver does for a dead job only once submitit stops waiting for its
    result. The lock holds for the whole run. The system releases it when
    the driver's process ends, however it ends (SIGKILL included), so a
    killed driver never holds it: its launch files, if any, then tell
    whether its jobs still run.

    The lock's file, and the dirs taking it made, are removed as it is
    released (the dirs while empty): a sweep dir holds no more than it did
    before the lock, and a run refused before its launch leaves none.

    In a sweep dir that users share, each user's driver locks the file
    another's made, opened to read where it cannot write it (`_open_lock`).

    Where the lock cannot be taken, the driver runs without it, as before
    the lock, guarded by the launch files alone: it warns that it does on a
    filesystem that refuses the lock, or whose lock server does not answer
    within `_LOCK_TIMEOUT_S`, and where the lock's file is there but
    cannot be opened, even to read. Not where the lock's file cannot be
    made (a dir that cannot be written): the run then fails as it writes
    the dir, with the error that says why."""
    return _Driver(Path(working_dir) / JOBS_DIR / DRIVER_LOCK, who)


class _Driver:
    """`driving`'s context manager. A class, not a generator under
    `contextlib.contextmanager`, so that no frame outside mushin lies
    between its warning (`_warn_unlocked`) and the line of the driver
    that took the lock."""

    def __init__(self, lock: Path, who: str) -> None:
        self._lock, self._who = lock, who
        self._held: _DriverLock | None = None

    def __enter__(self) -> None:
        self._held = _take_driver_lock(self._lock, self._who)

    def __exit__(self, *exc_info) -> None:
        held, self._held = self._held, None
        if held is not None:
            _release_driver_lock(held)


def _take_driver_lock(lock: Path, who: str) -> _DriverLock | None:
    """The driver lock ``lock``, taken for ``who``; None where it cannot be
    taken (`driving`), with a warning where the filesystem would not lock
    it. Raises a ValueError when another driver holds it."""
    if fcntl is None and msvcrt is None:
        return None
    # The dirs an attempt made, deepest first. One that finds them all
    # there (an earlier attempt made them) has made them still: the longer
    # chain holds the shorter.
    made: tuple[Path, ...] = ()
    with _DRIVING_GUARD:
        for _ in range(_LOCK_ATTEMPTS):
            try:
                info = os.stat(lock)
            except OSError:
                pass  # made below
            else:
                mine = _DRIVING.get((info.st_dev, info.st_ino))
                if mine is not None:
                    _refuse_driven(lock, f"{mine.who}, in this process")
            missing = _missing_dirs(lock.parent)
            made = missing if len(missing) > len(made) else made
            try:
                lock.parent.mkdir(parents=True, exist_ok=True)
                fd, created, writable = _open_lock(lock)
            except FileNotFoundError:
                continue  # a driver letting go of it removed its dir meanwhile
            except _LockUnopenable as exc:
                _remove_dirs(made)
                _warn_unlocked(lock, f"its file cannot be opened: {exc.__cause__!r}")
                return None
            except OSError as exc:
                log.debug(f"mushin could not make the driver lock {lock} ({exc!r})")
                _remove_dirs(made)
                return None
            try:
                got = _lock_driver_fd(fd)
            except BaseException as exc:  # Ctrl-C included: nothing is left held
                _forget_lock_file(lock, created)
                _remove_dirs(made)
                if not isinstance(exc, OSError):
                    raise
                # A filesystem without locks (ENOLCK where an NFS mount has
                # no lock daemon, EOPNOTSUPP), or a refusal of another kind:
                # EBADF where an NFS client emulates `flock` with POSIX
                # locks, which lock no file opened only to read.
                why = f"the filesystem refused: {exc!r}"
                if not writable:
                    why += ", on the file opened only to read (another user's)"
                _warn_unlocked(lock, why)
                return None
            if got is None:
                _forget_lock_file(lock, created)
                _remove_dirs(made)
                _warn_unlocked(
                    lock,
                    f"its filesystem's lock server did not answer within "
                    f"{_LOCK_TIMEOUT_S} s",
                )
                return None
            if got is False:
                _refuse_driven(lock, _holder(lock))
            opened = os.fstat(fd)
            identity = (opened.st_dev, opened.st_ino)
            try:
                now = os.stat(lock)
            except OSError:
                now = None
            if now is None or (now.st_dev, now.st_ino) != identity:
                # The driver that held it removed it as it let go: the file
                # this one opened before then is no longer the dir's lock.
                _unlock_and_close(fd)
                continue
            if not writable:
                # Another user's file, opened only to read (`_open_lock`),
                # and now held: no driver holds it. Its driver ended without
                # removing it (killed), or made it and has yet to lock it,
                # and then finds it is no longer the dir's lock, as after a
                # release. It names the driver that held it last, and this
                # one cannot write its own name there: removed, as a holder
                # letting go removes it, and taken again on a file this
                # driver makes. Where the dir refuses that (its sticky bit;
                # Windows, which removes no open file), held as it is: it
                # excludes all the same, and a driver it refuses reads the
                # name of the driver that held it last.
                try:
                    lock.unlink()
                except OSError as exc:
                    log.debug(f"mushin could not replace the driver lock ({exc!r})")
                else:
                    _unlock_and_close(fd)
                    continue
            held = _DriverLock(fd, identity, lock, made)
            _DRIVING[identity] = _Driving(fd, who)
            break
        else:
            _remove_dirs(made)
            _warn_unlocked(
                lock,
                f"its file was replaced each of the {_LOCK_ATTEMPTS} times "
                "this driver locked it",
            )
            return None
    _write_holder(fd, who)
    return held


class _LockFile(NamedTuple):
    fd: int
    #: The call made the file.
    created: bool
    #: Open to write, so that its holder can say who it is (`_write_holder`).
    writable: bool


class _LockUnopenable(Exception):
    """The driver lock's file is there, and cannot be opened even to read:
    the OSError that says why is its ``__cause__``."""


def _open_lock(lock: Path) -> _LockFile:
    """A descriptor of the driver lock's file ``lock``, made if missing.

    It is made with the mode the umask leaves of ``0o666``, as the cells
    and launch files a driver writes beside it are: in a sweep dir that
    users share through a group (a umask of ``002``), a driver opens the
    file another user's driver made, to lock it and say who holds it. A
    file this driver cannot write (another user's, made under a umask of
    ``022``) is opened to read, and locked all the same: a lock on it
    excludes as one on a file opened to write does (`_take_driver_lock`).
    Its lock was lost before: with the file made ``0o644``, a driver of
    another user failed to open it, and ran without the lock, silently,
    while the first driver held it.

    Raises FileNotFoundError when a driver letting go of it removed it
    meanwhile, and `_LockUnopenable` when it is there but cannot be opened
    at all: whether another driver holds it then cannot be told."""
    try:
        return _LockFile(
            os.open(lock, os.O_RDWR | os.O_CREAT | os.O_EXCL, 0o666), True, True
        )
    except FileExistsError:
        pass
    try:
        return _LockFile(os.open(lock, os.O_RDWR), False, True)
    except FileNotFoundError:
        raise
    except OSError:
        pass  # another user's file, or one on a filesystem mounted read-only
    try:
        return _LockFile(os.open(lock, os.O_RDONLY), False, False)
    except FileNotFoundError:
        raise
    except OSError as exc:
        raise _LockUnopenable from exc


def _forget_lock_file(lock: Path, created: bool) -> None:
    """Remove the driver lock's file ``lock`` that a driver made and could
    not lock (its descriptor closed): it holds nothing. One it found there
    is another driver's, which may hold it."""
    if created:
        try:
            lock.unlink()
        except OSError as exc:  # left in place, unlocked, it says nothing
            log.debug(f"mushin could not remove the driver lock {lock} ({exc!r})")


def _warn_unlocked(lock: Path, why: str) -> None:
    """Warn that a driver runs without the driver lock ``lock``: at the
    caller's line (`run()`, `mushin.collect` and the workflow's ``collect``
    reach it at different depths), and only logged where warnings are
    errors, since the driver runs on regardless."""
    from ._console import warn_best_effort

    warn_best_effort(
        f"mushin could not lock {str(lock)!r} ({why}), so it cannot tell "
        f"whether another driver is running in {str(lock.parent.parent)!r}, "
        "and runs anyway. If one is, both write the same cells.",
        stacklevel=None,
    )


def _missing_dirs(path: Path) -> tuple[Path, ...]:
    """``path`` and its parents that do not exist, deepest first."""
    missing = []
    while not path.exists() and path.parent != path:
        missing.append(path)
        path = path.parent
    return tuple(missing)


def _remove_dirs(dirs: Iterable[Path]) -> None:
    """Remove ``dirs``, deepest first, while each is empty."""
    for d in dirs:
        try:
            d.rmdir()
        except OSError:  # not empty (a cell, a launch file), or gone
            return


def _lock_driver_fd(fd: int) -> bool | None:
    """Take an exclusive lock on ``fd`` without waiting for it: True once
    held, False when another holds it, None when the lock server did not
    answer. Unless held, ``fd`` is closed (`_flock_within`)."""
    if fcntl is not None:
        return _flock_within(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        os.lseek(fd, _WINDOWS_LOCK_AT, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        os.close(fd)
        # Held by another process: Windows says it is locked, or that it
        # violates a lock.
        if exc.errno in (13, 36):  # EACCES, EDEADLOCK
            return False
        raise
    return True


def _unlock_and_close(fd: int) -> None:
    """Let go of the driver lock ``fd`` holds, and close it."""
    if fcntl is None:
        try:
            os.lseek(fd, _WINDOWS_LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        except OSError as exc:  # closing the file releases it all the same
            log.debug(f"mushin could not unlock a driver lock ({exc!r})")
    os.close(fd)


def _release_driver_lock(held: _DriverLock) -> None:
    """Let go of a driver lock this process holds, and remove its file and
    the dirs taking it made, while empty.

    The file goes while still locked, where the system allows that (not on
    Windows while another process has it open): a driver that opens the
    path later makes a new file, and one that opened this one, and then
    locks it, finds it is no longer the dir's lock (`_take_driver_lock`)."""
    with _DRIVING_GUARD:
        driving = _DRIVING.pop(held.identity, None)
        if driving is None:
            # A child forked while its parent held the lock, leaving the
            # parent's `with` (`_forget_driver_locks_in_child`): its copy of
            # the descriptor is closed, the number perhaps another file's
            # since, and the lock and its file are the parent's.
            return
        try:
            os.ftruncate(held.fd, 0)  # where it stays (Windows), no stale holder
        except OSError:
            pass
        if fcntl is not None:
            try:
                held.path.unlink()
            except OSError as exc:  # left in place, unlocked, it says nothing
                log.debug(f"mushin could not remove the driver lock ({exc!r})")
            _unlock_and_close(held.fd)
        else:
            _unlock_and_close(held.fd)
            try:
                held.path.unlink()
            except OSError:  # another process has it open: it stays
                pass
        if not driving.launched:
            # Once a launch was recorded there, its dir stays, empty, as a
            # submitit launcher always left it.
            _remove_dirs(held.made)


def _note_launch(jobs_dir: Path) -> None:
    """Note, on the driver lock this process holds in ``jobs_dir``, if any,
    that a launch file was recorded there (`_Driving.launched`)."""
    try:
        info = os.stat(jobs_dir / DRIVER_LOCK)
    except OSError:
        return
    with _DRIVING_GUARD:
        driving = _DRIVING.get((info.st_dev, info.st_ino))
        if driving is not None:
            driving.launched = True


def _write_holder(fd: int, who: str) -> None:
    """Say in the driver lock who holds it, for the message of a driver it
    refuses: ``who``, this process's id and its host."""
    import socket  # here, not at the top: the module stays cheap to import

    line = f"{who}, process {os.getpid()} on host {socket.gethostname()}\n"
    try:
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, line.encode("utf-8", "backslashreplace"))
    except OSError as exc:  # the refusal then names no holder
        log.debug(f"mushin could not say who holds a driver lock ({exc!r})")


def _holder(lock: Path) -> str:
    """Who holds the driver lock ``lock``, as its holder wrote it."""
    try:
        text = lock.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        text = ""
    return text.splitlines()[0] if text else "a driver that did not say which"


def _refuse_driven(lock: Path, holder: str) -> None:
    where = str(lock.parent.parent)
    raise ValueError(
        f"mushin: another driver is running in working_dir {where!r} "
        f"({holder}), and two drivers on one sweep would write the same cells. "
        "Wait for it to return, or stop it, then run again: `resume=True` "
        "reuses the cells it completed. It holds a lock the system releases "
        "when its process ends."
    )


def read_launches(root) -> tuple[list[Launch], list[Path]]:
    """The launch files under sweep root ``root``: those that are valid, and
    the paths of those that are not (unreadable, or of another shape). A
    file removed between the listing and its read is neither: its launch is
    over."""
    from ._sweep_io import restore_combo_value

    folder = Path(root) / JOBS_DIR
    try:
        paths = sorted(p for p in folder.iterdir() if _NAME.fullmatch(p.name))
    except OSError:  # no launch was ever recorded here
        return [], []
    launches, bad = [], []
    for path in paths:
        try:
            mtime_ns = path.stat().st_mtime_ns
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            continue
        except (OSError, ValueError, RecursionError):
            bad.append(path)
            continue
        launch = _launch(path, data, mtime_ns, restore_combo_value)
        if launch is None:
            bad.append(path)
        else:
            launches.append(launch)
    return launches, bad


def _launch(path: Path, data: Any, mtime_ns: int, restore) -> Launch | None:
    """``data`` as a Launch, or None when it is not one as written."""
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        return None
    run_id, cells = data.get("run_id"), data.get("cells")
    folder, clusters = data.get("folder"), data.get("clusters")
    host, depth = data.get("host"), data.get("depth")
    tasks = data.get("tasks", 1)
    # A file from before collect has none of the three.
    detached = data.get("detached", False)
    submitit_folder = data.get("submitit_folder")
    settled = data.get("settled", [])
    # Nor its sweep dir, which came later (review of #414).
    sweep_dir = data.get("sweep_dir")
    if not (
        type(tasks) is int
        and tasks >= 1
        and run_id == _NAME.fullmatch(path.name)["run_id"]
        # Only as written (a str): a hand-edited value may not even hash,
        # and a membership test would raise instead of refusing the file.
        and isinstance(data.get("executor"), str)
        and data["executor"] in _EXECUTORS
        and isinstance(folder, str)
        and _absolute(folder)
        and (clusters is None or (isinstance(clusters, str) and clusters))
        and isinstance(host, str)
        and host
        and type(depth) is int
        and depth >= 1
        and type(detached) is bool
        and (
            submitit_folder is None
            or (isinstance(submitit_folder, str) and _absolute(submitit_folder))
        )
        and (sweep_dir is None or (isinstance(sweep_dir, str) and _absolute(sweep_dir)))
        and isinstance(settled, list)
        and isinstance(cells, list)
        # Only a detached launch names no job: one whose cells all settled.
        and (cells or (detached and settled))
    ):
        return None
    read, nums = [], set()
    # Each job's controller's start: the cells of a job of several
    # (`cells_per_job`) name one process, so one start.
    starts: dict[str, str | None] = {}
    for cell in cells:
        if not isinstance(cell, dict):
            return None
        num, job_id, combo = cell.get("num"), cell.get("job_id"), cell.get("combo")
        overrides = _overrides(cell.get("overrides"))
        start = cell.get("start")
        if not (
            type(num) is int  # not a bool
            and num >= 0
            and num not in nums
            and isinstance(job_id, str)
            and _JOB_ID.fullmatch(job_id)
            and isinstance(combo, dict)
            and overrides is not False
            and (start is None or (isinstance(start, str) and "/" in start))
            and starts.setdefault(job_id, start) == start
        ):
            return None
        nums.add(num)
        try:
            combo = {k: restore(v) for k, v in combo.items()}
        except RecursionError:  # nested too deep to restore: as stored
            pass
        read.append(LaunchCell(num, job_id, combo, overrides, start))
    kept = []
    for cell in settled:
        if not isinstance(cell, dict):
            return None
        num, overrides = cell.get("num"), _overrides(cell.get("overrides"))
        if not (
            type(num) is int
            and num >= 0
            and num not in nums
            and isinstance(overrides, tuple)
            and isinstance(cell.get("value"), str)
            and cell["value"] in SETTLED_VALUES
        ):
            return None
        nums.add(num)
        kept.append(SettledCell(num, overrides, cell["value"]))
    return Launch(
        path=path,
        run_id=run_id,
        executor=data["executor"],
        folder=folder,
        clusters=clusters,
        host=host,
        depth=depth,
        mtime_ns=mtime_ns,
        cells=tuple(read),
        tasks=tasks,
        detached=detached,
        submitit_folder=submitit_folder,
        settled=tuple(kept),
        sweep_dir=sweep_dir,
    )


def _overrides(value: Any) -> tuple[str, ...] | None | bool:
    """A cell's stored overrides as a tuple; None when it stores none (a
    launch from before the field); False when they are not a list of
    strings."""
    if value is None:
        return None
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        return tuple(value)
    return False


def _absolute(folder: str) -> bool:
    # A POSIX path or a Windows one, whichever system reads it: a cluster's
    # sweep dir may be read from a desktop over a network share.
    return PurePosixPath(folder).is_absolute() or PureWindowsPath(folder).is_absolute()


def ended_locally(launch: Launch) -> bool:
    """Whether ``launch`` is a local one, submitted from this host, none of
    whose jobs still runs, and on which no driver still waits. A local
    job's id is its controller's process id on the driver's host, so there,
    and only there, a launch whose processes have all exited is over,
    though no driver removed its file (the driver was killed or
    interrupted). A process that has exited but that its parent has not
    reaped (a zombie) has ended. A pid the system has since given another
    process is no job where the launch recorded its controller's start
    (`starts_of`), which no other process has; in a file without one (an
    older mushin's) it still counts as running, and the launch is then
    read as before. A driver still in its wait on the jobs (`waiting_on`)
    has yet to record the end of one that died before its cell began, so
    its launch has not ended."""
    return (
        launch.executor == "local"
        and _local_state(launch, launch.cells) == "ended"
        and not _driver_waits(launch)
    )


def _local_state(launch: Launch, cells, *, own_command: bool = False) -> str:
    """``"ended"`` when none of ``cells``' jobs of local ``launch`` still
    runs, ``"live"`` when one may, and ``"unknown"`` where that cannot be
    told: on another host than the one that submitted it, on Windows, for
    an id that is not a pid, and where the launch read its controllers'
    starts in another process table than this process reads (another pid
    namespace: a container may keep its host's name). A job whose
    controller's start the launch recorded is judged by it (`_any_alive`);
    of the others, with ``own_command``, a process counts as a job only if
    its command line is the launch's controller's."""
    import socket  # here, not at the top: the module stays cheap to import

    if launch.host != socket.gethostname():
        return "unknown"
    # On Windows `os.kill` terminates the process it is given: never probe
    # there (submitit's local executor does not run there either).
    if sys.platform == "win32":
        return "unknown"
    # A local job's id is a bare pid; anything else cannot be probed.
    if not all(cell.job_id.isdigit() for cell in cells):
        return "unknown"
    pids = [int(cell.job_id) for cell in cells]
    starts = {int(c.job_id): c.start for c in cells if c.start is not None}
    # Numbered in another pid namespace, a pid names another process here,
    # or none: neither tells whether the job runs.
    here = _table_context()
    if any(start.rpartition("/")[0] != here for start in starts.values()):
        return "unknown"
    folder = launch.folder if own_command else None
    return "live" if _any_alive(pids, folder, starts) else "ended"


#: What a submitit_local job's controller runs, as submitit's
#: `start_controller` starts it: `python -m submitit.local._local <folder>`,
#: the executor's folder (``<working_dir>/.submitit/%j`` by default), which
#: lies under the launch's ``folder``. mushin's launcher runs its own
#: controller script in its place (`python <...>/mushin_submitit/_controller.py
#: <folder>`) where the installed submitit is the one it copies, and
#: submitit's elsewhere; a launch an older mushin made runs submitit's.
_LOCAL_CONTROLLERS = ("submitit.local._local", "mushin_submitit/_controller.py")
#: How long reading the process table with ``ps`` may take.
_PS_TIMEOUT_S = 10
#: Where Linux shows the process table (a seam for the tests).
_PROC = "/proc"
#: The flag ``/proc/<pid>/stat`` sets on a kernel thread (``PF_KTHREAD`` in
#: the kernel's ``include/linux/sched.h``), whose command line is empty.
_PF_KTHREAD = 0x00200000
#: How ``ps`` writes a process's start in the C locale (strftime's ``%c``,
#: its runs of spaces made one): `Wed Dec 9 21:01:02 2026`.
_LSTART = re.compile(r"[A-Z][a-z]{2} [A-Z][a-z]{2} \d{1,2} \d{2}:\d{2}:\d{2} \d{4}")


class _Process(NamedTuple):
    """A process as the system's table shows it: its ``state`` code (``Z``
    for a zombie), its ``command`` line, its arguments joined by spaces
    (None where it cannot be read yet), and its ``start`` (`starts_of`;
    None where the table shows none)."""

    state: str
    command: str | None
    start: str | None


def starts_of(pids: Iterable[int]) -> dict[int, str]:
    """When each of ``pids`` that names a process started, as a string no
    other process given the pid can have: the table it was read in
    (`_table_context`), then, after a ``/``, the boot and the clock tick
    of its start from Linux's ``/proc``, or its start to the second from
    ``ps`` (macOS gives out pids in turn, so one comes round again only
    after its whole range has). `fork` sets a process's start, `exec` keeps
    it, and no process can change its own, so a controller has its start
    from its fork, before its command line can be read, until it is
    reaped. The launcher records the starts at submission, before its
    driver can reap a controller, so each is that controller's."""
    pids = list(dict.fromkeys(pids))
    found = _processes(pids) if pids else {}
    return {pid: p.start for pid, p in (found or {}).items() if p.start is not None}


def _table_context() -> str:
    """Which process table this process reads (`_processes`): Linux's
    ``/proc``, named with this process's pid namespace, in which the pids
    it shows are numbered, or ``ps``."""
    if not (sys.platform.startswith("linux") and os.path.isdir(f"{_PROC}/self")):
        return "ps"
    try:
        namespace = os.readlink(f"{_PROC}/self/ns/pid")
    except OSError:
        namespace = "?"
    return f"proc:{namespace}"


def _any_alive(
    pids: list[int], folder: str | None, starts: dict[int, str] | None = None
) -> bool:
    """Whether any of ``pids`` names a process that still runs: one that
    exists and is not a zombie. A job's controller is a child of the driver
    that submitted it, so once it exits it stays a zombie until that driver
    reaps it, which a driver interrupted mid-wait in a live process (Ctrl-C
    in a notebook) may never do. It is not reaped here either: that would
    take the exit status from the driver's own handle on it.

    The system may have given an ended job's pid to any process. A pid
    with a start in ``starts`` (its controller's, `starts_of`) names the
    controller while its process has that start, whatever its command line
    reads: one still starting shows none yet, or its parent's. Another pid
    names a job, with ``folder``, only if its command line runs submitit's
    local controller on a path under ``folder``, or cannot be read yet;
    a controller read before it shows its own (a launch an older mushin
    made, read as it starts) is missed. A pid whose process, or whose
    start, cannot be read counts as running: it is not known to have
    ended."""
    starts = starts or {}
    existing = []
    for pid in pids:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            continue
        except PermissionError:
            pass  # another user's process: it exists
        # An id no process can have, which only a hand-edited file holds.
        except (OSError, OverflowError):
            return True
        existing.append(pid)
    if not existing:
        return False
    found = _processes(existing)
    if found is None:
        return True
    for pid in existing:
        if pid not in found:
            continue  # it exited after `os.kill` found it
        state, command, start = found[pid]
        if state.startswith("Z"):
            continue
        recorded = starts.get(pid)
        if recorded is not None:
            if start is None or start == recorded:
                return True
        elif folder is None or command is None or _runs_controller(command, folder):
            return True
    return False


def _processes(pids: list[int]) -> dict[int, _Process] | None:
    """Each of ``pids`` that names a process, as the system's table shows it
    (`_Process`); None when the table cannot be read. From ``/proc`` on
    Linux; elsewhere (macOS) from ``ps``, run here rather than through
    `_run`, which is the scheduler's (the tests fail it closed)."""
    context = _table_context()
    if context != "ps":
        try:
            boot = (
                Path(f"{_PROC}/sys/kernel/random/boot_id")
                .read_text(encoding="utf-8", errors="replace")
                .strip()
            )
        except OSError:
            boot = ""
        found: dict[int, _Process] = {}
        for pid in pids:
            try:
                stat = Path(f"{_PROC}/{pid}/stat").read_text(
                    encoding="utf-8", errors="replace"
                )
                argv = Path(f"{_PROC}/{pid}/cmdline").read_bytes()
            except (FileNotFoundError, ProcessLookupError):
                continue  # it has exited
            except OSError:
                return None
            # `<pid> (<name>) <state> <ppid> <pgrp> <session> <tty> <tpgid>
            # <flags> ...` (proc(5)): the name may hold spaces and
            # parentheses, so the fields are counted from the last `)`. The
            # 22nd is the start, in clock ticks since boot.
            fields = stat.rpartition(")")[2].split()
            if len(fields) < 20 or not (fields[6].isdigit() and fields[19].isdigit()):
                return None
            state, start = fields[0], f"{context}/{boot or '?'}:{fields[19]}"
            if argv or state.startswith("Z") or int(fields[6]) & _PF_KTHREAD:
                # Arguments end in NUL; a zombie's command line is empty, and
                # so is a kernel thread's, which is no job.
                command = argv.replace(b"\0", b" ").decode("utf-8", "replace")
                found[pid] = _Process(state, command.strip(), start)
            else:
                # No command line on a live process of a program: it is
                # between programs, its new one's arguments not laid out yet
                # (main's CI, 53ca980).
                found[pid] = _Process(state, None, start)
        return found
    try:
        out = subprocess.run(
            # A flag per column: POSIX leaves a comma after `=` open to
            # reading as part of the header.
            ["ps", "-ww", "-o", "pid=", "-o", "stat=", "-o", "lstart="]
            + ["-o", "command=", "-p", ",".join(map(str, pids))],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_PS_TIMEOUT_S,
            check=False,
            # A start written alike wherever it is read: in UTC, with C's
            # names for days and months.
            env={**os.environ, "TZ": "UTC0", "LC_ALL": "C"},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    # ps exits 1, printing nothing, when none of the pids names a process.
    if out.returncode not in (0, 1) or out.stderr.strip():
        return None
    found = {}
    for line in out.stdout.splitlines():
        fields = line.split(None, 2)
        if len(fields) < 2 or not fields[0].isdigit():
            return None
        state, rest = fields[1], fields[2] if len(fields) > 2 else ""
        # The start is five words, the command whatever follows.
        words = rest.split(None, 5)
        if _LSTART.fullmatch(" ".join(words[:5])):
            start, command = f"ps/{' '.join(words[:5])}", "".join(words[5:])
        elif words[:1] == ["-"]:
            # No start shown, as macOS's ps shows a zombie's; its command
            # reads `<defunct>`.
            start, command = None, rest.split(None, 1)[1] if len(words) > 1 else ""
        else:
            return None
        found[int(fields[0])] = _Process(state, command, start)
    return found


def _runs_controller(command: str, folder: str) -> bool:
    """Whether ``command`` runs a submitit_local job's controller on a path
    under ``folder``. Read as text: ``ps`` joins the arguments with spaces, and
    with submitit's ``setup`` the process is a shell given the controller's
    command as one argument, its folder quoted. On a path boundary, so
    ``/s/.submitit2`` is not under ``/s/.submitit``."""
    if not any(module in command for module in _LOCAL_CONTROLLERS):
        return False
    under = re.escape(folder.rstrip("/"))
    return re.search(rf"{under}(?:/|['\"\s]|$)", command) is not None


def cancel(working_dir, *, dry_run: bool = False) -> list[str]:
    """Cancel a sweep's SLURM jobs that are still queued or running.

    Each submission of ``run(launcher="submitit_slurm")`` names the jobs it
    sent in a file under ``<working_dir>/mushin_jobs/``, which its driver
    removes once it has waited on them, so the files that remain name jobs
    that may not have ended: a running sweep's, or those of a driver killed
    mid-sweep (Ctrl-C, a lost login session). ``cancel`` asks SLURM about
    each of their job arrays and runs ``scancel`` once, for those still
    queued or running. Call it where ``scontrol`` and ``scancel`` reach the
    cluster, such as a login node, with the driver running or not.

    Parameters
    ----------
    working_dir : str or os.PathLike
        The sweep's ``working_dir``.
    dry_run : bool
        Return the ids it would cancel, and cancel and remove nothing.

    Returns
    -------
    list of str
        The ids cancelled, one per job array (or per job, for a submission
        of one cell); with ``dry_run``, the ids it would cancel.

    Raises
    ------
    FileNotFoundError
        ``working_dir`` is not a directory.
    RuntimeError
        ``scontrol`` or ``scancel`` is not found, SLURM's answer about a job
        cannot be read (it took too long, failed, or is not in the expected
        form), or ``scancel`` fails. In the first two cases nothing is
        cancelled, and the message names the ``scancel`` command to run by
        hand.

    Notes
    -----
    A job is cancelled only while SLURM lists it as not ended and its
    script or log paths lie under the sweep's submitit folder. A job id
    SLURM has since given another job is left alone, with a warning. A job
    SLURM no longer lists (it forgets one some minutes after it ends) is
    over.

    Once a submission's jobs are cancelled or over, its file is removed,
    so `mushin.show` no longer lists its cells as ``queued``: a cell whose
    job never started shows its dir's earlier record, or no row. A driver
    still running records the cancelled cells as failed, and a later
    ``resume=True`` runs them again.

    Two kinds of submission are not checked. A ``launcher="submitit_local"``
    job's id is a process id on the machine that submitted it, not SLURM's:
    it is skipped with a warning, and its file is removed only on that
    machine, once none of its processes runs and no driver still waits on
    them. A submission sent to other
    clusters (``--clusters``) is out of plain ``scontrol``'s sight: the
    warning names the ``scancel --clusters=...`` command to run, and its
    file is removed.

    Nor are the jobs of a submission being sent, whose file does not yet
    name them, or of a driver stopped while it sent them (killed, or
    interrupted while ``sbatch`` ran), which never named them: a
    ``.sending`` file under ``mushin_jobs/`` stands for them, and
    ``cancel`` warns with the commands that find them.
    """
    from ._console import echo

    root = Path(working_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"mushin.cancel: {str(root)!r} is not a directory")
    launches, bad = read_launches(root)
    if bad:
        warnings.warn(
            f"mushin.cancel could not read the launch files {[p.name for p in bad]} "
            f"in {str(root / JOBS_DIR)!r}; the jobs they name, if any, are not "
            "cancelled.",
            UserWarning,
            stacklevel=2,
        )
    records, unread = read_sendings(root)
    if records or unread:
        listed = "".join(f"\n  - {line}" for line in sending_lines(records, unread))
        warnings.warn(
            "mushin.cancel cannot cancel the jobs of a run that is sending them, "
            "or stopped while it sent them, before it recorded which: nothing "
            f"names them.{listed}\nOnce the run has recorded them (its driver "
            "still runs), cancel again; or cancel them by hand and delete the "
            "file listed.",
            UserWarning,
            stacklevel=2,
        )
    # Launch files to remove once every job is known to be over or
    # cancelled, and the SLURM launches to ask about, with their arrays.
    over: list[Path] = []
    asked: list[tuple[Launch, list[str]]] = []
    for launch in launches:
        if not launch.cells:
            # A detached launch whose cells all settled in the driver: no
            # job to cancel, and its file is collect's to read.
            continue
        # A task of an array is `<array>_<index>`; scancel takes the array.
        arrays = list(dict.fromkeys(c.job_id.split("_")[0] for c in launch.cells))
        if launch.executor == "local":
            # A process id, not SLURM's: never passed to scancel. On its
            # host, a launch none of whose processes lives is over.
            if ended_locally(launch):
                over.append(launch.path)
            else:
                warnings.warn(
                    f"mushin.cancel leaves the jobs of {launch.path.name} alone: "
                    "a submitit_local job's ids are process ids on the host that "
                    f"submitted it ({launch.host!r}), not SLURM jobs.",
                    UserWarning,
                    stacklevel=2,
                )
            continue
        if launch.clusters is not None:
            # Plain `scontrol` sees only the default cluster's jobs, so these
            # cannot be checked; the file goes with the others (nothing here
            # would ever retire it), and the user is told how to cancel them.
            # Warned now, so a call that raises later still names the command.
            warnings.warn(
                f"mushin.cancel cannot check the jobs of {launch.path.name}, sent to "
                f"SLURM clusters {launch.clusters!r}. If they are still queued or "
                f"running, cancel them with `scancel --clusters={launch.clusters} "
                f"{' '.join(arrays)}`.",
                UserWarning,
                stacklevel=2,
            )
            over.append(launch.path)
            continue
        asked.append((launch, arrays))

    ids = list(dict.fromkeys(a for _, arrays in asked for a in arrays))
    if not ids:
        if not dry_run:
            _forget_all(over)
        echo(f"mushin.cancel: nothing to cancel in {root}")
        return []
    scontrol, scancel = _which("scontrol"), _which("scancel")
    if scontrol is None or scancel is None:
        missing = "scontrol" if scontrol is None else "scancel"
        raise RuntimeError(
            f"mushin.cancel needs SLURM's scontrol and scancel, and finds no "
            f"{missing} here; nothing was cancelled. Where SLURM is, check that "
            "each job is this sweep's (`scontrol show job <id>`) and cancel them "
            f"with `scancel {' '.join(ids)}`."
        )

    answers = {array: _ask(scontrol, array) for array in ids}
    to_cancel: set[str] = set()
    for launch, arrays in asked:
        verdicts = {}
        for array in arrays:
            kind, detail = answers[array]
            verdicts[array] = _judge(detail, launch.folder) if kind == "shown" else kind
        for array, verdict in verdicts.items():
            if verdict == "live":
                to_cancel.add(array)
            elif verdict == "not ours":
                warnings.warn(
                    f"mushin.cancel leaves job {array} alone: SLURM lists it, but "
                    f"its script and logs are not under {launch.folder!r}, so it is "
                    "not this sweep's (SLURM may have given its id to another job). "
                    f"Its launch file {launch.path.name} is kept.",
                    UserWarning,
                    stacklevel=2,
                )
        # A launch with a job that is not this sweep's keeps its file: the
        # check may have misread a job that is, and the file still names it.
        if all(v in ("gone", "live") for v in verdicts.values()):
            over.append(launch.path)
    unknown = {a: detail for a, (kind, detail) in answers.items() if kind == "unknown"}
    if unknown:
        # Never names a job that is gone or not this sweep's.
        by_hand = [a for a in ids if a in to_cancel or a in unknown]
        why = "; ".join(f"job {a}: {reason}" for a, reason in unknown.items())
        raise RuntimeError(
            f"mushin.cancel could not check every job, so it cancelled nothing "
            f"({why}). Try again, or check them (`scontrol show job <id>`) and "
            f"cancel them by hand: `scancel {' '.join(by_hand)}`."
        )

    cancelled = [a for a in ids if a in to_cancel]
    if dry_run:
        if cancelled:
            echo(f"mushin.cancel would cancel: {' '.join(cancelled)} (dry run)")
        else:
            echo("mushin.cancel: no job of this sweep is queued or running (dry run)")
        return cancelled
    if cancelled:
        _scancel(scancel, cancelled)
    _forget_all(over)
    if cancelled:
        echo(f"mushin.cancel cancelled: {' '.join(cancelled)}")
    else:
        echo("mushin.cancel: no job of this sweep is queued or running")
    return cancelled


# The states of a job that has ended (SLURM's JOB STATE CODES). Any other,
# a state this list does not know included, counts as not ended. The states
# of `_REQUEUED_FROM` are not here: SLURM may requeue such a job, and
# cancelling one that did end is harmless (scancel's "already completed" is
# tolerated). A waiting driver and `collect` ask the controller about one
# (`slurm_ended`).
_ENDED = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "COMPLETED",
        "DEADLINE",
        "FAILED",
        "LAUNCH_FAILED",
        "OUT_OF_MEMORY",
        "REVOKED",
        "TIMEOUT",
    }
)
# The states SLURM ends a job in, or requeues it from: PREEMPTED (preemption
# in REQUEUE mode), and NODE_FAIL (a node failure, for a job that may be
# requeued: submitted with ``--requeue``, which mushin's submitit launcher
# asks for with ``max_num_timeout``, or where ``JobRequeue=1``). Accounting
# reports either for a job SLURM requeues until the requeued run's record is
# written (#419).
_REQUEUED_FROM = frozenset({"NODE_FAIL", "PREEMPTED"})
# A job's line of `scontrol --oneliner show job`, and its state. Fields are
# `Key=value` tokens: a field name starts the line or follows whitespace, so
# `ArrayJobId=` is not `JobId=`.
_JOB_LINE = re.compile(r"(?:^|\s)JobId=\S")
_STATE = re.compile(r"(?:^|\s)JobState=(\S+)")


def slurm_state_ended(state: str) -> bool:
    """Whether accounting's (``sacct``'s) ``state`` is one SLURM ends a job
    in, by itself: a state in `_ENDED` (``CANCELLED by <uid>`` reads as
    CANCELLED). What `slurm_ended` takes for an end with no question asked;
    PREEMPTED and NODE_FAIL are not, since it asks the controller about
    those (`_REQUEUED_FROM`)."""
    words = state.split()
    return bool(words) and words[0].upper() in _ENDED


def slurm_ended(
    state: str,
    job_id: str,
    clusters: str | None = None,
    answers: dict | None = None,
) -> bool:
    """Whether SLURM job ``job_id``, which accounting (``sacct``) reports in
    ``state``, has ended for good: what mushin's submitit launcher waits
    for before it records a cell whose job gave no result, and `collect`
    before it collects a run.

    A state in `_ENDED` has (`slurm_state_ended`). So has PREEMPTED or
    NODE_FAIL (`_REQUEUED_FROM`), once the controller says so too, or no
    longer lists the job: accounting reports PREEMPTED for a job ended by
    preemption, NODE_FAIL for one a node failure ended, and either, until
    the requeued run's record is written, for one SLURM requeues, which the
    controller shows as COMPLETING, REQUEUED or PENDING instead.
    ``scontrol`` is asked, as `cancel` asks it (`_ask`): of the default
    cluster, or of each of ``clusters`` (a comma list, as sbatch takes it,
    where ``all`` names each cluster `_all_clusters` reads) in turn, since
    scontrol asks one cluster at a time. Every cluster asked must answer:
    the job has ended where each that shows it shows it ended (a state in
    `_ENDED` or `_REQUEUED_FROM`) and each other no longer lists it. Anything
    else (scontrol not found here, no answer from any one cluster, an
    answer it cannot read, clusters that cannot be named) is not an end.

    A job accounting does not list (``UNKNOWN``, or no state) is asked
    about the same way, by `_unlisted_ended`, which keeps the controller's
    answers in ``answers`` (a dict its caller holds) for a few seconds.
    Every other state has not ended: one SLURM resumes or runs the job
    again from (SUSPENDED, REQUEUED, REQUEUE_HOLD, RESIZING, ...), and one
    this does not know, though submitit's own ``done()`` takes most of
    them for an end."""
    if slurm_state_ended(state):
        return True
    words = state.split()
    if not words or words[0].upper() == "UNKNOWN":
        return _unlisted_ended(job_id, clusters, answers)
    if words[0].upper() not in _REQUEUED_FROM:
        return False
    scontrol = _which("scontrol")
    if scontrol is None:
        return False
    names = [None] if clusters is None else _cluster_names(clusters)
    if names is None:
        return False
    answers = [_ask(scontrol, job_id, cluster=name) for name in names]
    # Each cluster's answer is needed: the job may run on the one that gave
    # none (requeued there), whatever another shows of a job of its id.
    if not answers or any(kind not in ("shown", "gone") for kind, _ in answers):
        return False
    ended = _ENDED | _REQUEUED_FROM
    return all(
        _STATE.search(line)[1] in ended
        for kind, lines in answers
        if kind == "shown"
        for line in lines
    )


#: How long `_unlisted_ended` keeps the controller's answer about an array:
#: a waiting driver asks after every job it waits on each half second, and
#: on a cluster without accounting no job is listed.
_UNLISTED_ANSWER_TTL_S = 10.0

# The `ArrayTaskId=` of a line of `scontrol --oneliner show job`: one task,
# or the pending tasks of an array as ranges (`1-2,4-5%1`, the `%` giving
# the array's limit of tasks run at once).
_TASKS = re.compile(r"(?:^|\s)ArrayTaskId=(\S+)")
_SHOWN_JOB_ID = re.compile(r"(?:^|\s)JobId=(\S+)")
_ARRAY_ID = re.compile(r"(?:^|\s)ArrayJobId=(\S+)")


def _unlisted_ended(
    job_id: str, clusters: str | None, answers: dict | None = None
) -> bool:
    """Whether SLURM job ``job_id``, which accounting does not list, has
    ended, as the controller tells: it has where each cluster asked
    (``clusters``, as `slurm_ended` names them) lists it in a state of
    `_ENDED` or `_REQUEUED_FROM`, or no longer lists it.

    Accounting never lists a task of a job array cancelled while it was
    pending: SLURM takes it out of the array's pending tasks, and no record
    of it is written anywhere (SLURM 23.11), so a driver waiting on it, and
    `collect`, waited for good. Nor does accounting list any job where it is
    off, or before it has caught up with a job just submitted, which the
    controller lists as pending. The controller is asked about the whole
    array (``scontrol show job <array>``), which names a task it no longer
    holds nowhere (``show job <array>_<task>`` answers that it is not
    found). Its answer is read once (`_read_shown`) and kept in ``answers``
    for `_UNLISTED_ANSWER_TTL_S`, so each task of an array a driver waits
    on costs a lookup. Anything it does not tell (scontrol not found, no
    answer, a line or task list it cannot read) is not an end."""
    states = _unlisted_states(job_id, clusters, answers)
    ended = _ENDED | _REQUEUED_FROM
    return states is not None and all(state in ended for state in states)


def unlisted_end_state(
    job_id: str, clusters: str | None = None, answers: dict | None = None
) -> str | None:
    """The state the controller shows SLURM job ``job_id`` ended in, where
    accounting does not list it (`_unlisted_ended`, whose answer in
    ``answers`` it reads): what a cell's error then names for the job's
    state, in place of ``UNKNOWN``, where accounting is off. None where the
    job has not ended by that answer, or has but is shown nowhere (no
    longer listed, as a task of an array cancelled while it was pending)."""
    states = _unlisted_states(job_id, clusters, answers)
    ended = _ENDED | _REQUEUED_FROM
    if not states or any(state not in ended for state in states):
        return None
    return states[0]


# A job's `Restarts=` in a line of `scontrol --oneliner show job`: how often
# SLURM has requeued it, which a run reads as `SLURM_RESTART_COUNT`.
_RESTARTS = re.compile(r"(?:^|\s)Restarts=(\d+)")


def slurm_reruns(
    job_id: str, run: int, clusters: str | None = None
) -> tuple[str, int] | None:
    """Where SLURM job ``job_id``'s run ``run`` (the job's
    ``SLURM_RESTART_COUNT`` in that run) may not be its last: the state the
    controller shows the job in, and how often SLURM has requeued it
    (``Restarts=``). That is where the job is not ended (a state outside
    `_ENDED` and `_REQUEUED_FROM`) and either SLURM requeued it after that
    run, so runs it again or will, or the controller still shows that run
    going, in any state but COMPLETING (RUNNING, SUSPENDED and the like), so
    SLURM may yet requeue it; on a cluster asked (``clusters``, as
    `slurm_ended` names them). None otherwise, and where the controller
    cannot tell (scontrol not found, no answer, a job no longer listed): the
    run is the job's last.

    What a job's result file is judged by (#419). SLURM requeues a job
    (``scontrol requeue``, a preemption, a node failure) with SIGTERM, which
    submitit's process ignores, so a job that ends inside the cluster's
    ``KillWait`` writes its result, and SLURM then runs it again: that file
    is not the job's result. Nor, yet, is one a run wrote that the
    controller still shows going: the run's process outlives the file (it
    still exits, running the task's exit handlers), and a preemption in
    that time requeues the job just the same. The controller counts a
    requeue as it makes it (it shows the job COMPLETING, then PENDING,
    restarted once more), and shows a run that ended COMPLETING at the
    count it ran at, so asked once the file is seen, it tells which run
    wrote it and whether that run is over, where its state alone could not:
    a job that wrote its result and ended is COMPLETING too, for good on a
    node whose processes will not die. Accounting has no restart count. Only
    the job is asked about (``show job <array>_<task>``), not its array:
    each job a waiting driver reads costs one short answer."""
    array, _, task = job_id.partition("_")
    if not array or (task and not task.isdigit()):
        return None
    scontrol = _which("scontrol")
    if scontrol is None:
        return None
    names = [None] if clusters is None else _cluster_names(clusters)
    ended = _ENDED | _REQUEUED_FROM
    for name in names or ():
        kind, lines = _ask(scontrol, job_id, cluster=name)
        if kind != "shown":
            continue
        for line in lines:
            if task:
                listed = _ARRAY_ID.search(line), _TASKS.search(line)
                if any(found is None for found in listed):
                    continue
                if (listed[0][1], listed[1][1]) != (array, task):
                    continue
            elif (shown := _SHOWN_JOB_ID.search(line)) is None or shown[1] != array:
                continue
            state, restarts = _STATE.search(line)[1], _RESTARTS.search(line)
            if state in ended or restarts is None:
                continue
            count = int(restarts[1])
            # Requeued since the run; or that run, still going.
            if count > run or (count == run and state != "COMPLETING"):
                return state, count
    return None


def _unlisted_states(
    job_id: str, clusters: str | None, answers: dict | None
) -> list[str] | None:
    """The states the controller shows SLURM job ``job_id`` in, on each
    cluster asked that lists it (none where no cluster does), from its
    answer about the job's array: kept in ``answers`` for
    `_UNLISTED_ANSWER_TTL_S`, asked anew (`_ask_unlisted`) once older. None
    where the controller cannot tell, or ``job_id`` is not a job or task id
    it could be asked about."""
    import time

    array, _, task = job_id.partition("_")
    if not array or (task and not task.isdigit()):
        return None
    answers = {} if answers is None else answers
    kept = answers.get((array, clusters))
    if kept is None or time.monotonic() - kept[0] > _UNLISTED_ANSWER_TTL_S:
        kept = (time.monotonic(), _ask_unlisted(array, clusters))
        answers[(array, clusters)] = kept
    readings = kept[1]
    if readings is None:
        return None
    states: list[str] = []
    for reading in readings:
        if reading is None:  # no longer listed on this cluster
            continue
        jobs, tasks, runs = reading
        if task:
            wanted = int(task)
            states += [
                *tasks.get(wanted, ()),
                *(s for a, b, s in runs if a <= wanted <= b),
            ]
        else:
            states += jobs
    return states


def _ask_unlisted(array: str, clusters: str | None) -> list | None:
    """The controller's answer about job ``array`` on each cluster asked (the
    default one, or each ``clusters`` names): per cluster, its lines read
    by `_read_shown`, or None where it no longer lists the job. None where
    any one cannot tell, as `_unlisted_ended` takes no end then."""
    scontrol = _which("scontrol")
    if scontrol is None:
        return None
    names = [None] if clusters is None else _cluster_names(clusters)
    if not names:
        return None
    readings: list = []
    for name in names:
        kind, lines = _ask(scontrol, array, cluster=name)
        if kind == "gone":
            readings.append(None)
            continue
        reading = _read_shown(lines, array) if kind == "shown" else None
        if reading is None:
            return None
        readings.append(reading)
    return readings


def _read_shown(lines: list[str], array: str) -> tuple | None:
    """scontrol's ``lines`` about job ``array``, read: the states of its
    lines as a job of its own (``JobId=<array>``), the states of each array
    task a line names alone (``{task: [state, ...]}``), and the runs of
    tasks a line names as ranges (``(first, last, state)``, the pending
    tasks of the array). None for a task list it cannot read."""
    jobs: list[str] = []
    tasks: dict[int, list[str]] = {}
    runs: list[tuple[int, int, str]] = []
    for line in lines:
        state = _STATE.search(line)[1]
        shown = _SHOWN_JOB_ID.search(line)
        if shown is not None and shown[1] == array:
            jobs.append(state)
        found = _ARRAY_ID.search(line)
        if found is None or found[1] != array:
            continue
        listed = _TASKS.search(line)
        if listed is None:
            return None
        parts = listed[1].split("%")[0].split(",")
        for part in parts:
            first, _, last = part.partition("-")
            if not first.isdigit() or (last and not last.isdigit()):
                return None
            if last:
                runs.append((int(first), int(last), state))
            else:
                tasks.setdefault(int(first), []).append(state)
    return jobs, tasks, runs


def _cluster_names(clusters: str) -> list[str] | None:
    """The clusters a comma list ``clusters`` names, as scontrol's ``-M``
    takes them, one each: ``all`` (any case), which sbatch and sacct take
    but scontrol does not, is each cluster `_all_clusters` reads. None
    where those cannot be read."""
    names: list[str] = []
    for name in (part.strip() for part in clusters.split(",")):
        if name.lower() == "all":
            known = _all_clusters()
            if known is None:
                return None
            names.extend(known)
        elif name:
            names.append(name)
    return list(dict.fromkeys(names))


def _all_clusters() -> list[str] | None:
    """The clusters SLURM's database knows, as ``sacctmgr`` lists them: what
    ``clusters=all`` names. None where it cannot tell (not found here, no
    answer in time, a failure, or no name), so a job sent to them is not
    taken for ended."""
    sacctmgr = _which("sacctmgr")
    if sacctmgr is None:
        return None
    try:
        out = _run(
            [sacctmgr, "-n", "-P", "list", "clusters", "format=Cluster"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SCONTROL_TIMEOUT_S,
            check=False,
            env=_scheduler_env(),
        )
    except (OSError, subprocess.SubprocessError):  # TimeoutExpired among them
        return None
    if out.returncode != 0:
        return None
    names = [line.strip() for line in (out.stdout or "").splitlines()]
    return [name for name in names if name] or None


def _ask(scontrol: str, array: str, *, cluster: str | None = None) -> tuple[str, Any]:
    """scontrol's account of job ``array``, on ``cluster`` (``-M``, one
    cluster: scontrol takes no more) or the default one: ``("shown",
    lines)``, a line per job (or per run of pending array tasks); ``("gone",
    None)`` once SLURM has forgotten it; ``("unknown", why)`` for an answer
    that tells neither."""
    where = [] if cluster is None else ["-M", cluster]
    try:
        # `--all`, as `_slurm` asks: a job in a hidden partition is listed too.
        out = _run(
            [scontrol, *where, "--all", "--oneliner", "show", "job", array],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SCONTROL_TIMEOUT_S,
            check=False,
            env=_scheduler_env(),
        )
    except subprocess.TimeoutExpired:
        return "unknown", f"scontrol gave no answer in {_SCONTROL_TIMEOUT_S} s"
    except (OSError, subprocess.SubprocessError) as exc:
        return "unknown", f"scontrol could not run ({exc!r})"
    stdout, stderr = out.stdout or "", out.stderr or ""
    if out.returncode != 0:
        # SLURM's answer for a job it has purged, some minutes after it ended.
        if "invalid job id" in f"{stdout}\n{stderr}".lower():
            return "gone", None
        message = _first_line(stderr) or _first_line(stdout) or "no message"
        return "unknown", f"scontrol failed with exit code {out.returncode}: {message}"
    lines = [line for line in stdout.splitlines() if _JOB_LINE.search(line)]
    if not lines:
        return "unknown", f"scontrol listed no job: {_first_line(stdout) or 'nothing'}"
    if not all(_STATE.search(line) for line in lines):
        return "unknown", "scontrol listed a job with no JobState"
    return "shown", lines


def _judge(lines: list[str], folder: str) -> str:
    """``"live"``, ``"gone"`` or ``"not ours"``: what scontrol's ``lines``
    for one array say of a launch whose jobs submitit wrote under
    ``folder``."""
    if all(_STATE.search(line)[1] in _ENDED for line in lines):
        return "gone"
    # A folder at or just under the filesystem's root (`/`, `/scratch`) would
    # take nearly any job's paths as under it, so its jobs cannot be told from
    # another's: not cancelled. The check is only as strict as the folder:
    # one that several sweeps share cannot tell their jobs apart either.
    if len(PurePath(folder).parts) < 3:
        return "not ours"
    # Matched as text, so a folder holding a space matches, and on a path
    # boundary, so `/s/.submitit2` is not under `/s/.submitit`. `Command=` is
    # submitit's job script in that folder, there even when
    # `additional_parameters` moves the logs.
    under = re.escape(folder.rstrip("/") + "/")
    ours = re.compile(rf"(?:^|\s)(?:Command|StdOut|StdErr)={under}")
    return "live" if all(ours.search(line) for line in lines) else "not ours"


def _scheduler_env() -> dict[str, str]:
    """The environment for ``scontrol`` and ``scancel``: this process's,
    without what changes the jobs they act on. A shell's ``SCANCEL_STATE``
    or ``SCANCEL_PARTITION`` filters the ids scancel is given, so a job the
    check found live would stay running with no error, and ``SLURM_CLUSTERS``
    sends both commands to another cluster, where the sweep's ids read as
    gone. ``SCONTROL_*`` goes too, for what scontrol reports (#405)."""
    return {
        k: v
        for k, v in os.environ.items()
        if not k.startswith(("SCANCEL_", "SCONTROL_")) and k != "SLURM_CLUSTERS"
    }


def _scancel(scancel: str, ids: list[str]) -> None:
    """Cancel ``ids``; raise when scancel fails for any but a job that ended
    since it was checked."""
    command = f"scancel {' '.join(ids)}"
    try:
        out = _run(
            [scancel, *ids],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=_SCONTROL_TIMEOUT_S,
            check=False,
            env=_scheduler_env(),
        )
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f"mushin.cancel: `{command}` did not finish in {_SCONTROL_TIMEOUT_S} s, "
            "so some jobs may not be cancelled. Check them with `squeue --me`, "
            "and call mushin.cancel again."
        ) from None
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError(
            f"mushin.cancel: `{command}` could not run ({exc!r})."
        ) from exc
    if out.returncode == 0:
        return
    lines = [line for line in (out.stderr or "").splitlines() if line.strip()]
    # A job that ended between the check and scancel is not an error: SLURM
    # says its id is invalid (purged) or that it is already completing.
    ended = ("invalid job id", "already completing or completed")
    other = [line for line in lines if not any(e in line.lower() for e in ended)]
    if other or not lines:
        message = " ".join(other) or "no message"
        raise RuntimeError(
            f"mushin.cancel: `{command}` failed with exit code {out.returncode}: "
            f"{message}. Check the jobs with `squeue --me`."
        )


def _first_line(text: str) -> str:
    return next((line.strip() for line in text.splitlines() if line.strip()), "")


def _refuse_sending(root: Path, who: str, run_id: str | None = None) -> None:
    """Raise a RuntimeError when a sending record is left under ``root``
    (`read_sendings`), of run ``run_id`` if given: a driver stopped while
    it sent jobs, before it recorded which, so nothing tells whether they
    still run. Read by a driver that holds the dir's lock (`driving`), so
    the driver that wrote it is not running (unless the dir could not be
    locked)."""
    records, bad = read_sendings(root)
    if run_id is not None:
        records = [r for r in records if r.run_id == run_id]
        bad = [p for p in bad if p.name.startswith(f"{run_id}.")]
    if not (records or bad):
        return
    listed = "".join(f"\n  - {line}" for line in sending_lines(records, bad))
    raise RuntimeError(
        f"mushin: {who} found that a run stopped while it sent jobs into "
        f"working_dir {str(root)!r}, before it recorded which, so it cannot tell "
        "whether they are queued or running, and they would write the cells "
        f"this run writes. Nothing was written.{listed}\nOnce they are over, or "
        "were never sent, delete the file listed to run again: `resume=True` "
        "reuses the cells they completed."
    )


def _forget_all(paths: Iterable[Path]) -> None:
    for path in paths:
        forget_launch(path)


#: A record's statuses once its job has run its cell to an end, or its
#: driver has recorded the job's end.
_RECORDED_ENDS = frozenset({"completed", "failed", "skipped"})


def refuse_live_launches(working_dir) -> list[Path]:
    """Refuse a run into ``working_dir`` while jobs an earlier run submitted
    there may still be queued or running (#345). Return the launch files of
    those found over, for `run()` to remove once its own launch has returned:
    the new run has then superseded them, and nothing else would remove
    them, so every later run would ask about them again.

    Two drivers on one sweep (a resume started while the earlier run's jobs
    still wait, or the same script run twice) each submit the cells they
    find unfinished, and two jobs then write one cell. A launch's job has
    ended once its cell holds a record of the launch's run that says so;
    otherwise:

    - a SLURM job is asked about with ``scontrol``, as `cancel` asks
      (`_ask`, `_judge`). One not ended (PREEMPTED or NODE_FAIL included:
      SLURM may requeue it) refuses the run with a ValueError, and one SLURM
      no longer lists is over. One SLURM lists that is not this sweep's (its
      id reused) does not refuse the run: it warns, and the launch file is
      kept, as `cancel` keeps it. When scontrol is found but gives no answer
      to read (it failed, or took too long), the run is refused with a
      RuntimeError, as `cancel` then cancels nothing; so is a launch sent to
      other clusters (``--clusters``), whose jobs plain scontrol would call
      purged.
    - a local job's id is its controller's process id: on the host that
      submitted it, the controller, still running (not a zombie), refuses
      the run. The process holding the pid is the controller while it has
      the start the launch recorded for it; in a file an older mushin
      wrote, with none, while it runs submitit's local controller on the
      launch's folder.

    A driver still running holds the dir's driver lock (`driving`), which
    refuses the run before this check: these files speak for a driver that
    is gone (killed mid-sweep, or returned with ``wait=False``), whose jobs
    may run on. Where the jobs cannot be checked at all (no scontrol here,
    or a local launch of another host, or of another pid namespace on this
    one, in which its pids name other processes), the run warns and goes
    ahead: refusing would block every run on a machine without SLURM whose
    dir once ran there. Not for a run submitted with ``wait=False`` and not yet
    collected (a detached launch): going ahead would replace its
    multirun.yaml, and `mushin.collect` could no longer find it, so the run
    is refused with a RuntimeError. Each message names the launch file to
    delete once its jobs are known to be over."""
    root = Path(working_dir)
    _refuse_sending(root, "run()")
    launches, bad = read_launches(root)
    if bad:
        warnings.warn(
            f"mushin could not read the launch files {[str(p) for p in bad]}: if "
            "they name jobs of an earlier run that are still queued or running, "
            "those jobs and this run write the same cells.",
            UserWarning,
            stacklevel=3,
        )
    if not launches:
        return []
    recorded = _recorded_ends(root)
    ended: list[Path] = []
    # A line per launch for each message: those that refuse the run (live,
    # or not readable), then those it only warns of.
    live: list[str] = []
    unreadable: list[str] = []
    unchecked: list[str] = []
    others: list[str] = []
    asked: list[tuple[Launch, list[str], list[LaunchCell]]] = []
    # Whether a line names a detached launch, whose message says to collect.
    detached = False
    for launch in launches:
        if not launch.cells:
            # A detached launch whose cells all settled in the driver: no
            # job to wait for.
            ended.append(launch.path)
            continue
        detached = detached or launch.detached
        # A cell's recorded end is its job's only for a job of one task:
        # each task of a job of several writes the cell's record, so one
        # task's end leaves the others to the scheduler (#410). Nor is it
        # its job's for a job of several cells (`cells_per_job`), whose
        # cells share one job id: the first cell's end leaves the job
        # running the rest, so such a cell's own record (by its number) is
        # what ends it, as `show`'s rule 1 has it.
        counts = Counter(cell.job_id for cell in launch.cells)
        cells = [
            cell
            for cell in launch.cells
            if launch.tasks > 1
            or (
                (
                    counts[cell.job_id] > 1
                    or (launch.run_id, cell.job_id) not in recorded
                )
                and (launch.run_id, cell.num) not in recorded
            )
        ]
        if launch.executor == "slurm" and launch.clusters is None:
            # SLURM is asked about every job, recorded ends or not: a job
            # preempted after its cell recorded its end can be requeued and
            # run the cell again (#410). The records stand only where SLURM
            # cannot be asked (no scontrol here, below).
            arrays = list(dict.fromkeys(c.job_id.split("_")[0] for c in launch.cells))
            asked.append((launch, arrays, cells))
        elif not cells:
            ended.append(launch.path)
        elif launch.executor == "local":
            state = _local_state(launch, cells, own_command=True)
            ids = " ".join(cell.job_id for cell in cells)
            if state == "ended":
                ended.append(launch.path)
            elif state == "live":
                live.append(f"{launch.path}: local process ids {ids} on this host")
            else:
                line = f"{launch.path}: local process ids {ids} on host {launch.host!r}"
                # A detached run's jobs, unchecked, would be orphaned.
                (unreadable if launch.detached else unchecked).append(line)
        elif launch.clusters is not None:
            # Plain scontrol, asked, would call these jobs purged, and so let
            # the run go ahead while they run; `cancel` retires the file.
            unreadable.append(
                f"{launch.path}: sent to SLURM clusters {launch.clusters!r}, which "
                "plain scontrol does not see"
            )
    if asked:
        scontrol = _which("scontrol")
        if scontrol is None:
            # The cells' recorded ends are the best word left on their jobs.
            for launch, arrays, unrecorded in asked:
                if unrecorded:
                    line = (
                        f"{launch.path}: SLURM jobs {' '.join(arrays)}, "
                        "and no scontrol here"
                    )
                    (unreadable if launch.detached else unchecked).append(line)
                else:
                    ended.append(launch.path)
        else:
            answers: dict[str, tuple[str, Any]] = {}
            stalled = None
            for _, arrays, _ in asked:
                for array in arrays:
                    if array in answers:
                        continue
                    if stalled is not None:
                        # One answer that could not be read already refuses
                        # the run: the rest are not asked, each with its own
                        # wait for a scheduler that is not answering (#410).
                        answers[array] = (
                            "unknown",
                            f"not asked, as scontrol did not answer for job {stalled}",
                        )
                        continue
                    answers[array] = _ask(scontrol, array)
                    if answers[array][0] == "unknown":
                        stalled = array
            for launch, arrays, _ in asked:
                # The arrays of each verdict: "live", "gone", "not ours" or,
                # when scontrol's answer could not be read, "unknown".
                having: dict[str, list[str]] = {}
                for array in arrays:
                    kind, detail = answers[array]
                    verdict = _judge(detail, launch.folder) if kind == "shown" else kind
                    having.setdefault(verdict, []).append(array)
                if "live" in having:
                    live.append(f"{launch.path}: SLURM jobs {' '.join(having['live'])}")
                elif "unknown" in having:
                    why = "; ".join(
                        f"job {a}: {answers[a][1]}" for a in having["unknown"]
                    )
                    unreadable.append(f"{launch.path}: {why}")
                elif "not ours" in having:
                    others.append(
                        f"{launch.path}: SLURM jobs {' '.join(having['not ours'])}, "
                        f"whose script and logs are not under {launch.folder!r}"
                    )
                else:
                    ended.append(launch.path)
    where = str(root)
    collect = (
        f" A run submitted with `wait=False` is finished by `mushin.collect({where!r})` "
        "once its jobs have ended, where they can be checked: on the host that "
        "submitted a submitit_local run, or where SLURM's commands are."
        if detached
        else ""
    )
    if live:
        also = (
            "\nNor can it tell whether these have ended:\n" + _lines(unreadable)
            if unreadable
            else ""
        )
        raise ValueError(
            f"mushin: jobs an earlier run submitted in working_dir {where!r} may "
            "still be queued or running, and would write the same cells as this "
            f"run:\n{_lines(live)}{also}\nWait for them to end (a driver still "
            "waiting on them finishes its run, and a `resume=True` then reuses "
            f"the cells they completed), or cancel them: `mushin.cancel({where!r})` "
            "for SLURM jobs, or stop the processes of local ones. If they are not "
            f"this sweep's jobs, delete the launch file named and run again.{collect}"
        )
    if unreadable:
        raise RuntimeError(
            "mushin could not tell whether jobs an earlier run submitted in "
            f"working_dir {where!r} have ended, and two runs on one sweep would "
            f"write the same cells:\n{_lines(unreadable)}\nTry again, or check "
            "them with `scontrol show job <id>` (with `--clusters` for jobs sent "
            "to other clusters). Once they have ended or are cancelled "
            f"(`mushin.cancel({where!r})`), or if they are not this sweep's "
            f"jobs, delete the launch file named and run again.{collect}"
        )
    if unchecked:
        warnings.warn(
            "mushin cannot check whether these jobs of an earlier run in "
            f"working_dir {where!r} have ended, and runs anyway:\n"
            f"{_lines(unchecked)}\nIf they are still queued or running, they "
            "write the same cells as this run. Once they have ended, delete the "
            "launch file named.",
            UserWarning,
            stacklevel=3,
        )
    if others:
        warnings.warn(
            "mushin found jobs under the ids an earlier run in working_dir "
            f"{where!r} submitted that are not this sweep's (SLURM may have "
            f"given the ids to other jobs), and runs anyway:\n{_lines(others)}\n"
            "Once you are sure, delete the launch file named.",
            UserWarning,
            stacklevel=3,
        )
    return ended


def _lines(lines: list[str]) -> str:
    return "\n".join(f"  {line}" for line in lines)


def _recorded_ends(root: Path) -> set[tuple[str, Any]]:
    """``(run id, job id)`` and ``(run id, job number)`` of each record in a
    cell dir of ``root`` (`cell_dirs`, where `show` reads records) that says
    its job's end, indexed as `show`'s rule 1 indexes a record of a job
    that ran."""
    from ._resume import read_cell_status
    from ._sweep_io import cell_dirs

    ends: set[tuple[str, Any]] = set()
    try:
        dirs = cell_dirs(root)
    except OSError:
        return ends
    for d in dirs:
        record = read_cell_status(d)
        if record is None or record.get("status") not in _RECORDED_ENDS:
            continue
        # Only as written (a str, or an int): a hand-edited value may not
        # even hash.
        run = record.get("run_id")
        if not isinstance(run, str):
            continue
        if isinstance(record.get("job_id"), str):
            ends.add((run, record["job_id"]))
        if type(record.get("job_num")) is int:  # not a bool
            ends.add((run, record["job_num"]))
    return ends
