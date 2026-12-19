# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""One driver at a time per ``working_dir`` (`mushin._jobs.driving`).

Two drivers on one sweep each run the cells they find unfinished, and write
the same cells. `run()` and `mushin.collect` hold
``<working_dir>/mushin_jobs/driver.lock`` locked from before they first
read the dir until they return; a second driver is refused. The launch
files (tests/test_guard.py) say that jobs may still run only while a
driver waits on them, and not for a killed driver, so they cover a driver
gone, and the lock one still running: before its first launch, between
two, and while it records the cells of jobs that have all exited
(tests/test_submitit_local.py has those of mushin's launchers). Seen in a
model of the launch protocol, checked with TLC; in the code, a second
run's `refuse_live_launches` found the first run's launch ended while its
driver still waited, and the first driver then recorded a dead job's cell
over the second run's record."""

from __future__ import annotations

import errno
import os
import signal
import sys

import pytest

import mushin
from _drivers import holder, second_driver
from mushin import _jobs, multirun
from mushin import workflows as _workflows


@mushin.sweep
def _t(x):
    return dict(v=float(x))


def _listing(wd) -> list[str]:
    return sorted(str(p.relative_to(wd)).replace(os.sep, "/") for p in wd.rglob("*"))


def test_a_run_is_refused_while_another_process_drives_its_dir(tmp_path):
    wd = tmp_path / "s"
    proc = holder(wd, tmp_path)
    try:
        before = _listing(wd)
        assert before == ["mushin_jobs", "mushin_jobs/driver.lock"]
        with pytest.raises(ValueError, match="another driver is running") as info:
            _t.run(x=multirun([0, 1]), working_dir=str(wd))
        # It names the holder, as the holder wrote it, and wrote nothing.
        said = str(info.value)
        assert f"(run(), process {proc.driver} on host " in said, said
        assert _listing(wd) == before
    finally:
        proc.kill()
        proc.wait()
    # The system let go of the killed holder's lock: a run goes ahead, and
    # removes the lock's file as it returns.
    ds = _t.run(x=multirun([0, 1]), working_dir=str(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert not (wd / "mushin_jobs" / "driver.lock").exists()


def test_a_holder_that_returns_lets_the_next_run_go_ahead(tmp_path):
    wd = tmp_path / "s"
    proc = holder(wd, tmp_path)
    proc.stdin.close()
    assert proc.wait(timeout=60) == 0
    # It removed its file, and the dirs it made.
    assert not wd.exists()
    ds = _t.run(x=multirun([0, 1]), working_dir=str(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0]


def test_a_run_in_a_task_on_its_own_sweep_dir_is_refused(tmp_path):
    """A task of the run, in its process (the basic launcher), starts
    another run on the sweep's dir: refused from this process's own
    table, without opening the lock's file, which would let go of the
    first run's lock where `flock` is emulated with POSIX locks."""
    wd = tmp_path / "s"
    refused = []

    @mushin.sweep
    def outer(x):
        try:
            _t.run(x=multirun([0]), working_dir=str(wd))
        except ValueError as exc:
            refused.append(str(exc))
        return dict(v=float(x))

    ds = outer.run(x=multirun([0, 1]), working_dir=str(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert len(refused) == 2
    assert all("(run(), in this process)" in msg for msg in refused)
    # The outer run let go of it as it returned, and removed its file.
    assert _jobs._DRIVING == {}
    assert not (wd / "mushin_jobs").exists()


@pytest.mark.parametrize("point", ["before its launch", "after its launch"])
def test_a_second_driver_is_refused_while_a_run_runs(tmp_path, monkeypatch, point):
    """At either end of the run, where no launch file says it runs: before
    its first launch (run() has taken the lock, and reads the dir next),
    and after its last launch has returned, while it post-processes."""
    wd = tmp_path / "s"
    said = []
    if point == "before its launch":
        original = _jobs.refuse_live_launches

        def at_point(working_dir):
            said.append(second_driver(wd, tmp_path))
            return original(working_dir)

        monkeypatch.setattr(_jobs, "refuse_live_launches", at_point)
    else:
        original = _workflows._remove_budget_start

        def at_point(*args, **kwargs):
            said.append(second_driver(wd, tmp_path))
            return original(*args, **kwargs)

        monkeypatch.setattr(_workflows, "_remove_budget_start", at_point)
    ds = _t.run(x=multirun([0, 1, 2]), working_dir=str(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    (one,) = said
    assert one.startswith("refused: mushin: another driver is running")
    assert f"(run(), process {os.getpid()} on host " in one


@pytest.mark.parametrize("fails", ["refused", "no answer"])
def test_a_run_whose_dir_cannot_be_locked_warns_and_runs(tmp_path, monkeypatch, fails):
    """A filesystem without locks (ENOLCK: an NFS mount with no lock
    daemon), or a lock server that does not answer: the run goes ahead
    as before the lock, and says that it cannot tell whether another
    driver runs. The warning points at the caller's line."""
    wd = tmp_path / "s"

    def lock(fd):
        os.close(fd)  # as `_lock_driver_fd` does, unless it holds the lock
        if fails == "no answer":
            return None
        raise OSError(errno.ENOLCK, "No locks available")

    monkeypatch.setattr(_jobs, "_lock_driver_fd", lock)
    with pytest.warns(UserWarning, match="could not lock") as record:
        ds = _t.run(x=multirun([0, 1]), working_dir=str(wd))
    (warned,) = (w for w in record if "could not lock" in str(w.message))
    why = "the filesystem refused" if fails == "refused" else "did not answer"
    assert why in str(warned.message)
    assert warned.filename == __file__
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert not (wd / "mushin_jobs").exists()


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows removes no file another process has open: the holder's "
    "release leaves it in place",
)
def test_a_lock_file_removed_as_it_is_taken_is_taken_again(tmp_path, monkeypatch):
    """The driver that held the lock removed its file as it let go, after
    this one opened it: the lock taken on that file guards nothing, as a
    third driver would make and lock a new one. Taken again, on the file
    at the path."""
    wd = tmp_path / "s"
    lock_path = wd / "mushin_jobs" / "driver.lock"
    original = _jobs._lock_driver_fd
    calls = []

    def lock(fd):
        calls.append(os.fstat(fd).st_ino)
        if len(calls) == 1:
            lock_path.unlink()  # as the holder's release does
        return original(fd)

    monkeypatch.setattr(_jobs, "_lock_driver_fd", lock)
    with _jobs.driving(wd, "run()"):
        assert len(calls) == 2
        assert os.stat(lock_path).st_ino == calls[1]
        assert "run(), process" in lock_path.read_text(encoding="utf-8")
    assert not wd.exists()


@pytest.mark.skipif(sys.platform == "win32", reason="the lock is flock's on POSIX")
def test_the_lock_is_released_with_its_process_however_it_ends(tmp_path):
    """SIGKILL included: the system releases a flock with the last
    descriptor of its file, so a killed driver never holds the dir."""
    wd = tmp_path / "s"
    proc = holder(wd, tmp_path)
    os.kill(proc.pid, signal.SIGKILL)
    proc.wait()
    # Its file stays, unlocked: it says nothing.
    assert (wd / "mushin_jobs" / "driver.lock").exists()
    assert second_driver(wd, tmp_path) == "ran"


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_worker_that_outlives_its_driver_does_not_hold_the_lock(
    tmp_path,
):
    """A task's worker forked without exec (multiprocessing's fork start
    method) shares the lock's open file: before, the lock held until the
    worker ended too, and a resume after the driver was killed was refused
    as long as a stuck worker lived. Found in review."""
    wd = tmp_path / "s"
    proc = holder(wd, tmp_path, fork="stay")
    try:
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait()
        os.kill(proc.child, 0)  # the worker lives on
        assert second_driver(wd, tmp_path) == "ran"
    finally:
        try:
            os.kill(proc.child, signal.SIGKILL)
        except ProcessLookupError:
            pass


@pytest.mark.skipif(not hasattr(os, "fork"), reason="no fork")
def test_a_forked_child_does_not_release_or_remove_its_parents_lock(tmp_path):
    """The child closes only its copy: the parent's lock holds, and its file
    stays, though the child left the parent's `with` and exited."""
    wd = tmp_path / "s"
    proc = holder(wd, tmp_path, fork="leave")
    try:
        assert (wd / "mushin_jobs" / "driver.lock").exists()
        assert second_driver(wd, tmp_path).startswith(
            "refused: mushin: another driver is running"
        )
    finally:
        proc.stdin.close()
        proc.wait()
    assert not (wd / "mushin_jobs").exists()


def test_collect_holds_the_lock_and_is_refused_while_another_holds_it(
    tmp_path, monkeypatch
):
    """`mushin.collect` records cells as a driver does: refused while
    another driver runs in the dir, and holding the lock while it runs."""
    from mushin import _collect
    from mushin.workflows import MultiRunMetricsWorkflow

    wd = tmp_path / "s"
    _t.run(x=multirun([0, 1]), working_dir=str(wd))
    proc = holder(wd, tmp_path)
    try:
        with pytest.raises(ValueError, match="another driver is running"):
            MultiRunMetricsWorkflow().collect(wd)
    finally:
        proc.kill()
        proc.wait()
    said = []

    def at_point(wf, *args):
        said.append(second_driver(wd, tmp_path))
        return wf

    monkeypatch.setattr(_collect, "_collect", at_point)
    MultiRunMetricsWorkflow().collect(wd)
    (one,) = said
    assert one.startswith("refused: mushin: another driver is running")
    assert "(mushin.collect, process " in one
