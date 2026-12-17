# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`run()` refuses a `working_dir` whose earlier jobs may still be queued or
running (#345), so two drivers never run one sweep at once.

mushin's submitit launchers name each submission's jobs in a launch file
under ``<working_dir>/mushin_jobs/``. A run asks SLURM about the jobs of
those files (faked here, as in tests/test_cancel.py), or, for a
``submitit_local`` launch, looks for their processes. Every test runs the
default launcher: the check is the same whatever launcher the new run uses.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import warnings
from pathlib import Path

import pytest

import mushin
from _scheduler import (
    PURGED,
    R0,
    R1,
    R2,
    SCONTROL,
    fail_closed,
    fake_slurm,
    job,
    launch,
    shown,
)
from mushin import _jobs, multirun

posix = pytest.mark.skipif(
    sys.platform == "win32", reason="a pid is probed on POSIX only"
)


@pytest.fixture(autouse=True)
def _no_scheduler(monkeypatch):
    fail_closed(monkeypatch)


@pytest.fixture
def slurm(monkeypatch):
    return fake_slurm(monkeypatch)


@mushin.sweep
def _task(lr):
    return dict(v=float(lr))


@mushin.sweep
def _boom(lr):
    raise RuntimeError("boom")


def _run(wd: Path):
    return _task.run(lr=multirun([0.1, 0.2]), working_dir=str(wd))


def _written(wd: Path) -> list[str]:
    """What a run wrote in ``wd``: nothing but the launch files a test put
    there, for one refused before it launched."""
    return sorted(p.name for p in wd.iterdir() if p.name != "mushin_jobs")


def _record(wd: Path, name: str, *, run, status, num=None, job_id=None):
    """A cell's record, as the runner writes it."""
    fields = {"combo": {"lr": 0.0}, "status": status, "run_id": run}
    if num is not None:
        fields["job_num"] = num
    if job_id is not None:
        fields["job_id"] = job_id
    cell = wd / name
    cell.mkdir(parents=True)
    (cell / "mushin_cell_status.json").write_text(json.dumps(fields))


def _ours(wd: Path) -> str:
    return str(wd / ".submitit")


# SLURM launches.


def test_a_run_refuses_a_dir_whose_earlier_jobs_are_live(tmp_path, slurm):
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100_0"), (1, "100_1")])
    slurm.jobs["100"] = shown(
        job("RUNNING", _ours(wd), task=0), job("PENDING", _ours(wd), task="1")
    )
    with pytest.raises(ValueError, match="queued or running") as caught:
        _run(wd)
    message = str(caught.value)
    # It says to wait or cancel, and names the file to delete.
    assert "mushin.cancel" in message and str(path) in message and "100" in message
    assert _written(wd) == [] and path.exists()
    assert slurm.asked == ["100"] and slurm.scancels == []


def test_a_preempted_job_counts_as_live(tmp_path, slurm):
    """SLURM may requeue a preempted job, which then runs its cell again."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = shown(job("PREEMPTED", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    assert _written(wd) == [] and path.exists()


def test_only_the_live_launch_is_named(tmp_path, slurm):
    """SLURM is asked about every launch, a job whose cells recorded their
    ends included: it may have been requeued (#410). Only the live one is
    named."""
    wd = tmp_path / "s"
    over = launch(wd, R1, [(0, "100_0"), (1, "100_1")])
    _record(wd, "0", run=R1, num=0, status="completed")
    _record(wd, "1", run=R1, job_id="100_1", status="failed")
    live = launch(wd, R2, [(2, "200")])
    slurm.jobs["100"] = PURGED
    slurm.jobs["200"] = shown(job("RUNNING", _ours(wd), job="200"))
    with pytest.raises(ValueError) as caught:
        _run(wd)
    assert live.name in str(caught.value) and over.name not in str(caught.value)
    assert sorted(slurm.asked) == ["100", "200"]


@pytest.mark.parametrize(
    "record",
    [dict(run=R1, status="running"), dict(run=R0, status="completed")],
    ids=["running", "another run's"],
)
def test_a_record_ends_a_job_only_if_its_run_says_it_ended(tmp_path, slurm, record):
    """A `running` record of the launch's run, or an end another run
    recorded in the cell's dir, leaves the job to SLURM."""
    wd = tmp_path / "s"
    launch(wd, R1, [(0, "100")])
    _record(wd, "0", num=0, job_id="100", **record)
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    assert slurm.asked == ["100"]


def test_an_unknown_scheduler_warns_and_runs(tmp_path, slurm, monkeypatch):
    """Where SLURM's commands are not found, the jobs cannot be checked:
    the run warns and goes ahead, and the launch file stays."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    with pytest.warns(UserWarning, match="no scontrol") as caught:
        ds = _run(wd)
    assert any(str(path) in str(w.message) for w in caught)
    assert ds["v"].values.tolist() == [0.1, 0.2]
    assert path.exists()


def test_a_purged_job_does_not_block(tmp_path, slurm):
    """SLURM forgets a job some minutes after it ends. Once this run's own
    launch has returned, it removes the launch files of the jobs it found
    over."""
    wd = tmp_path / "s"
    gone = launch(wd, R1, [(0, "100")])
    live = launch(wd, R2, [(1, "200")])
    slurm.jobs["100"] = PURGED
    slurm.jobs["200"] = shown(job("RUNNING", _ours(wd), job="200"))
    with pytest.raises(ValueError) as caught:
        _run(wd)
    assert live.name in str(caught.value) and gone.name not in str(caught.value)
    assert gone.exists() and live.exists()
    slurm.jobs["200"] = shown(job("COMPLETED", _ours(wd), job="200"))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        ds = _run(wd)
    assert not [w for w in caught if "mushin_jobs" in str(w.message)]
    assert ds["v"].values.tolist() == [0.1, 0.2]
    assert not gone.exists() and not live.exists()


def test_launch_files_stay_when_the_run_raises(tmp_path, slurm):
    """A run that raises has superseded no earlier launch: the files of the
    jobs it found over stay."""
    wd = tmp_path / "s"
    gone = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = PURGED
    with pytest.raises(RuntimeError, match="boom"):
        _boom.run(lr=multirun([0.1]), working_dir=str(wd))
    assert slurm.asked == ["100"] and gone.exists()


@pytest.mark.parametrize(
    "answer",
    [
        (1, "", "slurm_load_jobs error: Unable to contact slurm controller\n"),
        subprocess.TimeoutExpired([SCONTROL], 10),
        (0, "nothing a job line holds\n", ""),
    ],
    ids=["failed", "timeout", "unreadable"],
)
def test_a_scheduler_that_cannot_answer_refuses(tmp_path, slurm, answer):
    """scontrol is there but gives no answer to read: as `mushin.cancel`
    cancels nothing then, the run does not go ahead."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = answer
    with pytest.raises(RuntimeError, match="could not tell") as caught:
        _run(wd)
    assert str(path) in str(caught.value)
    assert _written(wd) == [] and path.exists()


def test_a_launch_to_other_clusters_is_refused_unchecked(tmp_path, slurm):
    """Plain scontrol does not see another cluster's jobs, so it would call
    them purged: they are not asked about, and the run does not go ahead.
    `mushin.cancel` names the command that cancels them and removes the
    file; the run then goes ahead."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100_0")], clusters="gpu2")
    slurm.jobs["100"] = PURGED
    with pytest.raises(RuntimeError, match="gpu2") as caught:
        _run(wd)
    assert str(path) in str(caught.value) and "mushin.cancel" in str(caught.value)
    assert slurm.asked == [] and _written(wd) == []
    with pytest.warns(UserWarning, match="scancel --clusters=gpu2"):
        mushin.cancel(wd)
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]


def test_a_job_that_is_not_this_sweeps_warns_and_runs(tmp_path, slurm):
    """SLURM reuses ids: a job whose script and logs are not under the
    sweep's submitit folder is another's. The run warns and goes ahead, and
    the launch file stays, as `mushin.cancel` keeps it."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    slurm.jobs["100"] = shown(job("RUNNING", "/home/other/.submitit"))
    with pytest.warns(UserWarning, match="not this sweep's"):
        ds = _run(wd)
    assert ds["v"].values.tolist() == [0.1, 0.2]
    assert path.exists()


def test_a_dir_with_no_launch_asks_nothing(tmp_path):
    """The scheduler fails closed here: a run into a dir with no launch, or
    an empty `mushin_jobs/`, asks it nothing."""
    wd = tmp_path / "s"
    (wd / "mushin_jobs").mkdir(parents=True)
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]


# submitit_local launches: a job's id is its controller's process id on the
# host that submitted it.

# A stand-in for a submitit_local job's controller: its command line holds
# what the real one's does (`python -m submitit.local._local <folder>/%j`, or
# mushin's controller script in its place), and it runs until the file its
# first argument names exists.
_HOLD = """\
import pathlib, sys, time
release = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 60
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
"""


#: What a local job's controller runs: submitit's module, and the script
#: mushin's launcher runs in its place where it copies the installed
#: submitit (`launcher._local_executor`), by its path in this checkout.
CONTROLLERS = {
    "submitit's": ["-m", "submitit.local._local"],
    "mushin's": [
        str(
            Path(mushin.__file__).parents[1]
            / "hydra_plugins/mushin_submitit/_controller.py"
        )
    ],
}


@contextlib.contextmanager
def _controller(tmp_path: Path, folder: str, runs: str = "submitit's"):
    """A running stand-in controller of jobs under ``folder``, and the file
    that ends it. It is killed and reaped on the way out."""
    release = tmp_path / f"release-{time.monotonic_ns()}"
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(release)]
        + CONTROLLERS[runs]
        + [f"{folder}/%j"]
    )
    try:
        yield proc, release
    finally:
        release.touch()
        proc.kill()
        proc.wait()


def _zombie(pid: int) -> bool:
    """Whether ``pid`` has exited and its parent has not reaped it, as the
    system reports it (the test's own reading, not mushin's)."""
    if sys.platform.startswith("linux"):
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rpartition(")")[2].split()[0] == "Z"
    out = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True)
    return out.stdout.decode().strip().startswith("Z")


def _until(condition, seconds=30) -> bool:
    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _table(monkeypatch, read) -> None:
    """Stand ``read`` in for the process table mushin reads: a dict of each
    pid's state, command line and start, or None when it cannot be read. Not
    `raising`: each test that sets it also asserts what the real table
    gives, which a renamed seam would leave in place, failing the test."""
    monkeypatch.setattr(_jobs, "_processes", read, raising=False)


def _local(
    wd: Path, pid: int, host: str | None = None, start: str | None = None
) -> Path:
    """A local launch of one job, ``pid``, with its controller's ``start``
    recorded where given (a launch an older mushin wrote has none)."""
    return launch(
        wd,
        R1,
        [(0, str(pid))],
        executor="local",
        starts={str(pid): start} if start else None,
        host=socket.gethostname() if host is None else host,
    )


@posix
@pytest.mark.parametrize("runs", CONTROLLERS)
def test_a_running_local_job_blocks(tmp_path, runs):
    wd = tmp_path / "s"
    with _controller(tmp_path, _ours(wd), runs) as (proc, _):
        path = _local(wd, proc.pid)
        with pytest.raises(ValueError, match="queued or running") as caught:
            _run(wd)
        message = str(caught.value)
        assert str(proc.pid) in message and str(path) in message
        assert _written(wd) == [] and path.exists()
    # Ended and reaped: the run goes ahead, and removes the file.
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert not path.exists()


@posix
@pytest.mark.parametrize("holder", ["another program", "another sweep"])
def test_a_pid_another_process_now_holds_does_not_block(tmp_path, holder):
    """The system gives an ended job's pid to new processes: only a process
    running submitit's controller on the launch's folder is its job. A
    sibling folder (`.submitit2`) is not the launch's."""
    wd = tmp_path / "s"
    with (
        _controller(tmp_path, _ours(wd)) as (mine, _),
        _controller(tmp_path, _ours(wd) + "2") as (sibling, _),
    ):
        path = _local(wd, mine.pid)
        with pytest.raises(ValueError, match="queued or running"):
            _run(wd)
        path.unlink()
        path = _local(wd, os.getpid() if holder == "another program" else sibling.pid)
        assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
        assert not path.exists()


@posix
def test_a_zombie_local_job_has_ended(tmp_path):
    """A job's controller that has exited stays in the process table until
    its parent reaps it, which the driver that submitted it may not do while
    it lives: it has ended."""
    wd = tmp_path / "s"
    with _controller(tmp_path, _ours(wd)) as (proc, release):
        path = _local(wd, proc.pid)
        with pytest.raises(ValueError, match="queued or running"):
            _run(wd)
        (read,), _ = _jobs.read_launches(wd)
        assert not _jobs.ended_locally(read)
        release.touch()
        assert _until(lambda: _zombie(proc.pid))
        # As `show` and `cancel` judge it, by the process's state alone.
        assert _jobs.ended_locally(read)
        assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
        assert _zombie(proc.pid)  # the run did not reap it
        assert not path.exists()


@posix
def test_a_zombie_has_ended_whatever_its_command_line_reads(tmp_path, monkeypatch):
    """The process table's state, not only its command line, says a zombie
    has ended (some systems keep a zombie's command line)."""
    wd = tmp_path / "s"
    path = _local(wd, os.getpid())
    command = f"python -m submitit.local._local {_ours(wd)}/%j"
    _table(monkeypatch, lambda pids: {os.getpid(): ("S", command, None)})
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    _table(monkeypatch, lambda pids: {os.getpid(): ("Z", command, None)})
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert not path.exists()


@posix
def test_a_controller_whose_command_line_cannot_be_read_yet_is_running(
    tmp_path, monkeypatch
):
    """A process starting its program has no command line until the kernel
    has laid out its arguments, which it does after `Popen` has returned
    (main's CI, 53ca980). The table gives None for it: what it runs cannot
    be told, so it counts as running, as any process that cannot be read."""
    wd = tmp_path / "s"
    path = _local(wd, os.getpid())
    _table(monkeypatch, lambda pids: {os.getpid(): ("R", None, None)})
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    assert path.exists()


linux = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="Linux's /proc process table"
)


def _stat(pid: int, name: str, state: str, flags: int, start: int) -> str:
    """A ``/proc/<pid>/stat`` line as Linux writes it, up to its start (the
    22nd field) and a few fields after."""
    return (
        f"{pid} ({name}) {state} 1 {pid} {pid} 0 -1 {flags} 120 0 0 0 1 2 0 0 "
        f"20 0 1 0 {start} 1000 50\n"
    )


@linux
def test_the_proc_table_reads_each_process_and_its_start(tmp_path, monkeypatch):
    """An empty command line on a live process is no command it runs: a
    kernel thread's (flag ``PF_KTHREAD``), which is no job, or a program's
    process between programs, whose command cannot be read yet. A zombie's
    is empty too, and the state says it has ended. Each process's start is
    its tick since boot, with the boot and the pid namespace the table
    numbers its pids in."""
    proc = tmp_path / "proc"
    (proc / "self" / "ns").mkdir(parents=True)
    (proc / "self" / "ns" / "pid").symlink_to("pid:[42]")
    (proc / "sys" / "kernel" / "random").mkdir(parents=True)
    (proc / "sys" / "kernel" / "random" / "boot_id").write_text("b1\n")
    controller = b"python\0-m\0submitit.local._local\0/s/.submitit/%j\0"
    entries = {
        10: (_stat(10, "python", "R", 0x400000, 110), b""),
        11: (_stat(11, "kworker/0:1", "I", 0x04208060, 111), b""),
        12: (_stat(12, "python", "Z", 0x40040C, 112), b""),
        13: (_stat(13, "python", "S", 0x400000, 113), controller),
        # A name holding `) ` is read from its last `)`.
        14: (_stat(14, "a) S (b", "S", 0x400000, 114), controller),
    }
    for pid, (stat, argv) in entries.items():
        (proc / str(pid)).mkdir()
        (proc / str(pid) / "stat").write_text(stat)
        (proc / str(pid) / "cmdline").write_bytes(argv)
    monkeypatch.setattr(_jobs, "_PROC", str(proc))
    command = "python -m submitit.local._local /s/.submitit/%j"
    P = _jobs._Process
    assert _jobs._processes([*entries, 99]) == {
        10: P("R", None, "proc:pid:[42]/b1:110"),
        11: P("I", "", "proc:pid:[42]/b1:111"),
        12: P("Z", "", "proc:pid:[42]/b1:112"),
        13: P("S", command, "proc:pid:[42]/b1:113"),
        14: P("S", command, "proc:pid:[42]/b1:114"),
    }
    assert _jobs.starts_of([13, 13, 99]) == {13: "proc:pid:[42]/b1:113"}
    # A pid namespace or a boot that cannot be read is read as such.
    (proc / "self" / "ns" / "pid").unlink()
    (proc / "sys" / "kernel" / "random" / "boot_id").unlink()
    assert _jobs.starts_of([13]) == {13: "proc:?/?:113"}
    # A line without its flags, or without its start, is not a table this
    # reads.
    for line in ("10 (python) R 1 10\n", _stat(10, "python", "R", 0, 7)[:-12]):
        (proc / "10" / "stat").write_text(line)
        assert _jobs._processes([10]) is None


@linux
def test_a_kernel_thread_is_not_a_job(tmp_path):
    """On a real table: a pid the system gave a kernel thread after the job
    ended is not the job."""
    threads = [
        int(entry.name)
        for entry in Path("/proc").iterdir()
        if entry.name.isdigit() and _kernel_thread(entry)
    ]
    if not threads:
        pytest.skip("no kernel thread is visible here (a pid namespace)")
    found = _jobs._processes(threads[:1])
    assert found is not None and found[threads[0]].command == ""
    assert not _jobs._any_alive(threads[:1], _ours(tmp_path / "s"))


def _kernel_thread(entry: Path) -> bool:
    try:
        fields = (entry / "stat").read_text().rpartition(")")[2].split()
    except OSError:
        return False  # it exited
    return bool(int(fields[6]) & 0x00200000)


@posix
@pytest.mark.parametrize("runs", CONTROLLERS)
def test_a_controller_probed_as_popen_returns_is_running(tmp_path, runs):
    """The race itself, on real processes: each stand-in controller is
    probed the moment `Popen` returns, its start read first, as the
    launcher reads it. Until its `exec` is through, a controller's command
    line reads empty, or its parent's (min-versions' CI, on 44129a5): read
    by its command line alone, a running controller was taken for an ended
    job in 21 of 300 starts on Linux. Its start is its own from its fork."""
    folder = _ours(tmp_path / "s")
    for _ in range(100):
        with _controller(tmp_path, folder, runs) as (proc, _):
            starts = _jobs.starts_of([proc.pid])
            seen = _jobs._processes([proc.pid])
            assert proc.pid in starts, seen
            assert _jobs._any_alive([proc.pid], folder, starts), seen


@posix
def test_a_controller_is_judged_by_its_start_whatever_its_command_line_reads(
    tmp_path, monkeypatch
):
    """A launch that recorded its controller's start judges the process
    holding the pid by it. The same start is the controller, running
    whatever its command line reads (its parent's while it starts, as on
    min-versions' CI); another is a process given the pid since, whatever
    it runs, as is one after a reboot; a start that cannot be read is not
    known to have ended. So judge run()'s guard and collect (by command
    line), and `show` and `cancel` (`ended_locally`)."""
    wd = tmp_path / "s"
    here = _jobs._table_context()
    path = _local(wd, os.getpid(), start=f"{here}/b1:100")
    (read,), _ = _jobs.read_launches(wd)
    assert read.cells[0].start == f"{here}/b1:100"
    parent = "python -u -c import sys;exec(eval(sys.stdin.readline()))"
    ours = f"python -m submitit.local._local {_ours(wd)}/%j"

    def holder(command, start, state="R"):
        _table(monkeypatch, lambda pids: {os.getpid(): (state, command, start)})

    def judged():
        return (
            _jobs._local_state(read, read.cells, own_command=True),
            _jobs.ended_locally(read),
        )

    for command, start in [(parent, f"{here}/b1:100"), (None, f"{here}/b1:100")]:
        holder(command, start)
        assert judged() == ("live", False)
    holder(ours, None)
    assert judged() == ("live", False)
    holder(ours, f"{here}/b1:100", "Z")
    assert judged() == ("ended", True)
    for start in (f"{here}/b1:101", f"{here}/b2:100"):
        holder(ours, start)
        assert judged() == ("ended", True)
    holder(parent, f"{here}/b1:100")
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    holder(ours, f"{here}/b1:101")
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert not path.exists()


@posix
def test_a_launch_from_another_pid_namespace_is_not_judged_here(tmp_path, monkeypatch):
    """A pid names a process of the pid namespace that numbered it, and a
    container with a namespace of its own may keep its host's name: a
    launch whose starts were read in another table than this process reads
    tells nothing of this one's processes. The run warns and goes ahead, as
    for another host's launch, and the table is not read."""
    wd = tmp_path / "s"
    path = _local(wd, os.getpid(), start="proc:pid:[1]/b1:100")
    _table(monkeypatch, lambda pids: pytest.fail(f"the table was read for {pids}"))
    (read,), _ = _jobs.read_launches(wd)
    assert _jobs._local_state(read, read.cells, own_command=True) == "unknown"
    assert not _jobs.ended_locally(read)
    with pytest.warns(UserWarning) as caught:
        assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert any(str(path) in str(w.message) for w in caught)
    assert path.exists()
    # Nor for no pids at all (a detached launch whose cells all settled).
    assert _jobs.starts_of([]) == {}


@posix
def test_ps_gives_each_process_its_start(tmp_path, monkeypatch):
    """Where there is no ``/proc`` (macOS; on Linux, here hidden), ``ps``
    gives each process's start, to the second: a controller's is the same
    before its exec and after, another's is not the job, and a zombie has
    ended."""
    if shutil.which("ps") is None:
        pytest.skip("no ps here")
    if sys.platform.startswith("linux"):
        monkeypatch.setattr(_jobs, "_PROC", str(tmp_path / "no-proc"))
    assert _jobs._table_context() == "ps"
    folder = _ours(tmp_path / "s")
    with _controller(tmp_path, folder) as (proc, release):
        starts = _jobs.starts_of([proc.pid])
        stamp = r"[A-Z][a-z]{2} [A-Z][a-z]{2} \d{1,2} \d\d:\d\d:\d\d \d{4}"
        assert re.fullmatch(f"ps/{stamp}", starts[proc.pid])
        assert _jobs._any_alive([proc.pid], folder, starts)

        def runs() -> bool:
            command = (_jobs._processes([proc.pid]) or {})[proc.pid].command
            return _jobs._runs_controller(command or "", folder)

        assert _until(runs)
        assert _jobs.starts_of([proc.pid]) == starts
        other = {proc.pid: "ps/Thu Jan 1 00:00:00 1970"}
        assert not _jobs._any_alive([proc.pid], folder, other)
        release.touch()
        assert _until(lambda: _zombie(proc.pid))
        assert not _jobs._any_alive([proc.pid], folder, starts)


def test_a_launch_file_keeps_each_jobs_start_and_refuses_a_bad_one(tmp_path):
    """A local launch's file keeps each job's controller's start, one for
    the cells of a job of several (`cells_per_job`). A start that is not a
    table's reading, or two for one job, make the file one this cannot
    read, as any field not as written does; a file an older mushin wrote
    has none."""
    wd = tmp_path / "s"
    path = launch(
        wd,
        R1,
        [(0, "11"), (1, "11"), (2, "12")],
        executor="local",
        starts={"11": "ps/a", "12": "ps/b"},
    )
    (read,), bad = _jobs.read_launches(wd)
    assert [c.start for c in read.cells] == ["ps/a", "ps/a", "ps/b"] and bad == []
    data = json.loads(path.read_text(encoding="utf-8"))
    first, second = data["cells"][:2]
    for cells in (
        [{**first, "start": 11}],
        [{**first, "start": "no table"}],
        [first, {**second, "start": "ps/c"}],
    ):
        path.write_text(json.dumps({**data, "cells": cells}), encoding="utf-8")
        assert _jobs.read_launches(wd) == ([], [path])
    del first["start"]
    path.write_text(json.dumps({**data, "cells": [first]}), encoding="utf-8")
    assert _jobs.read_launches(wd)[0][0].cells[0].start is None


@contextlib.contextmanager
def _exited(tmp_path: Path):
    """A stand-in controller that has exited and that this process has not
    reaped: a zombie, whose pid no other process can take meanwhile."""
    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    try:
        assert _until(lambda: _zombie(proc.pid))
        yield proc
    finally:
        proc.wait()


@posix
def test_a_launch_its_driver_still_waits_on_has_not_ended(tmp_path):
    """Its jobs' processes have all exited, but its driver, still in its
    wait, holds the lock on the launch's marker: the launch is not a killed
    driver's, so `show` reads it and `cancel` keeps it. The marker goes
    with the wait, however the wait ends."""
    wd = tmp_path / "s"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        marker = _jobs.waiting_path(path)
        assert marker.parent == path.parent and marker.name.endswith(".waiting")
        assert _jobs.ended_locally(read)
        with _jobs.waiting_on(path):
            assert marker.exists()
            # Not a launch file: read_launches reads the launch alone.
            assert _jobs.read_launches(wd) == ([read], [])
            assert not _jobs.ended_locally(read)
            with pytest.warns(UserWarning, match="process ids"):
                assert mushin.cancel(wd) == []
            assert path.exists()
        assert not marker.exists() and _jobs.ended_locally(read)
        with pytest.raises(KeyboardInterrupt), _jobs.waiting_on(path):
            assert not _jobs.ended_locally(read)
            raise KeyboardInterrupt
        assert not marker.exists() and _jobs.ended_locally(read)
        # With no launch file, nothing is held or made.
        with _jobs.waiting_on(None):
            assert sorted(p.name for p in path.parent.iterdir()) == [path.name]


_HOLD_MARKER = """\
import pathlib, sys, time
from mushin import _jobs
with _jobs.waiting_on(sys.argv[1]):
    pathlib.Path(sys.argv[2]).touch()
    time.sleep(60)
"""


@posix
def test_a_killed_drivers_marker_does_not_keep_its_launch(tmp_path):
    """A driver killed in its wait (SIGKILL: no `finally` runs) leaves its
    marker, but the system released its lock: the launch has ended once its
    jobs have, and removing the launch removes the marker too."""
    wd = tmp_path / "s"
    ready = tmp_path / "ready"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        driver = subprocess.Popen(
            [sys.executable, "-c", _HOLD_MARKER, str(path), str(ready)]
        )
        try:
            assert _until(ready.exists)
            assert not _jobs.ended_locally(read)
        finally:
            driver.kill()
            driver.wait()
        marker = _jobs.waiting_path(path)
        assert marker.exists() and _jobs.ended_locally(read)
        _jobs.forget_launch(path)
        assert not path.exists() and not marker.exists()


@posix
def test_a_marker_that_cannot_be_locked_is_not_left(tmp_path, monkeypatch):
    """Where the marker cannot be locked (a filesystem without locks), or
    `fcntl` is missing (Windows), the driver holds nothing and leaves no
    marker: the launch is read by its jobs alone, as before the marker."""
    import types

    def refused(fd, operation):
        raise OSError(37, "No locks available")

    wd = tmp_path / "s"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        marker = _jobs.waiting_path(path)
        no_locks = types.SimpleNamespace(flock=refused, LOCK_EX=2, LOCK_SH=1, LOCK_NB=4)
        for fcntl in (no_locks, None):
            monkeypatch.setattr(_jobs, "fcntl", fcntl)
            with _jobs.waiting_on(path):
                assert not marker.exists() and _jobs.ended_locally(read)

        # Interrupted while it waits for the lock: no marker is left either.
        def interrupted(fd, operation):
            raise KeyboardInterrupt

        monkeypatch.setattr(
            _jobs, "fcntl", types.SimpleNamespace(flock=interrupted, LOCK_EX=2)
        )
        with pytest.raises(KeyboardInterrupt), _jobs.waiting_on(path):
            pass
        assert not marker.exists()


def _posix_locks(monkeypatch) -> None:
    """`flock` as Linux's NFS and CIFS clients emulate it: a POSIX lock on
    the whole file (`fcntl.lockf`), which belongs to the process, not to the
    open descriptor, and goes when the process closes any descriptor of the
    file."""
    import fcntl
    import types

    monkeypatch.setattr(
        _jobs,
        "fcntl",
        types.SimpleNamespace(
            flock=fcntl.lockf,
            LOCK_EX=fcntl.LOCK_EX,
            LOCK_SH=fcntl.LOCK_SH,
            LOCK_NB=fcntl.LOCK_NB,
        ),
    )


# Exits 3 when another process holds a POSIX lock on the file it is given.
_POSIX_PROBE = """\
import fcntl, os, sys
fd = os.open(sys.argv[1], os.O_RDONLY)
try:
    fcntl.lockf(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
except OSError:
    sys.exit(3)
"""


def _held_for_another_process(marker: Path) -> bool:
    probe = subprocess.run([sys.executable, "-c", _POSIX_PROBE, str(marker)])
    assert probe.returncode in (0, 3), probe
    return probe.returncode == 3


@posix
def test_a_drivers_own_check_finds_its_marker_held_where_locks_are_posix(
    tmp_path, monkeypatch
):
    """Where `flock` is emulated with POSIX locks (`_posix_locks`), a check
    from the driver's own process, or a thread of it (a `show` in the
    notebook whose sweep runs in a thread), finds the driver's marker held,
    and leaves it held for every other process.

    Regression: found in an audit of the launchers: the check asked the
    lock, which a POSIX lock grants to the process holding it, so it read
    the marker free (and `show` the launch ended); and its closing of the
    marker released the driver's lock, so every other process then read it
    free too."""
    import threading

    _posix_locks(monkeypatch)
    wd = tmp_path / "s"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        marker = _jobs.waiting_path(path)
        with _jobs.waiting_on(path):
            assert _held_for_another_process(marker)
            assert not _jobs.ended_locally(read)
            seen = []
            thread = threading.Thread(
                target=lambda: seen.append(_jobs.ended_locally(read))
            )
            thread.start()
            thread.join()
            assert seen == [False]
            assert _held_for_another_process(marker)
        assert not marker.exists() and _jobs.ended_locally(read)


_HOLD_MARKER_POSIX = """\
import fcntl, pathlib, sys, time, types
from mushin import _jobs
_jobs.fcntl = types.SimpleNamespace(
    flock=fcntl.lockf, LOCK_EX=fcntl.LOCK_EX, LOCK_SH=fcntl.LOCK_SH,
    LOCK_NB=fcntl.LOCK_NB,
)
with _jobs.waiting_on(sys.argv[1]):
    pathlib.Path(sys.argv[2]).touch()
    time.sleep(60)
"""


@posix
def test_another_process_finds_a_waiting_drivers_marker_held_where_locks_are_posix(
    tmp_path, monkeypatch
):
    """Where `flock` is emulated with POSIX locks, a check from another
    process than the driver's asks the lock, which tells: held while the
    driver waits, free once it is killed."""
    _posix_locks(monkeypatch)
    wd = tmp_path / "s"
    ready = tmp_path / "ready"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        driver = subprocess.Popen(
            [sys.executable, "-c", _HOLD_MARKER_POSIX, str(path), str(ready)]
        )
        try:
            assert _until(ready.exists)
            assert not _jobs.ended_locally(read)
            assert not _jobs.ended_locally(read)  # the check let go of nothing
        finally:
            driver.kill()
            driver.wait()
        assert _jobs.waiting_path(path).exists() and _jobs.ended_locally(read)


def _returns_within(function, seconds: float):
    """What ``function`` returns, run in a thread; fails the test when it
    has not returned within ``seconds``."""
    import threading

    out = []
    thread = threading.Thread(target=lambda: out.append(function()), daemon=True)
    thread.start()
    thread.join(seconds)
    assert out, f"still running after {seconds} s"
    return out[0]


@posix
def test_a_lock_server_that_does_not_answer_holds_nothing_up(tmp_path, monkeypatch):
    """On a network filesystem a lock is a request to its lock server, which
    may never answer (a lock daemon that died), whatever ``LOCK_NB`` says.
    A check then says the driver may still wait, and a driver waits on its
    jobs without a marker, each within `_LOCK_TIMEOUT_S`.

    Regression: found in an audit of the launchers: both waited on the
    lock with no bound, the driver before it waited on any job."""
    import threading
    import types

    answers = threading.Event()

    def unanswered(fd, operation):
        answers.wait(60)

    monkeypatch.setattr(_jobs, "_LOCK_TIMEOUT_S", 0.5)
    wd = tmp_path / "s"
    with _exited(tmp_path) as proc:
        path = _local(wd, proc.pid)
        (read,), _ = _jobs.read_launches(wd)
        marker = _jobs.waiting_path(path)
        marker.touch()  # a driver's, locked before the server went
        monkeypatch.setattr(
            _jobs,
            "fcntl",
            types.SimpleNamespace(flock=unanswered, LOCK_EX=2, LOCK_SH=1, LOCK_NB=4),
        )
        try:
            assert _returns_within(lambda: _jobs.ended_locally(read), 10) is False
            marker.unlink()

            def wait_on_jobs():
                with _jobs.waiting_on(path):
                    return marker.exists()

            assert _returns_within(wait_on_jobs, 10) is False
            assert not marker.exists()
        finally:
            answers.set()


@posix
def test_a_process_table_that_cannot_be_read_counts_as_running(tmp_path, monkeypatch):
    """A pid that exists, but whose process cannot be read, is not known to
    have ended."""
    wd = tmp_path / "s"
    path = _local(wd, os.getpid())
    _table(monkeypatch, lambda pids: None)
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    monkeypatch.undo()
    fail_closed(monkeypatch)
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]  # this process is not a job
    assert not path.exists()


@posix
def test_a_local_launch_from_another_host_warns_and_runs(tmp_path, monkeypatch):
    """A local job's pid means something only on the host that submitted
    it: elsewhere the run warns and goes ahead, and the file stays."""
    wd = tmp_path / "s"
    command = f"python -m submitit.local._local {_ours(wd)}/%j"
    _table(monkeypatch, lambda pids: {os.getpid(): ("S", command, None)})
    here = _local(wd, os.getpid())
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    here.unlink()
    path = _local(wd, os.getpid(), host=socket.gethostname() + "-other")
    with pytest.warns(UserWarning, match="-other") as caught:
        assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert any(str(path) in str(w.message) for w in caught)
    assert path.exists()


@posix
def test_show_and_cancel_count_a_zombie_as_ended(tmp_path, monkeypatch):
    """The process-table state is shared: `show` no longer lists the cells
    of a local launch whose jobs are zombies, and `cancel` removes it."""
    wd = tmp_path / "s"
    command = "python -m submitit.local._local /elsewhere/%j"
    path = _local(wd, os.getpid())
    _table(monkeypatch, lambda pids: {os.getpid(): ("S", command, None)})
    assert [r["status"] for r in mushin.show(wd).rows] == ["queued"]
    _table(monkeypatch, lambda pids: {os.getpid(): ("Z", command, None)})
    assert mushin.show(wd).rows == []
    mushin.cancel(wd)
    assert not path.exists()


def test_a_scheduler_that_times_out_is_not_asked_again(tmp_path, slurm):
    """One scontrol timeout already refuses the run: the other launches'
    arrays are not asked about too, each with its own wait (#410)."""
    wd = tmp_path / "s"
    first = launch(wd, R1, [(0, "100")])
    second = launch(wd, R2, [(1, "200")])
    slurm.jobs["100"] = subprocess.TimeoutExpired([SCONTROL], 10)
    slurm.jobs["200"] = shown(job("RUNNING", _ours(wd), job="200"))
    with pytest.raises(RuntimeError, match="could not tell") as caught:
        _run(wd)
    assert slurm.asked == ["100"]
    assert str(first) in str(caught.value) and str(second) in str(caught.value)


def test_a_job_slurm_could_not_launch_has_ended(tmp_path, slurm):
    """LAUNCH_FAILED is an end state (SLURM 20.11 and later): the run goes
    ahead, as for any ended job (#410)."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = shown(job("LAUNCH_FAILED", _ours(wd)))
    _run(wd)
    assert not path.exists()


def test_a_record_does_not_end_a_job_of_several_tasks(tmp_path, slurm):
    """Each task of a job of several tasks writes the cell's record: one
    task's end is not the job's, so the job is asked about (#410)."""
    wd = tmp_path / "s"
    launch(wd, R1, [(0, "100")], tasks=2)
    _record(wd, "0", run=R1, status="completed", num=0, job_id="100")
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    assert slurm.asked == ["100"]


@posix
def test_a_record_does_not_end_a_job_of_several_cells(tmp_path):
    """The cells of a job of several (`cells_per_job`) share its job id, so
    one cell's recorded end is not the job's: the job runs its other cells
    after it, and a run into the dir would write them too. Each cell's own
    record (by its number) ends it, as `show` reads them.

    Regression: a record naming the shared job id ended every cell of the
    job, so a second run went ahead while the first one's job still ran,
    and the job's later cells overwrote the second run's."""
    wd = tmp_path / "s"
    with _controller(tmp_path, _ours(wd)) as (proc, _):
        pid = str(proc.pid)
        path = launch(
            wd,
            R1,
            [(0, pid), (1, pid)],
            executor="local",
            host=socket.gethostname(),
        )
        _record(wd, "0", run=R1, status="completed", num=0, job_id=pid)
        with pytest.raises(ValueError, match="queued or running") as caught:
            _run(wd)
        assert pid in str(caught.value) and path.exists()
        # Both cells' ends recorded: the launch is over, its process or not.
        _record(wd, "1", run=R1, status="completed", num=1, job_id=pid)
        assert _jobs.refuse_live_launches(wd) == [path]


def test_with_no_scontrol_one_cells_end_does_not_end_its_shared_job(
    tmp_path, slurm, monkeypatch
):
    """Where SLURM cannot be asked, a job of several cells is over only
    when each of its cells has recorded its end: until then the run warns
    that it could not check the job, as for any job it cannot ask about."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100"), (1, "100")])
    _record(wd, "0", run=R1, status="completed", num=0, job_id="100")
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    with pytest.warns(UserWarning, match="100"):
        assert _jobs.refuse_live_launches(wd) == []
    assert path.exists()
    _record(wd, "1", run=R1, status="completed", num=1, job_id="100")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _jobs.refuse_live_launches(wd) == [path]


@pytest.mark.parametrize(
    "edit",
    [
        pytest.param(lambda d: d.update(executor={"x": 1}), id="executor-dict"),
        pytest.param(lambda d: d.update(executor=["local"]), id="executor-list"),
        pytest.param(
            lambda d: d["settled"][0].update(value=["skipped"]), id="settled-list"
        ),
    ],
)
def test_a_launch_file_with_an_unhashable_field_is_one_it_cannot_read(tmp_path, edit):
    """A field of a type no launch file holds (a dict or a list where a
    name belongs) makes the file one this cannot read, as any field not as
    written does.

    Regression: such a field was looked up in a set of names, which raised
    a TypeError from every reader of launch files (`show`, `cancel` and the
    check `run()` makes) instead of naming the file."""
    path = _jobs.record_launch(
        tmp_path,
        run_id=R1,
        executor="slurm",
        folder=str(tmp_path / ".submitit"),
        clusters=None,
        host="login1",
        depth=1,
        cells=[_jobs.LaunchCell(0, "100", {"lr": 0.1})],
        settled=[_jobs.SettledCell(1, ("lr=0.2",), "skipped")],
    )
    assert len(_jobs.read_launches(tmp_path)[0]) == 1
    data = json.loads(path.read_text(encoding="utf-8"))
    edit(data)
    path.write_text(json.dumps(data), encoding="utf-8")
    assert _jobs.read_launches(tmp_path) == ([], [path])


def test_a_launch_file_keeps_its_jobs_task_count(tmp_path):
    """Written and read back; a file from before the field reads as one task."""
    import json

    path = _jobs.record_launch(
        tmp_path,
        run_id=R1,
        executor="slurm",
        folder=str(tmp_path / ".submitit"),
        clusters=None,
        host="login1",
        depth=1,
        cells=[_jobs.LaunchCell(0, "100", {"lr": 0.1})],
        tasks=4,
    )
    (read,), _ = _jobs.read_launches(tmp_path)
    assert read.tasks == 4
    data = json.loads(path.read_text())
    del data["tasks"]
    path.write_text(json.dumps(data))
    (read,), _ = _jobs.read_launches(tmp_path)
    assert read.tasks == 1


def test_a_requeued_job_is_asked_about_whatever_its_cell_records(tmp_path, slurm):
    """A job preempted after its cell recorded its end can be requeued, and
    run the cell again: SLURM, not the record, says whether it has ended
    (#410)."""
    wd = tmp_path / "s"
    launch(wd, R1, [(0, "100")])
    _record(wd, "0", run=R1, status="completed", num=0, job_id="100")
    slurm.jobs["100"] = shown(job("PENDING", _ours(wd)))
    with pytest.raises(ValueError, match="queued or running"):
        _run(wd)
    assert slurm.asked == ["100"]


def test_with_no_scontrol_a_recorded_end_ends_the_job(tmp_path, slurm, monkeypatch):
    """Where SLURM cannot be asked, a cell's recorded end is the best word on
    its job: a launch whose cells all recorded theirs is over, with no
    warning (#410)."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")])
    _record(wd, "0", run=R1, status="completed", num=0, job_id="100")
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _run(wd)
    assert not path.exists()


def test_an_interpolated_working_dir_is_checked_where_it_resolves(
    tmp_path, slurm, monkeypatch
):
    """`working_dir="${oc.env:...}"` names the dir Hydra writes to, not its
    text: the launches there are checked (#410)."""
    wd = tmp_path / "s"
    launch(wd, R1, [(0, "100")])
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    monkeypatch.setenv("MUSHIN_TEST_SWEEP", str(wd))
    with pytest.raises(ValueError, match="queued or running"):
        _task.run(lr=multirun([0.1, 0.2]), working_dir="${oc.env:MUSHIN_TEST_SWEEP}")


# A run submitted with `wait=False` and not yet collected (#345): a run that
# went ahead would replace its multirun.yaml, and collect could no longer
# find it. Its jobs refuse a run while they live, as any launch's do, and
# the message says to collect them.


def test_a_detached_runs_live_jobs_say_to_collect(tmp_path, slurm):
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")], detached=True)
    slurm.jobs["100"] = shown(job("RUNNING", _ours(wd)))
    with pytest.raises(ValueError, match=r"mushin\.collect") as caught:
        _run(wd)
    assert str(path) in str(caught.value)
    assert _written(wd) == [] and path.exists()


def test_a_detached_launch_no_scontrol_can_check_refuses(tmp_path, slurm, monkeypatch):
    """Where SLURM cannot be asked, a launch a driver waited on warns and
    the run goes ahead (`test_an_unknown_scheduler_warns_and_runs`); a
    detached one refuses it."""
    wd = tmp_path / "s"
    path = launch(wd, R1, [(0, "100")], detached=True)
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    with pytest.raises(RuntimeError, match=r"mushin\.collect") as caught:
        _run(wd)
    assert str(path) in str(caught.value) and "no scontrol" in str(caught.value)
    assert _written(wd) == [] and path.exists()


@posix
def test_a_detached_local_launch_of_another_host_refuses(tmp_path):
    """A local launch of another host cannot be checked here: a waited one
    warns (`test_a_local_launch_from_another_host_warns_and_runs`), a
    detached one refuses the run."""
    wd = tmp_path / "s"
    path = launch(
        wd,
        R1,
        [(0, str(os.getpid()))],
        executor="local",
        host="elsewhere",
        detached=True,
    )
    with pytest.raises(RuntimeError, match="'elsewhere'") as caught:
        _run(wd)
    assert "mushin.collect" in str(caught.value) and str(path) in str(caught.value)
    assert _written(wd) == [] and path.exists()


def test_a_detached_launch_whose_cells_all_settled_is_over(tmp_path):
    """A batch whose cells all needed no job names none: nothing to wait
    for, and the run that goes ahead removes it."""
    wd = tmp_path / "s"
    path = _jobs.record_launch(
        wd,
        run_id=R1,
        executor="slurm",
        folder=_ours(wd),
        clusters=None,
        host="login1",
        depth=1,
        cells=[],
        detached=True,
        submitit_folder=_ours(wd) + "/%j",
        settled=[_jobs.SettledCell(0, ("lr=0.1",), "skipped")],
    )
    assert mushin.show(wd).rows == []
    assert mushin.cancel(wd) == [] and path.exists()
    assert _run(wd)["v"].values.tolist() == [0.1, 0.2]
    assert not path.exists()
