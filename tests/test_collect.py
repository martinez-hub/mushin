# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`run(..., wait=False)` submits a sweep and returns; `mushin.collect`
builds its dataset once the jobs have ended (#345).

These tests run no job. They check what `run()` refuses before it writes
anything, and how collect judges a launch's jobs before it reads any: a
SLURM job by submitit's own `sacct` reader (its command faked here, as
SLURM would print), a `submitit_local` job by its process. A launch whose
jobs have all ended goes on to its jobs' submission files, which these
tests do not write, so collect stops there, having written nothing.
Running jobs are in tests/test_submitit_local.py."""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import json
import re
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
from hydra_zen import make_config

import mushin
from _scheduler import PURGED, SACCTMGR, fail_closed, fake_slurm, job, shown
from mushin import _jobs, multirun
from mushin.workflows import (
    MultiRunMetricsWorkflow,
    _mushin_launchers_available,
    _TaskRunner,
)

R = "d" * 32  # the run id of the hand-written sweeps below

posix = pytest.mark.skipif(
    sys.platform == "win32", reason="a pid is probed on POSIX only"
)
needs_launchers = pytest.mark.skipif(
    not _mushin_launchers_available(), reason="needs the `slurm` extra"
)


@pytest.fixture(autouse=True)
def _no_scheduler(monkeypatch):
    # Collect asks SLURM through submitit's sacct reader, and `_jobs._run`
    # only about a job sacct says is PREEMPTED (`_jobs.slurm_ended`), which
    # the tests of that state set up (`fake_slurm`).
    fail_closed(monkeypatch)


@mushin.sweep
def _task(lr):
    return dict(v=float(lr))


@mushin.sweep
def _waits(lr, wait):
    """A task with a parameter of its own named `wait`."""
    return dict(v=float(lr) * wait)


@mushin.sweep
def _keeps_wait(lr, wait):
    """A task with a `wait` of its own, of any type."""
    return dict(v=float(lr))


class _WaitField(MultiRunMetricsWorkflow):
    """Its config has a field named `wait` (`make_config(wait=1)`)."""

    @staticmethod
    def task(lr):
        return dict(v=float(lr))


class _PreTaskWaits(MultiRunMetricsWorkflow):
    """Its pre_task has a parameter named `wait`."""

    @staticmethod
    def pre_task(wait):
        pass

    @staticmethod
    def task(lr):
        return dict(v=float(lr))


# What run(wait=False) refuses, before anything is written.


@pytest.mark.parametrize(
    "kwargs, match",
    [
        pytest.param({}, "launcher=", id="default launcher"),
        pytest.param({"launcher": "joblib"}, "launcher=", id="joblib"),
        pytest.param(
            {"launcher": "submitit_local", "working_dir": None},
            "working_dir",
            id="no working_dir",
            marks=needs_launchers,
        ),
        pytest.param(
            {
                "launcher": "submitit_local",
                "working_dir": "${hydra:runtime.output_dir}/s",
            },
            "working_dir",
            id="working_dir only each job resolves",
            marks=needs_launchers,
        ),
        pytest.param(
            {"launcher": "submitit_local", "sweeper": "nevergrad"},
            "sweeper",
            id="sweeper",
            marks=needs_launchers,
        ),
        pytest.param(
            {"launcher": "submitit_local", "overrides": ["hydra/sweeper=optuna"]},
            "sweeper",
            id="raw sweeper",
            marks=needs_launchers,
        ),
    ],
)
def test_wait_false_is_refused_where_nothing_could_collect(
    tmp_path, monkeypatch, kwargs, match
):
    monkeypatch.chdir(tmp_path)  # Hydra's default dir, for the case with none
    wd = tmp_path / "s"
    sweep = {"lr": multirun([0.1, 0.2]), "working_dir": str(wd), "wait": False}
    with pytest.raises(ValueError, match=match):
        _task.run(**{**sweep, **kwargs})
    assert sorted(p.name for p in tmp_path.iterdir()) == []


def test_wait_must_be_a_bool(tmp_path):
    wd = tmp_path / "s"
    with pytest.raises(TypeError, match="`wait` must be True or False"):
        _task.run(lr=multirun([0.1]), working_dir=str(wd), wait="no")
    assert not wd.exists()


@pytest.mark.parametrize(
    "sweep",
    [
        pytest.param(_waits, id="task parameter"),
        pytest.param(_PreTaskWaits(), id="pre_task parameter"),
        pytest.param(_WaitField(make_config(wait=1)), id="config field"),
    ],
)
def test_wait_is_refused_where_it_names_the_tasks_own_value(tmp_path, sweep):
    """`wait` became run()'s own parameter: a value meant for the task's
    `wait` is refused, not taken as run()'s, and the message says how to
    pass it now."""
    wd = tmp_path / "s"
    # True first: a bool passes run()'s type check, so only the refusal
    # stops it.
    for wait in (True, 2):
        with pytest.raises(ValueError, match=re.escape('overrides=["++wait=')):
            sweep.run(lr=multirun([1.0]), wait=wait, working_dir=str(wd))
    assert not wd.exists()
    # The migration: the job's `wait` as an override.
    sweep.run(lr=multirun([1.0]), overrides=["++wait=2"], working_dir=str(wd))
    workflow = getattr(sweep, "workflow", sweep)
    assert [cfg["wait"] for cfg in workflow.cfgs] == [2]


def test_a_hydra_zen_multirun_for_wait_is_refused_with_mushins_override(tmp_path):
    """hydra-zen's `multirun` given as `wait` is advised as the `choice()`
    sweep run() writes for its own, not as a list, with the deprecation
    the other keywords give."""
    import hydra_zen

    wd = tmp_path / "s"
    with (
        pytest.warns(DeprecationWarning, match="mushin.multirun"),
        pytest.raises(ValueError, match=re.escape("++wait=choice(1,2)")),
    ):
        _waits.run(
            lr=multirun([1.0]), wait=hydra_zen.multirun([1, 2]), working_dir=str(wd)
        )
    assert not wd.exists()


@pytest.mark.parametrize(
    "wait, received",
    [
        pytest.param(2, [2], id="int"),
        pytest.param(None, [None], id="None"),
        pytest.param("a,b", ["a,b"], id="string"),
        pytest.param('say "hi" in C:\\data', ['say "hi" in C:\\data'], id="quotes"),
        pytest.param(multirun([0.5, 2.0]), [0.5, 2.0], id="multirun"),
    ],
)
def test_the_wait_hint_passes_the_value_as_run_would(tmp_path, wait, received):
    """The override the refusal suggests, pasted as written, gives the task
    the value run(wait=...) was given: written as run() writes a keyword's
    value (a string quoted, a `multirun` swept), not as its text, which
    gave a string "None", split "a,b", and swept nothing (review of #414)."""
    wd = tmp_path / "s"
    with pytest.raises(ValueError, match=re.escape('overrides=["++wait=')) as info:
        _keeps_wait.run(lr=multirun([1.0]), wait=wait, working_dir=str(wd))
    written = re.search(r"`overrides=(\[.*\])`", str(info.value)).group(1)
    _keeps_wait.run(
        lr=multirun([1.0]), overrides=ast.literal_eval(written), working_dir=str(wd)
    )
    assert [cfg["wait"] for cfg in _keeps_wait.workflow.cfgs] == received


def test_a_runner_pickled_by_an_earlier_mushin_waits():
    """A runner unpickled from a job queued before the fields existed
    neither leaves its jobs to collect nor carries a run's lineage."""
    runner = _TaskRunner.__new__(_TaskRunner)
    runner.__setstate__({"max_total_seconds": None})
    assert runner.detached is False and runner.lineage is None


# The runner's fields in mushin 0.16.0, the last release before
# `_TaskRunner.__setstate__` gave the fields added since then a default
# (#271): a submitit job it queued may start after an upgrade.
_RUNNER_FIELDS_0_16 = {
    "_budget_rank_warned",
    "_deadline",
    "base_provenance",
    "cache_dir",
    "code_hash",
    "inject_resume",
    "max_total_seconds",
    "on_error",
    "pre_task",
    "prior_manifest",
    "sampled_indices",
    "swept_names",
    "task",
}


def test_a_runner_pickled_by_mushin_0_16_has_every_field_a_runner_has():
    """Unpickled from only the fields 0.16.0 pickled, a runner holds every
    field one built now holds, so a field added without a default fails
    here, not in a queued job, after its task has run (as `returns_metrics`
    did: a cell whose task had returned raised AttributeError)."""
    runner = _TaskRunner(
        task=None,
        pre_task=None,
        swept_names=(),
        base_provenance={},
        on_error="raise",
        inject_resume=False,
        prior_manifest=None,
        returns_metrics=True,
    )
    state = {k: v for k, v in vars(runner).items() if k in _RUNNER_FIELDS_0_16}
    state["_deadline"] = None
    old = _TaskRunner.__new__(_TaskRunner)
    old.__setstate__(state)
    assert sorted(set(vars(runner)) - set(vars(old))) == []
    assert old.returns_metrics is False


# Collect with nothing pending: the reload's view, and nothing written.


def _files(wd: Path) -> dict:
    return {p: p.stat().st_mtime_ns for p in wd.rglob("*") if p.is_file()}


def test_collect_with_nothing_pending_reloads_and_writes_nothing(tmp_path):
    wd = tmp_path / "s"
    ds = _task.run(lr=multirun([0.1, 0.2]), working_dir=str(wd))
    before = _files(wd)
    again = mushin.collect(wd)
    assert again["v"].values.tolist() == ds["v"].values.tolist()
    assert _files(wd) == before
    assert "collect" in mushin.__all__


def test_collect_needs_a_sweep_dir(tmp_path):
    with pytest.raises(FileNotFoundError):
        mushin.collect(tmp_path / "nope")
    with pytest.raises(FileNotFoundError, match="multirun.yaml"):
        mushin.collect(tmp_path)


# A detached launch, written by hand: run R's sweep over `lr`, its cells
# each sent to a job, none of whose submission files exist.


def _detached(
    wd: Path, cells, *, executor="slurm", host="login1", detached=True, clusters=None
):
    """``wd`` as a `run(wait=False)` leaves it before collect: the sweep's
    multirun.yaml naming run R, and a launch file naming ``cells``
    (``(num, job_id)``), sent to SLURM ``clusters`` (None: the default
    one)."""
    wd.mkdir(parents=True, exist_ok=True)
    # The jobs' folder, as submitit makes it on submission.
    (wd / ".submitit").mkdir(exist_ok=True)
    nums = [n for n, _ in cells]
    values = ",".join(str(n / 10) for n in range(max(nums) + 1))
    (wd / "multirun.yaml").write_text(
        "hydra:\n"
        "  sweeper:\n"
        "    _target_: hydra._internal.core_plugins.basic_sweeper.BasicSweeper\n"
        "  job:\n"
        f"    mushin_run_id: '{R}'\n"
        "  overrides:\n"
        "    task:\n"
        f"    - lr=choice({values})\n",
        encoding="utf-8",
    )
    return _jobs.record_launch(
        wd,
        run_id=R,
        executor=executor,
        folder=str(wd / ".submitit"),
        clusters=clusters,
        host=host,
        depth=1,
        cells=[
            _jobs.LaunchCell(n, j, {"lr": n / 10}, overrides=(f"lr={n / 10}",))
            for n, j in cells
        ],
        detached=detached,
        submitit_folder=str(wd / ".submitit" / "%j"),
        # As the launcher records it: only for a detached launch.
        sweep_dir=str(wd.resolve()) if detached else None,
    )


def _untouched(wd: Path) -> list[str]:
    """What is in ``wd``: only what `_detached` wrote, for a collect that
    must write nothing."""
    return sorted(p.name for p in wd.iterdir() if p.name != ".submitit")


@pytest.fixture
def sacct(monkeypatch):
    """submitit's own sacct reader, its command answering from ``table``
    (job id -> state) as SLURM prints it; ``table["fail"] = True`` makes
    the command fail, as where sacct is missing. ``table["on"]`` holds the
    jobs of other clusters (cluster -> job id -> state), which sacct lists
    only when its ``--clusters`` names theirs, cluster by cluster (so an
    id two of them hold is listed twice), and then lists no job of the
    default cluster. A fresh watcher, so no state carries over from
    another test."""
    slurm = pytest.importorskip("submitit.slurm.slurm")
    from submitit.core import core

    monkeypatch.setattr(slurm.SlurmJob, "watcher", slurm.SlurmInfoWatcher(delay_s=600))
    # No wait for a result file that never comes: these jobs wrote none.
    monkeypatch.setattr(core.Job, "_results_timeout_s", 0)
    table: dict = {}

    def command(self):
        if table.get("fail"):
            return [sys.executable, "-c", "raise SystemExit(1)"]
        here = {job: state for job, state in table.items() if job != "on"}
        script = (
            "import sys\n"
            f"rows, on = {here!r}, {table.get('on', {})!r}\n"
            # The options the launcher's reader adds after submitit's.
            "asked = [a[11:] for a in sys.argv[1:] if a.startswith('--clusters=')]\n"
            "rows = list(rows.items())\n"
            "if asked:\n"
            "    rows = [row for name in asked[-1].split(',')\n"
            "            for row in on.get(name, {}).items()]\n"
            "sys.stdout.write('JobID|State|NodeList\\n' + ''.join(\n"
            "    f'{job}|{state}|n1\\n' for job, state in rows))\n"
        )
        return [sys.executable, "-c", script]

    monkeypatch.setattr(slurm.SlurmInfoWatcher, "_make_command", command)
    return table


@needs_launchers
@pytest.mark.parametrize(
    "state", ["PENDING", "RUNNING", "REQUEUED", "SUSPENDED", "REQUEUE_HOLD"]
)
def test_collect_refuses_while_a_slurm_job_has_not_ended(tmp_path, sacct, state):
    """SUSPENDED is not an end, though submitit's own `done()` takes it
    for one: collect counts only SLURM's end states, so it never records
    a live job's cell. (PREEMPTED: the tests below.)"""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1")])
    sacct.update({"100_0": "COMPLETED", "100_1": state})
    with pytest.raises(RuntimeError, match="not ended") as caught:
        mushin.collect(wd)
    assert f"1 of 2 jobs ({state}: 1)" in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_refuses_when_sacct_gives_no_answer(tmp_path, sacct, monkeypatch):
    """A job sacct does not list, which the controller lists as running, has
    not ended: collect refuses, naming sacct and scontrol."""
    wd = tmp_path / "s"
    _detached(wd, [(0, "100_0")])
    sacct["fail"] = True
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100"] = shown(job("RUNNING", str(wd / ".submitit"), task=0))
    with pytest.raises(RuntimeError, match="UNKNOWN") as caught:
        mushin.collect(wd)
    assert "sacct" in str(caught.value) and "scontrol" in str(caught.value)
    assert slurm.asked == ["100"]
    assert _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_takes_a_job_neither_sacct_nor_the_controller_lists_as_ended(
    tmp_path, sacct, monkeypatch
):
    """A task of an array cancelled while it was pending is in no record of
    SLURM's: sacct does not list it, and the controller no longer holds it
    among the array's tasks. It has ended: collect goes on to its submission
    file (not written here).

    Regression: found on a single-node SLURM (#419): such a job read
    UNKNOWN for good, so collect refused its run forever, and a waiting
    driver waited on it forever."""
    wd = tmp_path / "s"
    _detached(wd, [(0, "100_0"), (1, "100_1"), (2, "100_2")])
    sacct.update({"100_0": "COMPLETED", "100_2": "COMPLETED"})
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100"] = shown(job("COMPLETED", str(wd / ".submitit"), task=2))
    with pytest.raises(RuntimeError) as caught:
        mushin.collect(wd)
    assert "_submitted.pkl" in str(caught.value)
    assert slurm.asked == ["100"]


@needs_launchers
@pytest.mark.parametrize(
    "state",
    ["COMPLETED", "FAILED", "OUT_OF_MEMORY", "CANCELLED by 1000", "TIMEOUT"],
)
def test_an_ended_slurm_job_is_collected(tmp_path, sacct, state):
    """A job SLURM says has ended, with or without a result, passes the
    check: collect goes on to its submission file (not written here), and
    stops there with nothing written."""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1")])
    sacct.update({"100_0": "COMPLETED", "100_1": state})
    with pytest.raises(RuntimeError, match="_submitted.pkl") as caught:
        mushin.collect(wd)
    assert "not ended" not in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_counts_a_job_of_several_cells_once(tmp_path, sacct):
    """A job of several cells (`cells_per_job`, #348) names one id for each
    of its cells: collect rebuilds it once, asks sacct about it once, and
    counts it once among the run's jobs."""
    from mushin._collect import _plugin

    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1"), (2, "100_1")])
    sacct.update({"100_0": "COMPLETED", "100_1": "RUNNING"})
    with pytest.raises(RuntimeError, match="not ended") as caught:
        mushin.collect(wd)
    assert "1 of 2 jobs (RUNNING: 1)" in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]
    (launch,), _ = _jobs.read_launches(wd)
    jobs = _plugin().rebuild_jobs(launch)
    assert [str(job.job_id) for job in jobs] == ["100_0", "100_1"]


# A job sacct says is PREEMPTED was ended by preemption, or is being requeued
# (sacct shows the preempted run until the requeued one's record is written):
# the controller, asked, tells them apart. What `scontrol` answers, and
# whether the job has ended by it.
_PREEMPTED_ANSWERS = {
    "ended by preemption": ("PREEMPTED", True),
    "requeued": ("PENDING", False),
    "being requeued": ("REQUEUED", False),
    "completing its requeue": ("COMPLETING", False),
    "forgotten by the controller": (PURGED, True),
    "no answer from scontrol": (subprocess.TimeoutExpired(["scontrol"], 10), False),
}


def _answer(answer, folder: str):
    """``answer`` from `_PREEMPTED_ANSWERS` as `_scheduler.Scheduler` holds
    it for job 100_1: scontrol's line for the job in that state, or the
    exit or error given as it is."""
    if isinstance(answer, str):
        return shown(job(answer, folder, job="100", task=1))
    return answer


@pytest.mark.parametrize("state", ["PREEMPTED", "NODE_FAIL"])
@pytest.mark.parametrize("case", list(_PREEMPTED_ANSWERS))
def test_a_preempted_slurm_job_has_ended_once_the_controller_says_so(
    tmp_path, monkeypatch, case, state
):
    """A PREEMPTED job has ended only once the controller says so too
    (PREEMPTED there, or no longer listed): one it shows as requeued, or
    one it gives no answer about, has not. So has a NODE_FAIL one, which
    SLURM requeues as it does a preempted one where the job may be requeued
    (``--requeue``). Every other state is SLURM's end state or not by
    `_jobs._ENDED` alone, with no question asked.

    Regression: found in an audit of the launchers: PREEMPTED was
    never taken as an end, so a waiting driver waited on a job ended by
    preemption forever, and collect refused its run for good. NODE_FAIL,
    found in a review of #419's requeue: taken as an end with no question
    asked, so a driver waiting on a job SLURM requeued after a node
    failure recorded its cell as failed, and forgot the launch, while the
    job ran again and wrote the cell."""
    answer, ended = _PREEMPTED_ANSWERS[case]
    # The controller shows a job that ended so in the state accounting does.
    answer = state if answer == "PREEMPTED" else answer
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_1"] = _answer(answer, str(tmp_path / ".submitit"))
    assert _jobs.slurm_ended(state, "100_1") is ended
    assert slurm.asked_on == [(None, "100_1")]
    # A job sent to another cluster is asked about there.
    slurm.jobs["other", "100_1"] = slurm.jobs.pop("100_1")
    assert _jobs.slurm_ended(state, "100_1", "other") is ended
    assert slurm.asked_on == [(None, "100_1"), ("other", "100_1")]
    assert not _jobs.slurm_state_ended(state)
    for other, end in [("COMPLETED", True), ("CANCELLED by 1000", True)] + [
        (s, False) for s in ("SUSPENDED", "REQUEUED", "RUNNING")
    ]:
        assert _jobs.slurm_ended(other, "100_1") is end, other
        assert _jobs.slurm_ended(other, "100_1", "a,b") is end, other
    assert len(slurm.asked) == 2


def _array(folder, *lines):
    """scontrol's answer for array 100 (``show job 100``): a line for each
    ``(state, task)``, ``task`` an index or a run of pending tasks."""
    return shown(*(job(state, folder, task=task) for state, task in lines))


# A job sacct does not list (UNKNOWN): what scontrol answers about its
# array, job 100, and whether its task 1 has ended by it.
_UNLISTED_ANSWERS = {
    # SLURM takes a pending task cancelled on its own out of the array.
    "cancelled while pending": ([("RUNNING", 0), ("PENDING", "2-3%1")], True),
    "pending in the array": ([("RUNNING", 0), ("PENDING", "1-3%1")], False),
    "pending among other runs": ([("PENDING", "0,1,3-4")], False),
    "running": ([("RUNNING", 1), ("PENDING", "2-3")], False),
    "ended, not yet in accounting": ([("COMPLETED", 1)], True),
    "ended by preemption": ([("PREEMPTED", 1)], True),
    "ended by a node failure": ([("NODE_FAIL", 1)], True),
    "cancelled with its pending tasks": ([("CANCELLED", "1-3")], True),
    "requeued and held": ([("REQUEUE_HOLD", 1)], False),
    "a task list it cannot read": ([("PENDING", "0-6:2")], False),
    "forgotten by the controller": (PURGED, True),
    "no answer from scontrol": (subprocess.TimeoutExpired(["scontrol"], 10), False),
}
# The state `_jobs.unlisted_end_state` reads for task 1 by each answer above:
# the one the controller shows it ended in; none for every other case (not
# ended, or ended but shown nowhere).
_UNLISTED_END_STATES = {
    "ended, not yet in accounting": "COMPLETED",
    "ended by preemption": "PREEMPTED",
    "ended by a node failure": "NODE_FAIL",
    "cancelled with its pending tasks": "CANCELLED",
}


@pytest.mark.parametrize("state", ["UNKNOWN", ""])
@pytest.mark.parametrize("case", list(_UNLISTED_ANSWERS))
def test_a_job_accounting_does_not_list_has_ended_once_the_controller_says_so(
    tmp_path, monkeypatch, case, state
):
    """A job sacct does not list has ended once the controller lists it
    ended, or no longer holds it: SLURM records a task of an array
    cancelled while it was pending nowhere, so asked about on its own it
    "is not found", and the array's own listing leaves it out. The array is
    asked about, once, whatever task: its answer is kept. A job the
    controller lists as queued, running or held, or gives no answer about,
    has not ended.

    Regression: found on a single-node SLURM (#419): such a job never
    ended, so a driver waiting on it waited forever, and collect refused
    its run for good."""
    answer, ended = _UNLISTED_ANSWERS[case]
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    slurm.jobs["100"] = (
        answer if not isinstance(answer, list) else _array(folder, *answer)
    )
    answers: dict = {}
    assert _jobs.slurm_ended(state, "100_1", None, answers) is ended
    assert slurm.asked_on == [(None, "100")]
    # The state it ended in, read from the answer kept.
    end_state = _jobs.unlisted_end_state("100_1", None, answers)
    assert end_state == _UNLISTED_END_STATES.get(case)
    assert slurm.asked_on == [(None, "100")]
    # Kept: another task of the array is judged on the same answer.
    _jobs.slurm_ended(state, "100_0", None, answers)
    assert slurm.asked_on == [(None, "100")]
    # A job of its own (not an array's) is its own line.
    if isinstance(answer, list):
        slurm.jobs["7"] = shown(job(answer[0][0], folder, job="7"))
        alone = answer[0][0] in _jobs._ENDED | _jobs._REQUEUED_FROM
        assert _jobs.slurm_ended(state, "7") is alone


def test_the_controllers_answer_about_an_unlisted_job_is_asked_again_once_old(
    tmp_path, monkeypatch
):
    """The answer about an array is kept only so long: a job that was
    pending ends, and the next question after that sees it."""
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    slurm.jobs["100"] = _array(folder, ("PENDING", "1-2"))
    answers: dict = {}
    assert _jobs.slurm_ended("UNKNOWN", "100_1", None, answers) is False
    slurm.jobs["100"] = _array(folder, ("CANCELLED", "1-2"))
    assert _jobs.slurm_ended("UNKNOWN", "100_1", None, answers) is False
    monkeypatch.setattr(_jobs, "_UNLISTED_ANSWER_TTL_S", -1.0)
    assert _jobs.slurm_ended("UNKNOWN", "100_1", None, answers) is True
    assert slurm.asked == ["100", "100"]


@pytest.mark.parametrize(
    ("on_a", "on_b", "ended"),
    [
        (PURGED, [("COMPLETED", 1)], True),
        (PURGED, [("PENDING", "1-2")], False),
        ([("RUNNING", 0)], PURGED, True),
        (PURGED, subprocess.TimeoutExpired(["scontrol"], 10), False),
    ],
    ids=["ended on b", "pending on b", "not held on a", "no answer from b"],
)
def test_a_job_accounting_does_not_list_is_asked_about_on_each_cluster(
    tmp_path, monkeypatch, on_a, on_b, ended
):
    """Sent to clusters a and b, the job is asked about on each: it has
    ended where each that holds it shows it ended, and each other holds it
    no longer."""
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    for cluster, answer in (("a", on_a), ("b", on_b)):
        slurm.jobs[cluster, "100"] = (
            _array(folder, *answer) if isinstance(answer, list) else answer
        )
    assert _jobs.slurm_ended("UNKNOWN", "100_1", "a,b") is ended
    assert slurm.asked_on == [("a", "100"), ("b", "100")]


def test_a_job_accounting_does_not_list_has_not_ended_where_scontrol_is_not_found(
    monkeypatch,
):
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    assert _jobs.slurm_ended("UNKNOWN", "100_1") is False


def test_a_job_accounting_does_not_list_has_not_ended_where_no_cluster_is_named(
    monkeypatch,
):
    """Clusters that name no cluster (``","``) ask no controller, and no
    answer is no end."""
    slurm = fake_slurm(monkeypatch)
    assert _jobs.slurm_ended("UNKNOWN", "100_1", ",") is False
    assert slurm.asked == []


# A PREEMPTED job sent to clusters a and b: what scontrol answers on each,
# and whether the job has ended by both answers.
_ON_TWO_CLUSTERS = {
    "forgotten by both": ((PURGED, PURGED), True),
    "ended by preemption on b": ((PURGED, "PREEMPTED"), True),
    "ended on a, another job of its id ended on b": (("PREEMPTED", "FAILED"), True),
    "requeued on b": ((PURGED, "PENDING"), False),
    "ended on a, another job of its id running on b": (
        ("PREEMPTED", "RUNNING"),
        False,
    ),
    "no answer from b": (
        (PURGED, subprocess.TimeoutExpired(["scontrol"], 10)),
        False,
    ),
    "ended on a, no answer from b": (
        ("PREEMPTED", subprocess.TimeoutExpired(["scontrol"], 10)),
        False,
    ),
    "no answer from a, ended on b": (
        (subprocess.TimeoutExpired(["scontrol"], 10), "PREEMPTED"),
        False,
    ),
}


@pytest.mark.parametrize("case", list(_ON_TWO_CLUSTERS))
def test_a_preempted_job_on_other_clusters_is_asked_about_on_each(
    tmp_path, monkeypatch, case
):
    """scontrol asks one cluster at a time (``-M``), so a job sent to
    several is asked about on each, in turn. It has ended where each
    cluster that shows it shows it ended and each other calls it an invalid
    id; anything else has not, a cluster that gives no answer among them:
    the job may run there, requeued, whatever another shows of a job of its
    id.

    Regression: found in an audit of the launchers: such a job was not
    asked about, so it never ended, and a waiting driver waited on it
    forever."""
    (on_a, on_b), ended = _ON_TWO_CLUSTERS[case]
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    slurm.jobs["a", "100_1"] = _answer(on_a, folder)
    slurm.jobs["b", "100_1"] = _answer(on_b, folder)
    assert _jobs.slurm_ended("PREEMPTED", "100_1", "a, b") is ended
    assert slurm.asked_on == [("a", "100_1"), ("b", "100_1")]


@pytest.mark.parametrize("named", ["all", "ALL", "a,all"])
@pytest.mark.parametrize("on_b, ended", [(PURGED, True), ("PENDING", False)])
def test_a_preempted_job_on_all_clusters_is_asked_about_on_each(
    tmp_path, monkeypatch, named, on_b, ended
):
    """``clusters=all``, which sbatch and sacct take, but not scontrol (its
    ``-M`` takes one cluster's name), is each cluster SLURM's database
    lists (``sacctmgr``): the job is asked about on each, in turn, as for
    a list. Asked of a cluster named "all", which names none, scontrol
    would answer nothing, so the job would never end, and a waiting driver
    would wait on it forever."""
    slurm = fake_slurm(monkeypatch)
    slurm.sacctmgr_answer = (0, "a\nb\n", "")
    slurm.jobs["a", "100_1"] = PURGED
    slurm.jobs["b", "100_1"] = _answer(on_b, str(tmp_path / ".submitit"))
    assert _jobs.slurm_ended("PREEMPTED", "100_1", named) is ended
    assert slurm.asked_on == [("a", "100_1"), ("b", "100_1")]


# What sacctmgr answers when it cannot name the clusters `all` is.
_NO_CLUSTER_NAMED = {
    "sacctmgr failed": (1, "", "sacctmgr: error: Problem talking to the database\n"),
    "no answer from sacctmgr": subprocess.TimeoutExpired(["sacctmgr"], 10),
    "sacctmgr could not run": PermissionError(13, "Permission denied"),
    "no cluster listed": (0, "\n", ""),
    "sacctmgr not found": None,
}


@pytest.mark.parametrize("case", list(_NO_CLUSTER_NAMED))
def test_a_preempted_job_on_all_clusters_has_not_ended_where_none_is_named(
    monkeypatch, case
):
    """Where sacctmgr cannot name the clusters ``all`` is, the job's end is
    unknown, so it has not ended, and no cluster is asked about it."""
    slurm = fake_slurm(monkeypatch)
    answer = _NO_CLUSTER_NAMED[case]
    if answer is None:
        del slurm.tools["sacctmgr"]
    else:
        slurm.sacctmgr_answer = answer
    assert _jobs.slurm_ended("PREEMPTED", "100_1", "all") is False
    assert slurm.asked == []
    asked = [argv for argv in slurm.calls if argv[0] == SACCTMGR]
    assert len(asked) == (answer is not None)


def test_a_preempted_slurm_job_has_not_ended_where_scontrol_is_not_found(
    monkeypatch,
):
    monkeypatch.setattr(_jobs, "_which", lambda name: None)
    assert _jobs.slurm_ended("PREEMPTED", "100_1") is False


@needs_launchers
@pytest.mark.parametrize("case", ["ended by preemption", "requeued"])
def test_collect_takes_a_preempted_job_as_the_controller_does(
    tmp_path, sacct, monkeypatch, case
):
    """A job sacct says is PREEMPTED and the controller shows as such has
    ended: collect goes on to its submission file (not written here). One
    the controller shows as requeued has not, and collect refuses."""
    answer, ended = _PREEMPTED_ANSWERS[case]
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1")])
    sacct.update({"100_0": "COMPLETED", "100_1": "PREEMPTED"})
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_1"] = _answer(answer, str(wd / ".submitit"))
    with pytest.raises(RuntimeError) as caught:
        mushin.collect(wd)
    if ended:
        assert "_submitted.pkl" in str(caught.value)
    else:
        assert "1 of 2 jobs (PREEMPTED: 1)" in str(caught.value)
    assert slurm.asked == ["100_1"]
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


# A job sent to another cluster: what sacct says of it there, scontrol's
# answer there (for a PREEMPTED one), and whether it has ended.
_ON_ANOTHER_CLUSTER = {
    "failed": ("FAILED", None, True),
    "ended by preemption, then forgotten": ("PREEMPTED", PURGED, True),
    "ended by preemption": ("PREEMPTED", "PREEMPTED", True),
    "requeued after preemption": ("PREEMPTED", "PENDING", False),
    "ended by a node failure": ("NODE_FAIL", "NODE_FAIL", True),
    "requeued after a node failure": ("NODE_FAIL", "PENDING", False),
    "running": ("RUNNING", None, False),
}


@needs_launchers
@pytest.mark.parametrize("case", list(_ON_ANOTHER_CLUSTER))
def test_collect_asks_about_a_job_on_the_cluster_it_was_sent_to(
    tmp_path, sacct, monkeypatch, case
):
    """A launch's jobs sent to other clusters are asked about there: sacct
    of their clusters, which lists no job of another's, and scontrol of
    each (a PREEMPTED or NODE_FAIL job). One that has ended there passes the
    check, and collect goes on to its submission file (not written here);
    one that has not is refused.

    Regression: found in an audit of the launchers: sacct was asked of
    the default cluster alone, so such a job read UNKNOWN for good, and
    collect refused its run whatever became of the job."""
    state, answer, ended = _ON_ANOTHER_CLUSTER[case]
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1")], clusters="a,b")
    # Job 100 ran on b; sacct also lists a task of a job 100 of a, not the sweep's.
    sacct["on"] = {"a": {"100_7": "RUNNING"}, "b": {"100_0": "COMPLETED"}}
    sacct["on"]["b"]["100_1"] = state
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["a", "100_1"] = PURGED
    if answer is not None:
        slurm.jobs["b", "100_1"] = _answer(answer, str(wd / ".submitit"))
    with pytest.raises(RuntimeError) as caught:
        mushin.collect(wd)
    if ended:
        assert "_submitted.pkl" in str(caught.value)
    else:
        assert f"1 of 2 jobs ({state}: 1)" in str(caught.value)
    asked = [("a", "100_1"), ("b", "100_1")] if answer is not None else []
    assert slurm.asked_on == asked
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


# One job id sacct lists on both clusters a and b (ids repeat across clusters
# that are not federated): its state on each, a's row then b's, and whether
# the job has ended by them.
_LISTED_TWICE = {
    "failed on a, running on b": (("FAILED", "RUNNING"), False),
    "running on a, failed on b": (("RUNNING", "FAILED"), False),
    "failed on both": (("FAILED", "FAILED"), True),
    "completed on a, failed on b": (("COMPLETED", "FAILED"), True),
}


@needs_launchers
@pytest.mark.parametrize("case", list(_LISTED_TWICE))
def test_collect_takes_a_job_id_sacct_lists_twice_by_a_row_that_has_not_ended(
    tmp_path, sacct, case
):
    """A job whose id sacct lists on two clusters (one of the rows a
    stranger's job) reads as a row that has not ended, so a stranger's job
    only delays the verdict on it: collect refuses while either runs. Once
    every row has ended, the job has. Read as the row sacct lists last, as
    submitit reads it, a stranger's job of its id that had ended on another
    cluster would make a running job read as ended, and its cell be
    recorded failed while it ran."""
    (on_a, on_b), ended = _LISTED_TWICE[case]
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0"), (1, "100_1")], clusters="a,b")
    sacct["on"] = {"a": {"100_0": "COMPLETED", "100_1": on_a}, "b": {"100_1": on_b}}
    with pytest.raises(RuntimeError) as caught:
        mushin.collect(wd)
    if ended:
        assert "_submitted.pkl" in str(caught.value)
    else:
        assert "1 of 2 jobs (RUNNING: 1)" in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_the_sacct_reader_takes_a_repeated_job_by_a_row_that_has_not_ended():
    """A job (or task) sacct lists more than once reads as the last of its
    rows that has not ended by `_jobs.slurm_state_ended` (a PREEMPTED one
    among them: the controller is asked about that one), or, where every
    row has ended, as the last, which submitit keeps. A repeat is the same
    job or task: each row is read by submitit, so a range of pending tasks
    is each of its tasks, and distinct tasks and steps are never merged.
    With no repeat, the reader reads as submitit's, which keeps the last
    row: a stranger's job's, maybe, where ids repeat across clusters."""
    from submitit.slurm.slurm import SlurmInfoWatcher

    from hydra_plugins.mushin_submitit.launcher import _slurm_watcher

    watcher = _slurm_watcher()("a,b")

    def text(*rows):
        return "JobID|State|NodeList\n" + "".join(f"{row}\n" for row in rows)

    def states(*rows):
        info = watcher.read_info(text(*rows).encode())
        return {job: stats["State"] for job, stats in info.items()}

    # a's rows, then b's: b's job 100 is a stranger's, and has ended.
    assert states("100_0|RUNNING|n1", "100_1|PENDING|", "100_0|COMPLETED|n2") == {
        "100_0": "RUNNING",
        "100_1": "PENDING",
    }
    assert states("100_0|FAILED|n1", "100_0|COMPLETED|n2") == {"100_0": "COMPLETED"}
    assert states("100|PREEMPTED|n1", "100|CANCELLED by 1|n2") == {"100": "PREEMPTED"}
    assert states("100|PENDING|", "100|RUNNING|n1", "100|FAILED|n2") == {
        "100": "RUNNING"
    }
    assert states("100_[1-2]|PENDING|", "100_1|COMPLETED|n2") == {
        "100_1": "PENDING",
        "100_2": "PENDING",
    }
    distinct = (
        "100|RUNNING|n1",
        "100.batch|COMPLETED|n1",
        "100.extern|COMPLETED|n1",
        "100_0|RUNNING|n1",
        "100_0.batch|FAILED|n1",
        "100_1|FAILED|n2",
        "100_[2-3%1]|PENDING|",
    )
    assert states(*distinct) == {
        "100": "RUNNING",
        "100_0": "RUNNING",
        "100_1": "FAILED",
        "100_2": "PENDING",
        "100_3": "PENDING",
    }
    assert watcher.read_info(text(*distinct)) == SlurmInfoWatcher().read_info(
        text(*distinct)
    )
    assert watcher.read_info("") == {} == watcher.read_info(text())


@needs_launchers
def test_the_sacct_reader_names_the_jobs_clusters():
    """sacct's own command, as the launcher's reader runs it: submitit's,
    told the jobs' clusters (a comma list, as sacct takes it), and
    untouched for jobs sent to the default cluster."""
    from submitit.slurm.slurm import SlurmInfoWatcher

    from hydra_plugins.mushin_submitit.launcher import _slurm_watcher

    for clusters, more in [("a,b", ["--clusters=a,b"]), (None, [])]:
        watcher = _slurm_watcher()(clusters)
        assert watcher._make_command() is None  # no job to ask about
        watcher.register_job("100_0")
        command = watcher._make_command()
        assert command == [*SlurmInfoWatcher._make_command(watcher), *more]
        assert command[0] == "sacct" and "100" in command


class _Waits:
    """What `_wait` reads of mushin's runner."""

    _mushin_collects_dead_jobs = True


def _submitted_slurm_job(tmp_path, monkeypatch, **params):
    """A SLURM job of one cell, as the waiting driver's `_submit` returns it
    (submitit's executor stood in for, its job submitit's own), with the
    launcher, given ``params``, whose `_dead_return` notes each cell it is
    called for."""
    import submitit
    from omegaconf import OmegaConf
    from submitit.slurm.slurm import SlurmJob

    from hydra_plugins.mushin_submitit.launcher import MushinSlurmLauncher

    folder = tmp_path / ".submitit" / "%j"

    class Executor:
        def __init__(self, cluster, **kwargs):
            self.cluster = cluster

        def update_parameters(self, **kwargs):
            pass

        def map_array(self, fn, *args):
            job = SlurmJob(folder=folder, job_id="100_0")
            job.paths.folder.mkdir(parents=True)  # as submitit makes it
            return [job]

    monkeypatch.setattr(submitit, "AutoExecutor", Executor)
    launcher = MushinSlurmLauncher(submitit_folder=str(folder), timeout_min=1, **params)
    launcher.config = OmegaConf.create({"hydra": {"sweep": {"dir": str(tmp_path)}}})
    launcher.task_function = _Waits()
    dead: list = []
    launcher._dead_return = lambda job, overrides, num, exc: (
        dead.append((num, type(exc).__name__)) or "dead"
    )
    jobs, params = launcher._submit([["lr=0.1"]], 0)
    return launcher, jobs, params, dead


def _waited(launcher, jobs, params):
    """`launcher._wait` on ``jobs``, in a thread: its returns, once it has
    returned, in the list returned with the thread."""
    import threading

    out: list = []
    thread = threading.Thread(
        target=lambda: out.append(launcher._wait(jobs, params)), daemon=True
    )
    thread.start()
    return thread, out


@needs_launchers
@pytest.mark.parametrize("state", ["SUSPENDED", "RESIZING"])
def test_a_waiting_driver_waits_on_a_job_slurm_has_paused(
    tmp_path, sacct, monkeypatch, state
):
    """A job SLURM suspends (gang scheduling, suspend preemption), or
    resizes, has not ended, though submitit's own `done()` takes it for an
    end: the driver waits on it, as collect does, and its sacct reader keeps
    asking about it, so it sees the job end once it does.

    Regression: found in an audit of the launchers: the driver
    recorded such a job's cell failed (and forgot its launch) while the job
    was paused, and the job then resumed and wrote the cell."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    sacct["100_0"] = state
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and dead == []
    # It resumes, and ends with no result (killed, say).
    sacct["100_0"] = "OUT_OF_MEMORY"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]


@needs_launchers
def test_a_waiting_driver_records_a_job_ended_by_preemption(
    tmp_path, sacct, monkeypatch
):
    """A job ended by preemption, which SLURM did not requeue, has ended:
    the driver records its cell as a job that gave no result.

    Regression: found in an audit of the launchers: the driver waited
    on it forever."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    sacct["100_0"] = "PREEMPTED"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = _answer("PREEMPTED", str(tmp_path / ".submitit"))
    thread, out = _waited(launcher, jobs, params)
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]
    assert slurm.asked == ["100_0"]  # once per sacct answer, not per poll


@needs_launchers
def test_a_waiting_driver_records_a_task_cancelled_while_it_was_pending(
    tmp_path, sacct, monkeypatch
):
    """A task of an array cancelled while it was pending is first listed
    among the array's pending tasks, then nowhere: the driver waits on it
    while it is listed pending, and, once sacct lists the array's other
    tasks but not it, asks the controller, which no longer holds it either,
    and records its cell as a job that gave no result.

    Regression: found on a single-node SLURM (#419): submitit kept the
    task's last row, PENDING, for good, so the driver waited forever."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    sacct["100_[0-1%1]"] = "PENDING"
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    slurm.jobs["100"] = _array(folder, ("RUNNING", 1))
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and dead == [] and slurm.asked == []
    # `scancel 100_0`: the array's other task starts; 100_0 is listed nowhere.
    del sacct["100_[0-1%1]"]
    sacct["100_1"] = "RUNNING"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]
    assert slurm.asked == ["100"]
    assert jobs[0].state == "UNKNOWN"


def _wrote(job, value, run):
    """``job``'s result file holding ``value``, as submitit pickles a
    task's return, written by its run ``run`` (SLURM's restart count), which
    its run file names; no run file for None, as a job an older mushin sent
    leaves."""
    import pickle

    from hydra_plugins.mushin_submitit.launcher import _run_file

    job.paths.folder.mkdir(parents=True, exist_ok=True)
    if run is not None:
        _run_file(job.paths).write_text(str(run), encoding="utf-8")
    with job.paths.result_pickle.open("wb") as out:
        pickle.dump(("success", value), out)


def _rerun(job, run, value=None):
    """``job``'s run ``run`` starting, as `_begin_run` does: the earlier
    result removed, the run recorded; and, given ``value``, its result."""
    from hydra_plugins.mushin_submitit.launcher import _run_file

    job.paths.result_pickle.unlink(missing_ok=True)
    _run_file(job.paths).write_text(str(run), encoding="utf-8")
    if value is not None:
        _wrote(job, value, run)


@needs_launchers
@pytest.mark.parametrize("collects", [True, False], ids=["runner", "plain"])
def test_a_waiting_driver_waits_on_a_job_slurm_runs_again_after_it_wrote_its_result(
    tmp_path, sacct, monkeypatch, collects
):
    """A job SLURM requeued (``scontrol requeue``, a preemption) while it
    ran, which wrote its result inside the cluster's ``KillWait`` (its
    process ignores the SIGTERM), is run again: the driver takes that
    result for the job's only once the run that wrote it is the job's
    latest by the controller, and so reads the next run's. It watches the
    job's files, and asks the controller about the job again, less often
    as it waits. So for any task function.

    Regression: found on a single-node SLURM (#419): the driver took the
    first run's result, its cell failed of the SIGTERM (NaN), and forgot
    the launch, while SLURM ran the job again and it wrote the cell."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    if not collects:
        launcher.task_function = lambda cfg: None
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "first run's", run=0)
    sacct["100_0"] = "PENDING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("PENDING", folder, task=0, restarts=1))
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and out == [] and dead == []
    # Asked at once, then again 2 s on (the next pause is 4 s).
    assert 1 <= len(slurm.asked) <= 2 and set(slurm.asked) == {"100_0"}
    # The next run starts, then writes its result.
    _rerun(jobs[0], 1)
    sacct["100_0"] = "RUNNING"
    slurm.jobs["100_0"] = shown(job("RUNNING", folder, task=0, restarts=1))
    thread.join(3)
    assert thread.is_alive() and out == []
    _wrote(jobs[0], "next run's", run=1)
    sacct["100_0"] = "COMPLETED"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["next run's"]] and dead == []


@needs_launchers
def test_a_waiting_driver_reads_a_rerun_that_ended_between_its_looks(
    tmp_path, sacct, monkeypatch
):
    """A next run that starts and writes its result between two of the
    driver's looks is seen by its run file: its result is read."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "first run's", run=0)
    sacct["100_0"] = "PENDING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("PENDING", folder, task=0, restarts=1))
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive()
    slurm.jobs["100_0"] = shown(job("COMPLETED", folder, task=0, restarts=1))
    _rerun(jobs[0], 1, "next run's")
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["next run's"]] and dead == []


@needs_launchers
def test_a_waiting_driver_takes_the_result_of_a_job_cancelled_before_its_next_run(
    tmp_path, sacct, monkeypatch
):
    """A requeued job cancelled while it was pending never runs again: its
    result is the one its last run wrote, read once its accounting shows it
    ended."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "last run's", run=0)
    sacct["100_0"] = "PENDING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("PENDING", folder, task=0, restarts=1))
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and out == []
    sacct["100_0"] = "CANCELLED by 1000"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["last run's"]] and dead == []


class _Line(tuple):
    """The controller's line for a job of array 100: ``(state, task,
    restarts)``, apart from the answers `_scheduler` gives as they are."""


def _answered(answer, folder: str):
    """``answer`` as `_scheduler.Scheduler` holds it: a `_Line` as the
    controller prints it, anything else as it is."""
    if isinstance(answer, _Line):
        state, task, restarts = answer
        return shown(job(state, folder, task=task, restarts=restarts))
    return answer


# A job whose result file is there, sacct showing it running: the run that
# wrote the file (None: no run file), and what the controller answers about
# it; the result is the job's at once in each.
_RESULT_STANDS = {
    # A node whose processes will not die keeps a job COMPLETING for good.
    "its latest run, completing": (0, _Line(("COMPLETING", 0, 0))),
    "its latest run, ended": (1, _Line(("COMPLETED", 0, 1))),
    "its latest run, failed": (0, _Line(("FAILED", 0, 0))),
    "no run file (an older mushin's job)": (None, _Line(("PENDING", 0, 1))),
    "no answer from scontrol": (0, subprocess.TimeoutExpired(["scontrol"], 10)),
    "forgotten by the controller": (0, PURGED),
    "scontrol not found": (0, None),
}


@needs_launchers
@pytest.mark.parametrize("case", list(_RESULT_STANDS))
def test_a_waiting_driver_takes_a_result_no_later_run_follows(
    tmp_path, sacct, monkeypatch, case
):
    """A result the job's latest run wrote is the job's once the controller
    shows that run ended: COMPLETING is enough (a job is COMPLETING for
    good on a node whose processes will not die, which a wait for its end
    would wait on forever). So is one the controller cannot judge, as
    before."""
    run, answer = _RESULT_STANDS[case]
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "its result", run=run)
    sacct["100_0"] = "RUNNING"
    slurm = fake_slurm(monkeypatch)
    if answer is None:
        del slurm.tools["scontrol"]
    slurm.jobs["100_0"] = _answered(answer, folder)
    thread, out = _waited(launcher, jobs, params)
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["its result"]] and dead == []
    asked = run is not None and slurm.tools.get("scontrol")
    assert slurm.asked == (["100_0"] if asked else [])


@needs_launchers
@pytest.mark.parametrize("then", ["ends", "is preempted"])
def test_a_waiting_driver_waits_for_the_run_that_wrote_its_result_to_end(
    tmp_path, sacct, monkeypatch, then
):
    """A run's process outlives the result it writes (it still exits,
    running the task's exit handlers), and SLURM shows the run going
    (RUNNING) until it has exited: a preemption in that time requeues the
    job, which then runs its cell again. The driver takes the result only
    once the controller, asked again as it waits, shows that run ended
    (COMPLETING), and once the job is requeued, it waits for the next run
    and reads that run's result.

    Regression: found on a single-node SLURM (#419, job 791): a job whose
    process lingered after its result, preempted then, ran its cell again
    after `run()` had returned the first run's values, and its launch was
    forgotten, so no later run waited for it."""
    from hydra_plugins.mushin_submitit import launcher as plugin

    monkeypatch.setattr(plugin, "_ASK_AGAIN_S", 0.1)
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "first run's", run=0)
    sacct["100_0"] = "RUNNING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("RUNNING", folder, task=0, restarts=0))
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and out == [] and dead == []
    assert len(slurm.asked) >= 2 and set(slurm.asked) == {"100_0"}
    if then == "ends":
        slurm.jobs["100_0"] = shown(job("COMPLETING", folder, task=0, restarts=0))
        thread.join(30)
        assert not thread.is_alive()
        assert out == [["first run's"]] and dead == []
        return
    # Preempted and requeued: the controller counts the requeue at once.
    slurm.jobs["100_0"] = shown(job("COMPLETING", folder, task=0, restarts=1))
    sacct["100_0"] = "PREEMPTED"
    thread.join(3)
    slurm.jobs["100_0"] = shown(job("PENDING", folder, task=0, restarts=1))
    sacct["100_0"] = "PENDING"
    thread.join(3)
    assert thread.is_alive() and out == []
    _rerun(jobs[0], 1)
    slurm.jobs["100_0"] = shown(job("RUNNING", folder, task=0, restarts=1))
    sacct["100_0"] = "RUNNING"
    thread.join(3)
    assert thread.is_alive() and out == []
    _wrote(jobs[0], "next run's", run=1)
    slurm.jobs["100_0"] = shown(job("COMPLETED", folder, task=0, restarts=1))
    sacct["100_0"] = "COMPLETED"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["next run's"]] and dead == []


@needs_launchers
def test_a_waiting_driver_says_why_it_waits_on_a_run_that_does_not_exit(
    tmp_path, sacct, monkeypatch, caplog
):
    """A run whose process does not exit after its result (a thread the
    task left running) keeps its job running: the driver waits for it, and
    says once why, and how to end the wait; `scancel` then ends the job, and
    its result stands."""
    import logging

    from hydra_plugins.mushin_submitit import launcher as plugin

    monkeypatch.setattr(plugin, "_ASK_AGAIN_S", 0.1)
    monkeypatch.setattr(plugin, "_RUN_ON_WARN_S", 1.0)
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "its result", run=0)
    sacct["100_0"] = "RUNNING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("RUNNING", folder, task=0, restarts=0))
    with caplog.at_level(logging.WARNING, logger=plugin.__name__):
        thread, out = _waited(launcher, jobs, params)
        thread.join(5)
        assert thread.is_alive() and out == []
        slurm.jobs["100_0"] = shown(job("CANCELLED", folder, task=0, restarts=0))
        thread.join(30)
    assert not thread.is_alive()
    assert out == [["its result"]] and dead == []
    said = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(said) == 1, said
    assert "job 100_0 wrote its result" in said[0]
    assert "still shows the run that wrote it RUNNING" in said[0]
    assert "`scancel 100_0` ends it" in said[0]


@needs_launchers
def test_a_waiting_driver_asks_the_controller_less_often_as_it_waits(
    tmp_path, sacct, monkeypatch
):
    """Where accounting never shows the job ended (no sacct answer), the
    controller's answer ends the wait: asked again after each pause, the
    pause doubling up to its bound, and the result taken once the job
    shows ended."""
    from hydra_plugins.mushin_submitit import launcher as plugin

    monkeypatch.setattr(plugin, "_ASK_AGAIN_S", 0.5)
    monkeypatch.setattr(plugin, "_ASK_AGAIN_MAX_S", 2.0)
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    folder = str(tmp_path / ".submitit")
    _wrote(jobs[0], "its result", run=0)
    sacct["fail"] = True
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(job("RUNNING", folder, task=0, restarts=0))
    slurm.jobs["100"] = slurm.jobs["100_0"]
    times: list = []
    ask = plugin._rerun_of

    def timed(job):
        times.append(time.monotonic())
        return ask(job)

    monkeypatch.setattr(plugin, "_rerun_of", timed)
    thread, out = _waited(launcher, jobs, params)
    thread.join(9)
    assert thread.is_alive() and out == []
    # Each look but the first is a pause (a second at least, as the files
    # are looked at each second) after the one before, the pauses growing
    # up to the bound: 1, 1, 2, 2 s.
    gaps = [b - a for a, b in zip(times, times[1:])]
    assert len(gaps) >= 3
    assert all(0.9 <= gap < 3.5 for gap in gaps)
    assert gaps[-1] >= 1.9
    slurm.jobs["100_0"] = shown(job("COMPLETED", folder, task=0, restarts=0))
    slurm.jobs["100"] = slurm.jobs["100_0"]
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["its result"]] and dead == []


@needs_launchers
def test_collect_counts_a_job_slurm_runs_again_after_it_wrote_its_result(
    tmp_path, sacct, monkeypatch
):
    """`slurm_states`, by which collect refuses a run whose jobs have not
    ended, judges a job's result as a waiting driver does: one written by a
    run SLURM then requeued is not the job's, and the job has the state
    the controller shows it in, as has one whose result was written by the
    run the controller still shows going; one accounting shows ended is not
    asked about. A job of several tasks is judged by the earliest run any of
    its results was written by."""
    from submitit.slurm.slurm import SlurmJob

    from hydra_plugins.mushin_submitit.launcher import _watch, slurm_states

    folder = tmp_path / ".submitit" / "%j"
    jobs = [SlurmJob(folder=folder, job_id=f"100_{i}") for i in range(4)]
    jobs.append(SlurmJob(folder=folder, job_id="200", tasks=(0, 1)))
    _watch(jobs, None)
    _wrote(jobs[0], "a", run=0)  # requeued since: pending again
    _wrote(jobs[1], "b", run=0)  # ended, by accounting
    _wrote(jobs[2], "c", run=1)  # written by its latest run, completing
    _wrote(jobs[3], "e", run=0)  # written by its latest run, still going
    _wrote(jobs[4]._sub_jobs[0], "d0", run=1)
    _wrote(jobs[4]._sub_jobs[1], "d1", run=0)  # an earlier run's
    sacct.update(
        {
            "100_0": "PENDING",
            "100_1": "COMPLETED",
            "100_2": "RUNNING",
            "100_3": "RUNNING",
            "200": "RUNNING",
        }
    )
    slurm = fake_slurm(monkeypatch)
    f = str(tmp_path / ".submitit")
    slurm.jobs["100_0"] = shown(job("PENDING", f, task=0, restarts=1))
    slurm.jobs["100_2"] = shown(job("COMPLETING", f, task=2, restarts=1))
    slurm.jobs["100_3"] = shown(job("RUNNING", f, task=3, restarts=0))
    slurm.jobs["200"] = shown(job("RUNNING", f, job="200", restarts=1))
    states = slurm_states(jobs)
    assert states == ["PENDING", "ENDED", "ENDED", "RUNNING", "RUNNING"]
    assert slurm.asked == ["100_0", "100_2", "100_3", "200"]


@needs_launchers
def test_collect_refuses_a_run_whose_job_slurm_runs_again(tmp_path, sacct, monkeypatch):
    """collect writes nothing while a job's result is one a run SLURM then
    requeued wrote: the job has not ended."""
    from submitit.slurm.slurm import SlurmJob

    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0")])
    _wrote(SlurmJob(folder=wd / ".submitit" / "%j", job_id="100_0"), "a", run=0)
    sacct["100_0"] = "PENDING"
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_0"] = shown(
        job("PENDING", str(wd / ".submitit"), task=0, restarts=1)
    )
    with pytest.raises(RuntimeError, match="not ended") as caught:
        mushin.collect(wd)
    assert "1 of 1 jobs (PENDING: 1)" in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


# What the controller shows job 100_1 as: (state, task, restarts), or an
# answer as it is; and what `slurm_reruns` makes of it after the job's run 1.
_RERUN_ANSWERS = {
    "requeued, pending": (_Line(("PENDING", 1, 2)), ("PENDING", 2)),
    "requeued, completing": (_Line(("COMPLETING", 1, 2)), ("COMPLETING", 2)),
    "running again": (_Line(("RUNNING", 1, 2)), ("RUNNING", 2)),
    "requeued and held": (_Line(("REQUEUE_HOLD", 1, 3)), ("REQUEUE_HOLD", 3)),
    # The run still going: SLURM may yet requeue the job.
    "run 1, running": (_Line(("RUNNING", 1, 1)), ("RUNNING", 1)),
    "run 1, suspended": (_Line(("SUSPENDED", 1, 1)), ("SUSPENDED", 1)),
    "run 1, completing": (_Line(("COMPLETING", 1, 1)), None),
    "run 1, completed": (_Line(("COMPLETED", 1, 1)), None),
    "run 1, preempted for good": (_Line(("PREEMPTED", 1, 1)), None),
    # A line counting fewer requeues than the run is no rerun of it.
    "fewer requeues than the run": (_Line(("RUNNING", 1, 0)), None),
    "requeued, then cancelled": (_Line(("CANCELLED", 1, 2)), None),
    "requeued, then preempted for good": (_Line(("PREEMPTED", 1, 2)), None),
    "requeued, then lost with its node": (_Line(("NODE_FAIL", 1, 2)), None),
    "another task's line": (_Line(("PENDING", 2, 2)), None),
    "forgotten by the controller": (PURGED, None),
    "no answer from scontrol": (subprocess.TimeoutExpired(["scontrol"], 10), None),
}


@pytest.mark.parametrize("case", list(_RERUN_ANSWERS))
def test_slurm_reruns_reads_the_controllers_count_of_requeues(
    tmp_path, monkeypatch, case
):
    """A job may run again after its run ``run`` where the controller shows
    it not ended and requeued more often (``Restarts=``), or shows that run
    still going (any state but COMPLETING at its count); only the job is
    asked about. Anything the controller does not tell is no rerun."""
    answer, rerun = _RERUN_ANSWERS[case]
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["100_1"] = _answered(answer, str(tmp_path))
    assert _jobs.slurm_reruns("100_1", 1) == rerun
    assert slurm.asked_on == [(None, "100_1")]


def test_slurm_reruns_asks_each_cluster_and_reads_a_plain_job(tmp_path, monkeypatch):
    """A job sent to other clusters is asked about on each; a job that is
    no array's is read by its own line. A line with no restart count, an id
    that names no job, or no scontrol here, is no rerun."""
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path)
    slurm.jobs["a", "100_1"] = PURGED
    slurm.jobs["b", "100_1"] = shown(job("PENDING", folder, task=1, restarts=1))
    assert _jobs.slurm_reruns("100_1", 0, "a,b") == ("PENDING", 1)
    assert slurm.asked_on == [("a", "100_1"), ("b", "100_1")]
    slurm.jobs["200"] = shown(job("PENDING", folder, job="200", restarts=1))
    assert _jobs.slurm_reruns("200", 0) == ("PENDING", 1)
    assert _jobs.slurm_reruns("200", 2) is None
    line = job("PENDING", folder, job="200").replace(" Restarts=0", "")
    slurm.jobs["200"] = shown(line)
    assert _jobs.slurm_reruns("200", 0) is None
    asked = len(slurm.calls)
    assert _jobs.slurm_reruns("100_x", 0) is None
    del slurm.tools["scontrol"]
    assert _jobs.slurm_reruns("100_1", 0) is None
    assert len(slurm.calls) == asked


def _in_slurm_job(monkeypatch, folder, restarts=None):
    """The environment submitit's SLURM job runs task 1 of array task
    100_3 in, its folder ``folder``, requeued ``restarts`` times (None: its
    first run, where SLURM sets no count)."""
    for name, value in {
        "SUBMITIT_EXECUTOR": "slurm",
        "SUBMITIT_FOLDER": str(folder),
        "SLURM_JOB_ID": "104",
        "SLURM_ARRAY_JOB_ID": "100",
        "SLURM_ARRAY_TASK_ID": "3",
        "SLURM_PROCID": "1",
    }.items():
        monkeypatch.setenv(name, value)
    if restarts is None:
        monkeypatch.delenv("SLURM_RESTART_COUNT", raising=False)
    else:
        monkeypatch.setenv("SLURM_RESTART_COUNT", restarts)


@needs_launchers
@pytest.mark.parametrize("restarts", [None, "2"])
def test_a_slurm_jobs_run_records_itself_once_an_earlier_runs_result_is_gone(
    tmp_path, monkeypatch, restarts
):
    """Each run of a SLURM job removes the result an earlier run of it
    left, then records which run it is, by SLURM's count of its requeues,
    next to its result: a driver reads a result found there as that run's
    or a later one's."""
    from submitit.core.utils import JobPaths

    from hydra_plugins.mushin_submitit.launcher import _begin_run, _run_file

    folder = tmp_path / "%j"
    paths = JobPaths(folder, job_id="100_3", task_id=1)
    paths.folder.mkdir(parents=True)
    paths.result_pickle.write_bytes(b"an earlier run's")
    _in_slurm_job(monkeypatch, folder, restarts)
    _begin_run()
    assert sorted(p.name for p in paths.folder.iterdir()) == ["100_3_1_run.txt"]
    assert _run_file(paths).read_text(encoding="utf-8") == (restarts or "0")


@needs_launchers
@pytest.mark.parametrize("executor", [None, "local"])
def test_a_run_outside_a_slurm_job_records_nothing(tmp_path, monkeypatch, executor):
    """Outside a SLURM job (the driver, a local job), nothing is removed or
    written."""
    from submitit.core.utils import JobPaths

    from hydra_plugins.mushin_submitit.launcher import _begin_run

    folder = tmp_path / "%j"
    paths = JobPaths(folder, job_id="100_3", task_id=1)
    paths.folder.mkdir(parents=True)
    paths.result_pickle.write_bytes(b"a result")
    _in_slurm_job(monkeypatch, folder)
    if executor is None:
        monkeypatch.delenv("SUBMITIT_EXECUTOR")
    else:
        # submitit's local job, whose paths are those of the result above.
        monkeypatch.setenv("SUBMITIT_EXECUTOR", executor)
        monkeypatch.setenv("SUBMITIT_LOCAL_JOB_ID", "100_3")
        monkeypatch.setenv("SUBMITIT_LOCAL_GLOBALID", "1")
        import submitit

        assert submitit.JobEnvironment().paths.result_pickle == paths.result_pickle
    _begin_run()
    assert sorted(p.name for p in paths.folder.iterdir()) == ["100_3_1_result.pkl"]


@needs_launchers
@pytest.mark.parametrize("fails", ["remove", "record"])
def test_a_run_that_cannot_record_itself_leaves_the_run_before_named(
    tmp_path, monkeypatch, caplog, fails
):
    """A run that cannot remove the earlier result records nothing, and one
    that cannot record itself leaves nothing half-written: either way the
    run file still names an earlier run, so a driver waits for this run to
    end before it reads the result. It says so in the job's log."""
    import logging
    import os
    from pathlib import Path

    from submitit.core.utils import JobPaths

    from hydra_plugins.mushin_submitit.launcher import _begin_run, _run_file

    folder = tmp_path / "%j"
    paths = JobPaths(folder, job_id="100_3", task_id=1)
    paths.folder.mkdir(parents=True)
    paths.result_pickle.write_bytes(b"an earlier run's")
    _run_file(paths).write_text("0", encoding="utf-8")
    _in_slurm_job(monkeypatch, folder, "1")
    if fails == "remove":
        unlink = Path.unlink

        def refuse(self, *args, **kwargs):
            if self == paths.result_pickle:
                raise PermissionError(13, "Permission denied", str(self))
            return unlink(self, *args, **kwargs)

        monkeypatch.setattr(Path, "unlink", refuse)
    else:

        def refuse(src, dst):
            raise OSError(122, "Disk quota exceeded")

        monkeypatch.setattr(os, "replace", refuse)
    with caplog.at_level(logging.WARNING):
        _begin_run()
    assert _run_file(paths).read_text(encoding="utf-8") == "0"
    names = sorted(p.name for p in paths.folder.iterdir())
    kept = ["100_3_1_result.pkl"] if fails == "remove" else []
    assert names == sorted([*kept, "100_3_1_run.txt"])
    assert "could not record run 1" in caplog.text


@needs_launchers
def test_the_sacct_reader_drops_a_row_sacct_no_longer_lists(
    sacct, monkeypatch, tmp_path
):
    """A job of an array whose rows sacct's latest answer lists, but not
    its own, has no row (UNKNOWN), and is asked of the controller; a job
    whose array that answer lists no row of keeps the row it read. Once
    ended, a job with no row stays ended, whatever the controller answers
    later."""
    from hydra_plugins.mushin_submitit.launcher import _slurm_watcher

    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    watcher = _slurm_watcher()(None)
    for job_id in ("100_0", "100_1", "100_2", "200_0"):
        watcher.register_job(job_id)
    sacct.update({"100_0": "RUNNING", "100_[1-2%1]": "PENDING", "200_0": "COMPLETED"})
    watcher.update()
    assert [watcher.get_state(j, mode="cache") for j in ("100_1", "200_0")] == [
        "PENDING",
        "COMPLETED",
    ]
    assert not watcher.is_done("100_1", mode="cache")
    # 100_1 is cancelled while pending; 200 is no longer asked about.
    sacct.clear()
    sacct.update({"100_0": "RUNNING", "100_[2%1]": "PENDING"})
    slurm.jobs["100"] = _array(folder, ("RUNNING", 0), ("PENDING", "2%1"))
    watcher.update()
    assert watcher.get_state("100_1", mode="cache") == "UNKNOWN"
    assert watcher.get_state("100_2", mode="cache") == "PENDING"
    assert watcher.get_state("200_0", mode="cache") == "COMPLETED"
    assert watcher.is_done("100_1", mode="cache")
    assert watcher.is_done("200_0", mode="cache")
    assert not watcher.is_done("100_2", mode="cache")
    assert slurm.asked == ["100"]
    # The controller no longer answers: 100_1 has still ended.
    slurm.jobs["100"] = subprocess.TimeoutExpired(["scontrol"], 10)
    monkeypatch.setattr(_jobs, "_UNLISTED_ANSWER_TTL_S", -1.0)
    assert watcher.is_done("100_1", mode="cache")
    assert slurm.asked == ["100"]
    # Listed again (requeued, say), it reads its row.
    sacct["100_1"] = "RUNNING"
    watcher.update()
    assert watcher.get_state("100_1", mode="cache") == "RUNNING"
    assert not watcher.is_done("100_1", mode="cache")


@needs_launchers
def test_a_job_accounting_does_not_list_reads_the_state_the_controller_ended_it_in(
    sacct, monkeypatch, tmp_path
):
    """Where accounting is off (sacct fails), a job the controller shows
    ended reads, once taken for ended, the state it shows it in (TIMEOUT
    here), so its cell's error names that state; one the controller shows
    running, or no longer holds (a task cancelled while it was pending),
    reads UNKNOWN.

    Regression: found on a single-node SLURM (#419): where accounting was
    off, the error of every dead job's cell named its state UNKNOWN, though
    the controller had shown it CANCELLED, TIMEOUT or OUT_OF_MEMORY."""
    from hydra_plugins.mushin_submitit.launcher import _slurm_watcher

    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    watcher = _slurm_watcher()(None)
    ids = ("100_0", "100_1", "100_2")
    for job_id in ids:
        watcher.register_job(job_id)
    sacct["fail"] = True
    slurm.jobs["100"] = _array(folder, ("TIMEOUT", 0), ("RUNNING", 1))
    watcher.update()  # which judges each job (submitit's own `update`)
    assert [watcher.is_done(j, mode="cache") for j in ids] == [True, False, True]
    assert [watcher.get_state(j, mode="cache") for j in ids] == [
        "TIMEOUT",
        "UNKNOWN",
        "UNKNOWN",
    ]
    assert slurm.asked == ["100"]


@needs_launchers
def test_a_waiting_driver_without_accounting_names_the_state_the_controller_shows(
    tmp_path, sacct, monkeypatch
):
    """With sacct failing (no accounting), a driver waits on a job the
    controller shows running, and, once it shows the job ended with no
    result, records its cell, the job reading the state the controller
    showed (OUT_OF_MEMORY), which the cell's error names."""
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch)
    sacct["fail"] = True
    slurm = fake_slurm(monkeypatch)
    folder = str(tmp_path / ".submitit")
    slurm.jobs["100"] = _array(folder, ("RUNNING", 0))
    monkeypatch.setattr(_jobs, "_UNLISTED_ANSWER_TTL_S", -1.0)
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and dead == []
    slurm.jobs["100"] = _array(folder, ("OUT_OF_MEMORY", 0))
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]
    assert jobs[0].state == "OUT_OF_MEMORY"


@needs_launchers
def test_a_waiting_driver_waits_on_a_job_id_sacct_lists_twice_while_one_runs(
    tmp_path, sacct, monkeypatch
):
    """A job whose id sacct lists on two clusters, running on one and
    failed on the other (a stranger's job), is waited on until both have
    ended: read as the row sacct lists last, it would read as ended, and
    the driver would record the cell of a running job as failed."""
    launcher, jobs, params, dead = _submitted_slurm_job(
        tmp_path, monkeypatch, additional_parameters={"clusters": "a,b"}
    )
    sacct["on"] = {"a": {"100_0": "RUNNING"}, "b": {"100_0": "FAILED"}}
    thread, out = _waited(launcher, jobs, params)
    thread.join(3)
    assert thread.is_alive() and dead == []
    sacct["on"]["a"]["100_0"] = "OUT_OF_MEMORY"
    thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]


@needs_launchers
@pytest.mark.parametrize("sent", ["additional_parameters", "SBATCH_CLUSTERS"])
@pytest.mark.parametrize("case", list(_ON_ANOTHER_CLUSTER))
def test_a_waiting_driver_asks_about_a_job_on_the_cluster_it_was_sent_to(
    tmp_path, sacct, monkeypatch, case, sent
):
    """A job sent to another cluster (``additional_parameters.clusters``,
    or ``SBATCH_CLUSTERS`` in the driver's environment) is asked about
    there: one that has ended there with no result is recorded so; one that
    has not is waited on, until it ends.

    Regression: found in an audit of the launchers: sacct was asked of
    the default cluster alone, so the job read UNKNOWN for good, and the
    driver waited on it forever, whatever became of it; and a PREEMPTED
    one was not asked about at all."""
    state, answer, ended = _ON_ANOTHER_CLUSTER[case]
    if sent == "SBATCH_CLUSTERS":
        monkeypatch.setenv("SBATCH_CLUSTERS", "a,b")
        params = {}
    else:
        monkeypatch.delenv("SBATCH_CLUSTERS", raising=False)
        params = {"additional_parameters": {"clusters": "a,b"}}
    launcher, jobs, params, dead = _submitted_slurm_job(tmp_path, monkeypatch, **params)
    sacct["on"] = {"a": {}, "b": {"100_0": state}}
    slurm = fake_slurm(monkeypatch)
    slurm.jobs["a", "100_0"] = PURGED
    if answer is not None:
        slurm.jobs["b", "100_0"] = _answer(answer, str(tmp_path / ".submitit"))
    thread, out = _waited(launcher, jobs, params)
    thread.join(30 if ended else 3)
    if not ended:
        assert thread.is_alive() and dead == []
        sacct["on"]["b"]["100_0"] = "FAILED"
        thread.join(30)
    assert not thread.is_alive()
    assert out == [["dead"]] and dead == [(0, "UncompletedJobError")]


# A stand-in for submitit's local controller, as in tests/test_guard.py: its
# command line holds what the real one's does, and it runs until the file
# its first argument names exists.
_HOLD = """\
import pathlib, sys, time
release = pathlib.Path(sys.argv[1])
deadline = time.monotonic() + 60
while not release.exists() and time.monotonic() < deadline:
    time.sleep(0.02)
"""


@contextlib.contextmanager
def _controller(tmp_path: Path, folder: str):
    release = tmp_path / f"release-{time.monotonic_ns()}"
    proc = subprocess.Popen(
        [sys.executable, "-c", _HOLD, str(release)]
        + ["-m", "submitit.local._local", f"{folder}/%j"]
    )
    try:
        yield proc
    finally:
        release.touch()
        proc.kill()
        proc.wait()


@posix
@needs_launchers
def test_collect_judges_a_local_job_by_its_process(tmp_path, monkeypatch):
    from submitit.core import core

    monkeypatch.setattr(core.Job, "_results_timeout_s", 0)
    wd = tmp_path / "s"
    with _controller(tmp_path, str(wd / ".submitit")) as proc:
        path = _detached(
            wd, [(0, str(proc.pid))], executor="local", host=socket.gethostname()
        )
        with pytest.raises(RuntimeError, match="not ended"):
            mushin.collect(wd)
    # Its process has ended: collect goes on to its submission file.
    with pytest.raises(RuntimeError, match="_submitted.pkl"):
        mushin.collect(wd)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_refuses_a_local_launch_of_another_host(tmp_path):
    wd = tmp_path / "s"
    _detached(wd, [(0, "12345")], executor="local", host="elsewhere")
    with pytest.raises(RuntimeError, match="'elsewhere'"):
        mushin.collect(wd)
    assert _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_leaves_a_waiting_drivers_launch_alone(tmp_path, sacct):
    """A launch a driver waits on (or did, until it was killed) is that
    driver's to finish, or a resume's: collect would race it over the same
    records."""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0")], detached=False)
    with pytest.raises(RuntimeError, match="resume=True"):
        mushin.collect(wd)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@needs_launchers
def test_collect_refuses_a_run_whose_launch_file_is_gone(tmp_path, sacct):
    """Cells 0 and 1 were sent to jobs, but only cell 1's launch file is
    left (another was removed by hand, or by `cancel`): a dataset of the
    rest would read as the whole sweep."""
    wd = tmp_path / "s"
    _detached(wd, [(1, "100_1")])
    with pytest.raises(RuntimeError, match=r"cells \[0\]"):
        mushin.collect(wd)


_BASIC = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"


@pytest.mark.parametrize(
    ("edit", "why"),
    [
        (lambda t: t.replace("lr=choice(0.0)", "lr=choice(0.0,"), "do not parse"),
        (lambda t: t.replace("lr=choice(0.0)", "lr=glob(*)"), "do not parse"),
        (lambda t: t.replace("    - lr=choice(0.0)\n", "    - 3\n"), "no list"),
        (lambda t: t.replace("  sweeper:\n", "  not_a_sweeper:\n"), "no sweeper"),
    ],
    ids=["unparsable", "glob", "not-overrides", "no-sweeper"],
)
def test_collect_refuses_a_basic_sweep_whose_grid_cannot_be_counted(
    tmp_path, edit, why
):
    """The grid tells whether a launch file of the trailing cells is gone:
    one Hydra's basic sweeper ran that cannot be counted from its
    multirun.yaml is refused, saying why, with nothing written, rather than
    collected as whole from the launches that are left.

    Regression: unreleased: the count was taken as the highest named cell's,
    so a removed launch file of the last cells went unseen."""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0")])
    multirun_yaml = wd / "multirun.yaml"
    multirun_yaml.write_text(edit(multirun_yaml.read_text()))
    with pytest.raises(RuntimeError, match="cannot be counted") as caught:
        mushin.collect(wd)
    assert why in str(caught.value)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


@pytest.mark.parametrize("damage", ["unparsable", "directory", "broken-link"])
def test_collect_refuses_a_multirun_yaml_it_cannot_read(tmp_path, damage):
    """The multirun.yaml names the run to collect: one that cannot be read
    is refused, naming it, with nothing written.

    Regression: one that was a directory, or a link to nothing, was said
    not to be there ("no multirun.yaml"), as for a dir that is no sweep's."""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0")])
    multirun_yaml = wd / "multirun.yaml"
    if damage == "unparsable":
        multirun_yaml.write_text("hydra: {job: [", encoding="utf-8")
    else:
        multirun_yaml.unlink()
        if damage == "directory":
            multirun_yaml.mkdir()
        else:
            multirun_yaml.symlink_to(tmp_path / "nowhere.yaml")
    with pytest.raises(RuntimeError, match="multirun.yaml' cannot be read"):
        mushin.collect(wd)
    assert path.exists() and _untouched(wd) == ["multirun.yaml", "mushin_jobs"]


def test_another_sweepers_run_is_checked_for_gaps_only(tmp_path):
    """Another sweeper decides its own cells, so there is no grid to count:
    a gap below the highest named cell is refused, and nothing past it can
    be seen."""
    from mushin._collect import _refuse_missing, grid_size

    wd = tmp_path / "s"
    _detached(wd, [(0, "100_0"), (2, "100_2")])
    text = (wd / "multirun.yaml").read_text().replace(_BASIC, "my_pkg.MySweeper")
    (wd / "multirun.yaml").write_text(text)
    from mushin._hydra import load_yaml

    cfg = load_yaml(wd / "multirun.yaml")
    assert grid_size(cfg) is None
    (launch,), _ = _jobs.read_launches(wd)
    with pytest.raises(RuntimeError, match=r"cells \[1\]"):
        _refuse_missing(wd, [launch], cfg)
    # Cell 2 alone: what precedes it is a gap too.
    alone = dataclasses.replace(launch, cells=launch.cells[1:])
    with pytest.raises(RuntimeError, match=r"cells \[0, 1\]"):
        _refuse_missing(wd, [alone], cfg)
    # Cells 0 to 2: no gap, and the cells past them, if any, are unseen.
    one = dataclasses.replace(launch.cells[0], num=1)
    _refuse_missing(wd, [dataclasses.replace(launch, cells=(*launch.cells, one))], cfg)


def test_grid_size_takes_no_error_of_its_own_for_the_files(tmp_path, monkeypatch):
    """Only the parser's refusal of what a file holds reads as a grid that
    cannot be counted; an error of mushin's own (a bug) is raised."""
    from mushin._collect import grid_size
    from mushin._hydra import load_yaml
    from mushin.workflows import BaseWorkflow

    wd = tmp_path / "s"
    _detached(wd, [(0, "100_0")])
    cfg = load_yaml(wd / "multirun.yaml")
    assert grid_size(cfg) == 1

    def broken(overrides):
        raise TypeError("a bug in the parser's caller")

    monkeypatch.setattr(BaseWorkflow, "_parse_overrides", staticmethod(broken))
    with pytest.raises(TypeError, match="a bug"):
        grid_size(cfg)


def test_a_detached_launch_file_round_trips(tmp_path):
    wd = tmp_path / "s"
    _detached(wd, [(0, "100_0"), (1, "100_1")])
    (read,), bad = _jobs.read_launches(wd)
    assert bad == [] and read.detached
    assert read.submitit_folder == str(wd / ".submitit" / "%j")
    assert [c.overrides for c in read.cells] == [("lr=0.0",), ("lr=0.1",)]
    # A launch whose cells all settled in the driver, under max_batch_size:
    # it names no job, only the cells collect composes.
    path = _jobs.record_launch(
        wd,
        run_id=R,
        executor="slurm",
        folder=str(wd / ".submitit"),
        clusters=None,
        host="login1",
        depth=1,
        cells=[],
        detached=True,
        submitit_folder=str(wd / ".submitit" / "%j"),
        settled=[_jobs.SettledCell(2, ("lr=0.2",), "skipped")],
    )
    assert path.name == f"{R}.2.json"
    launches, bad = _jobs.read_launches(wd)
    assert bad == [] and [len(x.cells) for x in launches] == [2, 0]
    assert launches[1].settled == (_jobs.SettledCell(2, ("lr=0.2",), "skipped"),)
    # Nothing to cancel or to show as queued; a run's check reads it as over.
    data = json.loads(path.read_text())
    data["settled"][0]["value"] = "other"
    path.write_text(json.dumps(data))
    assert len(_jobs.read_launches(wd)[1]) == 1


def test_a_detached_launch_file_records_its_sweep_dir(tmp_path):
    """The sweep dir as the driver resolved it, where collect records the
    cells (review of #414). A file from before the field reads None, and
    one naming a relative dir, or not a path, is not a launch file."""
    wd = tmp_path / "s"
    path = _detached(wd, [(0, "100_0")])
    (read,), bad = _jobs.read_launches(wd)
    assert bad == [] and read.sweep_dir == str(wd.resolve())
    data = json.loads(path.read_text())
    del data["sweep_dir"]
    path.write_text(json.dumps(data))
    (read,), bad = _jobs.read_launches(wd)
    assert bad == [] and read.sweep_dir is None
    for value in ("s", "", 1, ["/s"]):
        data["sweep_dir"] = value
        path.write_text(json.dumps(data))
        assert _jobs.read_launches(wd) == ([], [path]), value
