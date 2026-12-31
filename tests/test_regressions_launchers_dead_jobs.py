# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of mushin's submitit launchers: how the
driver waits on jobs, what a job that ended without a result comes back as,
and which record in a cell's dir is the job's own. What the driver does
before any job runs is in `test_regressions_launchers_driver.py`.

Every test here runs at the seam the fix lives in (the launcher's `_wait`,
`_summary` and `_bounded`, the runner's `record_dead_cell` and
`record_a_failed_task`), with fake jobs and hand-written cell records in
place of a scheduler, so each quantifies over the records and job outcomes
the bug lived in rather than over the few a real `submitit_local` sweep can
produce in a test's time.
"""

from __future__ import annotations

import functools
import json
import os
import string
import tempfile
from pathlib import Path
from types import SimpleNamespace

import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it.
_PER_EXAMPLE_DIRS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

THIS = {"lr": 0.2}  # the dead job's cell, as the driver composes it
RUN, JOB, NUM = "this", "7", 0  # this run, the dead job's id, its job number


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _ret(root, *, output_subdir=None):
    """The JobReturn mushin's launcher composes for the dead job of cell 0
    (``lr=0.2``) under sweep root ``root``."""
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    ret = JobReturn()
    ret.working_dir = "0"
    ret.cfg = OmegaConf.create(THIS)
    ret.overrides = ["+lr=0.2"]
    ret.hydra_cfg = OmegaConf.create(
        {
            "hydra": {
                "runtime": {"cwd": str(root)},
                "output_subdir": output_subdir,
                "job": {"num": NUM, "id": JOB, "mushin_run_id": RUN},
            }
        }
    )
    return ret


def _runner(on_error="nan"):
    """This run's task runner, as the driver holds it (no task needed)."""
    from mushin.workflows import _TaskRunner

    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ("lr",), None
    runner.on_error, runner.run_id = on_error, RUN
    runner.cache_dir, runner.cache_ok = None, True
    runner.code_hash, runner.code_roots = None, ()
    runner.code_body_roots, runner.script_entries = (), {}
    runner._code_token = "this run"
    return runner


def _dead(keepable):
    from mushin.workflows import _DeadJob

    return _DeadJob(
        RuntimeError("job 7 has not produced any output"),
        "UncompletedJobError('submitit job 7 gave no result; its log: /logs/7.err')",
        keepable=keepable,
    )


_METRICS = st.dictionaries(
    st.text(string.ascii_lowercase, min_size=1, max_size=6),
    st.floats(allow_nan=False),
    min_size=1,
    max_size=4,
)
# How the cell's metrics file stands when the driver reads it: the one the
# record's attempt wrote, one another job wrote since (in a dir two cells
# share), or none.
_FILE_STATES = st.sampled_from(["written", "changed", "gone"])
_OTHER_VALUES = st.one_of(
    st.floats(allow_nan=False),
    st.integers(),
    st.text(max_size=12),
)


def _write_record(cell: Path, record: dict, metrics: dict, file_state: str):
    """Write ``record`` as the cell's status sidecar beside a metrics file in
    ``file_state``. ``record["claims"]`` says what the record says of the
    file: its digest (``file``), nothing (``none``), or that the task
    returned None (``no_metrics``)."""
    from mushin._resume import write_cell_status
    from mushin._sweep_io import METRICS_FILE, write_metrics_sidecar

    digest = write_metrics_sidecar(cell, metrics)
    if file_state == "changed":
        write_metrics_sidecar(cell, {**metrics, "ANOTHER-JOB": 1.0})
    elif file_state == "gone":
        (cell / METRICS_FILE).unlink()
    write_cell_status(
        cell,
        status=record["status"],
        combo=record["combo"],
        attempt=1,
        job_num=record["job_num"],
        # A record holds a job number only beside its group choices.
        choices=None if record["job_num"] is None else {},
        run_id=record["run_id"],
        job_id=record["job_id"],
        metrics=digest if record["claims"] == "file" else None,
        no_metrics=record["claims"] == "no_metrics",
    )
    (cell / "mushin_error.txt").write_text("an earlier error\n")


def _files(cell: Path) -> dict:
    """The bytes of the cell's end: its record, metrics and error files."""
    names = ("mushin_cell_status.json", "mushin_metrics.json", "mushin_error.txt")
    return {n: (cell / n).read_bytes() for n in names if (cell / n).exists()}


def _assert_failed(status, value, dead, on_error):
    """The return the launcher sends for a cell the run fails: a FAILED job
    under ``"raise"`` (so the sweeper raises after the batch), the
    `_DeadJob` under ``"nan"``."""
    from hydra.core.utils import JobStatus

    if on_error == "raise":
        assert status is JobStatus.FAILED and value is dead.exception
    else:
        assert status is JobStatus.COMPLETED and value is dead


def _own_completed(**fields):
    return {
        "status": "completed",
        "run_id": RUN,
        "job_id": JOB,
        "job_num": NUM,
        "combo": THIS,
        "claims": "file",
        **fields,
    }


@_PER_EXAMPLE_DIRS
@given(
    metrics=_METRICS,
    keepable=st.booleans(),
    file_state=_FILE_STATES,
    on_error=st.sampled_from(["nan", "raise"]),
)
@example(metrics={"v": 1.0}, keepable=True, file_state="written", on_error="nan")
def test_a_dead_one_task_job_keeps_the_result_its_cell_recorded(
    tmp_path, metrics, keepable, file_state, on_error
):
    """A job that ended without a result, whose cell this run recorded
    completed, gives the cell that record's metrics exactly when it may stand
    for the job's result (one task, no error pickled in its place) and the
    file is still the one the record names; otherwise the cell fails.

    Regression: 0.20.0 (#354): such a job's cell failed, though its result
    was on disk (it reached the driver too late, say)."""
    from hydra.core.utils import JobStatus

    cell = _fresh(tmp_path) / "0"
    cell.mkdir()
    _write_record(cell, _own_completed(), metrics, file_state)
    dead = _dead(keepable)
    status, value = _runner(on_error).record_dead_cell(_ret(cell.parent), dead)
    if keepable and file_state == "written":
        assert status is JobStatus.COMPLETED and value == metrics
    else:
        _assert_failed(status, value, dead, on_error)


@_PER_EXAMPLE_DIRS
@given(
    stored=_OTHER_VALUES,
    run_id=st.sampled_from([RUN, "earlier"]),
    job_id=st.sampled_from([JOB, "8"]),
    job_num=st.sampled_from([NUM, None]),
    metrics=_METRICS,
)
# The reported case: a `${now:...}` the driver resolves to another time than
# the job did.
@example(
    stored="2026-11-14_10-00-01",
    run_id=RUN,
    job_id=JOB,
    job_num=NUM,
    metrics={"v": 1.0},
)
def test_a_dead_job_knows_its_record_by_run_and_job_whatever_its_combo(
    tmp_path, stored, run_id, job_id, job_num, metrics
):
    """A completed record whose combo is not the one the driver composes
    (a swept value that resolves anew each time it is read) is still the
    job's own, and gives the cell its result, exactly when it names this run
    and this job; any other run's or job's record does not.

    Regression: 0.20.0 (#393): the driver told the job's record by its combo
    alone, so a cell swept over `${now:...}` or a custom counter failed,
    though its result was on disk."""
    from hydra.core.utils import JobStatus

    from mushin._resume import same_cell

    combo = {"lr": stored}
    assume(not same_cell(combo, THIS))
    cell = _fresh(tmp_path) / "0"
    cell.mkdir()
    record = _own_completed(combo=combo, run_id=run_id, job_id=job_id)
    record["job_num"] = job_num
    _write_record(cell, record, metrics, "written")
    dead = _dead(keepable=True)
    status, value = _runner().record_dead_cell(_ret(cell.parent), dead)
    if run_id == RUN and job_id == JOB:
        assert status is JobStatus.COMPLETED and value == metrics
    else:
        _assert_failed(status, value, dead, "nan")


@_PER_EXAMPLE_DIRS
@given(
    other_num=st.integers(min_value=1, max_value=10**6),
    stored=_OTHER_VALUES,
    status=st.sampled_from(["completed", "skipped", "failed", "running"]),
    metrics=_METRICS,
)
@example(other_num=1, stored=0.1, status="completed", metrics={"v": 1.0})
def test_a_record_of_another_cell_of_the_same_job_is_left_to_that_cell(
    tmp_path, other_num, stored, status, metrics
):
    """In a dir the cells of one job share (``cells_per_job``), a record of
    this run naming the job's id but another cell's job number is never
    taken for this cell's end: this cell fails, and that record (any status)
    and its files stay as they are, unless it is a 'running' one, over which
    this cell's end is recorded as before.

    Regression: 0.20.0 (#411): the job id alone made it this cell's, so the
    cell took another cell's result as its own."""
    from mushin._resume import read_cell_status, same_cell

    combo = {"lr": stored}
    assume(not same_cell(combo, THIS))
    cell = _fresh(tmp_path) / "0"
    cell.mkdir()
    record = _own_completed(combo=combo, job_num=other_num, status=status)
    _write_record(cell, record, metrics, "written")
    before = _files(cell)
    dead = _dead(keepable=True)
    returned = _runner().record_dead_cell(_ret(cell.parent), dead)
    _assert_failed(*returned, dead, "nan")
    if status == "running":
        # The job died before its runner recorded an end: this one's.
        assert read_cell_status(cell)["status"] == "failed"
    else:
        assert _files(cell) == before


_RECORDS = st.one_of(
    st.none(),
    st.fixed_dictionaries(
        {
            "status": st.sampled_from(["running", "completed", "failed", "skipped"]),
            "run_id": st.sampled_from([RUN, "earlier", None]),
            "job_id": st.sampled_from([JOB, "8", None]),
            "job_num": st.sampled_from([NUM, 1, None]),
            "combo": st.one_of(st.just(THIS), _OTHER_VALUES.map(lambda v: {"lr": v})),
            "claims": st.sampled_from(["file", "none", "no_metrics"]),
        }
    ),
)


@_PER_EXAMPLE_DIRS
@given(
    prior=_RECORDS,
    metrics=_METRICS,
    file_state=_FILE_STATES,
    keepable=st.booleans(),
    on_error=st.sampled_from(["nan", "raise"]),
)
# The reported case: a job of several tasks one of which died after the cell
# completed, so its completed record cannot stand for the job's result.
@example(
    prior=_own_completed(),
    metrics={"v": 1.0},
    file_state="written",
    keepable=False,
    on_error="nan",
)
def test_a_dead_cells_record_says_what_the_run_reports(
    tmp_path, prior, metrics, file_state, keepable, on_error
):
    """Whatever the cell's dir held when its job ended without a result, the
    dir agrees with what the run reports afterwards: a record this run wrote
    for the job says 'completed' only when the run took its result, a cell
    the run fails loses its metrics file unless another job's record names
    it, a record another run left is replaced by this run's end, and this
    run's record of another cell stays as it was.

    Regression: 0.20.0 (#408): a completed record the run could not take
    (a job of several tasks one of which died, a result submitit could not
    save) stayed completed, so a reload, `show`, a resume and a later run
    with the same `cache_dir` all took the value the run had failed."""
    from hydra.core.utils import JobStatus

    from mushin._resume import read_cell_status, same_cell
    from mushin._sweep_io import METRICS_FILE
    from mushin.workflows import _SkippedRun

    cell = _fresh(tmp_path) / "0"
    cell.mkdir()
    if prior is None:
        # An earlier attempt's leftover file, and no record at all.
        from mushin._sweep_io import write_metrics_sidecar

        write_metrics_sidecar(cell, metrics)
    else:
        _write_record(cell, prior, metrics, file_state)
    before = _files(cell)
    dead = _dead(keepable)
    status, value = _runner(on_error).record_dead_cell(_ret(cell.parent), dead)
    after = read_cell_status(cell)

    own = (
        prior is not None
        and prior["run_id"] == RUN
        and (
            same_cell(prior["combo"], THIS)
            or (prior["job_id"] == JOB and prior["job_num"] in (None, NUM))
        )
    )
    took = status is JobStatus.COMPLETED and not (
        value is dead or isinstance(value, _SkippedRun)
    )
    if took:
        # Only the job's own completed record gives a result, and the dir
        # keeps saying so.
        assert own and prior["status"] == "completed" and keepable
        assert after["status"] == "completed"
        assert value == (None if prior["claims"] == "no_metrics" else metrics)
        assert _files(cell) == before
        return
    if own and prior["status"] == "skipped":
        assert isinstance(value, _SkippedRun) and _files(cell) == before
        return
    _assert_failed(status, value, dead, on_error)
    this_run = prior is not None and prior["run_id"] == RUN
    if prior is None or prior["status"] == "running" or own or not this_run:
        if own and prior["status"] in ("failed",):
            assert _files(cell) == before  # already says what the run says
            return
        # The job's end, as the run reports it, over any record another run
        # left: a resume submits a cell only when that one cannot stand.
        assert after["status"] == "failed"
        assert (after["run_id"], after["job_id"]) == (RUN, JOB)
        if not own:
            assert same_cell(after["combo"], THIS)
        another_jobs_file = (
            own
            and prior["status"] == "completed"
            and prior["claims"] == "file"
            and file_state == "changed"
        )
        assert (cell / METRICS_FILE).exists() == another_jobs_file
        if on_error == "nan":
            # It names the job's log.
            error = (cell / "mushin_error.txt").read_text(encoding="utf-8")
            assert dead.summary in error
    else:
        # This run's end of another cell, in a dir the cells of one job
        # share: that cell's job wrote it.
        assert _files(cell) == before


@_PER_EXAMPLE_DIRS
@given(
    status=st.sampled_from(["completed", "failed", "skipped"]),
    stored=st.one_of(st.just(0.2), _OTHER_VALUES),
    metrics=_METRICS,
)
@example(status="completed", stored=0.2, metrics={"v": 1.0})
def test_show_never_lists_an_earlier_runs_end_for_a_cell_this_run_failed(
    tmp_path, status, stored, metrics
):
    """A job that died before its cell started, in a dir an earlier run left
    its end in: `show` lists no end for the cell but the failure this run
    reports (this run's record replaces the earlier one).

    Regression: 0.20.0 (#408): nothing in the dir named this run, so a
    reload and `show` returned the earlier run's result for the cell."""
    import mushin
    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin._sweep_io import write_metrics_sidecar

    root = _fresh(tmp_path)
    cell = root / "0"
    snapshot = cell / ".hydra"
    snapshot.mkdir(parents=True)
    (snapshot / "hydra.yaml").write_text("hydra:\n  job:\n    mushin_run_id: earlier\n")
    (snapshot / "config.yaml").write_text(f"lr: {json.dumps(stored)}\n")
    write_metrics_sidecar(cell, metrics)
    write_cell_status(
        cell,
        status=status,
        combo={"lr": stored},
        attempt=1,
        job_num=NUM,
        choices={},
        run_id="earlier",
        job_id="3",
    )
    # The earlier run's files are older than anything this run writes.
    old = os.stat(cell / STATUS_FILE).st_mtime_ns - 60 * 10**9
    for path in (cell / STATUS_FILE, snapshot / "hydra.yaml", snapshot / "config.yaml"):
        os.utime(path, ns=(old, old))

    dead = _dead(keepable=True)
    _assert_failed(
        *_runner().record_dead_cell(_ret(root, output_subdir=".hydra"), dead),
        dead,
        "nan",
    )
    assert {row["status"] for row in mushin.show(root).rows} <= {"failed"}


# The writes a job of two tasks makes to its cell's record before it dies, in
# the order they land: each task's runner records 'running', and task 0,
# whose task returns, then 'completed' (its job died, as task 1 did, so the
# record cannot stand for the job's result).
_JOB_WRITES = st.permutations(
    ["task 0 running", "task 1 running", "task 0 completed"]
).flatmap(
    lambda order: st.integers(min_value=0, max_value=3).map(
        # The ones that landed before the driver read the record; a task's
        # 'completed' never lands before its 'running'.
        lambda n: [
            w
            for w in order[:n]
            if w != "task 0 completed" or "task 0 running" in order[: order.index(w)]
        ]
    )
)
# What the dir held before the job: nothing, a 'running' record an earlier
# (killed) run left for this cell, under another config and code, or one it
# left for another cell.
_BEFORE = st.sampled_from(["nothing", "this cell's", "another cell's"])


def _job_write(runner, cell: Path, write: str, attempts: dict) -> None:
    """One of the job's writes, as its runner makes it: this run's record of
    this cell, with the attempt the task counted over the record there when
    it started (kept in ``attempts``, by task), the config's fingerprint and
    the project code as the job computes them, and the runner's code
    fingerprint."""
    from omegaconf import OmegaConf

    from mushin._resume import (
        build_resume_context,
        cell_project_record,
        resolved_config,
        resolved_config_hash,
    )

    resolved = resolved_config(OmegaConf.create(THIS))
    write_status = functools.partial(
        runner._status_writer(resolved_config_hash(resolved), NUM, {}, JOB),
        code_deps=cell_project_record(
            runner._code_token, runner.code_roots, (), resolved
        ),
    )
    task, _, step = write.rpartition(" ")
    if step == "running":
        attempts[task] = build_resume_context(cell, THIS).attempt
        write_status(cell, status="running", combo=THIS, attempt=attempts[task])
    else:
        write_status(
            cell, status="completed", combo=THIS, attempt=attempts[task], metrics=None
        )


@_PER_EXAMPLE_DIRS
@given(writes=_JOB_WRITES, before=_BEFORE)
# The reported case (CI, macOS 3.15): the job died before either task wrote,
# in one run, and after both did, in another.
@example(writes=[], before="nothing")
@example(writes=["task 0 running", "task 1 running"], before="nothing")
def test_a_dead_jobs_failed_record_is_the_same_whatever_the_job_wrote_first(
    tmp_path, writes, before
):
    """However far a dead job of two tasks got, and in whatever order its
    tasks' records landed before the driver read the cell's, the failed
    record the driver writes holds the fingerprints of the attempt the run
    launched (the config's and the project code's as the job computes them,
    the run's code's), never an earlier run's, and is otherwise the same
    record, but for the attempt a task counted over its sibling's record.

    Regression: none released; found by CI (macOS 3.15): a waited run and a
    collected one recorded a job that died before its tasks wrote anything
    without fingerprints, and one that died after with them, since the
    driver took them from whatever record it found."""
    from omegaconf import OmegaConf

    from mushin._resume import (
        read_cell_status,
        resolved_config,
        resolved_config_hash,
        write_cell_status,
    )

    runner = _runner()
    runner.code_hash = "this run's code"
    runner.code_roots = (_runner,)  # a function of a project file: this one
    runner._code_token = "a run whose task has project code"
    expected = resolved_config_hash(resolved_config(OmegaConf.create(THIS)))
    records = []
    for landed in ([], writes):
        cell = _fresh(tmp_path) / "0"
        cell.mkdir()
        if before != "nothing":
            write_cell_status(
                cell,
                status="running",
                combo=THIS if before == "this cell's" else {"lr": 0.9},
                attempt=1,
                config_hash="an earlier config",
                code_hash="earlier code",
                code_deps={"code": {"earlier (file)": "0"}},
                run_id="earlier",
                job_id="3",
            )
        attempts: dict = {}
        for write in landed:
            _job_write(runner, cell, write, attempts)
        runner.record_dead_cell(_ret(cell.parent), _dead(keepable=False))
        records.append(read_cell_status(cell))
    nothing_landed, after = records
    assert after["status"] == "failed"
    assert (after["config_hash"], after["code_hash"]) == (expected, "this run's code")
    reached = set(after["code_deps"]["code"])
    assert any("test_regressions_launchers_dead_jobs" in entry for entry in reached)
    assert "earlier (file)" not in reached
    # The attempt the job's first task counts over what the dir held; the
    # second task counts one more over its sibling's 'running' record.
    counted = 2 if before == "this cell's" else 1
    assert nothing_landed["attempt"] == counted
    if sum(w.endswith("running") for w in writes) <= 1:
        assert after["attempt"] == counted
    assert {k: v for k, v in after.items() if k != "attempt"} == {
        k: v for k, v in nothing_landed.items() if k != "attempt"
    }


def test_the_driver_computes_a_jobs_config_fingerprint_as_the_job_does():
    """The driver's fingerprint of a dead job's config is the one the job
    computes, under the variables Hydra sets for the job; none for a config
    that reads the environment, which the job's may hold differently."""
    from omegaconf import OmegaConf

    from mushin._resume import resolved_config, resolved_config_hash
    from mushin.workflows import _config_hash_in_driver

    ret = _ret(Path("."))
    assert _config_hash_in_driver(ret) == resolved_config_hash(
        resolved_config(OmegaConf.create(THIS))
    )
    ret.cfg = OmegaConf.create({"lr": "${oc.env:MUSHIN_TEST_LR,0.2}"})
    assert _config_hash_in_driver(ret) is None


# --- waiting on jobs (`_wait`) -------------------------------------------------


class _Job:
    """A stand-in for a submitit job: ``results()`` returns the job's task
    returns or raises its error; it counts how often it was read."""

    def __init__(self, job_id, outcome, *, ended=True, tasks=1):
        self.job_id, self.outcome, self._ended = job_id, outcome, ended
        self.num_tasks, self.reads = tasks, 0

    def done(self):
        return self._ended

    def results(self):
        self.reads += 1
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return list(self.outcome)


def _task_return(kind, i):
    """One task's return: completed, the runner's failure sentinel (a task
    that raised under ``on_error="nan"``), or a FAILED Hydra job."""
    from hydra.core.utils import JobReturn, JobStatus

    from mushin.workflows import _FailedRun

    ret = JobReturn()
    if kind == "ok":
        ret.status, ret._return_value = JobStatus.COMPLETED, {"task": float(i)}
    elif kind == "sentinel":
        ret.status = JobStatus.COMPLETED
        ret._return_value = _FailedRun(RuntimeError(f"task {i}"))
    else:
        ret.status, ret._return_value = JobStatus.FAILED, RuntimeError(f"task {i}")
    return ret


_TASK_KINDS = st.lists(
    st.sampled_from(["ok", "ok", "sentinel", "failed"]), min_size=1, max_size=4
)
_OUTCOMES = st.one_of(
    _TASK_KINDS.map(lambda kinds: ("returned", kinds)),
    st.sampled_from(["lost", "raised", "unreadable", "unsure"]).map(lambda k: (k,)),
)


def _job_of(n, outcome):
    from submitit.core.utils import FailedJobError, UncompletedJobError

    job_id = f"{100 + n}"
    kind = outcome[0]
    if kind == "returned":
        tasks = [_task_return(k, i) for i, k in enumerate(outcome[1])]
        return _Job(job_id, tasks, tasks=len(tasks))
    errors = {
        # Killed out of memory, scancel'ed, on a failed node...
        "lost": UncompletedJobError(f"job {job_id} has not produced any output"),
        # It raised outside the task (could not import it, say).
        "raised": FailedJobError(f"job {job_id} raised"),
        # Its result file is truncated; submitit knows the job ended.
        "unreadable": EOFError("truncated result"),
        # The scheduler did not answer: whether it ended is not known.
        "unsure": OSError("sacct did not answer"),
    }
    return _Job(job_id, errors[kind], ended=kind != "unsure")


@pytest.fixture
def launcher():
    """mushin's local launcher for a mushin runner, with the dead-job return
    reduced to a marker and the record of a failed task to a log."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher
    from mushin.workflows import _TaskRunner

    launcher = MushinLocalLauncher()
    runner = object.__new__(_TaskRunner)
    runner.run_id = RUN
    runner.recorded = []
    runner.record_a_failed_task = lambda ret, job_id: runner.recorded.append(
        (ret, job_id)
    )
    launcher.task_function = runner
    launcher._dead_return = lambda job, overrides, idx, exc: ("dead", idx, exc)
    return launcher


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    outcomes=st.lists(_OUTCOMES, min_size=1, max_size=6),
    on_error=st.sampled_from(["nan", "raise"]),
)
# The reported case: the first job was killed, the second returned.
@example(outcomes=[("lost",), ("returned", ["ok"])], on_error="nan")
def test_every_job_is_waited_on_and_a_dead_one_comes_back_as_its_cell(
    launcher, outcomes, on_error
):
    """Whatever each job of a launch did, the driver reads every job's
    result exactly once, in launch order; a job that ended without a result
    comes back as its own cell's dead return, a returned job as its return,
    and an error that cannot be recorded (a job not known to have ended) is
    raised only once every job has been waited on.

    Regression: 0.20.0 (#350): the plugin waited in a list comprehension, so
    the first dead job raised out of the driver under any `on_error` while
    the later jobs ran on unobserved, and nothing was recorded."""
    from hydra.core.utils import JobStatus

    launcher.task_function.on_error = on_error
    launcher.task_function.recorded.clear()
    jobs = [_job_of(n, o) for n, o in enumerate(outcomes)]
    params = [([f"seed={n}"], "hydra.sweep.dir", 10 + n) for n in range(len(jobs))]
    unsure = [j.outcome for j, o in zip(jobs, outcomes) if o[0] == "unsure"]
    if unsure:
        with pytest.raises(OSError) as raised:
            launcher._wait(jobs, params)
        assert raised.value is unsure[0]
        assert [j.reads for j in jobs] == [1] * len(jobs)
        return
    returns = launcher._wait(jobs, params)
    assert [j.reads for j in jobs] == [1] * len(jobs)
    assert len(returns) == len(jobs)
    for job, outcome, (_, _, num), ret in zip(jobs, outcomes, params, returns):
        if outcome[0] != "returned":
            assert ret == ("dead", num, job.outcome)
        elif len(job.outcome) == 1:
            assert ret is job.outcome[0]
        else:
            assert ret.status in (JobStatus.COMPLETED, JobStatus.FAILED)


class _Ended:
    """A submitit job that has ended, as `_summary` reads it."""

    def __init__(self, job_id, state, tasks, folder):
        self.job_id, self.state, self.num_tasks = job_id, state, tasks
        self.paths = SimpleNamespace(
            folder=folder,
            stderr=f"{folder}/{job_id}_0_log.err",
            stdout=f"{folder}/{job_id}_0_log.out",
        )


@given(
    job_id=st.text(string.ascii_letters + string.digits + "_", min_size=1, max_size=10),
    state=st.text(max_size=12),
    tasks=st.integers(min_value=1, max_value=4),
    folder=st.text(min_size=1, max_size=20),
    to_stdout=st.booleans(),
    raised=st.booleans(),
    message=st.text(),
)
@example(
    job_id="1",
    state="OUT_OF_MEMORY",
    tasks=1,
    folder="/logs",
    to_stdout=True,
    raised=False,
    message="Job 1 (task: 0) has not produced any output",
)
def test_a_dead_jobs_summary_is_one_line_naming_the_job_and_its_log(
    job_id, state, tasks, folder, to_stdout, raised, message
):
    """The one line a dead job's cell keeps (in the manifest, the failures
    list and atop `mushin_error.txt`) is shaped like an exception's repr,
    reads back to a message naming the job and what ended it, and ends with
    the job's log: its stdout when stderr goes there, the folder of one log
    per task for a job of several tasks, else its stderr.

    Regression: 0.20.0 (#350): a dead job aborted the sweep with nothing
    recorded; its review: the line named task 0's log for a job of several
    tasks, and read the error from the traceback's text."""
    import ast

    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import FailedJobError, UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _summary

    job = _Ended(job_id, state, tasks, folder)
    exc = (FailedJobError if raised else UncompletedJobError)(message)
    summary = _summary(job, exc, {"stderr_to_stdout": to_stdout})
    name, _, rest = summary.partition("(")
    assert "\n" not in summary and name == type(exc).__name__
    text = ast.literal_eval(rest[:-1])
    what = "raised an error instead of returning" if raised else "gave no result"
    assert text.startswith(f"submitit job {job_id} {what} (state: {state});")
    if tasks > 1:
        log = f"{folder} (one per task)"
    else:
        log = job.paths.stdout if to_stdout else job.paths.stderr
    assert text.endswith(f"; its log: {log}")


@given(
    size=st.integers(min_value=0, max_value=60_000),
    char=st.characters(codec="utf-8"),
    raised=st.booleans(),
)
@example(size=5_000_000 // 100, char="\r", raised=False)  # a progress bar's log
def test_a_dead_jobs_message_is_bounded_to_its_start_and_end(size, char, raised):
    """submitit puts a dead job's whole error stream in its error: mushin
    keeps it whole when short, and otherwise its first 2,000 and last 20,000
    characters, of the same error type, with a marker naming the logs'
    folder between them.

    Regression: 0.20.0 (#350, its review): a job killed after a long run
    wrote megabytes into `mushin_error.txt` and kept them in the driver."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import FailedJobError, UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import (
        _HEAD_CHARS,
        _TAIL_CHARS,
        _bounded,
    )

    message = "".join(char if i % 7 else str(i % 10) for i in range(size))
    exc = (FailedJobError if raised else UncompletedJobError)(message)
    kept = _bounded(exc, "/logs/folder")
    if size <= _HEAD_CHARS + _TAIL_CHARS:
        assert kept is exc
        return
    text = str(kept)
    assert type(kept) is type(exc)
    assert text.startswith(message[:_HEAD_CHARS])
    assert text.endswith(message[-_TAIL_CHARS:])
    assert "/logs/folder" in text[_HEAD_CHARS : len(text) - _TAIL_CHARS]
    assert len(text) < _HEAD_CHARS + _TAIL_CHARS + 200


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    kinds=st.lists(
        st.sampled_from(["ok", "sentinel", "failed"]), min_size=2, max_size=5
    )
)
@example(kinds=["ok", "failed"])  # the reported case: task 0 returned, task 1 raised
@example(kinds=["ok", "sentinel"])
def test_a_cell_of_several_tasks_fails_when_any_of_its_tasks_fails(launcher, kinds):
    """A job of several tasks stands for its cell's result only when none of
    its tasks failed; otherwise the cell fails with the first failing task's
    error, under ``on_error="nan"`` as under ``"raise"`` (as a `_FailedRun`
    under "nan", so the sweep goes on), and the cell's record is made to
    say so.

    Regression: 0.20.0 (#389): the run took the first task's result even
    when another task had raised, while the cell's record was whichever task
    wrote last."""
    from hydra.core.utils import JobStatus

    from mushin.workflows import _FailedRun

    for on_error in ("nan", "raise"):
        runner = launcher.task_function
        runner.on_error = on_error
        runner.recorded.clear()
        tasks = [_task_return(k, i) for i, k in enumerate(kinds)]
        first = tasks[0]
        failing = [i for i, k in enumerate(kinds) if k != "ok"]
        (ret,) = launcher._wait(
            [_Job("9", tasks, tasks=len(tasks))], [(["seed=0"], "x", 0)]
        )
        if not failing:
            assert ret is first and runner.recorded == []
            continue
        i = failing[0]
        assert ret is tasks[i]
        assert runner.recorded == [(tasks[i], "9")]
        if kinds[i] == "sentinel":
            assert ret.status is JobStatus.COMPLETED
            assert str(ret._return_value.exception) == f"task {i}"
        elif on_error == "raise":
            assert ret.status is JobStatus.FAILED
        else:
            assert ret.status is JobStatus.COMPLETED
            assert isinstance(ret._return_value, _FailedRun)
            assert str(ret._return_value.exception) == f"task {i}"


@_PER_EXAMPLE_DIRS
@given(
    status=st.sampled_from(["running", "completed", "failed", "skipped"]),
    run_id=st.sampled_from([RUN, "earlier", None]),
    job_id=st.sampled_from([JOB, "8", None]),
    metrics=_METRICS,
)
@example(status="completed", run_id=RUN, job_id=JOB, metrics={"v": 1.0})
def test_a_completed_record_of_a_job_whose_task_failed_is_recorded_failed(
    tmp_path, status, run_id, job_id, metrics
):
    """When a task of a job of several failed, the cell's record is
    rewritten failed (its metrics file and its `cache_dir` entry removed)
    exactly when it is a completed one of this run's job, which another task
    wrote after the failing one; any other record is left as it was.

    Regression: 0.20.0 (#389): the record was whichever task wrote last, so
    a reload could call the cell completed (with another task's metrics)
    while the run had failed it."""
    from mushin._resume import read_cell_status, write_cell_status
    from mushin._sweep_io import METRICS_FILE, write_metrics_sidecar

    root = _fresh(tmp_path)
    cell = root / "0"
    runner = _runner()
    runner.cache_dir, runner.code_hash = str(root / "cache"), "k"
    entry = root / "cache" / runner._cache_key("c", None)
    write_metrics_sidecar(entry, metrics)
    write_cell_status(
        cell,
        status=status,
        combo=THIS,
        attempt=1,
        config_hash="c",
        code_hash="k",
        run_id=run_id,
        job_id=job_id,
        metrics=write_metrics_sidecar(cell, metrics),
    )
    before = _files(cell)
    runner.record_a_failed_task(_ret(root), JOB)
    if status == "completed" and run_id == RUN and job_id == JOB:
        assert read_cell_status(cell)["status"] == "failed"
        assert not (cell / METRICS_FILE).exists()
        assert not (entry / METRICS_FILE).exists()
    else:
        assert _files(cell) == before
        assert (entry / METRICS_FILE).exists()
