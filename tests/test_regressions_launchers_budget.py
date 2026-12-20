# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of the `max_total_seconds` budget under
every launcher, and of the rank each process of a multi-task job reads.

The budget is exercised at the task runner a launcher calls (or unpickles,
for a parallel launcher's worker), on a clock these tests control: each
"process" has its own monotonic clock, all share one wall clock, and a
wall-clock step moves only the wall clock. Nothing sleeps, so no assertion
depends on the machine's speed. Ranks come from the environment variables
each launcher sets, which the tests set themselves.
"""

from __future__ import annotations

import contextlib
import json
import os
import pickle
import re
import tempfile
import time
import uuid
import warnings
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it.
_PER_EXAMPLE_DIRS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

_WALL0 = 1_700_000_000.0  # a plausible start: the start file's reader checks it


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _compute(seed):
    return dict(v=float(seed))


def _no_pre_task():
    pass


def _runner(max_total_seconds):
    """The task runner `run()` builds, for a sweep over ``seed``."""
    from mushin._zen import zen
    from mushin.workflows import _TaskRunner

    return _TaskRunner(
        task=zen(_compute),
        pre_task=zen(_no_pre_task),
        swept_names=(),
        base_provenance={},
        on_error="raise",
        inject_resume=False,
        prior_manifest=None,
        max_total_seconds=max_total_seconds,
    )


def _shipped(runner):
    """The runner as a parallel launcher's worker receives it, once per job."""
    return pickle.loads(pickle.dumps(runner))


@pytest.fixture
def outside_hydra(monkeypatch):
    """A runner called directly runs outside a Hydra job; a launch earlier in
    this process can leave Hydra's config set, which would move the sweep
    root the budget's start file goes in."""
    from hydra.core.hydra_config import HydraConfig

    monkeypatch.setattr(HydraConfig.instance(), "cfg", None)


def _run_cell(runner, root: Path, num: int):
    """Call ``runner`` for cell ``num`` in its own dir under ``root``, as a
    launcher runs a cell (in the cell's dir); True when the cell computed,
    False when the budget skipped it."""
    from omegaconf import OmegaConf

    from mushin.workflows import _SkippedRun

    cell = root / str(num)
    cell.mkdir(parents=True, exist_ok=True)
    with contextlib.chdir(cell):
        out = runner(OmegaConf.create({"seed": num}))
    if isinstance(out, _SkippedRun):
        return False
    assert out == {"v": float(num)}
    return True


@contextlib.contextmanager
def _clocks(wall, monotonic):
    """``time.time`` and ``time.monotonic`` read ``wall()`` and
    ``monotonic()`` inside: the runner imports `time` where it reads it."""
    with (
        mock.patch.object(time, "time", wall),
        mock.patch.object(time, "monotonic", monotonic),
    ):
        yield


def _forget_deadline(runner):
    from mushin import workflows

    workflows._BUDGET_DEADLINES.pop(runner.budget_id, None)


@st.composite
def _parallel_sweeps(draw):
    """A sweep's cells, in the order they start, each on one of a few worker
    processes, with the whole seconds that pass before it starts; and each
    process's monotonic clock, which counts from its own origin."""
    procs = draw(st.integers(min_value=1, max_value=3))
    starts = draw(
        st.lists(
            st.tuples(
                st.integers(min_value=0, max_value=procs - 1),
                st.integers(min_value=0, max_value=20),
            ),
            min_size=1,
            max_size=6,
        )
    )
    origins = draw(
        st.lists(
            st.integers(min_value=-(10**6), max_value=10**6),
            min_size=procs,
            max_size=procs,
        )
    )
    return starts, origins


@_PER_EXAMPLE_DIRS
@given(
    sweep=_parallel_sweeps(),
    budget=st.integers(min_value=1, max_value=30).map(lambda s: s + 0.5),
)
# The reported case: joblib, two workers; cells after the deadline ran.
@example(sweep=([(0, 0), (1, 1), (0, 5), (1, 5)], [0, 0]), budget=2.5)
# A worker whose first cell starts after the sweep's deadline.
@example(sweep=([(0, 0), (1, 9)], [0, 500]), budget=2.5)
def test_the_budget_bounds_the_sweep_however_its_cells_are_spread(
    tmp_path, outside_hydra, sweep, budget
):
    """Under a parallel launcher (a fresh copy of the runner per job, jobs
    spread over worker processes, each with its own monotonic clock), a cell
    computes exactly when it starts before ``max_total_seconds`` have passed
    since the sweep's first computed cell, whichever process runs it; a
    start file another run left in the sweep root changes nothing.

    Regression: 0.17.0 (#271): every job unpickled the runner with no
    deadline of its own, so under `launcher="joblib"` the budget never fired
    and every cell ran."""
    from mushin import workflows

    starts, origins = sweep
    root = _fresh(tmp_path)
    # Another run's start, long past: named by that run's id, never read.
    stale = root / f".mushin_budget_start.{uuid.uuid4().hex}"
    stale.write_text(f"{_WALL0 - 10**5!r}\n")
    runner = _runner(budget)
    now = {"wall": _WALL0}
    deadlines: dict = {}  # each process's memory of the run's deadline
    proc = {"p": 0}
    first = None
    for num, (p, gap) in enumerate(starts):
        now["wall"] += gap
        proc["p"] = p
        # This process's memory of the deadline, and only its.
        _forget_deadline(runner)
        if deadlines.get(p) is not None:
            workflows._remember_deadline(runner.budget_id, deadlines[p])
        with _clocks(lambda: now["wall"], lambda: now["wall"] + origins[proc["p"]]):
            computed = _run_cell(_shipped(runner), root, num)
        deadlines[p] = workflows._BUDGET_DEADLINES.get(runner.budget_id)
        if first is None:
            first = now["wall"]
            assert computed  # the first computed cell starts the clock
        else:
            assert computed == (now["wall"] < first + budget)
    _forget_deadline(runner)


@_PER_EXAMPLE_DIRS
@given(
    steps=st.lists(
        st.tuples(
            st.integers(min_value=0, max_value=20),  # seconds that pass
            # A wall-clock step (NTP, DST) before the cell starts.
            st.integers(min_value=-(10**5), max_value=10**5),
        ),
        min_size=1,
        max_size=6,
    ),
    budget=st.integers(min_value=1, max_value=30).map(lambda s: s + 0.5),
)
# The wall clock steps back an hour: the budget must still expire.
@example(steps=[(0, 0), (5, -3600)], budget=2.5)
# The wall clock steps forward an hour: the budget must not expire early.
@example(steps=[(0, 0), (1, 3600)], budget=2.5)
def test_a_wall_clock_step_neither_stretches_nor_expires_the_budget(
    tmp_path, outside_hydra, steps, budget
):
    """Under the default sequential launcher, a cell computes exactly when it
    starts before ``max_total_seconds`` of elapsed (monotonic) time since the
    first computed cell, whatever steps the wall clock takes meanwhile.

    Regression: 0.10.1 (#147): the budget ran on `time.time()`, so a
    wall-clock step mid-sweep stretched it or expired it early."""
    root = _fresh(tmp_path)
    runner = _runner(budget)
    now = {"wall": _WALL0, "mono": 5_000.0}
    first = None
    for num, (gap, step) in enumerate(steps):
        now["mono"] += gap
        now["wall"] += gap + step
        with _clocks(lambda: now["wall"], lambda: now["mono"]):
            computed = _run_cell(runner, root, num)
        if first is None:
            first = now["mono"]
            assert computed
        else:
            assert computed == (now["mono"] < first + budget)
    _forget_deadline(runner)


@_PER_EXAMPLE_DIRS
@given(
    status=st.sampled_from(["running", "completed", "failed", "skipped"]),
    budget_of=st.sampled_from(["this", "another", None]),
    run_of=st.sampled_from(["this", "another", None]),
)
# The reported case: preempted after its 'completed' write, then requeued.
@example(status="completed", budget_of=None, run_of="this")
@example(status="running", budget_of="this", run_of="this")
def test_a_requeued_cell_that_started_under_the_budget_runs_after_it(
    tmp_path, outside_hydra, status, budget_of, run_of
):
    """A cell a scheduler requeued after the deadline enters again with its
    record in its dir: it runs on (its metrics kept) exactly when that record
    says it started under this run's budget, a 'running' one naming this
    budget or an end ('completed', 'failed') this run recorded; any other
    record is a cell that never started, and is skipped.

    Regression: 0.20.0 (#375): only a 'running' record counted, so a cell
    preempted after its 'completed' write was recorded skipped on requeue and
    lost its metrics file."""
    from mushin import workflows
    from mushin._resume import read_cell_status, write_cell_status
    from mushin._sweep_io import write_metrics_sidecar

    root = _fresh(tmp_path)
    runner = _runner(60.0)
    ids = {"this": (runner.budget_id, runner.run_id), "another": ("b" * 32, "r" * 32)}
    cell = root / "0"
    write_metrics_sidecar(cell, {"v": 0.0})  # what the cell's attempt wrote
    write_cell_status(
        cell,
        status=status,
        combo={},
        attempt=1,
        budget_id=ids[budget_of][0] if budget_of else None,
        run_id=ids[run_of][1] if run_of else None,
    )
    # The requeued job is a new process whose deadline has passed.
    workflows._remember_deadline(runner.budget_id, time.monotonic() - 1.0)
    began = (status == "running" and budget_of == "this") or (
        status in ("completed", "failed") and run_of == "this"
    )
    try:
        assert _run_cell(_shipped(runner), root, 0) is began
        assert read_cell_status(cell)["status"] == ("completed" if began else "skipped")
        assert (cell / "mushin_metrics.json").exists() is began
    finally:
        _forget_deadline(runner)


# The variables by which each launcher tells a process it is one of several
# ranks or tasks of one cell (SLURM, submitit's local executor, torchrun), and
# mushin's own single-node launcher's, which are not an external rank.
_RANK_VARS = (
    "SLURM_NTASKS",
    "SLURM_PROCID",
    "SUBMITIT_LOCAL_NTASKS",
    "SUBMITIT_LOCAL_GLOBALID",
    "WORLD_SIZE",
    "RANK",
    "LOCAL_RANK",
)
_COUNTS = st.sampled_from(["0", "1", "2", "4", "x"])
_IDS = st.sampled_from(["0", "1", "3"])
_RANK_ENVS = st.fixed_dictionaries(
    {},
    optional={
        "SLURM_NTASKS": _COUNTS,
        "SLURM_PROCID": _IDS,
        "SUBMITIT_LOCAL_NTASKS": _COUNTS,
        "SUBMITIT_LOCAL_GLOBALID": _IDS,
        "WORLD_SIZE": _COUNTS,
        "RANK": _IDS,
        "LOCAL_RANK": _IDS,
    },
)


@contextlib.contextmanager
def _environment(env):
    """Exactly ``env`` among the rank variables, the rest of the environment
    as it is; all restored after."""
    with mock.patch.dict(os.environ):
        for name in {*_RANK_VARS, *_SEED_RANK_VARS}:
            os.environ.pop(name, None)
        os.environ.update(env)
        yield


def _several(env, count, rank) -> bool:
    try:
        return int(env.get(count, "")) > 1 and rank in env
    except ValueError:
        return False


@_PER_EXAMPLE_DIRS
@given(env=_RANK_ENVS, filter_=st.sampled_from(["error", "ignore", "default"]))
# A task of a submitit_local job of two (tasks_per_node=2), under -W error.
@example(
    env={"SUBMITIT_LOCAL_NTASKS": "2", "SUBMITIT_LOCAL_GLOBALID": "1"}, filter_="error"
)
# A SLURM rank, as #149 found it, and torchrun's.
@example(env={"SLURM_NTASKS": "2", "SLURM_PROCID": "1"}, filter_="default")
@example(env={"WORLD_SIZE": "2", "RANK": "1"}, filter_="default")
# mushin's own single-node launcher's child: not an external rank.
@example(env={"WORLD_SIZE": "2", "LOCAL_RANK": "1"}, filter_="default")
def test_a_cell_run_as_one_of_several_ranks_is_never_cut_by_the_budget(
    tmp_path, outside_hydra, env, filter_
):
    """Past the deadline, a cell is skipped exactly when its process is not
    one of several ranks or tasks of the cell (``SLURM_NTASKS``,
    ``SUBMITIT_LOCAL_NTASKS`` or ``WORLD_SIZE`` above 1, with that launcher's
    per-rank id); a rank computes, under any warning filter, since ranks
    that check the deadline at different moments could diverge.

    Regression: 0.11.0 (#149): a multi-rank (DDP) cell kept the budget, so
    ranks could diverge and hang at rendezvous. 0.20.0 (#372): a task of a
    `submitit_local` job of several kept it too (it sets only submitit's own
    variables), so a late task recorded the cell skipped over the first
    task's result; and a filter that turned the disable warning into an
    error failed the cell."""
    from mushin import workflows

    root = _fresh(tmp_path)
    runner = _shipped(_runner(60.0))
    workflows._remember_deadline(runner.budget_id, time.monotonic() - 1.0)
    rank = (
        _several(env, "SLURM_NTASKS", "SLURM_PROCID")
        or _several(env, "SUBMITIT_LOCAL_NTASKS", "SUBMITIT_LOCAL_GLOBALID")
        or (
            _several(env, "WORLD_SIZE", "RANK")
            or _several(env, "WORLD_SIZE", "SLURM_PROCID")
        )
    )
    try:
        # Recorded, not shown: the disable warning is expected on every rank.
        with _environment(env), warnings.catch_warnings(record=True):
            warnings.simplefilter(filter_)
            assert _run_cell(runner, root, 0) is rank
    finally:
        _forget_deadline(runner)


# --- the rank `seed_everything_per_rank` reads ---------------------------------

_WELL_FORMED = st.integers(min_value=0, max_value=64).map(str)
_MALFORMED = st.sampled_from(["", "x", "1.5", " ", "-1"])
# The variables `seed_everything_per_rank` reads, in its order.
_SEED_RANK_VARS = (
    "MUSHIN_PL_CHILD_RANK",
    "RANK",
    "SLURM_PROCID",
    "LOCAL_RANK",
    "SUBMITIT_LOCAL_GLOBALID",
)
# Lightning reads RANK, LOCAL_RANK and SLURM_PROCID itself (at import, and in
# `seed_everything`'s log line) and raises on a malformed one, so a process
# with one cannot import Lightning: only submitit's id, which Lightning does
# not read, may be malformed beside a variable that decides. mushin writes
# MUSHIN_PL_CHILD_RANK from an int.
_SEED_ENVS = st.fixed_dictionaries(
    {},
    optional={
        "MUSHIN_PL_CHILD_RANK": _WELL_FORMED,
        "RANK": _WELL_FORMED,
        "SLURM_PROCID": _WELL_FORMED,
        "LOCAL_RANK": _WELL_FORMED,
        "SUBMITIT_LOCAL_GLOBALID": st.one_of(_WELL_FORMED, _MALFORMED),
    },
)


def _seeded(base, env, where: Path):
    """``seed_everything_per_rank(base)`` in a process whose rank variables
    are ``env``, run in ``where``: the seed, and the record it wrote."""
    import pytorch_lightning  # noqa: F401 - declared: must import, not skip

    from mushin.lightning import seed_everything_per_rank

    # The environment is restored after: Lightning exports the seed too.
    with _environment(env), contextlib.chdir(where):
        seed = seed_everything_per_rank(base)
    records = {p.name: json.loads(p.read_text()) for p in where.glob("mushin_seed*")}
    return seed, records


@_PER_EXAMPLE_DIRS
@given(
    tasks=st.integers(min_value=2, max_value=8),
    base=st.integers(min_value=0, max_value=2**31),
)
@example(tasks=2, base=0)  # the reported case: tasks_per_node=2, both seed 0
def test_each_task_of_a_local_job_of_several_gets_its_own_seed(tmp_path, tasks, base):
    """The tasks of a `submitit_local` job of several, which set only
    submitit's own variables, are seeded ``base`` to ``base + tasks - 1``,
    one each, and each records its own seed under its own name.

    Regression: 0.20.0 (#376): every such task read rank 0, so all got the
    same seed and wrote rank 0's record."""
    seeds, names = [], set()
    for task in range(tasks):
        where = _fresh(tmp_path)
        env = {
            "SUBMITIT_LOCAL_NTASKS": str(tasks),
            "SUBMITIT_LOCAL_GLOBALID": str(task),
        }
        seed, records = _seeded(base, env, where)
        ((name, record),) = records.items()
        assert record == {"seed": seed, "rank": task}
        seeds.append(seed)
        names.add(name)
    assert seeds == list(range(base, base + tasks))
    assert len(names) == tasks


@_PER_EXAMPLE_DIRS
@given(env=_SEED_ENVS, base=st.integers(min_value=0, max_value=2**31))
# A HydraDDP child of a local task: it inherits the task's id, and its rank
# is its LOCAL_RANK.
@example(env={"LOCAL_RANK": "1", "SUBMITIT_LOCAL_GLOBALID": "0"}, base=7)
# A rank HydraDDP starts in an interactive SLURM shell (`srun --pty bash`),
# which Lightning does not take for a SLURM job: the rank inherits
# SLURM_PROCID=0, and HydraDDP gives it its own rank.
@example(
    env={"MUSHIN_PL_CHILD_RANK": "1", "SLURM_PROCID": "0", "LOCAL_RANK": "1"},
    base=7,
)
# A malformed id after the variable that decides is not read; alone, it
# decides, and is refused.
@example(env={"RANK": "2", "SUBMITIT_LOCAL_GLOBALID": "x"}, base=7)
@example(env={"SUBMITIT_LOCAL_GLOBALID": "x"}, base=7)
def test_the_seed_rank_is_the_first_launcher_variable_set(tmp_path, env, base):
    """The rank a process seeds by is the first of ``MUSHIN_PL_CHILD_RANK``,
    ``RANK``, ``SLURM_PROCID``, ``LOCAL_RANK`` and ``SUBMITIT_LOCAL_GLOBALID``
    that is set, else 0: the rank HydraDDP gives a rank it starts comes
    first, as that rank inherits the others from rank 0, and an id a child
    process inherits from its task comes last, after the child's own
    ``LOCAL_RANK``. The variables after it are not read.

    Regression: 0.20.0 (#376, its review): read before ``LOCAL_RANK``, the
    inherited task id gave every child rank of a task the task's own id.
    Regression: found in an audit of the launchers: a rank HydraDDP started
    in an interactive SLURM shell read the ``SLURM_PROCID=0`` it inherits,
    so took rank 0's seed."""
    deciding = next((name for name in _SEED_RANK_VARS if name in env), None)
    if deciding is not None and not env[deciding].strip().isdigit():
        # The one malformed value this strategy draws for the variable that
        # decides is submitit's id, set alone: the next test's case.
        with pytest.raises(ValueError, match=deciding):
            _seeded(base, env, _fresh(tmp_path))
        return
    expected = int(env[deciding]) if deciding is not None else 0
    seed, records = _seeded(base, env, _fresh(tmp_path))
    assert seed == base + expected
    assert [r["rank"] for r in records.values()] == [expected]


@_PER_EXAMPLE_DIRS
@given(
    deciding=st.sampled_from(_SEED_RANK_VARS),
    value=_MALFORMED,
    others=st.fixed_dictionaries(
        {},
        optional=dict.fromkeys(_SEED_RANK_VARS, st.one_of(_WELL_FORMED, _MALFORMED)),
    ),
    base=st.integers(min_value=0, max_value=2**31),
)
@example(deciding="RANK", value="", others={}, base=0)  # `export RANK=`
@example(deciding="RANK", value="x", others={"SLURM_PROCID": "1"}, base=0)
def test_a_malformed_rank_variable_is_refused_before_seeding(
    tmp_path, deciding, value, others, base
):
    """A malformed or empty rank variable that decides the rank (the first
    of them set) raises a ValueError naming it and its value, before
    anything is seeded or recorded, whatever the variables after it hold.

    Regression: none released; found by a property. 0.10.1 (#147) read past
    such a value to the next variable, which gives ranks on different nodes
    the same ``LOCAL_RANK``, so the same seed, with no word; then Lightning's
    own `seed_everything` raised on ``RANK`` anyway."""
    from mushin.lightning import _cluster

    later = _SEED_RANK_VARS[_SEED_RANK_VARS.index(deciding) + 1 :]
    env = {deciding: value, **{k: v for k, v in others.items() if k in later}}
    where = _fresh(tmp_path)
    with (
        _environment(env),
        contextlib.chdir(where),
        mock.patch.object(_cluster, "seed_everything") as seeded,
        pytest.raises(ValueError, match=re.escape(f"{deciding}={value!r}")),
    ):
        _cluster.seed_everything_per_rank(base)
    seeded.assert_not_called()
    assert list(where.iterdir()) == []  # no seed recorded


# --- the attempt each task of a job of several takes --------------------------

# The test's hook into the task each "rank" runs: the context it was handed,
# the ranks whose whole run happens while rank 0's task runs (after its
# 'running' record, before its 'completed' one), and the runs still to start
# while a task that started before rank 0 waits for its record.
_TASKS: dict = {}


def _waiting(seconds):
    """A task waits for its first task's record (`_resume._pause`): the next
    run that starts meanwhile starts now, else time passes."""
    if _TASKS["waiting"]:
        _TASKS["waiting"].pop(0)()
    else:
        time.sleep(seconds)


def _rank_task(seed):
    from mushin._resume import _CURRENT_RESUME

    rank = int(os.environ["SUBMITIT_LOCAL_GLOBALID"])
    _TASKS["seen"].append((rank, _CURRENT_RESUME.get()))
    if rank == 0:
        for other in _TASKS["during"]:
            _TASKS["run"](other)
    return dict(rank=float(rank))


@_PER_EXAMPLE_DIRS
@given(
    when=st.lists(
        st.sampled_from(["before", "during", "after"]), min_size=1, max_size=3
    ),
    requeued=st.booleans(),
    before=st.sampled_from(
        [
            "nothing",
            "an earlier attempt",
            "and its checkpoint",
            "and another config's checkpoint",
        ]
    ),
    code=st.booleans(),
)
# The reported case: the second task read the first's 'running' record and
# counted it as a prior attempt.
@example(when=["during"], requeued=False, before="nothing", code=True)
@example(
    when=["after", "before", "during"],
    requeued=True,
    before="and its checkpoint",
    code=True,
)
# A task that started before the first, over a record of another config with
# that config's checkpoint, which the first task's record marks foreign
# (#391); and one over a checkpoint of a run this one cannot show is of its
# task code.
@example(
    when=["before"], requeued=False, before="and another config's checkpoint", code=True
)
@example(
    when=["after", "before", "during"],
    requeued=True,
    before="and another config's checkpoint",
    code=True,
)
@example(
    when=["before", "after"], requeued=False, before="and its checkpoint", code=False
)
def test_every_task_of_a_job_of_several_takes_the_attempt_its_first_task_decided(
    tmp_path, outside_hydra, monkeypatch, when, requeued, before, code
):
    """In a job of 2 to 4 tasks, whether each other task reaches the cell
    before the first task (global rank 0) writes 'running' (it waits for
    that record), while its task runs, or after its 'completed', every task
    gets the same attempt, ``is_resume`` and ``last_ckpt``; the attempt
    rises by exactly one per attempt of the job (a SLURM requeue, which
    keeps the job's id, is another); and only the first task writes the
    cell's records and result, so the final record and metrics are its own.
    The checkpoint an earlier run left is every task's when that run's
    record shows nothing else (``code``: the run has its task's fingerprint,
    as `run()` gives one for a task with source), and no task's when it is
    of another config, or this run has no task fingerprint to show it is of
    this code, which the first task warns of (the earlier run had its task's
    fingerprint).

    Regression: none released; found by CI's comparison of a waited and a
    collected run: each task counted its attempt, and decided whether it
    resumed, over whatever record it found, its sibling's 'running' one
    included. Then a task that read the cell's record before the first task
    wrote decided from the record that one replaces, and was handed a
    checkpoint the first task's record marks foreign (#391), or took an
    attempt the first task did not; such a task now waits for the first
    task's record (found in an audit of resume)."""
    from omegaconf import OmegaConf

    import mushin._resume as resume
    from mushin import workflows
    from mushin._resume import STATUS_FILE
    from mushin._zen import zen
    from mushin.workflows import _TaskRunner

    ntasks = len(when) + 1
    cell = _fresh(tmp_path) / "0"
    cell.mkdir()
    prior_attempt = 0
    if before != "nothing":
        # The earlier run's config fingerprint: this config's, or another's.
        # A record of it without one would be of a run that had none, whose
        # checkpoint no later run takes (`_resume.lacked_fingerprints`).
        this_config = resume.resolved_config_hash(
            resume.resolved_config(OmegaConf.create({"seed": 0}))
        )
        resume.write_cell_status(
            cell,
            status="running",
            combo={"seed": 0},
            attempt=3,
            run_id="earlier",
            config_hash="another" if "another config" in before else this_config,
            # The earlier run had its task's source: a run without it
            # (``code`` False) cannot show its checkpoint is of this code.
            code_hash="0123456789abcdef",
        )
        prior_attempt = 3
    if before.endswith("checkpoint"):
        (cell / "last.ckpt").write_text("weights")
    runner = _TaskRunner(
        task=zen(_rank_task),
        pre_task=zen(_no_pre_task),
        swept_names=("seed",),
        base_provenance={},
        on_error="raise",
        inject_resume=True,
        prior_manifest=None,
        max_total_seconds=None,
        code_hash="0123456789abcdef" if code else None,
    )
    # Inside a submitit job: its id, and this cell's job number and choices.
    monkeypatch.setattr(workflows, "_current_job_id", lambda: "7")
    monkeypatch.setattr(workflows, "_current_job_fields", lambda: (0, {}))
    monkeypatch.setattr(
        workflows,
        "_submitit_job_record",
        lambda job_id: {"job_id": job_id, "logs": str(tmp_path / "logs")},
    )
    writers = []
    real_write = resume.write_cell_status

    def write(*args, **kwargs):
        writers.append(int(os.environ["SUBMITIT_LOCAL_GLOBALID"]))
        real_write(*args, **kwargs)

    # Per example (a monkeypatch would wrap the last example's wrapper).
    recording = mock.patch.object(resume, "write_cell_status", write)
    # A task that waits for a record that never comes fails the example,
    # in seconds.
    waiting = mock.patch.multiple(
        resume, _pause=_waiting, ADOPT_WAIT_SECONDS=30.0, create=True
    )

    def run(rank, restart):
        env = {
            "SUBMITIT_LOCAL_NTASKS": str(ntasks),
            "SUBMITIT_LOCAL_GLOBALID": str(rank),
        }
        with _environment(env), mock.patch.dict(os.environ), contextlib.chdir(cell):
            os.environ.pop("SLURM_RESTART_COUNT", None)
            if restart:
                os.environ["SLURM_RESTART_COUNT"] = str(restart)
            runner(OmegaConf.create({"seed": 0}))

    attempts = []
    recording.start()
    waiting.start()
    try:
        _attempts(run, ntasks, when, requeued, before, code, cell, writers, attempts)
    finally:
        waiting.stop()
        recording.stop()
    assert attempts == list(range(prior_attempt + 1, prior_attempt + 1 + len(attempts)))
    assert (cell / STATUS_FILE).exists()


def _attempts(run, ntasks, when, requeued, before, code, cell, writers, attempts):
    """Run each attempt of the job (two, after a requeue), each other task
    reading the cell's record where ``when`` puts it, and check what each
    task took and what was written."""
    from mushin._resume import read_cell_status
    from mushin._sweep_io import read_metrics_sidecar

    for restart in [0, 1] if requeued else [0]:
        others = range(1, ntasks)
        # The tasks that start before the first, then the first: each one
        # starts while the one before it waits for the first task's record.
        starts = [r for r, w in zip(others, when) if w == "before"] + [0]
        _TASKS.update(
            seen=[],
            during=[r for r, w in zip(others, when) if w == "during"],
            run=lambda r, restart=restart: run(r, restart),
            waiting=[lambda r=r, restart=restart: run(r, restart) for r in starts],
        )
        writers.clear()
        # What no wait started (none waits for a record of its attempt that
        # is there) starts in turn.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            while _TASKS["waiting"]:
                _TASKS["waiting"].pop(0)()
        for r, w in zip(others, when):
            if w == "after":
                run(r, restart)
        contexts = {rank: rc for rank, rc in _TASKS["seen"]}
        assert sorted(contexts) == list(range(ntasks))
        first = contexts[0]
        for rank, rc in contexts.items():
            assert (rc.attempt, rc.is_resume, rc.last_ckpt) == (
                first.attempt,
                first.is_resume,
                first.last_ckpt,
            ), rank
        attempts.append(first.attempt)
        assert set(writers) == {0}  # only the first task wrote the cell's records
        record = read_cell_status(cell)
        assert record["status"] == "completed"
        assert (record["attempt"], record.get("restart", 0)) == (first.attempt, restart)
        assert read_metrics_sidecar(cell) == {"rank": 0.0}
        if before.endswith("checkpoint"):
            handed = before == "and its checkpoint" and code
            assert first.last_ckpt == (cell / "last.ckpt" if handed else None)
        refusals = [
            w for w in caught if "cannot be shown to be of this" in str(w.message)
        ]
        # Once, by the attempt that replaced the earlier run's record.
        refused = before == "and its checkpoint" and not code and restart == 0
        assert len(refusals) == int(refused)


@pytest.mark.parametrize("prior", [None, "an earlier attempt's"])
def test_a_task_whose_first_task_records_nothing_raises_in_time(
    tmp_path, monkeypatch, prior
):
    """A task of a job of several, other than its first, waits for the
    first task's record of their attempt; when none comes (the first task
    failed before it reached the cell) it raises TimeoutError once
    `ADOPT_WAIT_SECONDS` have passed, naming the record, rather than decide
    a context the first task may not."""
    import mushin._resume as resume
    from mushin._resume import STATUS_FILE, build_resume_context, write_cell_status

    if prior is not None:
        write_cell_status(
            tmp_path, status="failed", combo={"seed": 0}, attempt=1, run_id="old"
        )
    monkeypatch.setattr(resume, "ADOPT_WAIT_SECONDS", 0.3)
    identity = {"run_id": "r", "job_id": "7", "job_num": None, "restart": 0}
    started = time.monotonic()
    with pytest.raises(TimeoutError, match=rf"{STATUS_FILE}.*first task.*0\.3 s"):
        build_resume_context(tmp_path, {"seed": 0}, adopt=identity)
    assert 0.3 <= time.monotonic() - started < 10


def test_a_task_that_adopts_a_checkpoint_it_cannot_find_raises(tmp_path):
    """The first task recorded a checkpoint this task cannot find: the two
    would resume from different points, so it raises, naming the file."""
    from mushin._resume import build_resume_context, write_cell_status

    identity = {"run_id": "r", "job_id": "7", "job_num": None, "restart": 0}
    write_cell_status(
        tmp_path,
        status="running",
        combo={"seed": 0},
        attempt=2,
        run_id="r",
        job_id="7",
        is_resume=True,
        last_ckpt="last.ckpt",
    )
    with pytest.raises(FileNotFoundError, match="last.ckpt"):
        build_resume_context(tmp_path, {"seed": 0}, adopt=identity)
    (tmp_path / "last.ckpt").write_text("weights")
    rc = build_resume_context(tmp_path, {"seed": 0}, adopt=identity)
    assert (rc.attempt, rc.is_resume, rc.last_ckpt) == (2, True, tmp_path / "last.ckpt")
