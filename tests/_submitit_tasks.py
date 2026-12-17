# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Tasks for tests/test_submitit_local.py and test_submitit_launcher.py.

They live in a module of their own because submitit pickles a task by
reference: each job is a fresh `python -m submitit.core._submit` process that
imports this module by name, so it must be importable there (the tests put
tests/ on that process's PYTHONPATH).
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from typing import Any

from hydra.experimental.callback import Callback
from omegaconf import OmegaConf

import mushin
from mushin.workflows import BaseWorkflow, MultiRunMetricsWorkflow

# In a job of several tasks, the second (global rank 1) starts this many
# seconds after the first when `MUSHIN_TEST_RANK1_DELAY` says so, as the tasks
# of a multi-node job do: here, on import, which a task does when it
# unpickles its task from this module, before mushin's runner starts.
if os.environ.get("SUBMITIT_LOCAL_GLOBALID") == "1" and os.environ.get(
    "MUSHIN_TEST_RANK1_DELAY"
):
    import time

    time.sleep(float(os.environ["MUSHIN_TEST_RANK1_DELAY"]))
# ... or dies there, before its runner starts, when `MUSHIN_TEST_RANK1_DIES`
# is set, as a task on a lost node does: the first task runs on alone.
if os.environ.get("SUBMITIT_LOCAL_GLOBALID") == "1" and os.environ.get(
    "MUSHIN_TEST_RANK1_DIES"
):
    os._exit(9)


@mushin.sweep
def record_pid(seed):
    return dict(v=float(seed), pid=float(os.getpid()))


@mushin.sweep
def record_pid_with(seed, p):
    """`record_pid` with a parameter a test sets to an interpolation that
    reads the environment (`${oc.env:HOME}`), which mushin's submitit
    driver leaves to each cell's job to settle."""
    return dict(v=float(seed), pid=float(os.getpid()))


@mushin.sweep
def fail_on_one(seed):
    if seed == 1:
        raise RuntimeError("boom")
    return dict(v=float(seed))


@mushin.sweep
def die_on_two(seed):
    if seed == 2:
        # Ends the process with no Python error handling, as an out-of-memory
        # kill or `scancel` ends a job on a cluster.
        os._exit(9)
    return dict(v=float(seed))


@mushin.sweep
def fates(seed):
    """A cell of each fate: the seed `MUSHIN_TEST_DIE` names dies without a
    result, seed 1 raises, and any other completes."""
    if os.environ.get("MUSHIN_TEST_DIE") == str(seed):
        os._exit(9)
    if seed == 1:
        raise RuntimeError("boom")
    return dict(v=float(seed))


@mushin.sweep
def always_dies(seed):
    os._exit(9)


@mushin.sweep
def die_loudly(seed):
    """Writes a long error stream, its cause at the end, then dies."""
    if seed == 1:
        sys.stderr.write("x" * 1_000_000 + "\nthe cause, last\n")
        sys.stderr.flush()
        os._exit(9)
    return dict(v=float(seed))


@mushin.sweep
def die_on_zero_and_two(seed):
    # The first job and the last die, so a launcher that stopped waiting at
    # the first dead job would lose the cell between them.
    if seed in (0, 2):
        os._exit(9)
    return dict(v=float(seed))


def die_plainly(seed):
    """Not a mushin task: a plain Hydra task function that dies."""
    if seed == 1:
        os._exit(9)
    return seed


@mushin.sweep
def die_when_told(seed):
    """Dies on the seed `MUSHIN_TEST_DIE` names: set for one run, unset for
    the resume that follows."""
    if os.environ.get("MUSHIN_TEST_DIE") == str(seed):
        os._exit(9)
    return dict(v=float(seed), pid=float(os.getpid()))


@mushin.sweep
def die_when_told_over_x(x, seed):
    """`die_when_told` with a second axis, for a sweep whose `x` each job
    resolves for itself (an interpolation, #386)."""
    if os.environ.get("MUSHIN_TEST_DIE") == str(seed):
        os._exit(9)
    return dict(v=float(seed))


class NoteJobEnd(Callback):
    """A Hydra callback that does nothing, so a sweep has one. (Hydra's
    `LogJobReturnCallback` served before; Hydra 1.4 deprecates it.) Hydra
    instantiates it by its `_target_` in each job, which imports this
    module there."""


def _die_before_start(num):
    """A `hydra.sweep.subdir` resolver. Inside a job whose number is in
    `MUSHIN_TEST_DIE_BEFORE_START`, it ends the process while Hydra computes
    the cell's dir, before making it (and before mushin's runner starts).
    The driver evaluates the subdir too, outside any job, where it returns
    the default subdir."""
    doomed = os.environ.get("MUSHIN_TEST_DIE_BEFORE_START", "").split(",")
    if os.environ.get("SUBMITIT_EXECUTOR") and str(num) in doomed:
        os._exit(9)
    return str(num)


# Registered on import, which a job does when it unpickles a task from here.
OmegaConf.register_new_resolver(
    "mushin_test_die_before_start", _die_before_start, replace=True
)
# Quoted: Hydra's override grammar takes a nested interpolation only so.
DIE_BEFORE_START = (
    "hydra.sweep.subdir='${mushin_test_die_before_start:${hydra.job.num}}'"
)


def _gate(num):
    """A `hydra.sweep.subdir` resolver. Inside a job whose number is in
    `MUSHIN_TEST_GATE_NUMS`, it waits, while Hydra computes the cell's dir
    (before mushin's runner starts), until the file `MUSHIN_TEST_GATE`
    names exists, so a test sees the job's cell queued. It gives up after
    30 s, well within the jobs' time limit, so a broken test cannot hang a
    job. The driver evaluates the subdir too, outside any job, where it
    returns the default subdir at once."""
    import time
    from pathlib import Path

    gated = os.environ.get("MUSHIN_TEST_GATE_NUMS", "").split(",")
    gate = os.environ.get("MUSHIN_TEST_GATE")
    if os.environ.get("SUBMITIT_EXECUTOR") and gate and str(num) in gated:
        deadline = time.monotonic() + 30
        while not Path(gate).exists() and time.monotonic() < deadline:
            time.sleep(0.05)
    return str(num)


OmegaConf.register_new_resolver("mushin_test_gate", _gate, replace=True)
GATE = "hydra.sweep.subdir='${mushin_test_gate:${hydra.job.num}}'"


@mushin.sweep
def second_task_dies(seed):
    """In a job of two tasks, the second dies on seed 1 after the first has
    started, and the first returns only once it has, so the cell's last
    record is the first task's completed one. Both tasks run mushin's runner
    in the cell's dir; submitit's local tasks set no SLURM variable, only
    their own (SUBMITIT_LOCAL_NTASKS, SUBMITIT_LOCAL_GLOBALID)."""
    import time

    import submitit

    started = f"rank1_started_{seed}"
    if submitit.JobEnvironment().global_rank == 1:
        open(started, "w").close()
        if seed == 1:
            os._exit(9)
    else:
        deadline = time.monotonic() + 50
        while not os.path.exists(started) and time.monotonic() < deadline:
            time.sleep(0.05)
    return dict(v=float(seed))


@mushin.sweep
def unpicklable_result(seed):
    """On seed 0, returns a value a JSON sidecar holds only as text and pickle
    cannot hold at all. The job returns the cell's metrics as that file
    holds them, so submitit saves its result all the same."""
    import threading

    if seed == 0:
        return dict(v=float(seed), lock=threading.Lock())
    return dict(v=float(seed))


@mushin.sweep
def unsaved_result(seed):
    """On seed 0, returns a value a JSON sidecar holds only as text, and
    leaves submitit unable to write the job's result file or its error in
    its place, as a full disk would: the job ends with no result, after its
    runner recorded the cell completed. Only submitit's pickling of the
    job's result fails: the runner writes its record and metrics file as
    JSON, by other means."""
    import errno
    import threading

    if seed == 0:
        from submitit.core import utils

        def disk_full(obj, filename):
            # No path in it: a test compares this error across sweep dirs.
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

        utils.cloudpickle_dump = disk_full
        return dict(v=float(seed), lock=threading.Lock())
    return dict(v=float(seed))


@mushin.sweep
def raises_a_jobs_only_type(seed):
    """In a job of two tasks, the second raises, on seed 0, an error whose
    type comes from `_mushin_jobs_only`, a module a test puts on the jobs'
    PYTHONPATH only: a process without it cannot unpickle that task's
    result, which holds the error. (A value the task returns cannot do
    that: the job returns a cell's metrics as its metrics file holds them,
    as plain JSON types.) The first returns its metrics once the second
    has started: under `cache_dir=`, a first task done before the second
    looks in the cache leaves it the cell's entry to reuse, and the second
    then returns that entry without running."""
    import time

    import submitit

    started = "rank1_started"
    if submitit.JobEnvironment().global_rank == 1:
        open(started, "w").close()
        if seed == 0:
            import _mushin_jobs_only

            raise _mushin_jobs_only.Diverged("loss went to inf")
        return dict(v=float(seed))
    deadline = time.monotonic() + 50
    while not os.path.exists(started) and time.monotonic() < deadline:
        time.sleep(0.05)
    return dict(v=float(seed))


def _after_task_ended(task: int) -> None:
    """Wait until task ``task`` of this job has ended; raise if it never
    does, so a test runs the order it means to.

    The signal is the task's result file, which submitit writes once the
    task's function has returned or raised, so after mushin's runner wrote
    that task's last record (completed, or failed). The cell's own record is
    no such signal: both tasks write it, and the other task's 'running'
    record can replace it, and a fixed sleep only hopes the write has
    landed."""
    import time

    import submitit
    from submitit.core.utils import JobPaths

    env = submitit.JobEnvironment()
    result = JobPaths(env.paths.folder, job_id=env.job_id, task_id=task)
    deadline = time.monotonic() + 20  # well under the job's time limit
    while not result.result_pickle.exists():
        if time.monotonic() > deadline:
            raise TimeoutError(f"task {task} of job {env.job_id} never ended")
        time.sleep(0.05)


@mushin.sweep
def first_task_reports(seed):
    """In a job of two tasks, the first returns metrics at once and the
    second returns None once the first has ended, so after its completed
    record."""
    import submitit

    if submitit.JobEnvironment().global_rank == 0:
        return dict(v=float(seed))
    _after_task_ended(0)
    return None


@mushin.sweep
def none_on_one(seed):
    return None if seed == 1 else dict(v=float(seed))


@mushin.sweep
def second_task_raises_late(seed):
    """In a job of two tasks, the first returns metrics and the second
    raises once the first has ended, so after its completed record (#365)."""
    import submitit

    if submitit.JobEnvironment().global_rank == 0:
        return dict(v=float(seed))
    _after_task_ended(0)
    raise RuntimeError(f"task 1 of seed {seed}")


@mushin.sweep
def first_task_raises_early(seed):
    """In a job of two tasks, the first raises at once and the second
    returns metrics once the first has ended, so after its failed record
    (#365)."""
    import submitit

    if submitit.JobEnvironment().global_rank == 0:
        raise RuntimeError(f"task 0 of seed {seed}")
    _after_task_ended(0)
    return dict(v=float(seed) + 100)


@mushin.sweep
def second_task_raises_early(seed):
    """In a job of two tasks, the second raises at once and the first
    returns metrics once the second has ended, so after its failed record:
    the cell's last record is the first task's completed one (#365)."""
    import submitit

    if submitit.JobEnvironment().global_rank == 1:
        raise RuntimeError(f"task 1 of seed {seed}")
    _after_task_ended(1)
    return dict(v=float(seed))


@mushin.sweep
def seen_repr(a):
    """Each job's ``a`` as its task received it (`test_submitit_local.py`)."""
    return dict(a_repr=repr(a))


@mushin.sweep
def scaled(seed, scale):
    return dict(v=float(seed) * scale)


@mushin.sweep
def env_scaled(seed, n):
    return dict(v=float(n))


# A custom resolver reading a variable `hydra.job.env_set` sets for each job:
# registered in the driver and in every job, which import this module.
OmegaConf.register_new_resolver(
    "mushin_test_n", lambda: os.environ.get("MUSHIN_TEST_N", "1"), replace=True
)


def _job_only():
    """What only a job's environment holds: raises in the driver."""
    return os.environ["SUBMITIT_LOCAL_JOB_ID"]


OmegaConf.register_new_resolver("mushin_test_job_only", _job_only, replace=True)


@dataclass
class _Opt:
    beta: float = 0.5


@dataclass
class CombosConfig:
    """A config for one swept value of each kind. Its `lr` is typed float,
    so a swept `1` reaches the task, and the cell's record, as 1.0."""

    seed: int = 0
    lr: float = 0.0
    n: int = 0
    x: float = 0.0
    name: str = ""
    flag: bool = False
    xs: Any = None
    opt: _Opt = field(default_factory=_Opt)
    m345: Any = None


class Combos(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed, lr, n, x, name, flag, xs, opt, m345):
        return dict(v=float(seed))


# Jobs of several cells (`cells_per_job`, #348).


def _raise_before_start(num):
    """A `hydra.sweep.subdir` resolver. Inside a job, for a cell whose
    number is in `MUSHIN_TEST_RAISE_BEFORE_START`, it raises while Hydra
    computes the cell's dir, so `run_job` raises outside the task (before
    mushin's runner starts). The driver gets the default subdir."""
    doomed = os.environ.get("MUSHIN_TEST_RAISE_BEFORE_START", "").split(",")
    if os.environ.get("SUBMITIT_EXECUTOR") and str(num) in doomed:
        raise RuntimeError(f"cannot place cell {num}")
    return str(num)


OmegaConf.register_new_resolver(
    "mushin_test_raise_before_start", _raise_before_start, replace=True
)
RAISE_BEFORE_START = (
    "hydra.sweep.subdir='${mushin_test_raise_before_start:${hydra.job.num}}'"
)


def _shared_die(num, job_id):
    """A `hydra.sweep.subdir` resolver naming the job's id, ``job_<id>``, as
    ``job_${hydra.job.id}`` does: the cells of one submitit job
    (`cells_per_job`) share its dir, which run() cannot tell before the
    launch (a resolver of the user's may read the job's process), so the
    jobs' claims tell it. Inside a job, for a cell whose number is in
    `MUSHIN_TEST_SHARED_DIE`, it ends the process first, before the cell's
    runner starts."""
    doomed = os.environ.get("MUSHIN_TEST_SHARED_DIE", "").split(",")
    if os.environ.get("SUBMITIT_EXECUTOR") and str(num) in doomed:
        os._exit(9)
    return f"job_{job_id}"


OmegaConf.register_new_resolver("mushin_test_shared_die", _shared_die, replace=True)
SHARED_DIE = (
    "hydra.sweep.subdir='${mushin_test_shared_die:${hydra.job.num},${hydra.job.id}}'"
)


def _per_process(num):
    """A `hydra.sweep.subdir` resolver reading the process it runs in, as
    ``${oc.env:SLURM_ARRAY_TASK_ID,0}`` does: ``driver`` in the driver, so
    every cell there, and ``cell_<num>`` inside a submitit job, a dir per
    cell."""
    if os.environ.get("SUBMITIT_EXECUTOR"):
        return f"cell_{num}"
    return "driver"


OmegaConf.register_new_resolver("mushin_test_per_process", _per_process, replace=True)
PER_PROCESS = "hydra.sweep.subdir='${mushin_test_per_process:${hydra.job.num}}'"


@mushin.sweep
def lr_value(lr, seed):
    return dict(v=float(lr))


@mushin.sweep
def raise_when_told(seed):
    """Raises on the seed `MUSHIN_TEST_RAISE` names: set for one run, unset
    for the resume that follows."""
    if os.environ.get("MUSHIN_TEST_RAISE") == str(seed):
        raise RuntimeError(f"told to raise on {seed}")
    return dict(v=float(seed))


@mushin.sweep
def signal_self_once(seed):
    """Appends ``<seed> <pid>`` to the file `MUSHIN_TEST_RUNS` names on
    every run, and on seed 1's first run sends its own job the signal a
    scheduler sends before a time limit or a preemption (submitit's USR2),
    then waits for submitit's handler to act."""
    import signal
    import time
    from pathlib import Path

    runs = Path(os.environ["MUSHIN_TEST_RUNS"])
    with open(runs, "a") as f:
        f.write(f"{seed} {os.getpid()}\n")
    signalled = runs.with_suffix(".signalled")
    if seed == 1 and not signalled.exists():
        signalled.touch()
        os.kill(os.getpid(), signal.SIGUSR2)
        time.sleep(5)  # the handler requeues or raises well before this ends
    return dict(v=float(seed))


class TwoArgError(Exception):
    """Pickles (its args are the message) but cannot be unpickled: its
    `__init__` takes two arguments."""

    def __init__(self, step, loss):
        super().__init__(f"diverged at step {step}: loss {loss}")
        self.step, self.loss = step, loss


class Tag:
    """A value with no JSON form: a metrics file holds its text, so the
    cell's record names no digest, and cannot stand for a result its job
    did not return."""

    def __init__(self, name):
        self.name = name

    def __eq__(self, other):
        return isinstance(other, Tag) and other.name == self.name

    def __hash__(self):
        return hash(self.name)

    def __repr__(self):
        return f"Tag({self.name!r})"


@mushin.sweep
def two_arg_error_on_one(seed):
    """Seed 1 raises an error the driver cannot unpickle; the others return
    a value their metrics file holds only as its text (`Tag`), so their
    records name no digest and only their job's result gives them."""
    if seed == 1:
        raise TwoArgError(seed, 3.0)
    return dict(v=float(seed), tag=Tag(str(seed)))


class UnpicklableValue(BaseWorkflow):
    """A workflow that reads its results itself, so its jobs return what its
    task returns as it is, where a metrics workflow's return a cell's
    metrics as plain JSON types: on seed 0 a lock, which pickle cannot hold,
    on the others a plain dict."""

    @staticmethod
    def task(seed):
        if seed == 0:
            import threading

            return threading.Lock()
        return dict(v=float(seed))

    def jobs_post_process(self):
        pass


class JobsOnlyValue(BaseWorkflow):
    """A workflow that reads its results itself, so its jobs return what its
    task returns as it is, where a metrics workflow's return a cell's
    metrics as plain JSON types. Seed 0 returns an object whose type comes
    from `_mushin_jobs_only_value`, a module a test puts on the jobs'
    PYTHONPATH only, so the driver cannot load that cell's return."""

    @staticmethod
    def task(seed):
        if seed == 0:
            import _mushin_jobs_only_value

            return _mushin_jobs_only_value.Value(seed)
        return float(seed) * 10

    def jobs_post_process(self):
        pass


@mushin.sweep
def slow(seed):
    """Sleeps `MUSHIN_TEST_SLEEP` seconds (2 by default), for a budget a
    job's later cells start past."""
    import time

    time.sleep(float(os.environ.get("MUSHIN_TEST_SLEEP", "2")))
    return dict(v=float(seed))


# One dict every call fills and returns, as a task that reuses its metrics
# dict does: each cell's return must be its own, not the last cell's (#412).
_SHARED_METRICS: dict = {}


@mushin.sweep
def shared_metrics(seed):
    _SHARED_METRICS["v"] = float(seed)
    return _SHARED_METRICS
