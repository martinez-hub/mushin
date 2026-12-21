# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin on a SLURM cluster of several machines: the checks of the
cluster-validation runbook (docs/superpowers/cluster-validation-runbook.md,
issue #419) that need two nodes or two login nodes, with no GPU. Each test
names the runbook's steps.

Marked `slurm_multinode`, which addopts deselects: they need the cluster
tests/slurm_multinode/start.sh starts in Docker (CI's `slurm-multinode`
job), whose containers run as machines `ctl` (the controller and first login
node), `c1` (a compute node and the second login node) and `c2`. Run them
with ``-m slurm_multinode --basetemp <dir>``, where ``<dir>`` is one of the
directories start.sh shares with the cluster, as are this checkout and its
interpreter.

Every command that reaches SLURM runs on a machine of the cluster, through
``docker exec`` (`_slurm_tasks.Node`): the drivers, ``mushin.collect``,
``show`` and ``cancel``, and the test's own ``scontrol`` and ``sacct``. The
test reads the files the cluster writes where it is, as one more machine
that shares them.
"""

import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from _slurm_tasks import (
    Driver,
    Node,
    call,
    cancel_jobs_under,
    completed,
    error,
    job_info,
    record,
    running,
    until,
)
from mushin._jobs import JOBS_DIR
from mushin._sweep_io import METRICS_FILE

CTL = Node("mushin-slurm-ctl")
C1 = Node("mushin-slurm-c1")
NODES = ("c1", "c2")


def _cluster_runs() -> bool:
    if shutil.which("docker") is None:
        return False
    shown = subprocess.run(
        ["docker", "inspect", "-f", "{{.State.Running}}", CTL.container],
        capture_output=True,
        text=True,
        check=False,
    )
    return shown.stdout.strip() == "true"


pytestmark = pytest.mark.slurm_multinode

# A job asks to be requeueable, as the cluster sets JobRequeue=0.
REQUEUE = {"additional_parameters": {"requeue": True}}
# A cell of two nodes, one task on each: a rank per node.
TWO_NODES = {"nodes": 2, "tasks_per_node": 1, "cpus_per_task": 1}


@pytest.fixture
def start(tmp_path):
    """Start a driver of a sweep into ``working_dir`` (by default
    ``tmp_path / "sweep"``), on the controller unless ``node`` says where.
    After the test, kill the drivers still running, cancel the jobs left and
    return any node a test drained to service."""
    # Asked here, not in a skipif mark, so that collecting the module (as
    # every Linux test job does, then deselects it) asks Docker nothing.
    if not _cluster_runs():
        pytest.skip("needs the Docker cluster tests/slurm_multinode/start.sh starts")
    if CTL.run(["test", "-d", tmp_path]).returncode:
        pytest.fail(
            f"the cluster does not see {tmp_path}: run pytest with --basetemp "
            "in a directory tests/slurm_multinode/start.sh shares"
        )
    drivers = []

    def start(seeds, *, working_dir=None, node=CTL, **kwargs) -> Driver:
        driver = Driver(working_dir or tmp_path / "sweep", seeds, node=node, **kwargs)
        drivers.append(driver)
        return driver

    yield start
    for driver in drivers:
        driver.kill()
    cancel_jobs_under(tmp_path, CTL)
    for name in NODES:
        # IDLE+DRAIN, DRAINING, DOWN+DRAIN, ...: a drain flag in any state.
        if "DRAIN" in job_info_node(name).get("State", ""):
            CTL.run(["scontrol", "update", f"nodename={name}", "state=resume"])


def job_info_node(name: str) -> dict:
    """``scontrol show node``'s fields of the node."""
    shown = CTL.run(["scontrol", "--oneliner", "show", "node", name])
    return dict(re.findall(r"(\w+)=(\S*)", shown.stdout))


def _rank_lines(logs: Path, job: str) -> dict[int, dict]:
    """What each rank of the job printed of itself (`_slurm_ddp.RANK_PREFIX`),
    by its rank, from each task's log."""
    from _slurm_ddp import RANK_PREFIX

    ranks = {}
    for out in sorted(logs.glob(f"{job}_*_log.out")):
        for line in out.read_text().splitlines():
            if line.startswith(RANK_PREFIX):
                seen = json.loads(line[len(RANK_PREFIX) :])
                ranks[seen["rank"]] = seen
    return ranks


def _node_list(job: str) -> str:
    """The nodes sacct says the job ran on, once it says the job ended."""

    def listed():
        out = CTL.run(
            ["sacct", "-X", "-n", "-P", "-j", job, "-o", "State,NodeList"]
        ).stdout
        rows = [row.split("|") for row in out.split()]
        return rows and rows[-1][0] == "COMPLETED" and rows[-1][1]

    return until(f"sacct to report {job} completed", listed)


@pytest.mark.parametrize("detached", [False, True], ids=["waited", "detached"])
def test_a_cell_trains_across_two_nodes(tmp_path, start, detached):
    """T6, T14 step 2, T13 step 6: a cell of two nodes trains with
    `HydraDDP` (over gloo), one rank on each, then tests in the process
    group the fit formed; its record names the node of rank 0, the only rank
    that writes it, the metrics files are rank 0's alone, and no rank's
    error log says it was terminated without an active exception (#528). A
    run that did not wait gets the same from `collect`, called on the other
    login node."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1], module="_slurm_ddp", raw=True, slurm=TWO_NODES, wait=not detached
    )
    outcome = driver.outcome()
    if detached:
        assert outcome["values"] is None, outcome
        until(
            "both cells to end",
            lambda: all(record(wd, c).get("status") == "completed" for c in (0, 1)),
        )
        outcome = until(
            "collect to return",
            lambda: (got := call(C1, "collect", wd)).get("values") and got,
        )
    assert outcome["values"] == {"world_size": [2.0, 2.0], "test": [1.0, 1.0]}, (
        outcome,
        driver.output(),
    )
    for cell in (0, 1):
        rec = completed(wd, cell)
        job = rec["submitit"]
        assert _node_list(job["job_id"]) == "c[1-2]"
        ranks = _rank_lines(Path(job["logs"]), job["job_id"])
        assert sorted(ranks) == [0, 1], ranks
        assert {ranks[0]["host"], ranks[1]["host"]} == set(NODES)
        assert job["host"] == ranks[0]["host"]
        for seen in ranks.values():
            assert (seen["fit_world"], seen["test_world"], seen["group"]) == (
                2,
                2,
                True,
            )
        written = sorted(p.name for p in (wd / str(cell)).glob("*_metrics.pt"))
        assert written == ["fit_rank0_metrics.pt", "test_rank0_metrics.pt"]
        assert (wd / str(cell) / METRICS_FILE).is_file()
        for err in Path(job["logs"]).glob(f"{job['job_id']}_*_log.err"):
            assert "terminate called without an active exception" not in err.read_text()


def test_a_task_count_the_trainer_does_not_expect_fails_at_once(tmp_path, start):
    """T6: a job of one task on each of two nodes, for a Trainer that
    expects two devices on each, fails its cell with `HydraDDP`'s world-size
    error, at once, rather than hanging at the rendezvous."""
    wd = tmp_path / "sweep"
    outcome = start(
        [0], module="_slurm_ddp", raw=True, slurm=TWO_NODES, devices=2, on_error="nan"
    ).outcome(timeout=300)
    assert outcome.get("values") is not None, outcome
    assert outcome["elapsed"] < 120, outcome
    said = error(wd, 0)
    assert "distributed world size mismatch: the launcher started 2 process" in said
    assert "num_nodes=2 x devices=2 = 4" in said


def test_a_requeued_cell_records_the_node_of_its_new_run(tmp_path, start):
    """T14 step 3: a running cell's job requeued, with its node drained so it
    runs again on the other, records the node of the new run."""
    wd = tmp_path / "sweep"
    driver = start([0], plan={0: ["sleep", "return"]}, slurm=REQUEUE)
    job = running(wd, 0)
    first = record(wd, 0)["submitit"]["host"]
    assert first in NODES
    CTL.run(
        ["scontrol", "update", f"nodename={first}", "state=drain", "reason=T14"],
        check=True,
    )
    CTL.run(["scontrol", "requeue", job], check=True)
    assert driver.outcome()["values"] == {"value": [0.0], "attempt": [2.0]}, (
        driver.output()
    )
    rec = record(wd, 0)
    other = ({*NODES} - {first}).pop()
    assert rec["submitit"]["host"] == other
    assert rec["submitit"]["job_id"] == job


def test_another_login_node_shows_and_collects_a_detached_run(tmp_path, start):
    """T13 step 1, T15 step 1: a run that did not wait, read from the other
    login node: `show` lists its running and queued cells with their jobs,
    `collect` refuses while a job has not ended, then returns what a waited
    run of the same sweep returns (its values, and the failure of its
    failed cell)."""
    wd = tmp_path / "sweep"
    plan = {0: ["sleep:30"], 1: ["raise"]}
    slurm = {"array_parallelism": 1}
    start([0, 1, 2], plan=plan, slurm=slurm, on_error="nan", wait=False).outcome()
    job = running(wd, 0)
    shown = call(C1, "show", wd)
    rows = {(row["status"], row["job"]) for row in shown["rows"]}
    array = job.partition("_")[0]
    assert rows == {
        ("running", job),
        ("queued", f"{array}_1"),
        ("queued", f"{array}_2"),
    }, shown
    refused = call(C1, "collect", wd)
    assert "have not ended" in refused.get("raised", ""), refused
    collected = until(
        "collect to return",
        lambda: (got := call(C1, "collect", wd)).get("values") and got,
        timeout=300,
    )
    waited = start(
        [0, 1, 2],
        working_dir=tmp_path / "waited",
        plan=plan,
        slurm=slurm,
        on_error="nan",
    ).outcome()
    nan = [0.0, "nan", 2.0]
    for got in (collected, waited):
        values = got["values"]["value"]
        assert [("nan" if v != v else v) for v in values] == nan, got
    assert "seed 1 fails on purpose" in error(wd, 1)


def test_a_live_driver_refuses_one_on_another_node(tmp_path, start):
    """T17 step 1: while a driver runs on one login node, a second into the
    same `working_dir` on the other, fresh or resuming, raises a ValueError
    naming the first (its process and host, as its lock file says). Once the
    first returns, its lock is gone and the second goes ahead."""
    wd = tmp_path / "sweep"
    # The local launcher runs the cells one after the other: a minute, in
    # which the two refusals (each a Python process started in a container)
    # are done well before the first returns.
    first = start([0, 1], plan={0: ["sleep:30"], 1: ["sleep:30"]}, local=True)
    until("the first to run a cell", lambda: record(wd, 0).get("status") == "running")
    held = (wd / JOBS_DIR / "driver.lock").read_text().strip()
    assert held == f"run(), process {first.pid()} on host ctl"
    for resume in (False, True):
        second = start([0, 1], node=C1, local=True, resume=resume).outcome()
        assert "another driver is running in working_dir" in second.get("raised", ""), (
            second
        )
        assert f"(run(), process {first.pid()} on host ctl)" in second["raised"]
    assert first.outcome()["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 1.0]}
    assert not (wd / JOBS_DIR / "driver.lock").exists()
    again = start([0, 1], node=C1, local=True, resume=True).outcome()
    assert again["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 1.0]}, again


def test_a_killed_drivers_lock_goes_with_it(tmp_path, start):
    """T17 step 2: a driver killed (``kill -9``) on one login node holds
    nothing: a resume on the other is let through at once, and runs the cell
    the killed driver left."""
    wd = tmp_path / "sweep"
    first = start([0, 1], plan={1: ["sleep:600", "return"]}, local=True)
    until("the first to run cell 1", lambda: record(wd, 1).get("status") == "running")
    first.kill()
    killed = time.monotonic()
    second = start([0, 1], node=C1, local=True, resume=True).outcome()
    assert second["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 2.0]}, second
    assert time.monotonic() - killed < 60


def test_a_killed_drivers_jobs_are_guarded_and_cancelled_from_another_node(
    tmp_path, start
):
    """T13 step 7, T16 step 3, T17 step 5: while the jobs of a driver killed
    on one login node still queue, a resume on the other is refused, naming
    the launch file; `cancel` there cancels the array and removes the launch
    file; a resume then runs the cells."""
    wd = tmp_path / "sweep"
    seeds = [0, 1, 2, 3]
    plan = {s: ["sleep", "return"] for s in seeds}
    driver = start(seeds, plan=plan, slurm={"array_parallelism": 2})
    job = running(wd, 0)
    array = job.partition("_")[0]
    driver.kill()
    refused = start(seeds, node=C1, plan=plan, resume=True).outcome()
    assert "may still be queued or running" in refused.get("raised", ""), refused
    assert f"{wd / JOBS_DIR}" in refused["raised"], refused
    assert "mushin.cancel" in refused["raised"]
    cancelled = call(C1, "cancel", wd)
    assert cancelled.get("cancelled") == [array], cancelled
    assert not list((wd / JOBS_DIR).glob("*.json")), list((wd / JOBS_DIR).iterdir())

    def ended():
        info = job_info(array, CTL)
        return not info or info.get("JobState") in ("CANCELLED", "COMPLETED", "FAILED")

    until("the cancelled array to end", ended)
    # Cells whose jobs never started run their first attempt again: the
    # resume's plan returns at once.
    resumed = start(seeds, node=C1, resume=True).outcome()
    assert resumed["values"]["value"] == [0.0, 1.0, 2.0, 3.0], resumed
