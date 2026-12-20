# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin's SLURM launcher against a real SLURM: the checks of the
cluster-validation runbook (docs/superpowers/cluster-validation-runbook.md,
issue #419) that one node can make. Each test names the runbook's steps.

Marked `slurm_cluster`, which addopts deselects: they need `sbatch` and a
cluster that runs its jobs, the one tests/slurm_cluster/start.sh starts
(CI's `slurm-cluster` job). Run them with ``-m "slurm_cluster and not
slurm_exclusive"``, in parallel if you like; then, alone on the cluster, the
ones marked `slurm_exclusive` too, which preempt every job on the node or
take the node down.

Each test runs its sweep in a driver process (`_slurm_tasks.Driver`) and acts
on the jobs while it waits (``scancel``, ``scontrol requeue``). The test's
task does what the test's plan says for each seed and attempt
(`_slurm_tasks.act`). The cluster holds a requeued job 21 s before it runs it
again (`AuthInfo=cred_expire=20` in tests/slurm_cluster/slurm.conf, where a
site's default holds it two minutes).
"""

import math
import re
import shutil
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path

import pytest
import yaml

import mushin
from _slurm_tasks import (
    Driver,
    cancel_jobs_under,
    completed,
    error,
    job_info,
    record,
    running,
    sacct_states,
    until,
)

pytestmark = [
    pytest.mark.slurm_cluster,
    pytest.mark.skipif(
        shutil.which("sbatch") is None,
        reason="needs SLURM: tests/slurm_cluster/start.sh starts a cluster",
    ),
]

# A job asks to be requeueable (`--requeue`): the test cluster, as many sites
# do, sets JobRequeue=0, under which `scontrol requeue` is refused and a
# preemption or node failure cancels the job. (mushin asks for it itself only
# for `max_num_timeout`.)
REQUEUE = {"additional_parameters": {"requeue": True}}


@pytest.fixture
def start(tmp_path):
    """Start a driver of a sweep into ``tmp_path / "sweep"``. After the test,
    kill the drivers still running and cancel the jobs left."""
    drivers = []

    def start(seeds, **kwargs) -> Driver:
        driver = Driver(tmp_path / "sweep", seeds, **kwargs)
        drivers.append(driver)
        return driver

    yield start
    for driver in drivers:
        driver.kill()
    cancel_jobs_under(tmp_path)


def _nan(values) -> list:
    return ["nan" if math.isnan(v) else v for v in values]


def test_each_cell_records_the_job_that_ran_it(tmp_path, start):
    """T14 step 1: a cell's record names its job, the host it ran on, its
    partition and its logs; the job id is Hydra's, and sacct reports the
    job completed. `show(jobs=True)` lists them."""
    wd = tmp_path / "sweep"
    outcome = start([0, 1, 2]).outcome()
    assert outcome["values"] == {"value": [0.0, 1.0, 2.0], "attempt": [1.0] * 3}
    jobs = []
    for cell in range(3):
        rec = record(wd, cell)
        job = rec["submitit"]
        assert rec["status"] == "completed"
        assert job["job_id"] == rec["job_id"]
        assert (job["host"], job["partition"]) == (socket.gethostname(), "main")
        assert (Path(job["logs"]) / f"{job['job_id']}_0_log.out").is_file()
        hydra = yaml.safe_load((wd / str(cell) / ".hydra" / "hydra.yaml").read_text())
        assert hydra["hydra"]["job"]["id"] == job["job_id"]
        jobs.append(job["job_id"])
    assert len(set(jobs)) == 3
    for job in jobs:
        until(f"sacct to report {job}", lambda job=job: sacct_states(job))
        assert sacct_states(job) == ["COMPLETED"]
    shown = mushin.show(wd, jobs=True)
    assert [(r["status"], r["job"], r["host"]) for r in shown.rows] == [
        ("completed", job, socket.gethostname()) for job in jobs
    ]


@pytest.mark.parametrize("detached", [False, True], ids=["waited", "detached"])
def test_a_job_that_ends_without_a_result_is_a_failed_cell(tmp_path, start, detached):
    """T9, T13 steps 1 and 4: each way a cell's job can end without a
    result fails that cell, named in its error file, and the others still
    complete: the task raises, the job goes past its memory, it is cancelled
    while it runs, and it is cancelled before it starts (which SLURM records
    nowhere, #587). A run that did not wait gets the same from `collect`,
    which refuses while a job has not ended."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2, 3, 4],
        plan={1: ["raise"], 2: ["hog"], 3: ["sleep"], 4: ["sleep"]},
        # One job at a time, so cell 4's is still queued while 3's runs.
        slurm={"mem_gb": 1, "array_parallelism": 1},
        on_error="nan",
        wait=not detached,
    )
    if detached:
        assert driver.outcome()["values"] is None
    job = running(wd, 3)
    if detached:
        with pytest.raises(RuntimeError, match="have not ended; nothing was written"):
            mushin.collect(wd)
    array = job.partition("_")[0]
    subprocess.run(["scancel", f"{array}_4"], check=True)  # queued
    subprocess.run(["scancel", job], check=True)  # running
    if detached:

        def collected():
            try:
                return mushin.collect(wd)
            except RuntimeError as exc:
                assert "have not ended" in str(exc), exc
                return None

        ds = until("collect to settle the cells", collected)
        values = {name: ds[name].values.tolist() for name in ds.data_vars}
    else:
        values = driver.outcome()["values"]
    assert _nan(values["value"]) == [0.0, "nan", "nan", "nan", "nan"]
    assert "seed 1 fails on purpose" in error(wd, 1)
    assert re.search(r"gave no result \(state: (FAILED|OUT_OF_MEMORY)", error(wd, 2))
    assert "gave no result (state: CANCELLED" in error(wd, 3)
    assert "ended before its runner started" in error(wd, 4)
    assert "it wrote no log" in error(wd, 4)
    for cell in range(1, 5):
        assert record(wd, cell)["status"] == "failed"


def test_a_resume_submits_only_the_cells_it_must_compute(tmp_path, start):
    """T11 step 1, T12 steps 1 and 4: three cells per job. A job killed past
    its memory fails the cell it ran and the one it never started, and the
    other job goes on past a cell that raised. A resume with the causes
    gone submits the three failed cells, in one job, and reuses the rest."""
    wd = tmp_path / "sweep"
    slurm = {"mem_gb": 1, "cells_per_job": 3}
    first = start(
        range(6), plan={1: ["hog"], 4: ["raise"]}, slurm=slurm, on_error="nan"
    ).outcome()
    assert _nan(first["values"]["value"]) == [0.0, "nan", "nan", 3.0, "nan", 5.0]
    assert re.search(r"gave no result \(state: (FAILED|OUT_OF_MEMORY)", error(wd, 1))
    assert "ended before its runner started" in error(wd, 2)
    assert "seed 4 fails on purpose" in error(wd, 4)
    # The job that computed each cell (`submitit`), which a reused cell's
    # record keeps; its `job_id` is the job of the run that wrote it.
    jobs = {cell: record(wd, cell)["submitit"]["job_id"] for cell in range(6)}
    assert jobs[0] == jobs[1] == jobs[2] != jobs[3] == jobs[4] == jobs[5]

    second = start(range(6), slurm=slurm, resume=True).outcome()
    assert second["values"]["value"] == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    rerun = {cell: record(wd, cell) for cell in range(6)}
    for cell in (0, 3, 5):
        assert rerun[cell]["reused"] == "resume"
        assert rerun[cell]["submitit"]["job_id"] == jobs[cell]
    resumed = {rerun[cell]["submitit"]["job_id"] for cell in (1, 2, 4)}
    assert len(resumed) == 1 and not resumed & set(jobs.values())


def test_a_job_of_several_cells_requeued_at_its_time_limit_twice(tmp_path, start):
    """T12 step 3 (#590): `max_num_timeout` requeues a job at its time limit
    on a cluster that requeues nothing by default (mushin asks for
    `--requeue`); a second requeue works too (the launcher's classes pickle
    again); and each rerun skips the cells the job finished."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2],
        plan={1: ["sleep", "sleep", "return"]},
        # SIGUSR2 a minute before the two-minute limit, so each run of the
        # job is signalled about a minute in.
        slurm={
            "timeout_min": 2,
            "signal_delay_s": 60,
            "max_num_timeout": 2,
            "cells_per_job": 3,
        },
    )
    job = running(wd, 1)
    assert job_info(job)["Requeue"] == "1"
    outcome = driver.outcome()
    assert outcome["values"] == {"value": [0.0, 1.0, 2.0], "attempt": [1.0, 3.0, 1.0]}
    assert sacct_states(job) == ["REQUEUED", "REQUEUED", "COMPLETED"]


def test_a_job_requeued_after_it_wrote_its_result_is_waited_for(tmp_path, start):
    """#591, #594: a job's result is taken once the run that wrote it has
    ended. SLURM requeues cell 0's job while its process is still exiting
    with the result written: the driver waits for the next run and takes
    that one's result. Cell 1's job is not requeued, and its result is taken
    once it ends."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1],
        plan={0: ["linger:120", "return"], 1: ["linger:5"]},
        slurm=REQUEUE,
    )
    job = completed(wd, 0)["job_id"]
    logs = Path(record(wd, 0)["submitit"]["logs"])
    until("the job's result", (logs / f"{job}_0_result.pkl").is_file)
    assert job_info(job)["JobState"] == "RUNNING"  # still exiting
    subprocess.run(["scontrol", "requeue", job], check=True)
    outcome = driver.outcome()
    assert outcome["values"] == {"value": [0.0, 1.0], "attempt": [2.0, 1.0]}
    assert sacct_states(job) == ["REQUEUED", "COMPLETED"]


def test_a_run_that_did_not_wait_is_collected_after_a_requeue(tmp_path, start):
    """T13 step 5, T15 step 1: `run(wait=False)` returns once its jobs are
    queued. `show(jobs=True)` lists the running cell with its job and host,
    and the queued ones with theirs; `collect` refuses while a job is
    running or requeued, and returns the dataset once every job has ended,
    the requeued cell's from its second run."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2],
        plan={0: ["sleep", "return"]},
        slurm={"array_parallelism": 1, **REQUEUE},
        wait=False,
    )
    assert driver.outcome()["values"] is None
    job = running(wd, 0)
    array = job.partition("_")[0]
    rows = {row["seed"]: row for row in mushin.show(wd, jobs=True).rows}
    assert (rows[0]["status"], rows[0]["job"], rows[0]["host"]) == (
        "running",
        job,
        socket.gethostname(),
    )
    for seed in (1, 2):
        assert (rows[seed]["status"], rows[seed]["job"]) == (
            "queued",
            f"{array}_{seed}",
        )
    # A job's state is read from sacct, which lists a job only once slurmctld
    # has told slurmdbd of it; until then `collect` names it UNKNOWN.
    until(f"sacct to list {job} running", lambda: sacct_states(job) == ["RUNNING"])
    with pytest.raises(RuntimeError, match=r"3 of 3 jobs \(.*RUNNING"):
        mushin.collect(wd)
    subprocess.run(["scontrol", "requeue", job], check=True)
    until(
        f"job {job} to be requeued", lambda: job_info(job).get("JobState") == "PENDING"
    )
    with pytest.raises(RuntimeError, match="have not ended"):
        mushin.collect(wd)

    def collected():
        try:
            return mushin.collect(wd)
        except RuntimeError as exc:
            assert "have not ended" in str(exc), exc
            return None

    ds = until("collect to return", collected)
    assert ds["value"].values.tolist() == [0.0, 1.0, 2.0]
    assert ds["attempt"].values.tolist() == [2.0, 1.0, 1.0]


def test_a_killed_drivers_jobs_are_cancelled_before_a_resume(tmp_path, start):
    """T16 steps 2 to 4, T17 steps 1 and 2: a second driver is refused while
    the first runs; once the first is killed, a resume is refused while its
    jobs may still run, naming `mushin.cancel`; `cancel` (after a dry run
    that cancels nothing) cancels them, then finds nothing; the resume then
    runs every cell."""
    wd = tmp_path / "sweep"
    seeds = [0, 1, 2]
    first = start(seeds, plan={seed: ["sleep"] for seed in seeds})
    job = running(wd, 0)
    array = job.partition("_")[0]
    second = start(seeds, resume=True).outcome()
    assert "another driver is running" in second["raised"], second
    first.kill()
    third = start(seeds, resume=True).outcome()
    assert "may still be queued or running" in third["raised"], third
    assert "mushin.cancel" in third["raised"]
    assert mushin.cancel(wd, dry_run=True) == [array]
    assert job_info(job).get("JobState") == "RUNNING"
    assert mushin.cancel(wd) == [array]
    until(
        f"array {array} to end",
        lambda: all(
            job_info(f"{array}_{s}").get("JobState") != "RUNNING" for s in seeds
        ),
    )
    assert mushin.cancel(wd) == []
    last = start(seeds, resume=True).outcome()
    assert last["values"]["value"] == [0.0, 1.0, 2.0], last


def test_the_request_is_checked_against_the_clusters_partitions():
    """T10 step 2: `mushin.slurm` refuses a partition SLURM does not have
    and a time limit past a partition's, naming the partitions that fit."""
    with pytest.raises(ValueError, match="SLURM has no partition 'nosuch'") as caught:
        mushin.slurm(partition="nosuch", timeout_min=60)
    assert "allows 60 minutes: main, cancel, high" in str(caught.value)
    with pytest.raises(ValueError, match=r"past the limit of partition 'short'"):
        mushin.slurm(partition="short", timeout_min=6)
    assert mushin.slurm(partition="short", timeout_min=5)["partition"] == "short"


def test_an_array_larger_than_the_cluster_takes_is_refused_naming_cells_per_job(
    tmp_path, start
):
    """T12 step 6 (#419): a launch of more jobs than the cluster's
    `MaxArraySize` is refused before anything is sent, naming the limit and
    `cells_per_job` (sbatch's own refusal, "Invalid job array
    specification", named neither), and leaves nothing that stops the next
    run; that run, its cells packed as the refusal says, completes them
    all."""
    from mushin._slurm import max_array_size

    limit = max_array_size()
    assert limit == 201  # tests/slurm_cluster/slurm.conf
    cells = limit + 49
    wd = tmp_path / "sweep"
    raised = start(range(cells)).outcome()["raised"]
    assert raised.startswith("ValueError: ")
    assert f"sends {cells} cells to SLURM as {cells} jobs" in raised
    assert f"MaxArraySize={limit}" in raised and "Nothing was sent" in raised
    assert "cells_per_job" in raised
    assert not list(wd.glob("mushin_jobs/*.sending"))
    assert not list(wd.glob(".submitit/*"))
    outcome = start(range(cells), slurm={"cells_per_job": 25}).outcome()
    assert outcome["values"]["value"] == [float(c) for c in range(cells)]
    assert len({record(wd, c)["job_id"] for c in range(cells)}) == 10


def _ended_at(job: str) -> float:
    """When sacct says the job ended, as a timestamp."""
    out = subprocess.run(
        ["sacct", "--noheader", "--parsable2", "-X", "-j", job, "-o", "End"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return datetime.fromisoformat(out[-1]).timestamp()


def test_a_waiting_driver_sees_a_dead_job_end_within_a_minute(tmp_path, start):
    """T12 step 2 (#419): a job of several cells killed at its time limit
    leaves no result file, so the driver learns of its end from sacct, which
    submitit asks at 2, 4, 8, ... seconds into a launch and at most every
    ten minutes after: the driver of a three-minute job returned 170 to 200
    s after the job ended. It asks at least once a minute now,
    then gives the job 15 seconds for its file. Cell 0 completes, cell 1
    is failed by the timeout signal, cell 2 runs into the limit and cell 3
    never starts."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2, 3],
        plan={1: ["sleep"], 2: ["sleep"]},
        slurm={"timeout_min": 3, "signal_delay_s": 60, "cells_per_job": 4},
        on_error="nan",
    )
    outcome = driver.outcome()
    returned = time.time()
    assert _nan(outcome["values"]["value"]) == [0.0, "nan", "nan", "nan"]
    job = record(wd, 0)["job_id"]
    until(f"sacct to report {job} ended", lambda: "TIMEOUT" in sacct_states(job))
    late = returned - _ended_at(job)
    assert late < 90, f"the driver returned {late:.0f} s after the job ended"


@pytest.mark.slurm_exclusive
def test_a_preempted_job_of_several_cells_skips_the_cells_it_finished(tmp_path, start):
    """T12 step 3 on a preemptible partition (#590): a job that wants every
    CPU of the node preempts the sweep's job, which SLURM requeues; its next
    run skips the cell it finished and runs the one it was running again."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2],
        plan={1: ["sleep", "return"]},
        slurm={"cells_per_job": 3, **REQUEUE},
    )
    job = running(wd, 1)
    _preempt_the_node(tmp_path)
    outcome = driver.outcome()
    assert outcome["values"] == {"value": [0.0, 1.0, 2.0], "attempt": [1.0, 2.0, 1.0]}
    assert sacct_states(job)[0] == "PREEMPTED"


@pytest.mark.slurm_exclusive
def test_a_job_preempted_without_a_requeue_is_a_failed_cell(tmp_path, start):
    """T9: on a partition whose preemption cancels, the cell fails, named
    preempted."""
    wd = tmp_path / "sweep"
    driver = start(
        [0], plan={0: ["sleep"]}, slurm={"partition": "cancel"}, on_error="nan"
    )
    running(wd, 0)
    _preempt_the_node(tmp_path)
    outcome = driver.outcome()
    assert outcome["values"] == {}  # its one cell failed: no metric to hold
    assert "gave no result (state: PREEMPTED)" in error(wd, 0)
    assert record(wd, 0)["status"] == "failed"


@pytest.mark.slurm_exclusive
def test_a_node_failure_requeues_the_job_which_skips_the_cells_it_finished(
    tmp_path, start
):
    """T12 step 3 with a node failure (#590): SLURM requeues the job of a
    node that fails, and its next run skips the cell it finished."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2],
        plan={1: ["sleep", "return"]},
        slurm={"cells_per_job": 3, **REQUEUE},
    )
    job = running(wd, 1)
    node = record(wd, 1)["submitit"]["host"]
    subprocess.run(
        ["scontrol", "update", f"NodeName={node}", "State=DOWN", "Reason=test"],
        check=True,
    )
    try:
        until(
            f"job {job} to be requeued",
            lambda: job_info(job).get("JobState") == "PENDING",
        )
    finally:
        _return_to_service(node)
    outcome = driver.outcome()
    assert outcome["values"] == {"value": [0.0, 1.0, 2.0], "attempt": [1.0, 2.0, 1.0]}
    assert sacct_states(job)[0] == "NODE_FAIL"


def _return_to_service(node: str) -> None:
    """Return a node a test set DOWN to service, and wait until it is.

    Under ReturnToService=2 (tests/slurm_cluster/slurm.conf) the node may be
    back already: it rejoins as soon as its slurmd answers the controller,
    which a ping can ask milliseconds after the DOWN, and the controller then
    refuses RESUME for a node that is IDLE ("Invalid node state transition").
    So the RESUME may fail; what must hold is that the node serves again.
    """
    subprocess.run(
        ["scontrol", "update", f"NodeName={node}", "State=RESUME"],
        capture_output=True,
        check=False,
    )

    def in_service():
        shown = subprocess.run(
            ["scontrol", "--oneliner", "show", "node", node],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
        state = re.search(r"\bState=(\S+)", shown)
        # IDLE+DRAIN, IDLE+NOT_RESPONDING, ...: a flag of a node out of
        # service. A node resumed from DOWN is NOT_RESPONDING until the ping
        # the RESUME sends is answered, about a second later.
        out = {"DOWN", "DRAIN", "DRAINED", "DRAINING", "FAIL", "NOT_RESPONDING"}
        return state and not out & set(state.group(1).split("+"))

    until(f"node {node} to be back in service", in_service, timeout=60)


def _preempt_the_node(folder) -> None:
    """Run a job of the high-priority partition that wants every CPU of the
    node, which preempts every job on it, and wait for it to end."""
    cpus = _node_cpus()
    subprocess.run(
        [
            "sbatch",
            "--partition=high",
            f"--cpus-per-task={cpus}",
            "--mem=100M",
            "--wait",
            f"--output={Path(folder) / 'preemptor.out'}",
            "--wrap=sleep 2",
        ],
        check=True,
        capture_output=True,
    )


def _node_cpus() -> int:
    """The CPUs the node has, as SLURM counts them."""
    out = subprocess.run(
        ["sinfo", "--noheader", "-o", "%c"], capture_output=True, text=True, check=True
    ).stdout
    return int(out.split()[0])
