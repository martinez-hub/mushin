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

import json
import math
import os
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
    CONTEXT_PREFIX,
    RESOLVER_ENV,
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
from mushin._sweep_io import MANIFEST_FILE, METRICS_FILE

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
    """Start a driver of a sweep into ``working_dir``, by default
    ``tmp_path / "sweep"``. After the test, kill the drivers still running
    and cancel the jobs left."""
    drivers = []

    def start(seeds, *, working_dir=None, **kwargs) -> Driver:
        driver = Driver(working_dir or tmp_path / "sweep", seeds, **kwargs)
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
        lambda: all(_ended(f"{array}_{s}") for s in seeds),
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


def test_under_raise_a_dead_job_raises_once_the_others_have_ended(tmp_path, start):
    """T9 under ``on_error="raise"``: a job cancelled while it runs raises
    submitit's `UncompletedJobError`, naming the state, and the cell that
    returned is still recorded completed."""
    wd = tmp_path / "sweep"
    driver = start([0, 1], plan={0: ["sleep"]}, on_error="raise")
    job = running(wd, 0)
    completed(wd, 1)
    subprocess.run(["scancel", job], check=True)
    outcome = driver.outcome()
    assert outcome["raised"].startswith("UncompletedJobError"), outcome
    assert "CANCELLED" in outcome["raised"]
    assert record(wd, 0)["status"] == "failed"
    assert record(wd, 1)["status"] == "completed"


def test_a_suspended_or_held_job_is_waited_on(tmp_path, start):
    """T9 (#561): a job suspended while it runs, then resumed, completes
    its cell; so does one requeued and held, then released, which runs
    again. The driver records neither failed meanwhile."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1], plan={0: ["sleep:40"], 1: ["sleep", "return"]}, slurm=REQUEUE
    )
    first = running(wd, 0)
    subprocess.run(["scontrol", "suspend", first], check=True)
    until(f"job {first} to be suspended", lambda: _state(first) == "SUSPENDED")
    time.sleep(20)  # past the driver's look at the job (`_SACCT_EVERY_S`)
    assert record(wd, 0)["status"] == "running"
    assert driver.process.poll() is None
    subprocess.run(["scontrol", "resume", first], check=True)
    second = running(wd, 1)
    subprocess.run(["scontrol", "requeuehold", second], check=True)
    until(f"job {second} to be held", lambda: _state(second) == "PENDING")
    time.sleep(20)
    assert record(wd, 1)["status"] == "running"
    assert driver.process.poll() is None
    subprocess.run(["scontrol", "release", second], check=True)
    outcome = driver.outcome()
    assert outcome["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 2.0]}
    assert sacct_states(second) == ["REQUEUED", "COMPLETED"]


def test_rank_zero_decides_for_every_rank(tmp_path, start):
    """T9 (#453, #406): in jobs of two tasks, every rank of a cell gets rank
    0's attempt, `is_resume` and checkpoint, on its first run and after a
    requeue, and the cell's value is rank 0's. A cell whose rank 1 dies
    after rank 0 returned fails, in its record and the manifest, with no
    metrics file, and a reload reports it failed."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1],
        plan={0: ["sleep", "rank"], 1: ["exit1:3"]},
        slurm={"nodes": 1, "tasks_per_node": 2, **REQUEUE},
        raw=True,
        on_error="nan",
    )
    job = running(wd, 0)
    assert job_info(job)["NumTasks"] == "2"
    logs = Path(record(wd, 0)["submitit"]["logs"])
    until(
        "both ranks to start",
        lambda: all(
            CONTEXT_PREFIX in _text(logs / f"{job}_{rank}_log.out") for rank in (0, 1)
        ),
    )
    subprocess.run(["scontrol", "requeue", job], check=True)
    outcome = driver.outcome()
    assert _nan(outcome["values"]["value"]) == [0.0, "nan"]
    assert _nan(outcome["values"]["attempt"]) == [2.0, "nan"]
    for rank in (0, 1):
        contexts = _contexts(logs / f"{job}_{rank}_log.out")
        assert [(c["attempt"], c["is_resume"], c["rank"]) for c in contexts] == [
            (1, False, rank),
            (2, True, rank),
        ]
    assert record(wd, 1)["status"] == "failed"
    assert "gave no result (state: FAILED)" in error(wd, 1)
    assert not (wd / "1" / METRICS_FILE).exists()
    manifest = json.loads((wd / MANIFEST_FILE).read_text())
    assert manifest["cells"]["seed=1"]["status"] == "failed"
    reloaded = mushin.workflows.MultiRunMetricsWorkflow().load_from_dir(
        wd, METRICS_FILE
    )
    assert [Path(f["working_dir"]).name for f in reloaded.failures] == ["1"]


def test_dead_jobs_are_waited_on_together(tmp_path, start):
    """T9 (#519): twelve cells' jobs cancelled together. The driver returns
    within a minute of the cancel, not 15 s per job, every cell failed."""
    wd = tmp_path / "sweep"
    seeds = range(12)
    driver = start(seeds, plan={s: ["sleep"] for s in seeds}, on_error="nan")
    array = running(wd, 0).partition("_")[0]
    cancelled = time.monotonic()
    subprocess.run(["scancel", array], check=True)
    outcome = driver.outcome()
    late = time.monotonic() - cancelled
    assert outcome["values"] == {}, outcome  # no cell left a metric
    assert late < 60, f"the driver returned {late:.0f} s after the cancel"
    assert all(record(wd, s)["status"] == "failed" for s in seeds)


def test_a_cell_a_fresh_run_never_started_is_its_failure(tmp_path, start):
    """T9 (#406): a fresh run (not a resume) into a finished sweep's
    `working_dir`, whose job for cell 1 is cancelled while it is pending:
    the cell is recorded failed by that run, its earlier result gone, its
    `hydra.yaml` names that run's job, and a reload reports it failed."""
    wd = tmp_path / "sweep"
    assert start([0, 1, 2]).outcome()["values"]["value"] == [0.0, 1.0, 2.0]
    earlier = record(wd, 1)["run_id"]
    driver = start(
        [0, 1, 2],
        plan={0: ["sleep:30"]},
        slurm={"array_parallelism": 1},
        on_error="nan",
    )
    array = running(wd, 0).partition("_")[0]
    subprocess.run(["scancel", f"{array}_1"], check=True)
    outcome = driver.outcome()
    assert _nan(outcome["values"]["value"]) == [0.0, "nan", 2.0]
    rec = record(wd, 1)
    assert (rec["status"], rec["job_id"]) == ("failed", f"{array}_1")
    assert rec["run_id"] != earlier
    assert not (wd / "1" / METRICS_FILE).exists()
    hydra = yaml.safe_load((wd / "1" / ".hydra" / "hydra.yaml").read_text())
    assert hydra["hydra"]["job"]["id"] == f"{array}_1"
    reloaded = mushin.workflows.MultiRunMetricsWorkflow().load_from_dir(
        wd, METRICS_FILE
    )
    assert [Path(f["working_dir"]).name for f in reloaded.failures] == ["1"]


def test_setup_and_a_mapping_reach_the_jobs_script(tmp_path, start):
    """T10 steps 3 and 4 (#497): `mushin.slurm`'s ``setup`` runs once in
    each job, before its one task, and ``additional_parameters`` reach
    `sbatch`: the job's script asks for ``--requeue``, and SLURM says the
    job may be requeued."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1],
        plan={0: ["sleep:20"]},
        slurm={"setup": ["echo setup ran on $HOSTNAME"], **REQUEUE},
    )
    job = running(wd, 0)
    script = subprocess.run(
        ["scontrol", "write", "batch_script", job, "-"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert "#SBATCH --requeue" in script.splitlines()
    assert job_info(job)["Requeue"] == "1"
    assert driver.outcome()["values"]["value"] == [0.0, 1.0]
    for cell in (0, 1):
        rec = record(wd, cell)
        out = _text(Path(rec["submitit"]["logs"]) / f"{rec['job_id']}_0_log.out")
        assert out.count(f"setup ran on {socket.gethostname()}") == 1, out
        assert out.count(f"seed {cell} attempt 1") == 1, out


def test_sample_and_a_cache_submit_only_what_they_must(tmp_path, start):
    """T11 steps 2 and 3: ``sample=2`` of six cells submits an array of two
    tasks; a second sweep with the same ``cache_dir`` into another
    `working_dir` submits nothing, saying so."""
    start(range(6), working_dir=tmp_path / "sampled", sample=2).outcome()
    jobs = {record(tmp_path / "sampled", s).get("job_id") for s in range(6)} - {None}
    assert len(jobs) == 2, jobs
    array = next(iter(jobs)).partition("_")[0]
    until(f"sacct to list {array}", lambda: len(sacct_states(array)) == 2)
    assert sacct_states(array) == ["COMPLETED", "COMPLETED"]

    cache = str(tmp_path / "cache")
    first = start(range(6), working_dir=tmp_path / "first", cache_dir=cache).outcome()
    second = start(range(6), working_dir=tmp_path / "second", cache_dir=cache)
    assert second.outcome()["values"] == first["values"]
    assert "6 of 6 cells need no job" in second.output()
    assert not (tmp_path / "second" / ".submitit").exists()


def test_jobs_of_several_cells_list_and_guard_their_cells(tmp_path, start):
    """T12 steps 1 and 7, T13 step 3 (#556): ten cells, four per job. While
    the jobs run, `show(jobs=True)` lists the cells a job has not reached
    as queued with its id, and `cancel(dry_run=True)` names the array once.
    With the driver killed, a resume is refused while the jobs may run;
    once they end, every record of a job names it, as each cell's
    `hydra.yaml` does, sacct lists three tasks with their node, and a
    resume completes the rest."""
    wd = tmp_path / "sweep"
    seeds = range(10)
    plan = {s: ["sleep", "return"] if s % 4 == 1 else ["return"] for s in seeds}
    driver = start(seeds, plan=plan, slurm={"cells_per_job": 4})
    for cell in (1, 5, 9):
        running(wd, cell)
    jobs = {cell: record(wd, cell)["job_id"] for cell in (0, 1, 4, 5, 8, 9)}
    array = jobs[0].partition("_")[0]
    assert sorted(set(jobs.values())) == [f"{array}_{i}" for i in range(3)]
    rows = {row["seed"]: row for row in mushin.show(wd, jobs=True).rows}
    for cell in (2, 3, 6, 7):
        assert (rows[cell]["status"], rows[cell]["job"]) == (
            "queued",
            f"{array}_{cell // 4}",
        )
    assert mushin.cancel(wd, dry_run=True) == [array]
    driver.kill()
    refused = start(seeds, resume=True).outcome()
    assert "may still be queued or running" in refused["raised"], refused
    subprocess.run(["scancel", array], check=True)
    until(
        f"array {array} to end",
        lambda: all(_ended(f"{array}_{i}") for i in range(3)),
    )
    for cell in (0, 4, 8):
        rec = record(wd, cell)
        assert rec["job_id"] == f"{array}_{cell // 4}"
        hydra = yaml.safe_load((wd / str(cell) / ".hydra" / "hydra.yaml").read_text())
        assert hydra["hydra"]["job"]["id"] == rec["job_id"]
    listed = until(
        f"sacct to list {array}'s three jobs",
        lambda: _sacct_nodes([f"{array}_{i}" for i in range(3)]),
    )
    assert sorted(listed) == [
        (f"{array}_{i}", "CANCELLED", socket.gethostname()) for i in range(3)
    ]
    resumed = start(seeds, resume=True).outcome()
    assert resumed["values"]["value"] == [float(s) for s in seeds], resumed


@pytest.mark.parametrize("next_cell", ["return", "sleep:30"], ids=["quick", "slow"])
def test_a_requeue_kills_a_cells_worker(tmp_path, start, next_cell):
    """T12 step 3 with a worker (#590, #594): `scontrol requeue` while a
    cell runs a child process kills the child, failing the cell, which is
    not saved: the job's next run runs it again and skips the cells that
    completed. The next cell either ends before SLURM kills the job (the
    job wrote its result: the driver waits for its next run) or does not
    (it runs again too)."""
    wd = tmp_path / "sweep"
    driver = start(
        [0, 1, 2],
        plan={1: ["child:60", "return"], 2: [next_cell, "return"]},
        slurm={"cells_per_job": 3, **REQUEUE},
    )
    job = running(wd, 1)
    time.sleep(5)  # the child runs
    subprocess.run(["scontrol", "requeue", job], check=True)
    outcome = driver.outcome()
    attempt = 1.0 if next_cell == "return" else 2.0
    assert outcome["values"] == {
        "value": [0.0, 1.0, 2.0],
        "attempt": [1.0, 2.0, attempt],
    }
    assert sacct_states(job) == ["REQUEUED", "COMPLETED"]


def test_a_thousand_cells_are_submitted_without_waiting(tmp_path, start):
    """T13 step 2: `run(wait=False)` composes a 1,000-cell grid and submits
    it, ten cells per job, in a few minutes at most; `cancel` cancels the
    one array."""
    wd = tmp_path / "sweep"
    outcome = start(
        range(1000), slurm={"cells_per_job": 10, "array_parallelism": 1}, wait=False
    ).outcome(900)
    assert outcome["values"] is None, outcome
    assert outcome["elapsed"] < 300, outcome["elapsed"]
    jobs = list((wd / "mushin_jobs").glob("*.json"))
    assert len(jobs) == 1, jobs
    assert len(mushin.cancel(wd)) == 1


def test_a_resume_is_refused_while_a_detached_runs_jobs_queue(tmp_path, start):
    """T13 step 7: while the jobs of a run that did not wait are queued or
    running, a resume is refused, naming `mushin.collect`."""
    wd = tmp_path / "sweep"
    seeds = [0, 1, 2]
    start(seeds, plan={s: ["sleep"] for s in seeds}, wait=False).outcome()
    running(wd, 0)
    refused = start(seeds, resume=True).outcome()
    assert "may still be queued or running" in refused["raised"], refused
    assert "mushin.collect" in refused["raised"]


def test_without_accounting_collect_reads_scontrol(tmp_path, start, monkeypatch):
    """T13 step 3: where sacct cannot answer (a cluster without accounting),
    `collect` raises, naming the jobs UNKNOWN, while `scontrol` lists one
    running, and records none of their cells; once they are cancelled, it
    fails their cells with the state `scontrol` gives."""
    wd = tmp_path / "sweep"
    fake = tmp_path / "bin"
    fake.mkdir()
    (fake / "sacct").write_text(
        "#!/bin/sh\necho 'sacct: error: Slurm accounting storage is disabled' >&2\n"
        "exit 1\n"
    )
    (fake / "sacct").chmod(0o755)
    start(
        [0, 1, 2],
        plan={0: ["sleep"], 2: ["sleep"]},
        slurm={"array_parallelism": 2},
        wait=False,
        on_error="nan",
    ).outcome()
    first = running(wd, 0)
    second = completed(wd, 1)["job_id"]
    # A cell's record says it completed while its job's process still
    # exits, and `collect` counts that job as not ended (#594) until SLURM
    # says it has.
    until(f"job {second} to end", lambda: _state(second) in (None, "COMPLETED"))
    monkeypatch.setenv("PATH", f"{fake}{os.pathsep}{os.environ['PATH']}")
    with pytest.raises(RuntimeError, match=r"jobs \(UNKNOWN: 2\).*have not ended"):
        mushin.collect(wd)
    assert record(wd, 0)["status"] == "running"
    third = running(wd, 2)
    subprocess.run(["scancel", first, third], check=True)
    ds = until("collect to return", lambda: _collected(wd))
    assert _nan(ds["value"].values.tolist()) == ["nan", 1.0, "nan"]
    for cell in (0, 2):
        assert "gave no result (state: CANCELLED" in error(wd, cell)


def test_cancel_while_the_driver_waits_fails_every_cell(tmp_path, start):
    """T16 steps 1, 2 and 4 (#405): with two of six cells running,
    `scontrol` lists the pending ones under the array; `cancel` after a dry
    run cancels the array, the waiting driver fails every cell (those that
    never started saying so), and a second `cancel` finds nothing."""
    wd = tmp_path / "sweep"
    seeds = range(6)
    driver = start(
        seeds,
        plan={s: ["sleep"] for s in seeds},
        slurm={"array_parallelism": 2},
        on_error="nan",
    )
    first = running(wd, 0)
    running(wd, 1)
    array = first.partition("_")[0]
    pending = job_info(array)
    assert pending["JobState"] == "PENDING", pending
    assert pending["ArrayTaskId"].startswith("2-5"), pending
    assert mushin.cancel(wd, dry_run=True) == [array]
    assert _state(first) == "RUNNING"
    assert mushin.cancel(wd) == [array]
    assert driver.outcome()["values"] == {}
    for cell in (0, 1):
        assert "gave no result (state: CANCELLED" in error(wd, cell)
    for cell in (2, 3, 4, 5):
        assert "ended before its runner started" in error(wd, cell)
    assert mushin.cancel(wd) == []


def test_a_driver_killed_while_it_sends_leaves_its_jobs_named(tmp_path, start):
    """T18 steps 1 to 3 (#582): a driver killed while `sbatch` returns
    leaves a sending record. A resume, a fresh run and `collect` refuse,
    naming it; `show` and `cancel` warn that its jobs may be queued. Once
    the jobs are cancelled and the record deleted, a resume runs them."""
    wd = tmp_path / "sweep"
    wrapper = tmp_path / "slow"
    wrapper.mkdir()
    sbatch = shutil.which("sbatch")
    (wrapper / "sbatch").write_text(
        f'#!/bin/bash\n{sbatch} "$@"\ns=$?\nsleep 60\nexit $s\n'
    )
    (wrapper / "sbatch").chmod(0o755)
    seeds = [0, 1, 2]
    slow = start(
        seeds,
        plan={s: ["sleep"] for s in seeds},
        env={"PATH": f"{wrapper}{os.pathsep}{os.environ['PATH']}"},
    )
    until("the jobs to be queued", lambda: _queued_under(tmp_path))
    slow.kill()
    sending = list((wd / "mushin_jobs").glob("*.sending"))
    assert len(sending) == 1, sending
    # One at a time: two drivers at once would race for the driver lock, and
    # the one that lost would be refused for that, not for the record.
    for resume in (True, False):
        raised = start(seeds, resume=resume).outcome()["raised"]
        assert "stopped while it sent jobs" in raised, raised
        assert sending[0].name in raised
    with pytest.raises(RuntimeError, match="stopped while it sent jobs"):
        mushin.collect(wd)
    with pytest.warns(UserWarning, match="no row lists their cells as queued"):
        mushin.show(wd)
    with pytest.warns(UserWarning, match="cannot cancel the jobs of a run"):
        assert mushin.cancel(wd) == []
    cancel_jobs_under(tmp_path)
    until("the jobs to end", lambda: not _queued_under(tmp_path))
    sending[0].unlink()
    # No plan: every cell returns, whichever attempt it is on.
    resumed = start(seeds, resume=True).outcome()
    assert resumed["values"]["value"] == [0.0, 1.0, 2.0], resumed


def test_a_refused_sbatch_leaves_nothing(tmp_path, start):
    """T18 step 4: an `sbatch` SLURM refuses (an account the user has not)
    fails the run with sbatch's message, and leaves no launch file."""
    wd = tmp_path / "sweep"
    outcome = start([0], slurm={"account": "nosuch"}).outcome()
    assert outcome["raised"].startswith("FailedJobError"), outcome
    assert "Invalid account" in outcome["raised"]
    assert not list(wd.glob("mushin_jobs/*.json"))
    assert not list(wd.glob("mushin_jobs/*.sending"))


def test_a_requeued_attempt_is_handed_its_checkpoint(tmp_path, start):
    """T19 steps 1 and 2 (#399): a requeued attempt of a cell whose config
    resolves differently each time (``${now:...}``) is handed the
    checkpoint its first attempt wrote; a resume under a changed config
    trains from scratch."""
    wd = tmp_path / "sweep"
    driver = start(
        [0],
        plan={0: ["ckpt:600", "ckpt:1"]},
        slurm=REQUEUE,
        note="${now:%H%M%S%f}",
    )
    job = running(wd, 0)
    until("the checkpoint", (wd / "0" / "last.ckpt").is_file)
    subprocess.run(["scontrol", "requeue", job], check=True)
    assert driver.outcome()["values"]["attempt"] == [2.0]
    logs = Path(record(wd, 0)["submitit"]["logs"])
    contexts = _contexts(logs / f"{job}_0_log.out")
    assert [(c["attempt"], c["is_resume"]) for c in contexts] == [
        (1, False),
        (2, True),
    ]
    assert contexts[0]["last_ckpt"] is None
    assert contexts[1]["last_ckpt"] == str(wd / "0" / "last.ckpt")

    resumed = start([0], plan={0: ["ckpt:1"]}, note="changed", resume=True).outcome()
    assert resumed["values"]["attempt"] == [3.0], resumed
    rec = record(wd, 0)
    contexts = _contexts(Path(rec["submitit"]["logs"]) / f"{rec['job_id']}_0_log.out")
    assert [(c["is_resume"], c["last_ckpt"]) for c in contexts] == [(True, None)]


def test_a_config_with_no_fingerprint_hands_on_no_checkpoint(tmp_path, start):
    """T19 step 3 (#563): a cell whose config holds a value a resolver
    builds from an object has no fingerprint. Killed once it wrote a
    checkpoint, it resumes from scratch, its job warning why; a requeue
    within one run is still handed the checkpoint."""
    wd = tmp_path / "sweep"
    env = {RESOLVER_ENV: "1"}
    driver = start(
        [0],
        plan={0: ["ckpt:600", "ckpt:1"]},
        slurm=REQUEUE,
        env=env,
        note="${settings:}",
        on_error="nan",
    )
    job = running(wd, 0)
    until("the checkpoint", (wd / "0" / "last.ckpt").is_file)
    subprocess.run(["scontrol", "requeue", job], check=True)
    until(f"job {job}'s next run", lambda: len(_contexts_of(wd, job)) == 2)
    assert _contexts_of(wd, job)[1]["last_ckpt"] == str(wd / "0" / "last.ckpt")
    driver.kill()
    subprocess.run(["scancel", job], check=True)
    until(f"job {job} to end", lambda: _ended(job))
    resumed = start(
        [0], plan={0: ["ckpt:1"]}, env=env, note="${settings:}", resume=True
    ).outcome()
    assert resumed["values"]["value"] == [0.0], resumed
    rec = record(wd, 0)
    log = Path(rec["submitit"]["logs"]) / f"{rec['job_id']}_0_log"
    assert [
        (c["is_resume"], c["last_ckpt"]) for c in _contexts(Path(f"{log}.out"))
    ] == [(True, None)]
    assert "cannot be shown to be of this config and task code" in _text(
        Path(f"{log}.err")
    )


@pytest.mark.parametrize("left", ["killed", "completed"])
def test_a_record_of_a_run_with_no_fingerprint_matches_a_later_one_never(
    tmp_path, start, left
):
    """T19 step 4 (#600): a cell recorded by a run whose config had no
    fingerprint (a value a resolver builds from an object), then resumed
    with that value gone, so the config has a fingerprint again. Killed
    after it wrote a checkpoint, or completed, it trains from scratch and
    returns a new result; its job warns that the run that recorded it had
    no fingerprint of its config."""
    wd = tmp_path / "sweep"
    env = {RESOLVER_ENV: "1"}
    first = ["ckpt:600"] if left == "killed" else ["ckpt:1"]
    driver = start([0], plan={0: first}, env=env, note="${settings:}")
    if left == "killed":
        job = running(wd, 0)
        until("the checkpoint", (wd / "0" / "last.ckpt").is_file)
        driver.kill()
        subprocess.run(["scancel", job], check=True)
        until(f"job {job} to end", lambda: _ended(job))
    else:
        assert driver.outcome()["values"]["value"] == [0.0]
        job = record(wd, 0)["job_id"]
    resumed = start([0], plan={0: ["ckpt:1"]}, resume=True).outcome()
    assert resumed["values"]["value"] == [0.0], resumed
    rec = record(wd, 0)
    assert (rec["status"], rec.get("reused")) == ("completed", None), rec
    assert rec["job_id"] != job
    log = Path(rec["submitit"]["logs"]) / f"{rec['job_id']}_0_log"
    assert [c["last_ckpt"] for c in _contexts(Path(f"{log}.out"))] == [None]
    assert "the run that recorded it had no fingerprint of its config" in _text(
        Path(f"{log}.err")
    )


def test_a_working_dir_through_a_symlink_names_cells_by_their_real_path(
    tmp_path, start
):
    """T20 (#567): a sweep whose `working_dir` is spelled through a symlink
    names each cell's dir by its resolved path, in its failures and its
    `working_subdir`, as its `working_dir` and a reload do."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real)
    outcome = start(
        [0, 1, 2],
        working_dir=tmp_path / "link" / "sweep",
        plan={1: ["raise"]},
        on_error="nan",
        paths=True,
    ).outcome()
    paths = outcome["paths"]
    root = real.resolve() / "sweep"
    cells = [str(root / str(cell)) for cell in range(3)]
    assert paths["working_dir"] == paths["reloaded_working_dir"] == str(root)
    assert paths["failures"] == [cells[1]]
    assert paths["subdirs"] == paths["reloaded"] == cells


def _collected(wd: Path):
    """`collect`'s dataset, None while it says a job has not ended."""
    try:
        return mushin.collect(wd)
    except RuntimeError as exc:
        assert "have not ended" in str(exc), exc
        return None


def _state(job: str) -> str | None:
    return job_info(job).get("JobState")


def _text(path: Path) -> str:
    """The file's text, "" before it exists."""
    try:
        return path.read_text()
    except FileNotFoundError:
        return ""


def _contexts(log: Path) -> list[dict]:
    """The `mushin_resume` each attempt in a task's log printed."""
    return [
        json.loads(line[len(CONTEXT_PREFIX) :])
        for line in _text(log).splitlines()
        if line.startswith(CONTEXT_PREFIX)
    ]


def _contexts_of(wd: Path, job: str) -> list[dict]:
    """Those cell 0's job printed, before its record names it complete."""
    return _contexts(Path(record(wd, 0)["submitit"]["logs"]) / f"{job}_0_log.out")


def _ended(job: str) -> bool:
    """Whether SLURM has ended the job, or forgotten it. A job cancelled while
    it runs is COMPLETING first, until its processes are gone (submitit's
    outlives SIGTERM until `KillWait`), and is still live to `run()` and
    `cancel` then."""
    return _state(job) in (None, "CANCELLED", "COMPLETED", "FAILED", "TIMEOUT")


def _sacct_nodes(jobs: list[str]) -> list[tuple[str, str, str]]:
    """Each job as sacct lists it: id, state, node; [] until it lists every
    one ended. (Asked of the array alone, sacct may list only the job that
    kept the array's own id.)"""
    out = subprocess.run(
        ["sacct", "--noheader", "--parsable2", "-X", "-j", ",".join(jobs)]
        + ["-o", "JobID,State,NodeList"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    rows = [tuple(line.split("|")) for line in out.splitlines()]
    rows = [(job, state.split()[0], node) for job, state, node in rows]
    ended = all(state not in ("RUNNING", "PENDING") for _, state, _ in rows)
    return rows if len(rows) == len(jobs) and ended else []


def _queued_under(folder) -> bool:
    out = subprocess.run(
        ["squeue", "--noheader", "-o", "%Z"], capture_output=True, text=True
    ).stdout
    root = str(Path(folder).resolve())
    return any(line.startswith(root) for line in out.splitlines())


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
