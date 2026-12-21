# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin on a real SLURM cluster of GPU nodes: the checks of the
cluster-validation runbook (docs/superpowers/cluster-validation-runbook.md,
issue #419) that CI's clusters cannot run, as they have no GPU and share
their sweeps through one machine's filesystem. Each test names the runbook's
steps.

Marked `slurm_gpu`, which addopts deselects. Run them on a login node of the
cluster, from a checkout whose environment has the `eval`, `lightning` and
`slurm` extras, with ``--basetemp`` in a directory the compute nodes see
(your home or project space, not ``/tmp``)::

    MUSHIN_CLUSTER_PARTITION=<a GPU partition> \\
        uv run --extra eval --extra lightning --extra slurm \\
        pytest tests/test_slurm_gpu.py -m slurm_gpu -p no:cacheprovider \\
        --basetemp "$HOME/mushin-gpu-check" -v

The run writes what each test saw to ``<basetemp>/slurm-gpu-report.md``.
These variables set it up (`Cluster`):

- ``MUSHIN_CLUSTER_PARTITION`` (needed): the partition of the GPU jobs.
- ``MUSHIN_CLUSTER_GPUS``: the GPUs of each node to train on (2).
- ``MUSHIN_CLUSTER_TWO_NODE_GPUS``: the GPUs of each node in the checks of
  two nodes (by default ``MUSHIN_CLUSTER_GPUS``); 1 fits them in a limit of
  two GPUs a user.
- ``MUSHIN_CLUSTER_GPU_TYPE``: a GPU type to ask for (``--gres=gpu:<type>:<n>``
  in place of ``--gpus-per-node=<n>``).
- ``MUSHIN_CLUSTER_CPUS``: the CPUs of each task (4).
- ``MUSHIN_CLUSTER_SLURM``: a JSON object added to each job's launcher config
  (``account``, ``qos``, ``constraint``, ``mem_gb``, ``setup``,
  ``additional_parameters``), and given to ``srun`` as its flags.
- ``MUSHIN_CLUSTER_CPU_PARTITION``: the partition of the jobs that need no
  GPU (by default the GPU partition, each job given one GPU).
- ``MUSHIN_CLUSTER_OTHER_LOGIN``: another login node that shares the
  ``--basetemp`` filesystem, which ``ssh`` reaches without a password, for
  the checks of two login nodes; without it, they are skipped.
- ``MUSHIN_CLUSTER_FILESYSTEMS``: the directories, separated by ``:``, whose
  filesystems the lock checks run on (by default, ``--basetemp``'s).
- ``MUSHIN_CLUSTER_WAIT_MIN``: how long a test waits for its jobs, the
  queue included (60).
- ``MUSHIN_CLUSTER_ACCELERATOR``: ``cpu`` runs the training checks on CPUs
  over gloo, without asking for GPUs, and skips those that need GPUs: a dry
  run of this module's own plumbing on a cluster with no GPU (CI's Docker
  cluster).
"""

import getpass
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from importlib import metadata
from pathlib import Path

import pytest

from _slurm_tasks import (
    HERE,
    TESTS,
    Driver,
    Node,
    call,
    cancel_jobs_under,
    error,
    record,
    running,
    until,
)
from mushin._jobs import JOBS_DIR
from mushin._sweep_io import METRICS_FILE

pytestmark = pytest.mark.slurm_gpu


@dataclass(frozen=True)
class Cluster:
    """The cluster the tests run on, as the environment describes it."""

    partition: str = os.environ.get("MUSHIN_CLUSTER_PARTITION", "")
    gpus: int = int(os.environ.get("MUSHIN_CLUSTER_GPUS") or 2)
    two_node_gpus: int = int(
        os.environ.get("MUSHIN_CLUSTER_TWO_NODE_GPUS")
        or os.environ.get("MUSHIN_CLUSTER_GPUS")
        or 2
    )
    gpu_type: str = os.environ.get("MUSHIN_CLUSTER_GPU_TYPE", "")
    cpus: int = int(os.environ.get("MUSHIN_CLUSTER_CPUS") or 4)
    slurm: dict = field(
        default_factory=lambda: json.loads(
            os.environ.get("MUSHIN_CLUSTER_SLURM") or "{}"
        )
    )
    cpu_partition: str = os.environ.get("MUSHIN_CLUSTER_CPU_PARTITION", "")
    other_login: str = os.environ.get("MUSHIN_CLUSTER_OTHER_LOGIN", "")
    filesystems: tuple = tuple(
        p for p in os.environ.get("MUSHIN_CLUSTER_FILESYSTEMS", "").split(":") if p
    )
    wait: float = 60 * float(os.environ.get("MUSHIN_CLUSTER_WAIT_MIN") or 60)
    accelerator: str = os.environ.get("MUSHIN_CLUSTER_ACCELERATOR") or "gpu"

    @property
    def on_gpus(self) -> bool:
        return self.accelerator == "gpu"

    def gpu_request(self, gpus: int) -> dict:
        """The launcher config's request of ``gpus`` GPUs on each node."""
        if not self.on_gpus or not gpus:
            return {}
        if self.gpu_type:
            return {"gres": f"gpu:{self.gpu_type}:{gpus}"}
        return {"gpus_per_node": gpus}

    def jobs(self, nodes: int, tasks: int, *, gpus=None, cpu=False) -> dict:
        """The launcher config of a job of ``nodes`` nodes of ``tasks`` tasks
        each, given ``gpus`` GPUs on each (`gpus`; with ``cpu``, none, on
        the CPU partition if there is one)."""
        if cpu and self.cpu_partition:
            partition, gpus = self.cpu_partition, 0
        else:
            partition = self.partition
            gpus = (1 if cpu else self.gpus) if gpus is None else gpus
        return {
            "partition": partition,
            "nodes": nodes,
            "tasks_per_node": tasks,
            "cpus_per_task": self.cpus,
            "timeout_min": 20,
            **self.gpu_request(gpus),
            **self.slurm,
        }

    def srun(self, minutes: int) -> list[str]:
        """``srun``'s flags for a step of one task on one node, with `gpus`
        GPUs. It is named ``interactive``, so that Lightning does not take
        SLURM for what starts the ranks, as in an interactive allocation
        (runbook T1): mushin starts them."""
        flags = [
            "srun",
            "--job-name=interactive",
            f"--partition={self.partition}",
            "--nodes=1",
            "--ntasks=1",
            f"--cpus-per-task={self.cpus}",
            f"--time={minutes}",
        ]
        if self.on_gpus:
            flags.append(
                f"--gres=gpu:{self.gpu_type}:{self.gpus}"
                if self.gpu_type
                else f"--gpus-per-node={self.gpus}"
            )
        for key in ("account", "qos", "constraint", "exclude", "comment"):
            if self.slurm.get(key):
                flags.append(f"--{key}={self.slurm[key]}")
        if self.slurm.get("mem_gb"):
            flags.append(f"--mem={self.slurm['mem_gb']}G")
        for key, value in (self.slurm.get("additional_parameters") or {}).items():
            flag = "--" + key.replace("_", "-")
            flags.append(flag if value is True else f"{flag}={value}")
        return flags

    def stepped(self, argv) -> list[str]:
        """``argv`` after the launcher config's ``setup`` lines, if any."""
        if not self.slurm.get("setup"):
            return [str(a) for a in argv]
        script = "\n".join([*self.slurm["setup"], 'exec "$@"'])
        return ["bash", "-c", script, "bash", *map(str, argv)]


CLUSTER = Cluster()
OTHER = Node(host=CLUSTER.other_login) if CLUSTER.other_login else None
STRATEGIES = {"ddp": "HydraDDP", "fsdp": "HydraFSDP"}


class Srun(Node):
    """A command run as the one step of an allocation of one node, by
    ``srun`` (`Cluster.srun`): from this login node, on a compute node."""

    def __init__(self, minutes: int):
        super().__init__()
        self.minutes = minutes

    def argv(self, argv, *, env=None, cwd=None) -> list[str]:
        # srun hands the step this process's environment and directory.
        return [*CLUSTER.srun(self.minutes), *CLUSTER.stepped(argv)]


def _need_the_cluster() -> None:
    """Skip unless this is a login node of a cluster the environment names;
    fail on a setting no test can use."""
    if not CLUSTER.partition:
        pytest.skip("set MUSHIN_CLUSTER_PARTITION to a partition of GPU nodes")
    if shutil.which("sbatch") is None or shutil.which("srun") is None:
        pytest.skip("needs SLURM's commands: run it on a login node")
    if CLUSTER.gpus < 2:
        pytest.fail("MUSHIN_CLUSTER_GPUS must be 2 or more: the checks spread ranks")
    if CLUSTER.two_node_gpus < 1:
        pytest.fail("MUSHIN_CLUSTER_TWO_NODE_GPUS must be 1 or more")


def _default_basetemp() -> Path:
    return Path(tempfile.gettempdir()) / f"pytest-of-{getpass.getuser()}"


@pytest.fixture
def start(tmp_path):
    """Start a driver of a sweep into ``working_dir`` (by default
    ``tmp_path / "sweep"``), on this login node unless ``node`` says where.
    After the test, kill the drivers still running and cancel the jobs
    left."""
    _need_the_cluster()
    if tmp_path.is_relative_to(_default_basetemp()):
        pytest.fail(
            f"{tmp_path} is on this machine alone: run pytest with --basetemp "
            "in a directory the compute nodes see"
        )
    drivers = []

    def start(seeds, *, working_dir=None, node=HERE, **kwargs) -> Driver:
        driver = Driver(working_dir or tmp_path / "sweep", seeds, node=node, **kwargs)
        drivers.append(driver)
        return driver

    yield start
    for driver in drivers:
        driver.kill()
    cancel_jobs_under(tmp_path)


def _version(dist: str) -> str:
    try:
        return metadata.version(dist)
    except metadata.PackageNotFoundError:
        return "not installed"


def _shown(argv) -> str:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return f"({exc})"
    return (done.stdout or done.stderr).strip()


@pytest.fixture(scope="session")
def report_file(tmp_path_factory) -> Path:
    """``<basetemp>/slurm-gpu-report.md``, begun with what ran where."""
    import mushin

    path = tmp_path_factory.getbasetemp() / "slurm-gpu-report.md"
    # The checkout under test, which may not be the installed distribution.
    checkout = _shown(["git", "-C", TESTS.parent, "describe", "--always", "--dirty"])
    versions = ", ".join(
        f"{dist} {_version(dist)}"
        for dist in ("torch", "pytorch-lightning", "submitit", "hydra-core")
    )
    settings = {k: v for k, v in os.environ.items() if k.startswith("MUSHIN_CLUSTER_")}
    path.write_text(
        "# mushin on a GPU cluster (#419)\n\n"
        f"- {time.strftime('%Y-%m-%d %H:%M %Z')}, login node {socket.gethostname()}\n"
        f"- mushin {mushin.__version__} at {checkout}; "
        f"Python {sys.version.split()[0]}; {versions}\n"
        f"- {_shown(['sinfo', '--version'])}\n"
        f"- settings: `{json.dumps(settings)}`\n"
    )
    return path


@pytest.fixture
def report(request, report_file):
    """Add lines under the test's name to the report."""

    def report(*lines: str) -> None:
        with report_file.open("a") as out:
            out.write(f"\n## {request.node.name}\n\n")
            out.write("".join(f"- {line}\n" for line in lines))

    return report


def _ranks(cell: Path, stage: str) -> dict[int, dict]:
    """What each rank of the cell wrote of its stage, by its global rank."""
    return {
        int(p.stem.partition("-")[2]): json.loads(p.read_text())
        for p in (cell / "ranks").glob(f"{stage}-*.json")
    }


def _checked_ranks(cell: Path, stage: str, strategy: str, world: int, nodes: int):
    """The cell's ranks of the stage, once checked: ``world`` of them over
    ``nodes`` hosts, in one process group of the strategy's backend, each on
    a GPU of its own."""
    ranks = _ranks(cell, stage)
    assert sorted(ranks) == list(range(world)), (stage, ranks)
    assert len({seen["host"] for seen in ranks.values()}) == nodes, ranks
    for seen in ranks.values():
        assert seen["world"] == world, seen
        assert seen["strategy"] == STRATEGIES[strategy], seen
        assert seen["backend"] == ("nccl" if CLUSTER.on_gpus else "gloo"), seen
    if CLUSTER.on_gpus:
        # A GPU's UUID names it on every host and in every process.
        assert len({seen["gpu"] for seen in ranks.values()}) == world, ranks
    return ranks


def _check_cell(cell: Path, strategy: str, world: int, nodes: int, test: bool):
    """Each rank of the cell trained rank 0's module, FSDP each on a shard
    of it; only rank 0 wrote metrics; with ``test``, the test stage ran in
    the fit's group of ranks."""
    from _slurm_gpu import FILLED_SUM, FULL_NUMEL

    fit = _checked_ranks(cell, "fit", strategy, world, nodes)
    for seen in fit.values():
        assert seen["first_sum"] == pytest.approx(FILLED_SUM), (
            "a rank did not train rank 0's module",
            fit,
        )
        if strategy == "ddp":
            assert seen["local_numel"] == FULL_NUMEL, seen
        else:
            assert seen["local_numel"] < FULL_NUMEL, ("FSDP did not shard", seen)
    if strategy == "fsdp":
        assert sum(seen["local_numel"] for seen in fit.values()) >= FULL_NUMEL, fit
    stages = ["fit", "test"] if test else ["fit"]
    if test:
        _checked_ranks(cell, "test", strategy, world, nodes)
    written = sorted(p.name for p in cell.glob("*_metrics.pt"))
    assert written == [f"{s}_rank0_metrics.pt" for s in stages], written
    assert (cell / METRICS_FILE).is_file()
    return fit


def _check_logs(wd: Path, cell: int) -> str:
    """The cell's job, once none of its tasks' logs says it was terminated
    without an active exception (#528)."""
    job = record(wd, cell)["submitit"]
    for err in Path(job["logs"]).glob(f"{job['job_id']}_*_log.err"):
        assert "terminate called without an active exception" not in err.read_text()
    return job["job_id"]


def _gpus_seen(ranks: dict) -> str:
    return "; ".join(
        f"rank {r}: {seen['host']} {seen['device']} {seen['gpu']}"
        for r, seen in sorted(ranks.items())
    )


def test_the_request_is_checked_against_the_clusters_partitions(report, report_file):
    """T10 steps 1 and 2: the cluster's partitions as `scontrol` and `sinfo`
    state them (written beside the report, for the check's stand-ins), and
    `mushin.slurm` refusing a partition SLURM does not have, naming those
    that fit, and a time limit past the partition's, but not with a QoS,
    which may allow more."""
    _need_the_cluster()
    import mushin
    from mushin._slurm import _minutes

    listing = report_file.with_name("slurm-partitions.txt")
    listing.write_text(
        _shown(["scontrol", "--all", "--oneliner", "show", "partition"])
        + "\n\n"
        + _shown(["sinfo", "-o", "%P %l %G"])
        + "\n"
    )
    lines = [f"the partitions: {listing.name}, beside this report"]
    missing = "mushin-no-such-partition"
    with pytest.raises(ValueError, match=f"SLURM has no partition '{missing}'") as no:
        mushin.slurm(partition=missing, timeout_min=10)
    lines.append(f"no such partition: {no.value}")
    shown = _shown(["scontrol", "--oneliner", "show", "partition", CLUSTER.partition])
    limit = _minutes(dict(re.findall(r"(\w+)=(\S*)", shown)).get("MaxTime", ""))
    if limit is None or limit == float("inf"):
        lines.append(f"{CLUSTER.partition} has no time limit to pass: `{shown}`")
    else:
        past = int(limit) + 1
        with pytest.raises(ValueError, match="past the limit of partition") as over:
            mushin.slurm(partition=CLUSTER.partition, timeout_min=past)
        lines.append(f"past the limit: {over.value}")
        qos = CLUSTER.slurm.get("qos") or "normal"
        given = mushin.slurm(partition=CLUSTER.partition, timeout_min=past, qos=qos)
        assert given["partition"] == CLUSTER.partition
    report(*lines)


def test_a_job_of_one_gpu_runs_its_setup_and_its_cell_once(tmp_path, start, report):
    """T10 step 3: a two-cell sweep of `mushin.slurm(gpus=1, setup=...)` on
    the GPU partition: each job's log shows the setup line once and the cell
    once, and sacct shows one task in each of its steps."""
    wd = tmp_path / "sweep"
    slurm = {
        **{k: v for k, v in CLUSTER.slurm.items() if k != "setup"},
        "partition": CLUSTER.partition,
        "timeout_min": 10,
        "setup": [*CLUSTER.slurm.get("setup", []), "echo setup ran on $HOSTNAME"],
    }
    if CLUSTER.on_gpus and CLUSTER.gpu_type:
        slurm["gres"] = f"gpu:{CLUSTER.gpu_type}:1"
    elif CLUSTER.on_gpus:
        slurm["gpus"] = 1
    driver = start([0, 1], slurm=slurm)
    outcome = driver.outcome(timeout=CLUSTER.wait)
    assert outcome.get("values", {}).get("value") == [0.0, 1.0], (
        outcome,
        driver.output(),
    )
    lines = []
    for cell in (0, 1):
        rec = record(wd, cell)
        job = rec["submitit"]["job_id"]
        out = (Path(rec["submitit"]["logs"]) / f"{job}_0_log.out").read_text()
        assert out.count("setup ran on ") == 1, out
        assert out.count(f"seed {cell} attempt 1") == 1, out
        steps = _shown(["sacct", "-n", "-P", "-j", job, "-o", "JobID,NTasks"])
        tasks = [row.split("|")[1] for row in steps.splitlines() if "|" in row]
        assert all(n in ("", "1") for n in tasks), steps
        lines.append(f"cell {cell}: job {job}, sacct `{' '.join(steps.split())}`")
    report(*lines)


ONE_NODE = [
    pytest.param("ddp", "spawned", id="ddp-spawned"),
    pytest.param("ddp", "tasks", id="ddp-tasks"),
    pytest.param("fsdp", "spawned", id="fsdp-spawned"),
    pytest.param("fsdp", "tasks", id="fsdp-tasks"),
]


@pytest.mark.parametrize(("strategy", "launch"), ONE_NODE)
def test_one_node_trains_each_cell_on_all_its_gpus(
    tmp_path, start, report, strategy, launch
):
    """T1 (`HydraDDP`), T3 (`HydraFSDP`): each cell of a sweep trains on
    every GPU of one node, one rank on each, in a group over NCCL. Every
    rank trains rank 0's module (rank 0's task set its weights; the others
    built theirs anew), FSDP each on a shard of it, and only rank 0 writes
    the cell's metrics. ``spawned``: in an allocation of one task, as from
    an interactive shell, where rank 0 starts the others; ``tasks``: as a
    job of a task per GPU, which SLURM starts, the cell then tested in the
    group its fit formed. (`HydraFSDP` runs one stage of a Trainer whose
    ranks it starts: its docstring says why.)"""
    if strategy == "fsdp" and not CLUSTER.on_gpus:
        pytest.skip("FSDP shares rank 0's module states only from a GPU")
    wd = tmp_path / "sweep"
    test = not (strategy == "fsdp" and launch == "spawned")
    kit = {
        "mode": "train",
        "strategy": strategy,
        "accelerator": CLUSTER.accelerator,
        "devices": CLUSTER.gpus,
        "nodes": 1,
        "test": test,
    }
    if launch == "spawned":
        driver = start([0, 1], node=Srun(30), local=True, kit=kit, module="_slurm_gpu")
    else:
        jobs = CLUSTER.jobs(1, CLUSTER.gpus)
        driver = start([0, 1], slurm=jobs, raw=True, kit=kit, module="_slurm_gpu")
    outcome = driver.outcome(timeout=CLUSTER.wait)
    expected = {"world_size": [float(CLUSTER.gpus)] * 2}
    if test:
        expected["test"] = [1.0, 1.0]
    assert outcome.get("values") == expected, (outcome, driver.output())
    lines = [f"run() returned in {outcome['elapsed']} s"]
    for cell in (0, 1):
        fit = _check_cell(wd / str(cell), strategy, CLUSTER.gpus, 1, test)
        if launch == "tasks":
            lines.append(f"cell {cell}: job {_check_logs(wd, cell)}")
        lines.append(f"cell {cell}: {_gpus_seen(fit)}")
    report(*lines)


@pytest.mark.parametrize("strategy", ["ddp", "fsdp"])
def test_two_nodes_train_each_cell_on_all_their_gpus(tmp_path, start, report, strategy):
    """T6 (`HydraDDP`), T7 (`HydraFSDP`): each cell is a job of two nodes,
    a task per GPU (`two_node_gpus` on each), which trains on every GPU of
    both in one group over NCCL, then tests in the group its fit formed:
    every rank trains rank 0's module, only rank 0 writes the cell's
    metrics, and no rank's error log says it was terminated without an
    active exception (#528)."""
    if strategy == "fsdp" and not CLUSTER.on_gpus:
        pytest.skip("FSDP shares rank 0's module states only from a GPU")
    wd = tmp_path / "sweep"
    per_node = CLUSTER.two_node_gpus
    world = 2 * per_node
    kit = {
        "mode": "train",
        "strategy": strategy,
        "accelerator": CLUSTER.accelerator,
        "devices": per_node,
        "nodes": 2,
        "test": True,
    }
    jobs = CLUSTER.jobs(2, per_node, gpus=per_node)
    driver = start([0, 1], slurm=jobs, raw=True, kit=kit, module="_slurm_gpu")
    outcome = driver.outcome(timeout=CLUSTER.wait)
    expected = {"world_size": [float(world)] * 2, "test": [1.0, 1.0]}
    assert outcome.get("values") == expected, (outcome, driver.output())
    lines = [f"run() returned in {outcome['elapsed']} s"]
    for cell in (0, 1):
        fit = _check_cell(wd / str(cell), strategy, world, 2, test=True)
        assert record(wd, cell)["submitit"]["host"] == fit[0]["host"]
        lines.append(f"cell {cell}: job {_check_logs(wd, cell)}")
        lines.append(f"cell {cell}: {_gpus_seen(fit)}")
    report(*lines)


def _ran_for(job: str) -> str:
    """How long sacct says the job ran, or why it cannot say."""
    shown = _shown(["sacct", "-X", "-n", "-P", "-j", job, "-o", "Elapsed"])
    return shown.splitlines()[-1] if shown else "(sacct said nothing)"


def test_a_task_count_the_trainer_does_not_expect_fails_at_once(
    tmp_path, start, report
):
    """T6: a job of a task and a GPU on each of two nodes, for a Trainer
    that expects one rank on one node, fails its cell with `HydraDDP`'s
    world-size error rather than hanging at the rendezvous. (Two GPUs in
    all, within a limit of two a user.)"""
    wd = tmp_path / "sweep"
    kit = {
        "mode": "train",
        "strategy": "ddp",
        "accelerator": CLUSTER.accelerator,
        "devices": 1,
        "nodes": 1,
        "test": False,
    }
    jobs = CLUSTER.jobs(2, 1, gpus=1)
    driver = start(
        [0], slurm=jobs, raw=True, kit=kit, module="_slurm_gpu", on_error="nan"
    )
    outcome = driver.outcome(timeout=CLUSTER.wait)
    assert outcome.get("values") is not None, (outcome, driver.output())
    said = error(wd, 0)
    assert "distributed world size mismatch: the launcher started 2 process" in said
    assert "num_nodes=1 x devices=1 = 1" in said
    job = record(wd, 0)["submitit"]["job_id"]
    report(f"job {job} ran for {_ran_for(job)}", said.strip().splitlines()[-1])


def test_packing_puts_the_cells_on_every_gpu_in_turn(tmp_path, start, report):
    """T2: on a node of `gpus` GPUs, twice as many cells run at once (the
    joblib launcher), each pinned by `pin_gpu_round_robin` to the GPU of its
    turn: each cell sees one GPU, the cells of one turn the same one, and
    every GPU of the allocation takes two."""
    if not CLUSTER.on_gpus:
        pytest.skip("packs cells onto GPUs")
    wd = tmp_path / "sweep"
    cells = 2 * CLUSTER.gpus
    kit = {"mode": "pack", "gpus": CLUSTER.gpus, "hold": 15}
    driver = start(range(cells), node=Srun(20), kit=kit, module="_slurm_gpu")
    outcome = driver.outcome(timeout=CLUSTER.wait)
    slots = [float(c % CLUSTER.gpus) for c in range(cells)]
    assert outcome.get("values") == {"slot": slots}, (outcome, driver.output())
    seen = [json.loads((wd / str(c) / "gpu.json").read_text()) for c in range(cells)]
    by_slot = {}
    for cell, cell_seen in enumerate(seen):
        assert cell_seen["slot"] == cell % CLUSTER.gpus, seen
        assert cell_seen["count"] == 1, cell_seen
        by_slot.setdefault(cell_seen["slot"], set()).add(cell_seen["gpu"])
    assert all(len(gpus) == 1 for gpus in by_slot.values()), by_slot
    assert len({gpu for gpus in by_slot.values() for gpu in gpus}) == CLUSTER.gpus
    # The most cells that ran at one time: they are packed, not queued.
    at_once = max(
        sum(other["started"] <= s["started"] < other["ended"] for other in seen)
        for s in seen
    )
    assert at_once >= 2, seen
    report(
        f"{at_once} of {cells} cells ran at once",
        *(
            f"cell {c}: slot {s['slot']}, CUDA_VISIBLE_DEVICES={s['visible']}, "
            f"{s['gpu']}"
            for c, s in enumerate(seen)
        ),
    )


# The tests of T1's NCCL paths, whose durations the report gives.
NCCL_TESTS = (
    "test_a_slower_rank_ends_its_stage_before_it_is_reaped",
    "test_a_rank_that_fails_while_rank_0_waits_in_a_collective_fails_its_cell",
    "test_a_stages_end_hooks_run_on_every_rank_in_its_group",
    "test_a_rank_0_that_ends_its_stage_late_does_not_time_the_others_out",
    "test_a_rank_that_fails_mid_stage_fails_its_cell_and_the_sweep_goes_on",
)


def _took(name: str, durations: dict) -> str:
    """How long each case of the test ``name`` (each parameter) took."""
    took = [f"{d:.1f} s" for case, d in durations.items() if case.startswith(name)]
    return f"{name}: {', '.join(took) or 'not run'}"


def test_the_ddp_tests_pass_on_the_gpus(tmp_path, report):
    """T1's NCCL paths: tests/test_lightning_hydra_ddp.py, run on a node of
    `gpus` GPUs (where it trains on two of them over NCCL), passes whole."""
    _need_the_cluster()
    junit = tmp_path / "ddp.xml"
    python = shlex.quote(sys.executable)
    probe = "import torch; print('CUDA-DEVICES', torch.cuda.device_count())"
    pytest_argv = [
        sys.executable,
        "-m",
        "pytest",
        "tests/test_lightning_hydra_ddp.py",
        "-p",
        "no:cacheprovider",
        "--hypothesis-profile",
        "fast",
        "-n",
        "0",
        f"--junitxml={junit}",
        f"--basetemp={tmp_path / 'inner'}",
        "-q",
    ]
    line = f"{python} -c {shlex.quote(probe)} && exec {shlex.join(pytest_argv)}"
    argv = [*CLUSTER.srun(60), *CLUSTER.stepped(["bash", "-c", line])]
    try:
        done = subprocess.run(
            argv,
            cwd=TESTS.parent,
            capture_output=True,
            text=True,
            timeout=CLUSTER.wait,
        )
    finally:
        cancel_jobs_under(tmp_path)
    output = done.stdout + done.stderr
    devices = [ln for ln in output.splitlines() if ln.startswith("CUDA-DEVICES ")]
    assert devices, output[-8000:]
    if CLUSTER.on_gpus:
        assert int(devices[-1].split()[1]) >= 2, devices
    assert junit.is_file(), output[-8000:]
    suite = ET.parse(junit).getroot()
    suite = suite if suite.tag == "testsuite" else suite.find("testsuite")
    counts = {
        k: int(suite.get(k, 0)) for k in ("tests", "failures", "errors", "skipped")
    }
    durations = {
        case.get("name"): float(case.get("time", 0)) for case in suite.iter("testcase")
    }
    report(devices[-1], f"{counts}", *(_took(name, durations) for name in NCCL_TESTS))
    assert done.returncode == 0 and not counts["failures"] and not counts["errors"], (
        output[-8000:]
    )


# The lock tests of the regular suite: the driver lock (T17) and the
# marker a waiting local launch holds (T15 step 2), on a real filesystem.
LOCK_TESTS = ("tests/test_driver_lock.py", "tests/test_guard.py")


def _filesystems(tmp_path: Path) -> list[Path]:
    return [Path(p) for p in CLUSTER.filesystems] or [tmp_path]


def test_the_lock_tests_pass_on_each_filesystem(tmp_path, report):
    """T15 step 2, T17 step 4: on each filesystem, the regular suite's
    tests of the driver lock and of a waiting launch's marker pass, with
    their files there; and a one-cell sweep there runs, warning if
    mushin cannot lock it (which the report gives)."""
    failed = []
    for root in _filesystems(tmp_path):
        where = Path(tempfile.mkdtemp(prefix="mushin-locks-", dir=root))
        try:
            mount = _shown(["findmnt", "-no", "SOURCE,FSTYPE,OPTIONS", "-T", where])
            junit = where / "locks.xml"
            done = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pytest",
                    *LOCK_TESTS,
                    "-p",
                    "no:cacheprovider",
                    "--hypothesis-profile",
                    "fast",
                    "-n",
                    "0",
                    "-q",
                    f"--junitxml={junit}",
                    f"--basetemp={where / 'pytest'}",
                ],
                cwd=TESTS.parent,
                capture_output=True,
                text=True,
                timeout=1800,
            )
            driver = Driver(where / "sweep", [0], local=True)
            ran = driver.outcome(timeout=300)
            warned = [
                ln
                for ln in driver.log.read_text().splitlines()
                if "could not lock" in ln
            ]
            if done.returncode or ran.get("values") != {
                "value": [0.0],
                "attempt": [1.0],
            }:
                failed.append((root, done.stdout[-4000:], ran, driver.output()))
            summary = done.stdout.strip().splitlines()[-1] if done.stdout else "(none)"
            report(
                f"{root}: `{mount}`",
                f"{root}: lock tests: {summary}",
                f"{root}: one-cell sweep: {ran}; "
                + (f"warned: {warned[0]}" if warned else "no lock warning"),
            )
        finally:
            shutil.rmtree(where, ignore_errors=True)
    assert not failed, failed


def _other_login():
    if OTHER is None:
        pytest.skip(
            "set MUSHIN_CLUSTER_OTHER_LOGIN to another login node that shares "
            "--basetemp's filesystem"
        )
    return OTHER


def test_a_live_driver_refuses_one_on_the_other_login_node(tmp_path, start, report):
    """T17 step 1, on the cluster's shared filesystem: while a driver runs
    on this login node, a second into the same `working_dir` on the other,
    fresh or resuming, raises a ValueError naming the first (its process
    and host, as its lock file says). Once the first returns, its lock is
    gone and the second goes ahead."""
    other = _other_login()
    wd = tmp_path / "sweep"
    # Cell 0 runs two minutes, in which each refusal (a Python process
    # started over ssh, which may import from a cold network filesystem) is
    # done well before the first returns.
    first = start([0, 1], plan={0: ["sleep:120"]}, local=True)
    until("the first to run a cell", lambda: record(wd, 0).get("status") == "running")
    held = (wd / JOBS_DIR / "driver.lock").read_text().strip()
    host = socket.gethostname()
    assert held == f"run(), process {first.pid()} on host {host}"
    raised = []
    for resume in (False, True):
        second = start([0, 1], node=other, local=True, resume=resume).outcome()
        assert "another driver is running in working_dir" in second.get("raised", ""), (
            second
        )
        assert f"(run(), process {first.pid()} on host {host})" in second["raised"]
        raised.append(second["raised"])
    assert first.outcome()["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 1.0]}
    assert not (wd / JOBS_DIR / "driver.lock").exists()
    again = start([0, 1], node=other, local=True, resume=True).outcome()
    assert again["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 1.0]}, again
    report(f"lock: `{held}`", f"refused: {raised[0]}")


def test_a_killed_drivers_lock_goes_with_it_on_the_cluster(tmp_path, start, report):
    """T17 step 2, on the cluster's shared filesystem: a driver killed
    (``kill -9``) on this login node holds nothing: a resume on the other is
    let through at once, and runs the cell the killed driver left."""
    other = _other_login()
    wd = tmp_path / "sweep"
    first = start([0, 1], plan={1: ["sleep:600", "return"]}, local=True)
    until("the first to run cell 1", lambda: record(wd, 1).get("status") == "running")
    first.kill()
    killed = time.monotonic()
    second = start([0, 1], node=other, local=True, resume=True).outcome()
    took = time.monotonic() - killed
    assert second["values"] == {"value": [0.0, 1.0], "attempt": [1.0, 2.0]}, second
    report(f"the resume on {CLUSTER.other_login} returned {took:.1f} s after the kill")
    assert took < 120


def test_the_other_login_node_shows_and_collects_a_detached_run(
    tmp_path, start, report
):
    """T13 step 1, T15 step 1, on the cluster's shared filesystem: a run
    that did not wait, read from the other login node: `show` lists its
    running cell and its queued ones with their jobs, and `collect` returns
    its values once its jobs end."""
    other = _other_login()
    wd = tmp_path / "sweep"
    # Cell 0 runs three minutes, its array's others queued behind it: `show`
    # over ssh sees them so.
    plan = {0: ["sleep:180"]}
    jobs = {**CLUSTER.jobs(1, 1, cpu=True), "array_parallelism": 1}
    start([0, 1, 2], plan=plan, slurm=jobs, raw=True, wait=False).outcome(
        timeout=CLUSTER.wait
    )
    job = running(wd, 0, timeout=CLUSTER.wait)
    shown = call(other, "show", wd)
    rows = {(row["status"], row["job"]) for row in shown["rows"]}
    array = job.partition("_")[0]
    assert rows == {
        ("running", job),
        ("queued", f"{array}_1"),
        ("queued", f"{array}_2"),
    }, shown
    collected = until(
        "collect to return",
        lambda: (got := call(other, "collect", wd)).get("values") and got,
        timeout=CLUSTER.wait,
    )
    assert collected["values"]["value"] == [0.0, 1.0, 2.0], collected
    report(f"show on {CLUSTER.other_login}: {sorted(rows)}")
