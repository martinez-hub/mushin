# Cluster-gated validation runbook

> **Status (2026-07-18): COMPLETE.** All features below were validated on real
> SLURM/GPU hardware (`mantis`: L40S single-node + A100 multi-node) and merged —
> multi-node DDP (#50), HydraFSDP (#58), GPU packing (#59); resume (#83) and
> out-of-process submitit (#86) were covered too. This document is retained as a
> reusable template for validating future HPC features.

**Purpose:** a self-contained checklist to validate the mushin features that are
unit-/adversarially-verified but never run on real GPU/SLURM hardware. Anyone with
HPC access can run this — no mushin knowledge required. Run a test, record the
result, and send back what "Report" asks for; a PR **graduates from cluster-gated
to mergeable** once its tests PASS.

**Who runs it:** you or a colleague with access to a SLURM cluster with multi-GPU
nodes. You need: SSH to the cluster, the ability to `pip install` into a Python
3.10+ env, and (for Phase 2) the ability to submit SLURM jobs.

**What's being validated, and where it lives (branch → PR):**

| Feature | Branch to install | PR | Phase |
|---|---|---|---|
| `HydraDDP` (single-node multi-GPU) | `main` | (on main) | 1 |
| `pin_gpu_round_robin` (GPU packing) | `gpu-packing` | #59 | 1 |
| `HydraFSDP` (single-node) | `hydra-fsdp` | #58 | 1 |
| Resume: hard-kill durability | `main` | #83 | 1 |
| Out-of-process submitit launcher | `main` | #86 | 2 |
| Multi-node DDP | `multinode-ddp` | #50 | 2 |
| `HydraFSDP` (multi-node) | `hydra-fsdp` | #58 | 2 |
| Resume: real SLURM preemption | `main` | #83 | 2 |
| A dead job is a failed cell | `fix/345-dead-jobs` | #345 | 2 |

> **Phase 1** needs one node with **2+ GPUs** (an interactive/`salloc` GPU session
> is enough). **Phase 2** needs **2+ nodes + the SLURM scheduler** and the submitit
> launcher. Do Phase 1 first — it graduates most of the work at the lowest cost.

---

## 0. One-time setup

```bash
# Clone once; you'll check out a specific branch per test.
git clone https://github.com/martinez-hub/mushin.git && cd mushin

# A clean env (uv recommended; plain venv + pip works too).
python -m venv .venv && . .venv/bin/activate
```

Each test says which **branch** to check out and what to install. To install a
branch's mushin into the current env:

```bash
git checkout <branch> && pip install -e .        # editable install of that branch
```

Two Hydra launcher plugins are used (install when a test calls for them):

```bash
pip install hydra-joblib-launcher       # Phase 1 packing (local multiprocessing)
pip install hydra-submitit-launcher     # Phase 2 (SLURM submission)
```

**What to report for every test:** the test ID, **PASS / FAIL**, the exact command
you ran, the tail of stdout/stderr, and (Phase 2) the SLURM job id + the contents
of the `.out`/`.err` logs. For a FAIL, include the full traceback.

---

## Phase 1 — single-node multi-GPU (one node, 2+ GPUs)

Grab an interactive GPU session first, e.g. `salloc --gres=gpu:2 --time=1:00:00`
(adjust to your cluster), then activate the env.

### T1 — `HydraDDP` runs one training across the node's GPUs

**Branch:** `main` · **PR:** on main · **Needs:** 2+ GPUs on one node.

`HydraDDP` is a Lightning `DDPStrategy` used *inside* a task's `Trainer`. Write
`t1_hydraddp.py`:

```python
import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader, TensorDataset

import mushin
from mushin import HydraDDP


class Tiny(pl.LightningModule):
    def __init__(self):
        super().__init__()
        self.net = torch.nn.Linear(8, 2)

    def training_step(self, batch, _):
        x, y = batch
        return torch.nn.functional.cross_entropy(self.net(x), y)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


@mushin.sweep
def experiment(seed):
    torch.manual_seed(seed)
    x, y = torch.randn(256, 8), torch.randint(0, 2, (256,))
    loader = DataLoader(TensorDataset(x, y), batch_size=32)
    trainer = pl.Trainer(
        strategy=HydraDDP(),
        devices=2,
        accelerator="gpu",  # devices == #GPUs
        max_epochs=1,
        enable_progress_bar=False,
        logger=False,
    )
    trainer.fit(Tiny(), loader)
    return dict(loss=float(trainer.callback_metrics.get("train_loss", 0.0)))


if __name__ == "__main__":
    ds = experiment.run(seed=mushin.multirun([0, 1]), working_dir="t1_runs")
    print("DONE", dict(ds.sizes))
```

**Run:** `python t1_hydraddp.py`

**PASS if:** it prints `DONE {'seed': 2}` with no hang and no NCCL/DDP error; both
GPUs show utilization during the run (`nvidia-smi` in another shell); each of the 2
job dirs under `t1_runs/` contains one `mushin_metrics.json`. **FAIL** if it hangs
(rank desync), errors, or only one GPU is used.

**Report:** stdout tail + whether both GPUs were utilized.

**Also, the NCCL paths CI cannot run** (it has gloo only): on the same node,
run the DDP end-to-end tests, which train on the two GPUs when they are there:

```bash
uv run --extra eval pytest tests/test_lightning_hydra_ddp.py \
    -p no:cacheprovider --hypothesis-profile fast -n 0
```

**PASS if** the whole file passes, and in particular:

- `test_a_slower_rank_ends_its_stage_before_it_is_reaped` and the other
  stage-end tests take seconds, not a 60 s stall, and none fails with
  "was killed" or "still being destroyed": rank 0 destroys its group
  alongside the reap, so a rank's NCCL destroy, as its stage returns, does
  not wait on it.
- `test_a_rank_that_fails_while_rank_0_waits_in_a_collective_fails_its_cell`
  fails cell 0 within seconds (mushin's observer aborts rank 0's NCCL
  communicators through the public `ProcessGroup.abort`, so the pending
  all-reduce raises) and runs cell 1, with the pytest process alive
  throughout.
- `test_a_stages_end_hooks_run_on_every_rank_in_its_group` (both cases, an
  all-gather and a barrier in an end hook) passes over NCCL, and each child
  rank exits with code 0 well inside the reap's 60 s bound: a child destroys
  its group as its stage returns, which over NCCL flushes the end hook's last
  collective. (A rank's output without the "process group has NOT been
  destroyed" warning shows nothing here: over NCCL, Lightning destroys the
  group at exit in any case.)
- `test_a_rank_0_that_ends_its_stage_late_does_not_time_the_others_out` and
  `test_a_rank_that_fails_mid_stage_fails_its_cell_and_the_sweep_goes_on`
  pass with no process killed by NCCL's watchdog.

**Report:** the pytest summary, the torch version, and each listed test's
duration (`--durations=0`).

### T2 — `pin_gpu_round_robin` packs a sweep across GPUs (PR #59)

**Branch:** `gpu-packing` (`git checkout gpu-packing && pip install -e .`) · **Needs:**
2+ GPUs + `pip install hydra-joblib-launcher`.

`pin_gpu_round_robin` sets `CUDA_VISIBLE_DEVICES` from the Hydra job index so each
parallel job lands on a distinct GPU. Write `t2_packing.py`:

```python
import os

import mushin
from mushin import pin_gpu_round_robin
from mushin.workflows import MultiRunMetricsWorkflow


class Pack(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        gpu = pin_gpu_round_robin(num_gpus=2)  # this job -> GPU (job_num % 2)
        import torch

        assert torch.cuda.is_available()
        # record which physical GPU this job was pinned to
        return dict(
            pinned_gpu=float(gpu),
            cuda_visible=float(int(os.environ["CUDA_VISIBLE_DEVICES"])),
        )


if __name__ == "__main__":
    Pack().run(
        seed=mushin.multirun([0, 1, 2, 3]),
        working_dir="t2_runs",
        launcher="joblib",
        overrides=["hydra.launcher.n_jobs=4"],  # 4 parallel jobs over 2 GPUs
    )
    print("DONE")
```

**Run:** `python t2_packing.py`

**PASS if:** it completes; across the 4 job dirs the recorded `pinned_gpu` /
`cuda_visible` values cycle over `{0, 1}` (round-robin), i.e. jobs land on *both*
GPUs, not all on GPU 0. Check with:
`python -c "import json,glob; print([json.load(open(p))['pinned_gpu'] for p in glob.glob('t2_runs/*/mushin_metrics.json')])"`
**FAIL** if all jobs report the same GPU (packing didn't take effect) or it errors.

**Report:** the list of `pinned_gpu` values across jobs.

### T3 — `HydraFSDP` (single-node) shards one model across GPUs (PR #58)

**Branch:** `hydra-fsdp` (`git checkout hydra-fsdp && pip install -e .`) · **Needs:** 2+ GPUs.

Same shape as T1 but with `strategy=HydraFSDP()` in the `Trainer`. Copy
`t1_hydraddp.py` to `t3_fsdp.py` and change the import + strategy:

```python
from mushin import HydraFSDP

# ...
trainer = pl.Trainer(
    strategy=HydraFSDP(),
    devices=2,
    accelerator="gpu",
    max_epochs=1,
    enable_progress_bar=False,
    logger=False,
)
```

**Run:** `python t3_fsdp.py`

**PASS if:** completes with `DONE {'seed': 2}`, both GPUs utilized, no FSDP/sharding
error, one `mushin_metrics.json` per job dir. **FAIL** on hang or FSDP error.

**Report:** stdout tail + GPU utilization.

### T4 — Resume survives a hard process kill (PR #83)

**Branch:** `main` · **Needs:** just a multi-cell sweep you can `kill -9`. (No GPUs
required — this validates the durability mechanism, of which SLURM preemption is one
cause. GPUs optional.)

Write `t4_killresume.py`:

```python
import time

import mushin
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        open("ran.log", "a").write(f"{seed}\n")
        if seed == 2:
            time.sleep(120)  # hang so you can SIGKILL mid-cell
        return dict(v=float(seed))


if __name__ == "__main__":
    import sys

    resume = "--resume" in sys.argv
    W().run(seed=mushin.multirun([0, 1, 2, 3]), working_dir="t4_runs", resume=resume)
    print("COMPLETE")
```

**Run:**
```bash
rm -f ran.log
python t4_killresume.py &            # let seeds 0,1 finish, then it hangs on seed 2
sleep 20 && kill -9 %1               # hard kill mid-sweep (simulates preemption/OOM)
# edit t4_killresume.py: change `if seed == 2` to `if False` (the cause is "fixed")
: > ran.log
python t4_killresume.py --resume     # resume the same working_dir
```

**PASS if:** the resume run prints `COMPLETE`, and `ran.log` after the resume does
**not** contain `0` or `1` (the completed cells were NOT recomputed — only the
killed/remaining cells ran). Check: `cat ran.log`. **FAIL** if seeds 0/1 re-ran.

**Report:** the contents of `ran.log` after the resume run.

---

## Phase 2 — multi-node / SLURM (2+ nodes + scheduler)

Needs the submitit launcher: `pip install "mushin-py[slurm]"`. Replace
`<PARTITION>`/`<ACCOUNT>`/`<G>` (GPUs per node) with your cluster's values.

### T5 — Out-of-process submitit launcher submits cells as SLURM jobs (PR #86)

**Branch:** `main` · **Needs:** SLURM + submitit launcher.

This validates that mushin's picklable dispatch ships cells to SLURM workers. Write
`t5_submitit.py` with a **module-level** `@mushin.sweep` task (importable so the
worker can run it) returning a trivial metric, then:

```python
experiment.run(
    seed=mushin.multirun([0, 1, 2, 3]),
    working_dir="t5_runs",
    launcher="submitit_slurm",
    overrides=[
        "hydra.launcher.timeout_min=15",
        "hydra.launcher.partition=<PARTITION>",
        "hydra.launcher.tasks_per_node=1",
    ],
)
```

**Run:** `python t5_submitit.py`

**PASS if:** submitit submits 4 SLURM jobs (`squeue` shows them), all complete, and
`t5_runs/*/mushin_metrics.json` exists once per cell; no `PicklingError`. **FAIL** on
a pickling error or missing results.

**Report:** `squeue` snapshot, the submitit `.out` logs, and the job-dir listing.

### T6 — Multi-node DDP, the merge gate (PR #50)

**Branch:** `multinode-ddp` (`git checkout multinode-ddp && pip install -e .`) · **Needs:**
2 nodes × `<G>` GPUs + submitit. This is the merge gate documented in
`docs/guides/multinode.md` on that branch. The **one contract**:
`tasks_per_node == gpus_per_node == Trainer devices`, `world_size == nodes × gpus_per_node`.

1. Build the launcher config: `submitit_slurm_config(nodes=2, gpus_per_node=<G>, partition="<PARTITION>", account="<ACCOUNT>")`.
2. Trainer: `devices=<G>`, `num_nodes=2`, `strategy=builds(HydraDDP)`.
3. Launch the hydra-zen workflow with `hydra/launcher=submitit_slurm` and `--multirun`
   (see the branch's `docs/guides/multinode.md` for the full example).

**PASS if:** the 2-node job completes; `metrics.pt`/`mushin_metrics.json` exists
exactly once per job dir; `load_experiment` aggregates results; a
`trainer.test(...)` after the task's `trainer.fit(...)` passes on every rank,
in the process group the fit formed, and no rank's `.err` shows "terminate
called without an active exception" (#528); **and** a
deliberately mismatched `tasks_per_node` (≠ `devices`) raises the fail-fast
world-size error rather than hanging. **FAIL** on hang, world-size desync, or
duplicated/missing metrics.

**Report:** the SLURM job id, `.out`/`.err` logs, the per-job-dir metrics listing,
and confirmation that the mismatch case fails fast.

### T7 — `HydraFSDP` multi-node (PR #58)

**Branch:** `hydra-fsdp` · **Needs:** 2 nodes × `<G>` GPUs + submitit. Same as T6 but
`strategy=builds(HydraFSDP)`.

**PASS if:** the 2-node FSDP job completes, metrics once per job dir, no sharding/
world-size error. **Report:** as T6.

### T8 — Resume survives a real SLURM preemption/requeue (PR #83)

**Branch:** `main` · **Needs:** SLURM (ideally a preemptible/requeue-enabled
partition).

Run a multi-cell sweep as a SLURM job on a `--requeue` partition; `scancel` it (or
let it be preempted) after some cells finish, then resubmit the same script with
`resume=True` against the same `working_dir`.

**PASS if:** the resumed job does **not** recompute the cells that completed before
the cancellation (durable status survived the kill), and the grid completes. **FAIL**
if completed cells re-ran. **Report:** the before/after job-dir listing and which
cells re-executed.

### T9: A job that ends without a result is a failed cell (#345)

**Branch:** the #345 branch (then `main`) · **Needs:** SLURM + the `slurm` extra.

mushin runs `submitit_slurm` through its own subclass of the plugin's launcher
(`hydra_plugins/mushin_submitit/launcher.py`), which waits on every job and
returns one that ended without a result as a failed cell. Write
`t9_dead.py` with a module-level task: seed 0 sleeps past the time limit,
seed 1 returns at once, seed 2 allocates past `mem_gb`, seed 3 sleeps for 10
minutes (`scancel` its job once it runs).

```python
experiment.run(
    seed=mushin.multirun([0, 1, 2, 3]),
    working_dir="t9_runs",
    launcher="submitit_slurm",
    launcher_config={"timeout_min": 2, "mem_gb": 1, "partition": "<PARTITION>"},
    on_error="nan",
)
```

Then run it again with `on_error="raise"` and a fresh `working_dir`, and once
more with `max_num_timeout=1` and a task that saves and resumes a checkpoint
(the resilience guide's `mushin_resume` pattern).

**PASS if:**

- under `"nan"` the run returns; seeds 0, 2 and 3 are NaN, 1 has a value;
  each of those cells holds a `failed` status and a `mushin_error.txt`.
  Seed 0's should be a traceback ending in submitit's "timed-out" error (the
  task's own failure path, as a probe on `submitit_local` showed); seeds 2
  and 3 should hold submitit's message naming a `.submitit/<array>_<task>/`
  log (the dead-job path). Record which path each cell took;
- under `"raise"` an `UncompletedJobError` is raised once the other jobs have
  ended, and seed 1 completed;
- the requeue run resubmits the timed-out job (submitit's `checkpoint`,
  which pickles mushin's launcher class) and the cell completes;
- `t9_runs/1/.hydra/hydra.yaml` names `mushin_submitit_slurm`.

Also preempt (or `scontrol requeue`) a running job on a partition with
requeue on: note whether `results()` raised before the requeued job ran,
and what the cell holds once it has.

Split item 2 keeps a result for a dead job of one task whose cell's record,
written by this run, says completed with its metrics file. Check against
what SLURM does:

- if any cell whose `sacct` state is `COMPLETED` comes back failed with
  "gave no result", note the filesystem of the `.submitit` folder: the result
  arrived after submitit's 15 to 30 s wait, and the driver did not yet see
  the cell's completed record either (it reads the record once). Record the
  cell's `mushin_cell_status.json` and whether its `mushin_metrics.json`
  survived. Since #406, such a cell whose record could not stand for its
  result is recorded `failed` and recomputed on resume: count those cells;
- with `launcher_config={"nodes": 1, "tasks_per_node": 2}`, a task where rank
  1 calls `os._exit(9)` after rank 0 has returned its metrics (read the rank
  from `SLURM_PROCID`; sleep a few seconds on rank 1 first). The cell fails
  (a job of several tasks is not kept: every rank writes the cell's
  record). Expect `failed` in both the manifest and the cell's
  `mushin_cell_status.json`, and no `mushin_metrics.json` (#406). Record
  them, the error line `run()` warned with, whether a reload
  (`load_from_dir`) reports the cell failed, and whether every rank had
  ended when `results()` raised (srun without `--kill-on-bad-exit` lets rank
  0 run on);
- (#406) run a 3-cell sweep into `t9_reuse`, then the same sweep again,
  fresh (not `resume=True`), into the same `working_dir`, and `scancel
  <array>_1` while that task is still pending, so it never starts. The
  cell keeps the first run's `mushin_cell_status.json` and metrics, and its
  `.hydra/hydra.yaml` now names the second run (the driver, on the login
  node, wrote it). Check that a reload reports the cell failed, and record
  the two files' mtimes on the shared filesystem (the record must be older
  than the snapshot).

**Report:** what `sacct` says for seeds 0, 2 and 3 (`TIMEOUT`,
`OUT_OF_MEMORY`, `CANCELLED`),
the summary line of each `mushin_error.txt` (its second line: the first,
`mushin run: <id>`, names the run, and must match the `run_id` in the cell's
`mushin_cell_status.json`), and whether the job id in that summary matches
the `job_id` in the cell's `mushin_cell_status.json` and `hydra.job.id` in
its `hydra.yaml` (an array task's is `<array>_<task>`).


### T11: A resume submits only the cells it must compute (#345 item 3)

1. Run a 6-cell sweep with `launcher="submitit_slurm"` and `on_error="nan"`
   where one cell fails (e.g. raise on one seed), then `resume=True` with the
   failure fixed. `sacct -X --starttime <resume start> --format=JobID,JobName`
   must list one array task for the resume, and the dataset all six values.
2. `sample=2` on a fresh 6-cell sweep must submit an array of 2 tasks.
3. Run a fresh 6-cell sweep with `cache_dir=<cache>`, then the same sweep
   with the same `cache_dir` into a new `working_dir`: the second must submit
   nothing (the driver's log says "6 of 6 cells need no job").

**Report:** the `sacct` lines for each step.

### T13: Submit and return, then collect (#345 item 1)

`collect` reads each job's end from `sacct` through submitit's reader; its
tests fake `sacct` and use `submitit_local` jobs. On the cluster:

1. From a login node, run a 6-cell sweep with `launcher="submitit_slurm"`,
   `on_error="nan"` and `wait=False`, and log out. From a new session on
   another login node, `mushin.collect(working_dir)` raises "have not ended"
   while the jobs queue or run, then returns the dataset a waited run of the
   same sweep returns (same values, failures and manifest cells).
2. Time `run(wait=False)` on a 1,000-cell grid: Hydra composes every cell
   before submitting, which must stay within the login node's limits.
3. Right after the jobs end, `sacct -o JobID,State,NodeList --parsable2 -j
   <array>` lists every task with its end state. On a cluster without
   accounting, `collect` must raise with `UNKNOWN`, never record a live job's
   cell. A sweep with `additional_parameters={"clusters": ...}`: does `sacct`
   on the login node see its jobs?
4. Dead jobs while detached, each collected as a failed cell with the state
   SLURM gives in its summary: an out-of-memory kill, `scancel` of a running
   task, `scancel` of a pending task (it never started), and a time limit hit
   in C code.
5. A job preempted and requeued while detached: `collect` raises until the
   requeued job ends, then takes its result.
6. DDP (`submitit_slurm_config`, several tasks per job), detached and
   collected, gives what a waited run gives.
7. While a detached run's jobs are queued, a `resume=True` from another login
   node is refused, naming `mushin.collect`.
8. Collect after upgrading mushin, or from another Python, against the
   submission files the earlier version wrote.

**Report:** the `sacct` lines, the error messages, and the timings.

---

## Graduation

| Once these PASS… | …this graduates |
|---|---|
| T4 | #83 kill-durability (T8 adds real-SLURM confirmation) |
| T2 | #59 GPU packing |
| T1 + T6 | #50 multi-node DDP (T1 single-node, T6 multi-node) |
| T3 + T7 | #58 HydraFSDP |
| T5 | #86 submitit out-of-process |
| T5 + T9 | #345 mushin's submitit launchers (dead jobs) |

When a PR's tests pass, remove its `do-not-merge:needs-cluster` gate, rebase onto
`main`, and merge. Record the run (cluster, GPUs, date, logs) on the PR so the
"HPC-validated" claim is auditable. See the [[cluster-gated-prs]] memory for the
current parked-PR status and rebase notes.

### T10: `mushin.slurm` and its check of the request (#346)

The check is written from SLURM's documentation; its tests stand in
`scontrol` output. On the cluster:

1. Save the output of `scontrol --all --oneliner show partition`, and of
   `sinfo -o "%P %l %G"`. Report both (redact names if needed): the tests'
   stand-in output should match their shape, and whether GPU partitions list
   `gres/gpu` in `TRES` decides whether a GPU check could be added.
2. `mushin.slurm(partition="<a partition that does not exist>")` must raise,
   naming the partitions whose time limit fits; `mushin.slurm(partition="<P>",
   timeout_min=<one minute past P's MaxTime>)` must raise; the same with
   `qos="<a QoS>"` must not.
3. Run a two-cell sweep with `launcher="submitit_slurm",
   launcher_config=mushin.slurm(gpus=1, timeout_min=10, partition="<P>",
   setup=["echo setup ran on $HOSTNAME"])`. Each cell's job log must show the
   setup line once and the cell once (`sacct -j <array id> --format=JobID,NTasks`
   shows one task per job).

**Report:** the saved output, the two error messages, and the `sacct` lines.

### T12: Several cells per job (`cells_per_job`, #348)

**Needs:** SLURM + the `slurm` extra. `submitit_local` covers grouping,
records, a job that dies part-way and a self-sent requeue signal; these steps
cover what only SLURM does.

1. **An array of jobs of several cells.** Run 10 short cells with
   `launcher_config=mushin.slurm(timeout_min=10, partition="<P>",
   cells_per_job=4)`. `sacct -X -j <array id>` must list 3 tasks. Every
   record of one job names the same `<array>_<i>` (`job_id`), and
   `hydra.job.id` in each cell's `hydra.yaml` matches it. While it runs,
   `mushin.show(wd, jobs=True)` lists the cells a job has not reached as
   `queued` with its id, and `mushin.cancel(wd, dry_run=True)` names the
   array once.
2. **The time limit mid-job, without requeue** (the plugin's SLURM default,
   `max_num_timeout=0`). Four 60 s cells per job with `timeout_min=2`: the
   running cell at the limit fails with "Job not requeued", the next cells run
   in the 120 s window, and the job is then killed. After the kill, the
   finished cells keep their values from their records; record each cell's
   record and metrics mtimes against the driver's read (a slow filesystem's
   stale read can fail up to `cells_per_job - 1` finished cells).
3. **Requeue.** The same with `max_num_timeout=2`, and once on a
   preemptible partition: the requeued job skips the cells it finished and
   runs the interrupted one again (its `attempt` is 2). Also SLURM's own
   `--requeue` after a node failure, which reruns the whole job.
4. **An out-of-memory kill and `scancel` part-way**: the finished cells keep
   their values, the rest fail, and a resume runs them in fewer jobs.
5. **Process reuse on GPUs.** A torch task that fills most of a GPU, four
   cells per job: does the memory come back between cells? A single-task
   multi-GPU `HydraDDP` cell, twice in one job: is the process group
   initialized cleanly the second time?
6. **The issue's question.** What the cluster says when a grid exceeds
   `MaxArraySize` or the submit limit with one cell per job, and that
   `cells_per_job` brings it under; the wall time of 500 cells of 30 s at
   `cells_per_job=1` and `25`.

**Report:** the `sacct` lines, the records' `job_id`s, the error file of the
cell at the time limit, the mtimes in step 2, and the timings in step 6.
