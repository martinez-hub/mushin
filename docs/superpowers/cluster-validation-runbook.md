# Cluster-gated validation runbook

> **Status (2026-07-18): COMPLETE.** All features below were validated on real
> SLURM/GPU hardware (`mantis`: L40S single-node + A100 multi-node) and merged —
> multi-node DDP (#50), HydraFSDP (#58), GPU packing (#59); resume (#83) and
> out-of-process submitit (#86) were covered too. This document is retained as a
> reusable template for validating future HPC features.
>
> **Status (2026-12-24): of T9 to T20, what needs GPUs, a network filesystem
> or a site of several clusters is open.** They check mushin's own submitit
> launchers and the SLURM features built on them. CI runs the rest on SLURM
> clusters of its own (below); issue #419 tracks what is left. Run it from
> `main`. T9 to T13 were written for 0.20.0, and their notes marked "since"
> give what changed after it.
>
> **Installing:** since 0.23, `pip install mushin-py` brings no torch,
> Lightning or hydra-zen. The steps that train need
> `"mushin-py[slurm,lightning,zen]"`; those that only submit cells,
> `"mushin-py[slurm]"`.
>
> **CI:** the steps one node can cover run every night, and on every PR that
> touches the SLURM code or the Lightning launchers, on a single-node SLURM
> with accounting (CI's `slurm-cluster` job, `tests/test_slurm_cluster.py`):
> T9's job ends (an error, memory, a cancel while running and while queued, a
> preemption) under `"nan"` and `"raise"`, its suspended and held jobs, rank 0 deciding for a job of two
> tasks, dead jobs waited on together and the fresh run over a cell whose
> job never started (#406); T10 steps 2 to 4 (without a GPU); T11 steps 1
> to 3; T12 steps 1, 2 (when the driver sees the killed job end), 3 (time
> limit, preemption, node failure, a worker process), 4, 6 (a launch past
> `MaxArraySize`) and 7; T13 steps 1 to 5 and 7; T14 step 1; T15 step 1;
> T16 steps 1 to 4; T17 steps 1 and 2; T18 steps 1 to 4; T19 steps 1 to 4;
> T20; and a requeue after the result (#591, #594). The steps that need two
> nodes or two login nodes, but no GPU, run on a cluster of three Docker
> containers (CI's `slurm-multinode` job, `tests/test_slurm_multinode.py`):
> T6 on CPUs (a cell trained with `HydraDDP` over gloo, one rank on each of
> two nodes, fit then test, and the world-size error for a task count the
> Trainer does not expect); T13 steps 1 and 7 from the other login node,
> and 6; T14 steps 2 and 3; T15 step 1 from the other login node; T16 step
> 3; T17 steps 1, 2 and 5. Its login nodes share the sweep through one
> machine's filesystem, not NFS. What needs GPUs (T1 to T3, T6 and T7 on
> GPUs) or NFS (T15 step 2, T17 steps 3 and 4 as written) still needs a
> real cluster.
>
> **On a real cluster, in one command:** `tests/test_slurm_gpu.py` (marked
> `slurm_gpu`, which no CI job runs) runs the rest from a login node: T1,
> with the NCCL paths of `tests/test_lightning_hydra_ddp.py`; T2; T3; T6 and
> T7 on GPUs; T10 steps 1 to 3; T13 step 1, T15 step 1 and T17 steps 1 and 2 from a second
> login node, on the cluster's shared filesystem; and T15 step 2 and T17
> step 4 as the regular suite's lock tests, run on each filesystem you name.
> Its docstring lists the variables that describe the cluster. With uv
> installed, from a checkout on a login node:
>
> ```bash
> uv sync --extra eval --extra lightning --extra slurm
> sinfo -o "%P %G %l"   # the partitions, their GPUs and time limits
> MUSHIN_CLUSTER_PARTITION=<partition> MUSHIN_CLUSTER_GPUS=2 \
>   MUSHIN_CLUSTER_TWO_NODE_GPUS=1 \
>   MUSHIN_CLUSTER_OTHER_LOGIN=<another login node> \
>   MUSHIN_CLUSTER_FILESYSTEMS="$HOME:<project or scratch dir>" \
>   uv run --extra eval --extra lightning --extra slurm \
>   pytest tests/test_slurm_gpu.py -m slurm_gpu -p no:cacheprovider \
>   --basetemp "$HOME/mushin-gpu-check" -v
> ```
>
> `MUSHIN_CLUSTER_TWO_NODE_GPUS=1` keeps the checks of two nodes within a
> limit of two GPUs a user; leave it out to train on every GPU of both nodes.
> Leave `MUSHIN_CLUSTER_OTHER_LOGIN` out unless `ssh -o BatchMode=yes <node>
> hostname` works from this login node: those checks are then skipped.
>
> By hand stay T12 step 5 (a GPU's memory and the DDP process group from one
> cell to the next in a job of several), the wall times of T12 step 6, T13
> step 8 (collect after an upgrade) and step 9 (several clusters), and T17
> step 3 (two users).
>
> Send back pytest's summary and `$HOME/mushin-gpu-check/slurm-gpu-report.md`,
> which gives what each test saw (the GPU of each rank, how long the NCCL
> tests took, each filesystem's mount and whether mushin could lock it).

**Purpose:** a self-contained checklist to validate the mushin features that are
unit-/adversarially-verified but never run on real GPU/SLURM hardware. Anyone with
HPC access can run this — no mushin knowledge required. Run a test, record the
result, and send back what "Report" asks for; a PR **graduates from cluster-gated
to mergeable** once its tests PASS.

**Who runs it:** you or a colleague with access to a SLURM cluster with multi-GPU
nodes. You need: SSH to the cluster, the ability to `pip install` into a Python
3.11+ env, and (for Phase 2) the ability to submit SLURM jobs.

**What's being validated, and the PR it came from:**

| Feature | PR | Phase |
|---|---|---|
| `HydraDDP` (single-node multi-GPU) | (on main) | 1 |
| `pin_gpu_round_robin` (GPU packing) | #59 | 1 |
| `HydraFSDP` (single-node) | #58 | 1 |
| Resume: hard-kill durability | #83 | 1 |
| Out-of-process submitit launcher | #86 | 2 |
| Multi-node DDP | #50 | 2 |
| `HydraFSDP` (multi-node) | #58 | 2 |
| Resume: real SLURM preemption | #83 | 2 |
| A dead job is a failed cell | #345 | 2 |

> **Phase 1** needs one node with **2+ GPUs** (an interactive/`salloc` GPU session
> is enough). **Phase 2** needs **2+ nodes + the SLURM scheduler** and the submitit
> launcher. Do Phase 1 first — it graduates most of the work at the lowest cost.

---

## 0. One-time setup

```bash
git clone https://github.com/martinez-hub/mushin.git && cd mushin

# A clean env (uv recommended; plain venv + pip works too).
python -m venv .venv && . .venv/bin/activate
```

Every test runs on `main` (the branches some were written on are merged).
Install it with what the tests import: torch, PyTorch Lightning and hydra-zen
are extras since 0.23.

```bash
pip install -e ".[lightning,zen]"        # editable install of the checkout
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
uv run --extra eval --extra lightning pytest tests/test_lightning_hydra_ddp.py \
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

**Branch:** `main` · **Needs:**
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

**Branch:** `main` · **Needs:** 2+ GPUs.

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

**Branch:** `main` · **Needs:**
2 nodes × `<G>` GPUs + submitit. This is the merge gate documented in
`docs/guides/multinode.md`. The **one contract**:
`tasks_per_node == gpus_per_node == Trainer devices`, `world_size == nodes × gpus_per_node`.

1. Build the launcher config: `submitit_slurm_config(nodes=2, gpus_per_node=<G>, partition="<PARTITION>", account="<ACCOUNT>")`.
2. Trainer: `devices=<G>`, `num_nodes=2`, `strategy=builds(HydraDDP)`.
3. Launch the hydra-zen workflow with `hydra/launcher=submitit_slurm` and `--multirun`
   (see `docs/guides/multinode.md` for the full example).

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

**Branch:** `main` · **Needs:** 2 nodes × `<G>` GPUs + submitit. Same as T6 but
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

**Branch:** `main` (mushin 0.22.3 or later) · **Needs:** SLURM + the `slurm` extra.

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
    launcher_config={"timeout_min": 3, "mem_gb": 1, "partition": "<PARTITION>"},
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
  (a job of several tasks is not kept, whatever rank 0 recorded; since
  0.22.0 only global rank 0 writes the cell's record, #453). Expect `failed`
  in both the manifest and the cell's
  `mushin_cell_status.json`, and no `mushin_metrics.json` (#406). Record
  them, the error line `run()` warned with, whether a reload
  (`load_from_dir`) reports the cell failed, and whether every rank had
  ended when `results()` raised (srun without `--kill-on-bad-exit` lets rank
  0 run on);
- (#406) run a 3-cell sweep into `t9_reuse`, then the same sweep again,
  fresh (not `resume=True`), into the same `working_dir`, and `scancel
  <array>_1` while that task is still pending, so it never starts. The
  second run records the cell failed (its `mushin_cell_status.json` names
  that run and the cancelled job, and holds no metrics), and its
  `.hydra/hydra.yaml` names the second run's job (the driver, on the login
  node, wrote it). Check that a reload reports the cell failed, and record
  the two files' mtimes on the shared filesystem. (This step once expected
  the first run's record and metrics to stay; 0.22.4 on the single-node CI
  cluster records the cell as above.)

**Since 0.20.0**, also check:

- **A suspended or held job is waited on** (#561, 0.22.2). While a cell's
  job runs, `scontrol suspend <job>` (an operator's command: ask an admin, or
  use a partition whose `PreemptMode` is `SUSPEND`), wait a minute, then
  `scontrol resume <job>`: the cell completes. Before 0.22.2 it was recorded
  failed as soon as SLURM read `SUSPENDED`. The same for a job requeued and
  held (`scontrol requeuehold <job>`, then `scontrol release <job>`).
- **A job preempted and not requeued fails its cell** (#561, 0.22.2). On a
  partition whose `PreemptMode` is `CANCEL`, let a cell's job be preempted:
  the driver records the cell failed once `scontrol show job` says
  `PREEMPTED`, where it waited for good before. Record the `sacct` and
  `scontrol` lines for the job.
- **Rank 0 decides for every rank** (#453, 0.22.0). In a job of two tasks
  (`launcher_config={"nodes": 1, "tasks_per_node": 2}`) whose task returns
  `{"rank": float(os.environ["SLURM_PROCID"])}`, the cell's metric is 0.
  Give the task a `mushin_resume=None` parameter and have each rank print
  its `attempt`, `is_resume` and `last_ckpt`: every rank prints rank 0's, on
  a first run and on a requeue.
- **Dead jobs are waited on together** (#519, 0.22.0). Run 100 cells of a
  task that sleeps 10 minutes, with `on_error="nan"`, and `scancel` the
  array once some have started. `run()` returns about 15 s after the last job ends
  (30 s in a folder another user owns), not 15 s per job (25 minutes).
  Report the time and the filesystem of the `.submitit` folder.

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
   accounting, `collect` must raise with `UNKNOWN` while `scontrol show job
   <array>` lists a job as queued or running, never record a live job's
   cell. A job whose tasks all wrote their results has ended there as
   anywhere; one that wrote none (it died, or was cancelled) is taken as
   ended, since 0.22.4, once `scontrol` shows it ended or no longer lists it
   (after `MinJobAge`), where before `collect` raised for good.
4. Dead jobs while detached, each collected as a failed cell with the state
   SLURM gives in its summary: an out-of-memory kill, `scancel` of a running
   task, `scancel` of a pending task (it never started), and a time limit hit
   in C code. Since 0.22.0 (#497), collect the same once more under
   `on_error="raise"`: `collect` records every cell and raises a dead
   cell's error once, and the next `collect` reloads the sweep, where before
   every `collect` raised and recorded nothing. A pending task cancelled on
   its own (`scancel <array>_<task>`) leaves no `sacct` row and no
   `scontrol` record: before 0.22.4 `collect` raised `UNKNOWN` for it for
   good and a waited run never returned; each now fails its cell with
   "gave no result (state: UNKNOWN)" and "it wrote no log". Check both, the
   waited run with a pending task cancelled while the driver waits.
5. A job preempted and requeued while detached: `collect` raises until the
   requeued job ends, then takes its result.
6. DDP (`submitit_slurm_config`, several tasks per job), detached and
   collected, gives what a waited run gives.
7. While a detached run's jobs are queued, a `resume=True` from another login
   node is refused, naming `mushin.collect`.
8. Collect after upgrading mushin, or from another Python, against the
   submission files the earlier version wrote.
9. **Jobs sent to other clusters** (#561, 0.22.2), on a site of several
   clusters. Run a 3-cell sweep with `launcher_config=mushin.slurm(
   timeout_min=10, partition="<P on cluster C>",
   additional_parameters={"clusters": "<C>"})`, once waited and once with
   `wait=False` then `collect`; and once with `SBATCH_CLUSTERS=<C>` in the
   environment in place of the parameter. Before 0.22.2, `sacct` was asked of
   the default cluster alone, so each job read `UNKNOWN` for good: the
   waited run never returned, and `collect` always raised. Each now returns
   the three values (`mushin.slurm` skips its check of the request when the
   job goes to another cluster). Where cluster C preempts without requeue,
   let one job be preempted: its cell fails once `scontrol -M <C> show job`
   says `PREEMPTED`. With `"clusters": "all"`, mushin asks `scontrol` on
   each cluster `sacctmgr list clusters` lists.

**Report:** the `sacct` lines, the error messages, the timings, and for
step 9 `sacct -M <C> -j <array> -o JobID,State`.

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
4. **A mapping in `launcher_config` reaches `sbatch`** (#497, 0.22.0). Run
   one cell with `launcher_config=mushin.slurm(timeout_min=10,
   partition="<P>", additional_parameters={"requeue": True})`. In 0.20.0
   this failed the launch with `Key 'requeue' is not in struct`. The job's
   script (`scontrol write batch_script <job> -`) holds `#SBATCH --requeue`,
   and `scontrol show job <job>` says `Requeue=1`.

**Report:** the saved output, the two error messages, the `sacct` lines, and
step 4's `#SBATCH` lines.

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
   `max_num_timeout=0`). Six 45 s cells per job with `timeout_min=3` (since
   0.22.4, `run()` refuses a `timeout_min` of 2 or less with the default
   `signal_delay_s=120`, which signalled each job as it started): the
   running cell at the signal (due at 60 s; SLURM may send it up to 60 s
   early) fails with "Job not requeued", the next cells run in the 120 s
   window, and the job is then killed. After the kill, the
   finished cells keep their values from their records; record each cell's
   record and metrics mtimes against the driver's read (a slow filesystem's
   stale read can fail up to `cells_per_job - 1` finished cells). Since
   0.22.5 a waiting driver returns within about a minute and a quarter of
   the kill (`sacct`'s `End`), however long the job ran: it asks `sacct`
   at least once a minute, then waits 15 s for the job's result file.
   Before, it asked at submitit's pace, which slows to once every ten
   minutes as a launch ages: on the CI cluster, the driver of a job killed
   at three minutes returned 170 to 200 s after the kill.
3. **Requeue.** The same with `max_num_timeout=2`, and once on a
   preemptible partition: the requeued job skips the cells it finished and
   runs the interrupted one again (its `attempt` is 2). Since 0.22.4 such a
   job is submitted with `--requeue` (`scontrol show job <id>` reads
   `Requeue=1`): before, a cluster whose `JobRequeue` is 0 refused
   submitit's `scontrol requeue`, and the interrupted cell failed with
   that command's error. On a partition that preempts without a signal
   first (`PreemptParameters` without `send_user_signal`, SLURM's default),
   the job is run again from its submission: since 0.22.4 it still skips
   the cells it completed, read back from the `<job id>_cells_<token>/`
   folder in its log folder; before, it ran them again (each one's
   `attempt` 2). Also SLURM's own `--requeue` after a node failure, which
   likewise runs again only the cells the job had not completed; while the
   job is pending again (`sacct` reports `NODE_FAIL` for the run it
   requeued, as it reports `PREEMPTED` after a preemption), a waiting
   driver and `collect` still wait for it. And `scontrol requeue <id>`
   while a cell runs a worker process (a `DataLoader`'s, or a `subprocess`
   sleeping a minute), the next cell longer than the cluster's `KillWait`:
   the worker dies of SLURM's `SIGTERM` and the cell fails, but is not
   saved, so the job run again runs it again (`attempt` 2, `completed`) and
   skips the cells that completed (`attempt` 1). Then again with the next
   cell shorter than `KillWait`, so the job writes its result before SLURM
   kills it (submitit's process ignores the `SIGTERM`): a waiting driver
   waits for the job's next run and returns its values (the failed cell
   `completed` in the dataset), and its log says `SLURM requeued job <id>
   after the run that wrote its result`; the job's
   `<job id>_<task>_run.txt` reads 1. Before 0.22.4 the driver returned at
   once, that cell NaN, while SLURM ran the job again. Then a one-cell job
   preempted after it wrote its result, while its process still exits (a
   task that registers an `atexit` handler sleeping 40 s; the preemption a
   `high` job wanting the whole node): a waiting driver waits while
   `scontrol` shows the job `RUNNING` at `Restarts=0`, then for its next
   run, and returns that run's values (`attempt` 2). Before 0.22.4 it
   returned the first run's values within seconds, and SLURM then ran the
   cell again after `run()` had returned.
4. **An out-of-memory kill and `scancel` part-way**: the finished cells keep
   their values, the rest fail, and a resume runs them in fewer jobs.
5. **Process reuse on GPUs.** A torch task that fills most of a GPU, four
   cells per job: does the memory come back between cells? A single-task
   multi-GPU `HydraDDP` cell, twice in one job: is the process group
   initialized cleanly the second time?
6. **The issue's question.** What the cluster says when a grid exceeds
   `MaxArraySize` or the submit limit with one cell per job, and that
   `cells_per_job` brings it under; the wall time of 500 cells of 30 s at
   `cells_per_job=1` and `25`. Since 0.22.5 `run()` refuses a launch of
   more jobs than `MaxArraySize` before it sends anything, naming the limit
   and the `cells_per_job` that brings it under; before, sbatch refused it
   with only "Invalid job array specification". A cluster's submit limit
   (`MaxSubmitJobs` in an association or QOS) is not read: record what
   sbatch says past it.
7. **No second run while packed jobs may run** (#556, 0.22.2). Kill the
   driver of step 1 (`kill -9`) once one cell of each job has completed,
   and start the same sweep with `resume=True` from another login node
   while the jobs still run their other cells: it raises a `ValueError`
   naming the launch file. Before 0.22.2 it went ahead, and the jobs still
   running overwrote its cells. Once the jobs end, the resume runs.

**Report:** the `sacct` lines, the records' `job_id`s, the error file of the
cell at the time limit, the mtimes in step 2, the timings in step 6, and the
error in step 7.

### T14: A record names its job, host and logs (#402)

**Needs:** SLURM; two nodes for step 2.

1. Run a 3-cell sweep with `launcher="submitit_slurm"`. Each cell's
   `mushin_cell_status.json` holds `submitit: {job_id, logs, host,
   partition}`: `job_id` equals `hydra.job.id` in the cell's
   `.hydra/hydra.yaml` (`<array>_<task>`); `logs` is the folder holding that
   task's `<array>_<task>_0_log.out`; `partition` is the one requested; and
   `host` is the node `sacct -j <job> -o JobID,NodeList` names.
2. A cell of two nodes (`launcher_config={"nodes": 2, "tasks_per_node":
   1}`): `host` is global rank 0's node, the only one that writes the record
   since 0.22.0 (#453).
3. `scontrol requeue <job>` a running cell's job: once it runs again,
   `host` names the node of the new attempt.

**Report:** one record's `submitit` entry, and the `sacct` lines.

### T15: `show` lists queued cells (#403, #569)

**Needs:** SLURM for step 1; a `working_dir` on an NFS mount for step 2.

1. **Queued SLURM cells** (#403). Run a 3-cell sweep of 2-minute cells with
   `launcher_config=mushin.slurm(timeout_min=10, partition="<P>",
   array_parallelism=1)`. While the first runs, `print(mushin.show(wd,
   jobs=True))` from another login node lists it `running` and the other
   two `queued`, each with its job id. Then make two cells fail
   (`on_error="nan"`), fix the cause and `resume=True`: while the
   resubmitted jobs wait, `show` lists those cells `queued`, not `failed`,
   until each job starts. Note whether file times seen from different NFS
   clients ever make a started cell look queued, or the reverse.
2. **A local launch's marker on NFS** (#569, 0.22.2). A `submitit_local`
   driver holds a lock on `mushin_jobs/<run id>.<first job>.waiting` while
   it waits on its jobs; on the driver's host, that tells `show` the launch
   has not ended though its processes have. On an NFS mount that emulates
   `flock` with POSIX locks (`findmnt -no FSTYPE,OPTIONS -T <wd>` shows
   `nfs` or `nfs4` without `local_lock=flock` or `local_lock=all`), a
   `show` from the driver's own process released that lock before 0.22.2.
   On a login node, run 2 cells of 3 minutes with `launcher="submitit_local"`
   in such a `working_dir`, from a script that first starts
   `threading.Timer(30, lambda: print(mushin.show(wd, jobs=True))).start()`.
   Once the timer has printed, from another shell on the same host:

   ```bash
   python -c "import fcntl, glob, os; fd = os.open(glob.glob('<wd>/mushin_jobs/*.waiting')[0], os.O_RDONLY); fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)"
   ```

   must raise `BlockingIOError`: the driver still holds the lock. `kill -9`
   the driver, and the same command succeeds at once.

**Report:** `show`'s tables in step 1, the `findmnt` line, and what the
command printed before and after the kill.

### T16: `mushin.cancel` (#405)

**Needs:** SLURM; two login nodes for step 3.

`cancel` reads the launch files under `mushin_jobs/`, asks `scontrol --all
--oneliner show job <array>` about each job array, and runs `scancel` once
for those still queued or running whose script or logs lie under the
sweep's submitit folder. Its tests stand in `scontrol` output. On the
cluster:

1. Save `scontrol --all --oneliner show job <array>` for a pending array
   collapsed into one line (`ArrayTaskId=1-99`, with `array_parallelism=1`),
   and report whether its `StdOut` is expanded per task. Save it too for an
   id SLURM has purged (some minutes after its job ended): "Invalid job id
   specified".
2. Run 10 cells of 5 minutes with `array_parallelism=2`. With two tasks
   running and eight pending, `mushin.cancel(wd, dry_run=True)` returns the
   array's id once and cancels nothing; `mushin.cancel(wd)` then cancels
   both the running and the pending tasks (`sacct -j <array> -o
   JobID,State` lists each `CANCELLED`), and the driver, still running,
   records the ten cells failed.
3. The same, with the driver killed (`kill -9`) first and `cancel` called
   from another login node: it cancels the array and removes the launch
   file, and a `resume=True` then runs the ten cells.
4. A second `cancel` says there is nothing to cancel.

**Report:** the saved `scontrol` lines (redact names if needed), the ids
each call returned, and the `sacct` lines.

### T17: One driver per `working_dir` (#410, #580)

**Needs:** two login nodes that share the filesystem the `working_dir` is
on; SLURM for step 5. Report each filesystem used (`findmnt -no
SOURCE,FSTYPE,OPTIONS -T <wd>`).

Since 0.22.3, `run()` and `mushin.collect` hold a lock on
`<working_dir>/mushin_jobs/driver.lock` while they run, and write into it
which driver holds it. Its tests lock one machine's local filesystem. On
the cluster:

1. **A live driver refuses a second.** On login node A, run 3 cells of 5
   minutes with the default launcher. While it runs, start the same sweep
   into the same `working_dir` on login node B, with and without
   `resume=True`: each raises a `ValueError` saying another driver is
   running there and naming it (`run(), process <pid> on host <A>`, as
   `cat <wd>/mushin_jobs/driver.lock` shows). Once A's run returns,
   `driver.lock` is gone and B's run goes ahead.
2. **A killed driver's lock goes with it.** `kill -9` A's driver mid-run,
   then start `resume=True` on B in a loop until it is let through, and
   report how long that took. Expect at once: a client releases a dead
   process's locks. An NFS lease (about 90 s) holds them only when node A
   itself is lost; if you have a node you may reboot, report that case too.
3. **Two users.** In a directory two users share through a group, start
   user 1's run under a umask of `002`: user 2's run, started while it
   runs, raises the `ValueError` naming user 1's driver. Repeat with user
   1's umask at `022` (the lock file is then not group-writable): report
   whether user 2's run raises the same, or warns that it `could not lock`
   the file (`the filesystem refused: ..., on the file opened only to read
   (another user's)`) and runs anyway, as NFS emulating `flock` makes it.
4. **A filesystem that cannot lock.** Run a 1-cell sweep on each
   filesystem a user can write ($HOME, project space, scratch, a node's
   `/tmp`): report any that warns `mushin could not lock '...' (...), so it
   cannot tell whether another driver is running ...`, and why. A lock
   server that does not answer gives that warning after 10 s (`its
   filesystem's lock server did not answer within 10 s`), and the run goes
   on.
5. **The launch-file guard, with the driver dead** (#410). While a killed
   driver's SLURM array is still pending, a `resume=True` from another
   login node raises a `ValueError` naming the launch file. Once the jobs
   end (or are cancelled), the resume goes ahead and removes the launch
   file. A preempted job blocks the run until it ends.

**Report:** the error and warning messages, the time in step 2, and for
step 5 the `scontrol` lines of a live array, a purged id and a preempted
job.

### T18: A driver killed while it sends its jobs (#582)

**Needs:** SLURM.

Since 0.22.3, a launch writes `mushin_jobs/<run id>.<first job>.sending`
before it sends its jobs, and removes it once the launch file names them.
Its tests stand in a fake `sbatch`. On the cluster, so that the driver can
be killed once its jobs are queued but before `sbatch` returns, put first
on the driver's `PATH` a wrapper that runs the real `sbatch` and then
sleeps:

```bash
mkdir -p ~/slow-sbatch
cat > ~/slow-sbatch/sbatch <<EOF
#!/bin/bash
$(command -v sbatch) "\$@"
status=\$?
sleep 60
exit \$status
EOF
chmod +x ~/slow-sbatch/sbatch
```

1. With `PATH=~/slow-sbatch:$PATH`, run 3 cells of 5 minutes. Once `squeue
   --me` lists the array, `kill -9` the driver: `mushin_jobs/` holds the
   `.sending` file and no launch file. Report whether the submitit folder
   (`<wd>/.submitit/`) holds a `.submission_file_*.sh`: mushin compares
   those files before and after `sbatch` to tell whether it sent anything.
2. While the jobs are queued or running, a new `run()` (a resume or not)
   and `mushin.collect(wd)` raise a `RuntimeError` naming the `.sending`
   file, with where to look for the jobs (`squeue --me`, logs under the
   submitit folder); `mushin.show(wd)` and `mushin.cancel(wd)` warn of it.
   Check that the commands it gives find the jobs.
3. `scancel` the jobs, delete the `.sending` file, and resume: the three
   cells run.
4. **A refused `sbatch` leaves nothing.** Without the wrapper, run with
   `launcher_config=mushin.slurm(timeout_min=10, partition="<P>",
   account="<an account that does not exist>")` (`mushin.slurm` does not
   check accounts): the run raises submitit's error with `sbatch`'s
   message, and `mushin_jobs/` holds no `.sending` file. Report `sbatch`'s
   exact message: mushin reads one that mentions a timeout, a socket, a
   connection or communication as an `sbatch` that may have queued the job,
   and keeps the file. Then run with a valid account in the same
   `working_dir`: it goes ahead.
5. **An `sbatch` that lost the controller.** If you see one (during a
   controller restart, say), the `.sending` file stays, as in step 1, and
   the jobs `sbatch` queued, if any, are found by step 2's commands.

**Report:** the messages, the `mushin_jobs/` and `.submitit/` listings in
step 1, and `sbatch`'s message in step 4.

### T19: A checkpoint survives a requeue (#399, #563)

**Needs:** SLURM, and the right to `scontrol requeue` your own jobs (or a
partition that preempts with requeue).

Use the resilience guide's task: one that writes a checkpoint at the top of
`mushin_resume.dir` and resumes from `mushin_resume.last_ckpt`, printing
`mushin_resume`'s `attempt`, `is_resume` and `last_ckpt`. Run 1 cell of 10
minutes with `additional_parameters={"requeue": True}` and a config value
`${now:%H%M%S}`, so each attempt resolves its config differently.

1. Once it has written a checkpoint, `scontrol requeue <job>`: the requeued
   attempt (the same run) prints `attempt=2`, `is_resume=True` and that
   checkpoint as `last_ckpt`, though its `${now:...}` value differs.
2. Once it completes, change a config value and `resume=True`: the cell
   trains from scratch (`last_ckpt` is None).
3. Since 0.22.2 (#563): give the config a value a resolver builds from an
   object, so it has no fingerprint. At the top of the task's module,
   register `OmegaConf.register_new_resolver("settings", lambda:
   OmegaConf.create({"s": Settings()}, flags={"allow_objects": True}))`,
   and set a field to `${settings:}`. (A resolver that returns the bare
   object fails each cell before its task runs, with OmegaConf's
   `UnsupportedValueType`, since a cell's config is resolved in place, as
   `OmegaConf.resolve` does.) Kill the job once it has written a checkpoint
   (`scancel`), then `resume=True`: the cell trains from scratch, and its
   job warns, in the job's log (`.submitit/<job id>/<job id>_0_log.err`,
   not the driver's output), `resume: cell ...: its config could not be
   ..., so the checkpoint an earlier run left in its dir (...) cannot be
   shown to be of this config and task code`. A requeue within one run
   (step 1 with this config) is still handed its checkpoint.
4. Since 0.22.5: after step 3, drop `${settings:}` from the config (so it
   has a fingerprint again) and `resume=True`, once with the cell killed
   mid-run and once with it completed. Either way the cell trains from
   scratch (`last_ckpt` is None) and returns a new result, and its job
   warns `resume: cell ...: the run that recorded it had no fingerprint of
   its config (...)`. Before, the completed cell was reused unchecked,
   with a warning that its result predates fingerprinting, and the killed
   one was handed the checkpoint step 3's config left.

**Report:** what the task printed in each step, and the warnings in steps 3
and 4.

### T20: A `working_dir` reached through a symlink (#567)

**Needs:** SLURM, and a path reached through a symlink: a cluster's own
(`/scratch` to `/gpfs/...`), or one you make (`ln -s /scratch/$USER
~/scr`).

Run 3 cells with `launcher="submitit_slurm"` and `on_error="nan"`, one
raising, from a `MultiRunMetricsWorkflow` subclass `W` with `working_dir`
spelled through the link. Since 0.22.2, `wf.failures[0]["working_dir"]`
and `wf.to_xarray(include_working_subdirs_as_data_var=True)
["working_subdir"]` name each cell's dir by its resolved path (`realpath`),
as `wf.working_dir` and a reload (`W().load_from_dir(<the link>,
"mushin_metrics.json")`) name them; before, the run spelled them through
the link.

**Report:** the three paths, and the reload's.
