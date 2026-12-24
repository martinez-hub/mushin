# Multi-node training (SLURM / Elastic)

`HydraDDP` runs single-node multi-GPU out of the box. For **multi-node**, delegate
process launching to a cluster scheduler; Hydra's
[`hydra-submitit-launcher`](https://hydra.cc/docs/plugins/submitit_launcher/) +
Lightning's auto-detected `SLURMEnvironment`. Under an external launcher,
`HydraDDP` steps aside and Lightning uses the scheduler-launched ranks directly.

This guide is about a cell trained with DDP, a task per GPU, on one node or
several. For a sweep whose cells each run in one process as an ordinary SLURM
job (one task, with any GPUs it uses itself), build the launcher config with
[`mushin.slurm`](../reference/workflows.md#running-on-slurm) instead (the
[SLURM guide](slurm.md) walks through it): a job of several tasks runs the cell
once per task.

## The one contract: one SLURM task per GPU

For DDP there must be exactly one process (rank) per GPU:

```
tasks_per_node == gpus_per_node == Trainer `devices` per node
world_size     == nodes * gpus_per_node
```

Get this wrong and you hang at rendezvous (too few tasks), OOM (too many), or
silently run single-GPU. `mushin.submitit_slurm_config` derives `tasks_per_node`
from `gpus_per_node` so they cannot desync, and `HydraDDP` **fails fast** with a
clear error if the launched world size doesn't match `num_nodes x devices`.

## Building the launcher config

```python
from mushin import submitit_slurm_config

slurm = submitit_slurm_config(
    nodes=2,
    gpus_per_node=4,  # -> tasks_per_node=4, one rank per GPU
    cpus_per_task=8,
    partition="gpu",
    timeout_min=120,
    mem_gb=64,
)
```

Hand the dict straight to `run()` (install the plugin first, with Lightning
and the hydra-zen that this page builds its configs with:
`pip install "mushin-py[slurm,lightning,zen]"`): no hand-rolled
`hydra.launcher.*` overrides:

```python
wf.run(
    working_dir="runs",
    launcher="submitit_slurm",
    launcher_config=slurm,
)
```

(Outside the workflow API, the equivalent raw overrides are
`hydra/launcher=submitit_slurm` plus `hydra.launcher.<key>=<value>` per field.)
The Trainer must use a matching `devices`/`num_nodes`:

```python
import pytorch_lightning as pl
from hydra_zen import builds
from mushin import HydraDDP

TrainerConfig = builds(
    pl.Trainer,
    accelerator="gpu",
    devices=4,  # == gpus_per_node
    num_nodes=2,  # == nodes
    strategy=builds(HydraDDP),
    populate_full_signature=True,
)
```

## Reproducibility

Seed each rank deterministically, so that a rerun on the same number of GPUs
reproduces the run:

```python
from mushin import seed_everything_per_rank

seed_everything_per_rank(1234)  # each rank: 1234 + global_rank
```

Call it in the task, or where every rank runs (a callback's `setup`). On a
single node, `HydraDDP` and `HydraFSDP` start the other ranks from the job's
config, and those ranks do not run the task: each makes the task's call
itself, with its own rank, unless a later `seed_everything` replaced the
seed the call set (every rank then takes that one seed).

The `DistributedSampler` Lightning injects shuffles the data by one seed on
every rank, so that the ranks split one permutation of it: `HydraDDP` and
`HydraFSDP` give it the call's `base`. Lightning would give it the seed the
call set, each rank's own, so under another strategy pass
`use_distributed_sampler=False` to the Trainer and a
`DistributedSampler(dataset, seed=1234)` to your DataLoader, or an epoch
gives some examples to two ranks and others to none.

Each rank draws from a seed of its own, so a run on another number of GPUs (a
64-GPU run against a 1-GPU one) draws differently and does not reproduce it.

## Metrics

`MetricsCallback` writes its output (`fit_metrics.pt`, `validate_metrics.pt`,
`test_metrics.pt`, one per stage) only on global rank 0, so the N ranks don't
clobber the file on a shared filesystem; `load_experiment` reads it back as
usual.

## Preemption & resume

When SLURM preempts (or times out) a cell's job, the sweep driver observes a
failed job: under the default `on_error="raise"` the sweep raises that error
once the jobs launched with it have ended; under `on_error="nan"` it records
the failure and finishes the rest. At a time limit, submitit usually raises
an error inside the task, which fails the cell as any task error does. A job
that ends without returning (an out-of-memory kill, a failed node,
`scancel`, a time limit that ends the process before Python can act, or an
error outside the task, such as the job failing to import it) fails its cell
the same way, and under `on_error="nan"` the cell's `mushin_error.txt` then
names the job's log. A job of one task that ends so after its cell has
completed (its result reached the driver too late, say) can keep the cell's
result: mushin reads it from the cell's directory. Otherwise (a job of
several tasks, or a result submitit could not save) the cell fails, its
record says so too, and a resume runs it again.
(mushin runs `launcher="submitit_slurm"` through its own subclass of the
plugin's launcher, which waits on every job, so a cell's `.hydra/hydra.yaml`
names `mushin_submitit_slurm`.)
Either way, recovery is one command: re-run the same sweep with
`resume=True` (same `working_dir`): completed cells are reused from their
sidecars, and only the preempted/missing cells re-run. On mushin's submitit
launchers, a resume submits jobs only for those cells (as `sample=` does only
for the cells it keeps, and a `cache_dir` hit none); the others are settled
before anything is queued. A cell is still submitted, and its job decides as
before, when the driver cannot judge it as the job would: its config reads
the environment (`${oc.env:...}`), or the sweep has Hydra callbacks, which
run in each job. Inside a long cell, use
the [`mushin_resume` checkpoint contract](resilience.md) so the re-run
continues from `last.ckpt` instead of epoch 0.

To have SLURM requeue preempted jobs automatically, pass the scheduler knobs
through `submitit_slurm_config(**extra)`, e.g.
`signal_delay_s=120` (submitit's grace signal before the kill, time to write a
checkpoint) and `additional_parameters={"requeue": True}`.

Two multi-rank cautions:

- `max_total_seconds` is **disabled** for cells that run under a multi-rank
  launch, or as one of several tasks of a job (`tasks_per_node > 1`,
  `submitit_local` included). Each rank or task would check the deadline at
  its own moment: a rank that stops while its siblings train would hang DDP
  at rendezvous, and a late task could record the cell skipped. A warning is
  emitted in the job's log, and by `run()` before it submits anything when
  `launcher_config` gives each cell several tasks. Bound multi-rank jobs with the scheduler's own `timeout_min`
  instead. Single-rank jobs, one per cell, share the sweep's deadline; one
  that SLURM preempts and requeues after the deadline still runs, since it
  started before it.
- Every rank of a cell runs the task function, but only global rank 0
  writes the cell's status record, its metrics file, its provenance record
  and its `cache_dir` entry: the cell's result is rank 0's, and what is on
  disk does not depend on which rank finished last. Each rank still writes,
  under `on_error="nan"`, the traceback of a failure of its own;
  `MetricsCallback`'s `.pt` files are rank-0-only by design. The cell fails
  when the task raises on any rank, or a rank dies, under either `on_error`.
- Every rank's `mushin_resume` holds the same `attempt`, `is_resume` and
  `last_ckpt`: the ones rank 0 decided and recorded in the cell's 'running'
  record, which the other ranks take. A rank that reaches the cell before
  rank 0 has recorded them waits for that record, for up to ten minutes,
  then raises rather than decide on its own. A rank that cannot find the
  checkpoint rank 0 resumes from raises rather than start from another
  point. A SLURM requeue, which keeps the job's id, is a new attempt
  (`SLURM_RESTART_COUNT`).

## Runbook (manual check)

CI trains with `HydraDDP` on CPUs. On one node, it trains a two-cell sweep on
two ranks (each cell completes, `MetricsCallback` writes once, from rank 0, and
the sweep reloads): on Linux for every pull request that changes the code, and
on Windows and macOS once a day. On two nodes, it starts a SLURM cluster in
Docker and trains a sweep whose cells each run one rank on each node, over
gloo: each cell fits, then tests in the process group the fit formed, its
record names rank 0's node, `MetricsCallback` writes once, from rank 0, and a
job of fewer tasks than the Trainer expects fails at once with the world-size
error. That runs once a day, and for every pull request that changes the SLURM
or Lightning code. It covers the multi-node launch, but not what a GPU cluster
adds (NCCL, several GPUs per node, the site's network and filesystem). To check
a real multi-node run on your cluster, by hand:

1. `pip install "mushin-py[slurm,lightning,zen]"` on the cluster.
2. Build the launcher config with `submitit_slurm_config(nodes=2, gpus_per_node=<G>, partition=<P>, account=<A>)`.
3. Configure the Trainer with `devices=<G>`, `num_nodes=2`, `strategy=builds(HydraDDP)`.
4. Launch your hydra-zen workflow with `hydra/launcher=submitit_slurm` and `--multirun`.
5. Confirm: the job completes, `fit_metrics.pt` exists exactly once per job dir,
   `load_experiment` aggregates the results, and a mismatched `tasks_per_node`
   raises the fail-fast world-size error rather than hanging.

`examples/multinode_ddp.py` is such a run, with the partition and account to
fill in.

From a checkout of the repository, `tests/test_slurm_gpu.py` runs these checks
on a login node of your cluster, on its GPUs: `HydraDDP` and `HydraFSDP` on
one node and on two, over NCCL, each rank on a GPU of its own and training rank
0's module, and the mismatched `tasks_per_node`. Its docstring gives the
command and the variables that describe your cluster (partition, GPUs per
node, account); it writes what it saw to a report.
