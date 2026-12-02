# Sharded training under Hydra (FSDP)

`HydraDDP` is **data-parallel**: it replicates the whole model on each GPU. When a
model does **not** fit on one GPU you need **sharding**: splitting parameters,
gradients, and optimizer state across GPUs, which is Lightning's `FSDPStrategy`.
`HydraFSDP` is the sharded counterpart of `HydraDDP`: it makes FSDP work correctly
under Hydra `--multirun`.

## Why not stock `FSDPStrategy` under `--multirun`?

Lightning's `FSDPStrategy` (like `DDPStrategy`) launches ranks by **re-executing
the script with `sys.argv`**. Inside a Hydra sweep that argv is the *sweep*
command, so child ranks re-run the wrong job. `HydraFSDP` instead re-execs each
rank against the job's saved `config.yaml` (via `mushin.lightning._pl_main`),
exactly as `HydraDDP` does for DDP, so a `--multirun` sweep runs each job
correctly.

## When to shard vs DDP

| Question | Use |
|---|---|
| Model fits on one GPU | `HydraDDP` |
| Model / optimizer state does **not** fit on one GPU | `HydraFSDP` |

## Configure with hydra-zen

```python
import pytorch_lightning as pl
from hydra_zen import builds, make_config

from mushin import HydraFSDP

TrainerConf = builds(
    pl.Trainer,
    accelerator="gpu",
    devices=4,
    strategy=builds(HydraFSDP),
    populate_full_signature=True,
)
Config = make_config(trainer=TrainerConf, module=...)  # your LightningModule config
```

`HydraFSDP` requires Hydra to save a `config.yaml` with `trainer` and `module`
keys in the job dir (the same contract as `HydraDDP`). Its launcher is
`HydraDDP`'s, which CI runs on two CPU ranks; no automated test runs FSDP
itself, which needs GPUs (torch's FSDP refuses a process with no accelerator).
`examples/sharding_fsdp_multirun.py` is the manual check: a 2-GPU sweep to run
by hand on a host with two GPUs.

## Rank-launch stagger

`HydraDDP`/`HydraFSDP` wait 1 second between spawning each child rank (it
avoids dataloader startup contention). For short jobs in large sweeps that
per-cell tax adds up; set `MUSHIN_DDP_LAUNCH_DELAY=0` (any float works) to
tune or disable it.

## When a stage ends

Each child rank runs one stage (`fit`, `validate`, `test` or `predict`) and
exits. Before the stage returns on rank 0, `HydraDDP`/`HydraFSDP` wait for the
ranks they started to exit, up to 60 seconds in all, so that none is left
behind when the next job of a sweep starts in the same process. A rank still
running then is killed, with a warning naming the rank and its pid; a rank
that exits with an error is named in a warning too (its own output says
why). When the stage fails on rank 0, the other ranks cannot finish it, and
are killed at once.

## Several stages in one task

A task can run several stages on one `HydraDDP` Trainer (`fit`, then `test`),
as in plain Lightning. Each stage starts the other ranks anew, from the job's
saved config, in that stage's mode, and Lightning gives them rank 0's module
states as the stage sets up (DDP's wrapper for `fit`, a broadcast for the
other stages), so they test what the fit trained. Only what the module's
state dict holds is shared: the other ranks build everything else from the
config, not from what the task did to rank 0's objects.

A `HydraFSDP` Trainer runs one stage: a second raises a `RuntimeError` before
it starts any rank. Lightning's FSDP gives the ranks it would start none of
rank 0's module states, so each would shard weights of its own; a second
Trainer in the same task is no way around this, since its ranks are built
from the config too. Run each FSDP stage in a job of its own, with a module
config that builds the weights that stage needs (loading the checkpoint the
fit saved), or start every rank yourself (SLURM, torchrun), where each rank
runs the whole task.

## DeepSpeed

DeepSpeed ZeRO is the same idea; you would wrap `DeepSpeedStrategy` the same way.
mushin does not ship a `HydraDeepSpeed` class or the `deepspeed` dependency;
configure `DeepSpeedStrategy` directly if you need it.

## mushin is unchanged

Sharding only changes the Trainer `strategy`. `MetricsCallback`, checkpoints,
`load_experiment`, and the `compare`/significance pipeline are identical.
