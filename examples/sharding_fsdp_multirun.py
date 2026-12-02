# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""FSDP under Hydra multirun via HydraFSDP (requires >=2 GPUs; not run in CI).

Run a 2-job sweep:
  python examples/sharding_fsdp_multirun.py --multirun +run=a,b

Each Hydra job saves its config.yaml; HydraFSDP re-execs the other ranks against
THAT config (not the sweep argv), so both jobs run correctly in one process. The
model is tiny: the point is the wiring, not the workload. mushin's analysis
(compare/significance) is unchanged from a single-GPU run.

It is also the manual check that every rank shards rank 0's module. The task
loads "pretrained" weights into its module (as it would a checkpoint) before it
trains, on rank 0 only: the other ranks build their module from the config.
HydraFSDP has FSDP broadcast rank 0's module states as it wraps the module
(`sync_module_states`), and `CheckPretrained` raises on any rank whose full
parameters, at the start of training, are not those weights.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra_zen import builds, make_config, store, zen
from torch.utils.data import DataLoader, TensorDataset

from mushin import HydraFSDP


class TinyModule(pl.LightningModule):
    def __init__(self) -> None:
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.Linear(8, 64), torch.nn.ReLU(), torch.nn.Linear(64, 1)
        )

    def train_dataloader(self):
        g = torch.Generator().manual_seed(0)
        x = torch.randn(256, 8, generator=g)
        y = x.sum(dim=1)
        return DataLoader(TensorDataset(x, y), batch_size=32)

    def training_step(self, batch, _idx):
        x, y = batch
        return torch.nn.functional.mse_loss(self.net(x).squeeze(-1), y)

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=1e-3)


def pretrained_weights() -> dict[str, torch.Tensor]:
    """Stands in for a checkpoint: the same weights in every process."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1234)
        return TinyModule().state_dict()


class CheckPretrained(pl.Callback):
    """Raises on any rank whose full parameters, as training starts (the
    module wrapped, no step taken), are not the weights rank 0 loaded."""

    def on_train_start(self, trainer, pl_module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP

        model = trainer.strategy.model
        # Each rank holds a shard: gather the full parameters to compare.
        full = (
            FSDP.summon_full_params(model, writeback=False)
            if isinstance(model, FSDP)
            else contextlib.nullcontext()
        )
        with full:
            held = {k: v.detach().cpu() for k, v in pl_module.named_parameters()}
        wrong = [
            k for k, v in pretrained_weights().items() if not torch.equal(held[k], v)
        ]
        if wrong:
            raise RuntimeError(
                f"rank {trainer.global_rank} does not shard the weights rank 0 "
                f"loaded: {wrong} differ"
            )


TrainerConf = builds(
    pl.Trainer,
    accelerator="gpu",
    devices=2,
    strategy=builds(HydraFSDP),
    callbacks=[builds(CheckPretrained)],
    max_epochs=1,
    enable_checkpointing=False,
    logger=False,
    populate_full_signature=False,
    # Lightning adds its own callbacks to the list it is given, while Hydra
    # 1.4 hands a target the config's own containers read-only: a plain list.
    hydra_convert="all",
)
Config = make_config(trainer=TrainerConf, module=builds(TinyModule))


def task(trainer: pl.Trainer, module: pl.LightningModule) -> None:
    if torch.cuda.device_count() < 2:
        raise SystemExit("This demo needs >=2 GPUs (FSDP shards across ranks).")
    module.load_state_dict(pretrained_weights())  # rank 0's module only
    trainer.fit(module)


if __name__ == "__main__":
    # The other ranks run `python -m mushin.lightning._pl_main`, which builds
    # the module and callback from the job's saved config by their import
    # path: this file's, not `__main__`'s. They inherit this environment.
    here = str(Path(__file__).resolve().parent)
    os.environ["PYTHONPATH"] = os.pathsep.join(
        p for p in (here, os.environ.get("PYTHONPATH")) if p
    )
    import sharding_fsdp_multirun as example  # this file, under its own name

    store(example.Config, name="config")
    store.add_to_hydra_store()
    # Hydra 1.3 needs version_base="1.3" for its current defaults. Hydra 1.4
    # deprecates the parameter and warns when it is given: on 1.4, leave it out.
    zen(example.task).hydra_main(
        config_name="config", config_path=None, version_base="1.3"
    )
