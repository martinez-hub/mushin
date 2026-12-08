# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A rank torchrun starts, for tests/test_lightning_hydra_ddp.py: it fits a
module with `HydraDDP` on CPU (torchrun creates the processes, so mushin
starts none), and records at its process's exit whether the process group
is still initialized, from two `atexit` hooks: ``early``, registered before
the Trainer (so it runs after any hook the strategy registers), and
``late``, registered once the stages have run (so it runs before). It also
records, as ``kept``, whether every stage ran in the one process group the
first formed.

Modes: ``ends`` (one fit that ends), ``fails`` (one fit whose stage raises
on every rank), ``fails_then_ends`` (that, then a second Trainer's fit that
ends), ``ends_then_fails``, and ``fit_then_test`` (one Trainer's fit, then
its test: two stages on one Trainer).

Run as: python -m torch.distributed.run --standalone --nproc-per-node 2
_torchrun_group_exit.py MODE DIR
"""

import atexit
import os
import sys

import torch.distributed as dist
from pytorch_lightning import Callback, Trainer

from mushin.lightning import HydraDDP
from mushin.testing.lightning import SimpleLightningModule

mode, folder = sys.argv[1], sys.argv[2]
rank = os.environ["RANK"]


def _record(tag: str):
    def record() -> None:
        with open(os.path.join(folder, f"{tag}{rank}"), "w") as f:
            f.write(repr(dist.is_initialized()))

    return record


class _Raises(Callback):
    def on_train_start(self, trainer, pl_module):
        raise RuntimeError("the stage failed")


def _trainer(fails: bool) -> Trainer:
    return Trainer(
        accelerator="cpu",
        devices=2,
        strategy=HydraDDP(),
        callbacks=[_Raises()] if fails else [],
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        default_root_dir=folder,
    )


# The default process group each stage ran in, compared once they have run.
groups = []


def _fit(fails: bool) -> None:
    trainer = _trainer(fails)
    try:
        trainer.fit(SimpleLightningModule())
    except RuntimeError as exc:
        if not fails or "the stage failed" not in str(exc):
            raise
    groups.append(dist.group.WORLD)


atexit.register(_record("early"))
if mode == "fit_then_test":
    trainer = _trainer(fails=False)
    module = SimpleLightningModule()
    trainer.fit(module)
    groups.append(dist.group.WORLD)
    trainer.test(module)
    groups.append(dist.group.WORLD)
else:
    for part in mode.split("_then_"):
        _fit(fails=part == "fails")
with open(os.path.join(folder, f"kept{rank}"), "w") as f:
    f.write(repr(all(group is groups[0] for group in groups)))
groups.clear()
atexit.register(_record("late"))
