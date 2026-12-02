# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Lightning pieces for tests/test_lightning_hydra_ddp.py that its child
ranks import.

`HydraDDP` starts each rank past the first as a fresh
`python -m mushin.lightning._pl_main`, which builds the Trainer from the
job's saved config, so a class that config names must be importable there by
name (the test puts tests/ on the ranks' PYTHONPATH).
"""

from __future__ import annotations

from pathlib import Path

import torch
from pytorch_lightning import Callback
from pytorch_lightning.trainer.states import TrainerFn

from mushin.lightning import MetricsCallback


class RankNamedMetricsCallback(MetricsCallback):
    """A `MetricsCallback` whose files name the global rank that wrote them
    (``fit_rank0_metrics.pt``), so a test can see which ranks wrote: the
    callback's own files have one name that every rank shares, so a second
    writer would leave no trace."""

    _writer = None

    def _save(self, trainer, stored, stage):
        self._writer = trainer.global_rank
        super()._save(trainer, stored, stage)

    def _get_filename(self, stage):
        return self.save_dir / f"{stage}_rank{self._writer}_{self.filename}"


class WeightsAtStageStart(Callback):
    """Saves this rank's module weights as each stage starts, once the
    strategy has set the module up (DDP's wrapper for fit, Lightning's
    broadcast of rank 0's module states for the other stages) and restored
    the stage's checkpoint, as ``weights_rank{global rank}.pt`` in the job's
    dir, with the checkpoint this rank restored (``trainer.ckpt_path``) and
    its step. Each stage overwrites the file, so a test compares the ranks'
    files after each stage."""

    def _save(self, trainer, pl_module):
        from hydra.core.hydra_config import HydraConfig

        job_dir = Path(HydraConfig.get().runtime.output_dir)
        weights = [p.detach().cpu().clone() for p in pl_module.parameters()]
        torch.save(
            dict(
                weights=weights,
                ckpt_path=trainer.ckpt_path and str(trainer.ckpt_path),
                global_step=trainer.global_step,
            ),
            job_dir / f"weights_rank{trainer.global_rank}.pt",
        )

    def on_train_start(self, trainer, pl_module):
        self._save(trainer, pl_module)

    def on_validation_start(self, trainer, pl_module):
        if trainer.state.fn == TrainerFn.VALIDATING:  # not fit's own loop
            self._save(trainer, pl_module)

    def on_test_start(self, trainer, pl_module):
        self._save(trainer, pl_module)

    def on_predict_start(self, trainer, pl_module):
        self._save(trainer, pl_module)
