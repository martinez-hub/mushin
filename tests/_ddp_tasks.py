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
