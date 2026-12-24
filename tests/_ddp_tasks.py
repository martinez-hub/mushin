# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Lightning pieces for tests/test_lightning_hydra_ddp.py that its child
ranks import.

`HydraDDP` starts each rank past the first as a fresh Python running
`mushin.lightning._pl_main`, which builds the Trainer from the
job's saved config, so a class that config names must be importable there by
name: through rank 0's sys.path, which the rank takes as its own (pytest's
`pythonpath` puts tests/ on it), or the PYTHONPATH a test gives a driver it
runs as a process of its own.
"""

from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path

import torch
from pytorch_lightning import Callback
from pytorch_lightning.trainer.states import TrainerFn

from mushin.lightning import MetricsCallback
from mushin.testing.lightning import SimpleLightningModule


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


def _job_dir() -> Path:
    from hydra.core.hydra_config import HydraConfig

    return Path(HydraConfig.get().runtime.output_dir)


class SlowRank1Predict(SimpleLightningModule):
    """Rank 1 is healthy, but its first predict batch takes ``delay``
    seconds longer: predict ends with no collective, so rank 0 ends its own
    stage first."""

    def __init__(self, delay: float = 5.0):
        super().__init__()
        self.delay = delay

    def predict_step(self, batch, batch_idx):
        if self.trainer.global_rank == 1 and batch_idx == 0:
            time.sleep(self.delay)
        return self(batch)


class Rank1FailsLateInPredict(SimpleLightningModule):
    """Rank 1 fails in its own predict loop after rank 0 has ended its
    stage."""

    def predict_step(self, batch, batch_idx):
        if self.trainer.global_rank == 1 and batch_idx == 1:
            time.sleep(2)
            raise RuntimeError("rank 1 failed late in its predict loop")
        return self(batch)


class WriteOnPredictEnd(Callback):
    """Each rank records that it finished predicting, as a prediction
    writer would (``pred_rank{rank}.done``)."""

    def on_predict_end(self, trainer, pl_module):
        (_job_dir() / f"pred_rank{trainer.global_rank}.done").write_text(
            "ok", encoding="utf-8"
        )


class RecordsItsSeed(Callback):
    """Calls ``seed_everything_per_rank(base)`` in its ``setup``, which every
    rank runs, where ``base`` is given; then records, as training starts,
    the seed this rank's torch draws from, the seed of the sampler Lightning
    injected into its training DataLoader, and the rank's working directory
    (``seed_rank{rank}.json`` in the job's dir)."""

    def __init__(self, base: int | None = None):
        self.base = base

    def setup(self, trainer, pl_module, stage):
        if self.base is not None:
            from mushin.lightning import seed_everything_per_rank

            seed_everything_per_rank(self.base)

    def on_train_start(self, trainer, pl_module):
        import json
        import os

        path = _job_dir() / f"seed_rank{trainer.global_rank}.json"
        sampler = trainer.train_dataloader.sampler
        record = dict(
            seed=torch.initial_seed(),
            sampler_seed=getattr(sampler, "seed", None),
            cwd=os.getcwd(),
        )
        path.write_text(json.dumps(record), encoding="utf-8")


class GatherOnFitEnd(Callback):
    """A global value gathered across ranks once the fit ends, as plain DDP
    allows (``gathered_rank{rank}.txt``)."""

    def on_fit_end(self, trainer, pl_module):
        got = pl_module.all_gather(torch.tensor([float(trainer.global_rank)]))
        path = _job_dir() / f"gathered_rank{trainer.global_rank}.txt"
        path.write_text(repr(got.tolist()), encoding="utf-8")


class RecordsItsGroupAtExit(Callback):
    """A collective in ``on_fit_end`` (an all_gather,
    ``gathered_rank{rank}.txt``), then, on a child rank, a record of whether
    its process group was still initialized as its process exited
    (``group_at_exit_rank{rank}.txt``), written by an ``atexit`` callback,
    which runs before the interpreter shuts down."""

    def on_fit_end(self, trainer, pl_module):
        import atexit
        import os

        from mushin.lightning.launchers import CHILD_RANK_ENV

        rank = trainer.global_rank
        got = pl_module.all_gather(torch.tensor([float(rank)]))
        path = _job_dir() / f"gathered_rank{rank}.txt"
        path.write_text(repr(got.tolist()), encoding="utf-8")
        if CHILD_RANK_ENV in os.environ:
            at_exit = _job_dir() / f"group_at_exit_rank{rank}.txt"

            def record():
                alive = torch.distributed.is_initialized()
                at_exit.write_text(repr(alive), encoding="utf-8")

            atexit.register(record)


class BarrierOnTeardown(Callback):
    """A barrier in the stage's ``teardown`` hook, then a record that each
    rank passed it (``teardown_rank{rank}.done``)."""

    def teardown(self, trainer, pl_module, stage):
        trainer.strategy.barrier("test.teardown")
        path = _job_dir() / f"teardown_rank{trainer.global_rank}.done"
        path.write_text(stage, encoding="utf-8")


class EndsUncleanAfterTheStage(Callback):
    """In the cell whose ``seed`` is ``failing_seed``, rank 1 ends its stage
    normally (past the closing barrier) and then does not end cleanly: its
    interpreter dies at exit with code 134 (``"crash"``, as a native
    library's exit-time crash would), or never exits (``"hang"``); rank 0
    meanwhile spends ``rank0_delay`` seconds in its own ``on_fit_end`` (a
    logger's upload, say), longer than Lightning's observer takes to poll.
    Every rank records that its ``on_fit_end`` ran
    (``fit_end_rank{rank}.done``). In that cell rank 0 waits
    ``exit_timeout`` seconds, if given, for a rank to exit before it kills
    it, instead of `_RANK_EXIT_TIMEOUT` (which the test puts back)."""

    def __init__(
        self,
        seed: int,
        failing_seed: int,
        how: str,
        rank0_delay: float,
        exit_timeout: float | None = None,
    ):
        self.failing = seed == failing_seed
        self.how = how
        self.rank0_delay = rank0_delay
        self.exit_timeout = exit_timeout

    def on_fit_start(self, trainer, pl_module):
        import mushin.lightning.launchers as L

        if trainer.global_rank == 0 and self.exit_timeout is not None:
            L._RANK_EXIT_TIMEOUT = self.exit_timeout if self.failing else 60.0

    def on_fit_end(self, trainer, pl_module):
        if self.failing and trainer.global_rank == 1:
            import atexit
            import os

            if self.how == "crash":
                atexit.register(lambda: os._exit(134))
            else:
                atexit.register(lambda: time.sleep(600))
        elif self.failing:
            time.sleep(self.rank0_delay)
        path = _job_dir() / f"fit_end_rank{trainer.global_rank}.done"
        path.write_text("ok", encoding="utf-8")


class Rank0LagsAtStageEnd(Callback):
    """Rank 0 spends ``lag`` seconds in its own ``on_predict_end``
    (rank-zero-only work: an evaluation, an upload) after the other ranks
    have ended their stage. Before that, once the process group has formed,
    every rank's `timeout` (the group's, and the strategy's, which mushin
    reads) becomes ``timeout`` seconds: the one the strategy is made with
    also bounds the group's rendezvous, which waits for a rank to start, so
    a lag past that one would take minutes."""

    def __init__(self, lag: float, timeout: float):
        self.lag = lag
        self.timeout = timeout

    def on_predict_start(self, trainer, pl_module):
        import torch.distributed as dist
        from torch.distributed import distributed_c10d as c10d

        shorter = timedelta(seconds=self.timeout)
        # Newer torch has it public, and warns of the private one.
        set_timeout = getattr(dist, "set_timeout", None) or c10d._set_pg_timeout
        set_timeout(shorter)
        trainer.strategy._timeout = shorter

    def on_predict_end(self, trainer, pl_module):
        if trainer.global_rank == 0:
            time.sleep(self.lag)


class FailsEarlyInPredict(SimpleLightningModule):
    """In the cell whose ``seed`` is ``failing_seed``, rank 1 fails on its
    first predict batch while rank 0 is busy on its own for ``rank0_busy``
    seconds (no collective is pending)."""

    def __init__(self, seed: int, failing_seed: int, rank0_busy: float):
        super().__init__()
        self.failing = seed == failing_seed
        self.rank0_busy = rank0_busy

    def predict_step(self, batch, batch_idx):
        if self.failing and batch_idx == 0:
            if self.trainer.global_rank == 1:
                raise RuntimeError("rank 1 failed on its first predict batch")
            time.sleep(self.rank0_busy)
        return self(batch)


class FailsInTrainingStep(SimpleLightningModule):
    """In the cell whose ``seed`` is ``failing_seed``, rank 1 fails in its
    second training step, while rank 0 goes on to that step's backward and
    waits in DDP's gradient all-reduce for it."""

    def __init__(self, seed: int, failing_seed: int):
        super().__init__()
        self.failing = seed == failing_seed

    def training_step(self, batch, batch_idx):
        if self.failing and batch_idx == 1 and self.trainer.global_rank == 1:
            raise RuntimeError("rank 1 failed in its second training step")
        return super().training_step(batch, batch_idx)


class SlowClosingWaitInChild(SimpleLightningModule):
    """In a child rank, the closing step's wait for rank 0's key starts
    ``delay`` seconds late, as when the child is descheduled (a loaded
    node, a garbage collector's pause) at the closing step."""

    def __init__(self, delay: float = 0.05):
        super().__init__()
        import os

        import mushin.lightning.launchers as L

        if L.CHILD_RANK_ENV not in os.environ:
            return
        connect = L._store_client

        class _SlowWait:
            def __init__(self, store):
                self._store = store

            def wait(self, *args, **kwargs):
                time.sleep(delay)
                return self._store.wait(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._store, name)

        L._store_client = lambda environment, timeout: _SlowWait(
            connect(environment, timeout)
        )


class FailsToBuildInChild(SimpleLightningModule):
    """Raises as a child rank builds it, before that rank joins the process
    group (a file the child cannot find, say)."""

    def __init__(self):
        super().__init__()
        import os

        from mushin.lightning.launchers import CHILD_RANK_ENV

        if CHILD_RANK_ENV in os.environ:
            raise FileNotFoundError("weights.pt, relative to the child's dir")


def timeout_of_the_cell(seed: int, short: float, long: float) -> timedelta:
    """The strategy's `timeout` in a cell of a sweep over ``seed``: ``short``
    seconds in cell 0, whose group never forms, so that rank 0 waits all of
    it whatever it is, and ``long`` in every other, whose group must form
    within it."""
    return timedelta(seconds=short if seed == 0 else long)


def module_cell_0s_child_cannot_import(seed: int) -> SimpleLightningModule:
    """The cell's module, built by name on every rank. In the child ranks of
    the cell whose ``seed`` is 0 it imports a module that is not there, as
    a child that cannot import the user's module does: that child fails
    before it joins the process group."""
    import os

    from mushin.lightning.launchers import CHILD_RANK_ENV

    if seed == 0 and CHILD_RANK_ENV in os.environ:
        import mushin_tests_no_such_user_module  # noqa: F401
    return SimpleLightningModule()
