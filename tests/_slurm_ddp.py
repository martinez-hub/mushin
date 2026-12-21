# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The DDP training of the tests marked `slurm_multinode`
(tests/test_slurm_multinode.py: T6 and T14 of the cluster-validation
runbook), apart from `_slurm_tasks` so the single-node tests' drivers do not
import Lightning.

Its driver (``python -m _slurm_ddp SPEC``, which `_slurm_tasks.Driver` runs
with ``module="_slurm_ddp"``) runs one sweep whose cells each train with
`HydraDDP` over gloo on CPUs, in a job of ``spec["slurm"]``'s nodes and
tasks (a launcher config of several tasks per job, given as is), and prints
what ``run()`` returned or raised as `_slurm_tasks.main` does. Each rank
prints what it saw (`RANK_PREFIX`) to its own task's log.
"""

import json
import socket
import sys
import time

import pytorch_lightning as pl
import torch
from hydra_zen import builds, make_config

import mushin
from _ddp_tasks import RankNamedMetricsCallback
from _slurm_tasks import RESULT_PREFIX
from mushin import HydraDDP
from mushin.testing.lightning import SimpleLightningModule
from mushin.workflows import MultiRunMetricsWorkflow

RANK_PREFIX = "SLURM-DDP-RANK "

TrainerConfig = builds(
    pl.Trainer,
    accelerator="cpu",
    devices="${devices}",
    num_nodes="${nodes}",
    strategy=builds(HydraDDP),
    max_epochs=1,
    limit_train_batches=2,
    limit_val_batches=1,
    limit_test_batches=1,
    num_sanity_val_steps=0,
    logger=False,
    enable_checkpointing=False,
    enable_progress_bar=False,
    enable_model_summary=False,
    callbacks=[builds(RankNamedMetricsCallback)],
    # Lightning adds its own callbacks to the list it is given, and Hydra 1.4
    # hands a target the config's own containers read-only: converted, the
    # list is the Trainer's own.
    hydra_convert="all",
)
# HydraDDP builds each rank's Trainer from the job's saved config, so
# `trainer` and `module` are config keys, not values given to run().
Config = make_config(
    trainer=TrainerConfig, module=builds(SimpleLightningModule), devices=1, nodes=2
)


class TrainsAcrossNodes(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        """Fit, then test in the process group the fit formed (T6), on
        every rank; each rank prints its rank, host and the worlds it saw."""
        torch.manual_seed(seed)
        trainer.fit(module)
        fit_world = trainer.world_size
        trainer.test(module)
        seen = {
            "rank": trainer.global_rank,
            "host": socket.gethostname(),
            "fit_world": fit_world,
            "test_world": trainer.world_size,
            "group": torch.distributed.is_initialized(),
        }
        print(RANK_PREFIX + json.dumps(seen), flush=True)
        return dict(
            world_size=float(fit_world),
            test=float(trainer.callback_metrics["test_number_metric"]),
        )


def main(spec: dict) -> None:
    started = time.monotonic()
    wf = TrainsAcrossNodes(Config)
    try:
        wf.run(
            seed=mushin.multirun(spec["seeds"]),
            working_dir=spec["working_dir"],
            launcher="submitit_slurm",
            launcher_config=spec["slurm"],
            **spec.get("run", {}),
        )
    except Exception as exc:  # noqa: BLE001 - reported to the test, which judges it
        outcome = {"raised": f"{type(exc).__name__}: {exc}"}
    else:
        if spec.get("run", {}).get("wait", True):
            ds = wf.to_xarray()
            outcome = {"values": {k: ds[k].values.tolist() for k in ds.data_vars}}
        else:  # submitted only: `collect` reads the results
            outcome = {"values": None}
    outcome["elapsed"] = round(time.monotonic() - started, 1)
    print(RESULT_PREFIX + json.dumps(outcome, default=str), flush=True)


if __name__ == "__main__":
    # Through the module's own name, so a job unpickles the workflow's task
    # from `_slurm_ddp`, not `__main__`.
    import _slurm_ddp

    _slurm_ddp.main(json.loads(sys.argv[1]))
