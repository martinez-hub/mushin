# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""
This script is called from `mushin.lightning.launchers.HydraDDP`, run by
name in each rank past the first, by the prelude that has set rank 0's
sys.path (`launchers._CHILD_PRELUDE`). It leaves sys.path alone: a spawn
worker of the rank (a DataLoader's) re-imports it by name, after
multiprocessing has given the worker the rank's live sys.path, which holds
what the rank added since it started.
"""

import json
import logging
import os

import hydra
from pytorch_lightning import LightningDataModule, LightningModule, Trainer

from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    patch_hydra_main_parser,
    patch_yaml_loader_for_paths,
    version_base_kwargs,
)
from mushin._zen import zen
from mushin.lightning._cluster import SEED_PER_RANK_ENV, seed_everything_per_rank
from mushin.lightning.launchers import (
    CKPT_PATH_ENV,
    WEIGHTS_ONLY_ENV,
    _append_atomically,
    _destroy_rank_group,
    _ReportStageFailure,
)

# A `hydra.main` app in a process of its own: Hydra builds its argument
# parser, which Python 3.14 refuses on hydra-core 1.3 unpatched, and reads
# the job's config.yaml, whose `pathlib` paths (written on Python 3.13)
# OmegaConf 2.3 cannot read back unpatched. Each patch applies only where
# needed; mushin had both through its import of hydra-zen.
patch_hydra_main_parser()
patch_yaml_loader_for_paths()

log = logging.getLogger(__name__)


def task(
    trainer: Trainer,
    module: LightningModule,
    datamodule: LightningDataModule | None = None,
    pl_testing: bool = False,
    pl_predicting: bool = False,
    pl_validating: bool = False,
    pl_local_rank: int = 0,
) -> None:
    # The checkpoint rank 0's stage restores, resolved there ("best", "last"),
    # and its `weights_only`, from the environment HydraDDP/HydraFSDP started
    # this rank with (`launchers._subprocess_call`): every rank restores the
    # same one.
    # First among its callbacks, so that rank 0 learns of a failed stage
    # here even when another callback's `on_exception` then waits in a
    # collective rank 0 is not in.
    trainer.callbacks.insert(0, _ReportStageFailure())
    stage = {"ckpt_path": os.environ.get(CKPT_PATH_ENV)}
    if WEIGHTS_ONLY_ENV in os.environ:
        stage["weights_only"] = os.environ[WEIGHTS_ONLY_ENV] == "true"
    if pl_testing:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Training.test")
        trainer.test(module, datamodule=datamodule, **stage)
    elif pl_predicting:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Trainer.predict")
        trainer.predict(module, datamodule=datamodule, **stage)
    elif pl_validating:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Trainer.validate")
        trainer.validate(module, datamodule=datamodule, **stage)
    else:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Training.fit")
        trainer.fit(module, datamodule=datamodule, **stage)
    # The stage has returned, its end hooks with it: destroy this rank's
    # process group now, while the interpreter runs, not at its exit, where
    # the group's threads can abort or hang the rank (`_destroy_rank_group`).
    # Not when the stage raised (above): a destroy then could wait on a
    # collective a dead peer never finishes.
    _destroy_rank_group()


# On Hydra 1.4, which deprecates version_base, it is not passed (as in run()).
@hydra.main(
    config_path=None, config_name="config", **version_base_kwargs(VERSION_BASE_DEFAULT)
)
def main(cfg):
    # Hydra has configured this rank's logging, the job's log among it; on
    # Windows, from here each record goes to the log's end in one step, so
    # it cannot overwrite another rank's. Before the config is instantiated,
    # which may log too.
    _append_atomically()
    # Rank 0's task, which this rank does not run, called
    # `seed_everything_per_rank` (`launchers._subprocess_call`): make the same
    # call, with this rank's own rank, before the config is instantiated
    # (what a task builds after it seeds draws from the seed).
    call = os.environ.get(SEED_PER_RANK_ENV)
    if call is not None:
        call = json.loads(call)
        seed_everything_per_rank(call["base"], workers=call["workers"])
    zen(task)(cfg)


if __name__ == "__main__":
    main()
