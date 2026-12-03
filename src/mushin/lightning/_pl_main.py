# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""
This script is called from `mushin.lightning.launchers.HydraDDP`, run as a
file (`launchers._PL_MAIN`) in each rank past the first.
"""

# Rank 0's sys.path, whole and in its order, which HydraDDP and HydraFSDP hand
# on in `MUSHIN_PL_SYS_PATH` (`launchers.SYS_PATH_ENV`, `launchers._sys_path_env`),
# set before anything else is imported: every module this rank imports,
# mushin, Lightning and the user's own among them, then resolves as it did on
# rank 0. Hence the imports after it.
# ruff: noqa: E402
import json
import os
import sys

_RANK_0_SYS_PATH = os.environ.get("MUSHIN_PL_SYS_PATH")
if _RANK_0_SYS_PATH:
    _RANK_0_SYS_PATH = json.loads(_RANK_0_SYS_PATH)
    if isinstance(_RANK_0_SYS_PATH, str):  # too long for one variable: its file
        with open(_RANK_0_SYS_PATH, encoding="utf-8") as _file:
            _RANK_0_SYS_PATH = json.load(_file)
    sys.path[:] = _RANK_0_SYS_PATH

import logging

import hydra
from pytorch_lightning import LightningDataModule, LightningModule, Trainer

from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    patch_hydra_main_parser,
    patch_yaml_loader_for_paths,
    version_base_kwargs,
)
from mushin._zen import zen
from mushin.lightning.launchers import (
    CKPT_PATH_ENV,
    WEIGHTS_ONLY_ENV,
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


# On Hydra 1.4, which deprecates version_base, it is not passed (as in run()).
@hydra.main(
    config_path=None, config_name="config", **version_base_kwargs(VERSION_BASE_DEFAULT)
)
def main(cfg):
    zen(task)(cfg)


if __name__ == "__main__":
    main()
