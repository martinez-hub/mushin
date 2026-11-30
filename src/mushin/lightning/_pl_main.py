# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""
This script is called from `mushin.lightning.launchers.HydraDDP
"""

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
    if pl_testing:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Training.test")
        trainer.test(module, datamodule=datamodule)
    elif pl_predicting:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Trainer.predict")
        trainer.predict(module, datamodule=datamodule)
    elif pl_validating:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Trainer.validate")
        trainer.validate(module, datamodule=datamodule)
    else:
        log.info(f"Rank {pl_local_rank}: Launched subprocess using Training.fit")
        trainer.fit(module, datamodule=datamodule)


# On Hydra 1.4, which deprecates version_base, it is not passed (as in run()).
@hydra.main(
    config_path=None, config_name="config", **version_base_kwargs(VERSION_BASE_DEFAULT)
)
def main(cfg):
    zen(task)(cfg)


if __name__ == "__main__":  # pragma: no cover
    main()
