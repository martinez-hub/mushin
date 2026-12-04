# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

from .._extras import require_lightning

# Every name here imports torch or PyTorch Lightning at module level: name the
# `lightning` extra rather than let the first import inside fail bare.
require_lightning(
    "mushin.lightning (HydraDDP, HydraFSDP, MetricsCallback, "
    "submitit_slurm_config, seed_everything_per_rank)"
)

# After the check above, so a missing extra fails there, with the hint.
from ._cluster import seed_everything_per_rank, submitit_slurm_config  # noqa: E402
from .callbacks import MetricsCallback  # noqa: E402
from .launchers import HydraDDP, HydraFSDP  # noqa: E402

__all__ = [
    "MetricsCallback",
    "HydraDDP",
    "HydraFSDP",
    "submitit_slurm_config",
    "seed_everything_per_rank",
]
