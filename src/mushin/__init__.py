# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT
"""mushin: boilerplate-free, reproducible machine-learning experiment sweeps.

Sweep a Python function over a grid of parameters and seeds, and get the
results back as a labeled ``xarray.Dataset``, with per-run provenance and paired
statistics across seeds.

Main entry points:

- ``@mushin.sweep``: decorate a function, then ``.run(...)`` it over a grid
  built with ``mushin.multirun([...])``.
- ``mushin.MultiRunMetricsWorkflow``: the class API, for custom result
  collection or Lightning training.
- ``mushin.benchmark.compare_methods``: paired, corrected comparisons of methods
  across seeds (needs the ``eval`` extra).
- ``mushin.compare``: metric batteries for torch models (needs the ``eval``
  extra). ``mushin.Study``, which trains and then compares, is deprecated in
  0.22 and removed in 0.23.

AI coding agents: run ``python -m mushin guide`` for a usage guide matching this
version.
"""

# The version of this code, which `scripts/release.py` sets with
# pyproject.toml's (tests/test_release_metadata.py). Provenance records it,
# not the installed distribution's metadata, which describes the install and
# not the code imported: an editable install made before a version bump, or a
# checkout on PYTHONPATH over an older install, reads as the older version.
__version__ = "0.22.1"

import importlib
from typing import TYPE_CHECKING

from ._collect import collect
from ._extras import eval_available as _eval_available
from ._extras import lightning_available as _lightning_available
from ._jobs import cancel
from ._packing import pin_gpu_round_robin
from ._resume import ResumeContext
from ._show import best, diff, show
from ._slurm import slurm
from ._sweep_decorator import sweep
from ._tuning import tune_batch_size, tune_learning_rate
from ._utils import load_experiment, load_from_checkpoint, original_cwd
from .study import (
    Study,  # keep last of eager block: avoids circular import via .study -> _sweep
)
from .workflows import MultiRunMetricsWorkflow, hydra_list, multirun

# The Lightning integration (`HydraDDP`, `MetricsCallback`) is loaded on first
# attribute access (see __getattr__): `mushin.lightning.callbacks` imports
# pytorch_lightning, which alone accounts for ~1.1s (~65%) of a cold `import
# mushin` and is unused by the sweep -> xarray core. `_tuning`/`_study` import
# pytorch_lightning only inside functions, so they stay eager and cheap.
_LAZY_LIGHTNING = frozenset(
    {
        "HydraDDP",
        "HydraFSDP",
        "MetricsCallback",
        "submitit_slurm_config",
        "seed_everything_per_rank",
    }
)

# Benchmark exports are loaded on first attribute access (see __getattr__), so a
# bare `import mushin` does not pull torchmetrics-heavy battery code.
_LAZY_BENCHMARK = frozenset(
    {
        "BenchmarkResult",
        "Task",
        "compare",
        "register_task",
        "get_task",
        "list_tasks",
    }
)

# The battery factories, which also sat on this namespace until 0.22, live in
# `mushin.benchmark` alone from 0.23. Until then each name here still resolves
# to it, with a DeprecationWarning on every access: never cached in globals(),
# so a later access warns too, and kept out of __all__, so help(mushin), dir()
# and a star-import do not read it and warn.
_MOVED_TO_BENCHMARK = frozenset(
    {
        "audio_battery",
        "classification_battery",
        "detection_battery",
        "image_quality_battery",
        "regression_battery",
        "retrieval_battery",
        "segmentation_battery",
    }
)
# Of those, the batteries `mushin.benchmark` deprecates too (0.22, gone in 0.23).
_GOING_FROM_BENCHMARK = frozenset(
    {
        "audio_battery",
        "detection_battery",
        "image_quality_battery",
        "retrieval_battery",
    }
)

if TYPE_CHECKING:  # help static analysers/IDEs see the lazy names
    from . import llm
    from .benchmark import (
        BenchmarkResult,
        Task,
        compare,
        get_task,
        list_tasks,
        register_task,
    )
    from .lightning import (
        HydraDDP,
        HydraFSDP,
        MetricsCallback,
        seed_everything_per_rank,
        submitit_slurm_config,
    )


def __getattr__(name: str):
    if name in ("llm", "lightning", "benchmark", "mcp", "testing", "export"):
        # Lazy submodule access: `import mushin; mushin.benchmark.compare(...)`
        # works without an explicit `import mushin.benchmark`.
        module = importlib.import_module(f"mushin.{name}")
        globals()[name] = module
        return module
    if name in _LAZY_BENCHMARK:
        value = getattr(importlib.import_module("mushin.benchmark"), name)
        globals()[name] = value  # cache so later lookups skip __getattr__
        return value
    if name in _MOVED_TO_BENCHMARK:
        from ._zen import _warn_from_caller

        if name in _GOING_FROM_BENCHMARK:
            instead = (
                f", as will mushin.benchmark.{name}: build the torchmetrics "
                "metrics you want into a mushin.benchmark.Task instead."
            )
        else:
            instead = f": use mushin.benchmark.{name}."
        _warn_from_caller(
            f"mushin.{name} is deprecated and will be removed in mushin 0.23" + instead,
            DeprecationWarning,
        )
        return getattr(importlib.import_module("mushin.benchmark"), name)
    if name in _LAZY_LIGHTNING:
        value = getattr(importlib.import_module("mushin.lightning"), name)
        globals()[name] = value  # cache so later lookups skip __getattr__
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    # Only names that resolve: `__all__` (filtered below on a core install).
    return sorted(__all__)


__all__ = [
    "llm",
    "export",
    "ResumeContext",
    "load_experiment",
    "load_from_checkpoint",
    "best",
    "diff",
    "original_cwd",
    "show",
    "sweep",
    "tune_batch_size",
    "tune_learning_rate",
    "MetricsCallback",
    "MultiRunMetricsWorkflow",
    "HydraDDP",
    "pin_gpu_round_robin",
    "HydraFSDP",
    "slurm",
    "cancel",
    "collect",
    "submitit_slurm_config",
    "seed_everything_per_rank",
    "multirun",
    "hydra_list",
    "Study",
    "compare",
    "BenchmarkResult",
    "Task",
    "register_task",
    "get_task",
    "list_tasks",
]

# On a core install (no `eval` extra) the evaluation-layer names raise on
# access, which breaks help(mushin), pydoc, `from mushin import *` and
# inspect.getmembers. Advertise them only when they resolve; accessing one still
# raises the install hint.
_EVAL_NAMES = _LAZY_BENCHMARK | {"llm"}
if not _eval_available():
    __all__ = [name for name in __all__ if name not in _EVAL_NAMES]
# Likewise the Lightning names without the `lightning` extra (torch and
# PyTorch Lightning, core dependencies for this release only).
if not _lightning_available():
    __all__ = [name for name in __all__ if name not in _LAZY_LIGHTNING]
