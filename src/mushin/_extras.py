# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The optional extras: the modules each brings, and whether they are here.

`eval` brings the evaluation layer's (scipy, torchmetrics). `lightning` brings
torch and PyTorch Lightning, which the Lightning launchers and callback, the
tuners and the torch-format files (checkpoints, ``*.pt`` metrics) need. Both
are also core dependencies for this release only; the next drops them from
the core, so every path that needs them checks here and names the extra.
"""

from __future__ import annotations

import importlib
import importlib.util

# The third-party modules the evaluation layer imports at module level.
# `require_eval` (the install-hint guard of `mushin.benchmark` and `mushin.llm`)
# imports them, and `eval_available` looks them up, so the two cannot drift
# apart.
EVAL_MODULES = ("scipy", "torchmetrics")


def eval_available() -> bool:
    """Whether the `eval` extra's modules are installed, without importing them.

    `import mushin` calls this to decide what `__all__` and `dir(mushin)` list,
    so it must stay cheap: importing torchmetrics would import torch.
    """
    try:
        return all(importlib.util.find_spec(name) is not None for name in EVAL_MODULES)
    except (ImportError, ValueError):  # a broken or half-imported module
        return False


def require_eval(message: str) -> None:
    """Import the `eval` extra's modules, or raise `ImportError(message)` (with
    the original error as its cause) if one is missing."""
    try:
        for name in EVAL_MODULES:
            importlib.import_module(name)
    except ImportError as exc:  # no eval extra: the core-only CI job checks this
        raise ImportError(message) from exc


# The third-party modules the `lightning` extra brings. `mushin.lightning`
# imports both at module level; a torch-format file needs torch alone.
LIGHTNING_MODULES = ("torch", "pytorch_lightning")

LIGHTNING_HINT = 'pip install "mushin-py[lightning]"'


def lightning_available() -> bool:
    """Whether the `lightning` extra's modules are installed, without
    importing them (`import mushin` calls this, as it does `eval_available`)."""
    try:
        return all(
            importlib.util.find_spec(name) is not None for name in LIGHTNING_MODULES
        )
    except (ImportError, ValueError):  # a broken or half-imported module
        return False


def require_lightning(what: str, modules: tuple[str, ...] = LIGHTNING_MODULES) -> None:
    """Import ``modules`` (the `lightning` extra's, by default), or raise an
    `ImportError` saying that ``what`` needs them and how to install them,
    with the original error as its cause."""
    try:
        for name in modules:
            importlib.import_module(name)
    except ImportError as exc:  # no lightning extra: the core-only CI job checks this
        needs = " and ".join(modules)
        raise ImportError(
            f"{what} needs {needs}, which the `lightning` extra installs: "
            f"{LIGHTNING_HINT}"
        ) from exc
