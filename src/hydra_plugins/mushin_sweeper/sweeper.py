# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""SPIKE: the sweeper behind a `run()` with token axes (`mushin._token_axes`).

Hydra's basic sweeper, unchanged in how it enumerates and writes the jobs,
but the launcher it sets up composes each job through a config loader that
applies the job's tokens as values (`mushin._token_axes.TokenLoader`). Every
launcher composes a job through ``hydra_context.config_loader``, so this
covers the basic launcher, joblib and the submitit launchers, in the driver
(validation, mushin's settled cells) and in the job.

`run()` chooses it (``hydra/sweeper=mushin_basic``) only for a sweep with a
token axis, so every other sweep's files are as before.

Hydra imports every module under `hydra_plugins` whenever any Hydra
application starts, so this module imports nothing of mushin's and nothing
private of Hydra's at module level; mushin is imported when the sweeper is
made, which happens only in a mushin run.
"""

from dataclasses import dataclass
from typing import Any, Dict, Optional  # noqa: UP035 - Hydra's own conf form

from hydra.core.config_store import ConfigStore
from hydra.plugins.sweeper import Sweeper


@dataclass
class MushinBasicSweeperConf:
    """The basic sweeper's config, field for field, under mushin's target."""

    _target_: str = "hydra_plugins.mushin_sweeper.sweeper.MushinBasicSweeper"
    max_batch_size: Optional[int] = None  # noqa: UP045
    params: Optional[Dict[str, str]] = None  # noqa: UP006, UP045


ConfigStore.instance().store(
    group="hydra/sweeper",
    name="mushin_basic",
    node=MushinBasicSweeperConf,
    provider="mushin",
)


class MushinBasicSweeper(Sweeper):
    """Hydra's basic sweeper (held, not subclassed: its module is private),
    set up with a hydra context whose loader applies tokens."""

    def __init__(
        self,
        max_batch_size: int | None = None,
        params: Any = None,
    ) -> None:
        from mushin._hydra import basic_sweeper

        super().__init__()
        self._basic = basic_sweeper(max_batch_size=max_batch_size, params=params)

    def setup(self, *, hydra_context: Any, task_function: Any, config: Any) -> None:
        from mushin._token_axes import token_context

        self._basic.setup(
            hydra_context=token_context(hydra_context),
            task_function=task_function,
            config=config,
        )

    def sweep(self, arguments: Any) -> Any:
        return self._basic.sweep(arguments)
