# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A minimal sweeper plugin for ``tests/test_workflows.py``.

Hydra's plugin registry admits a sweeper only if it is defined under the
``hydra_plugins`` namespace package. ``run()`` builds its sweeper through that
registry (Hydra's own multirun does, as hydra-zen's ``launch`` has since
mit-ll-responsible-ai/hydra-zen#885), so a sweeper defined inside a test module
is refused. ``pyproject.toml`` puts ``tests/plugins`` on ``pythonpath`` so
Hydra's scanner finds it before any launch.
"""

import inspect

from hydra.core.config_store import ConfigStore
from hydra.plugins.sweeper import Sweeper
from hydra_zen import builds


class LocalBasicSweeper(Sweeper):
    def setup(self, *, hydra_context, task_function, config):
        pass

    def sweep(self, arguments):
        return dict(hi=1)


# Hydra 1.4 can import this module in a process whose ConfigStore already
# holds the entry (a joblib worker restores the driver's, then scans the
# plugins), and warns of a name stored twice unless told to replace it;
# Hydra 1.3 has no `replace=`, and replaces silently.
_replace = (
    {"replace": True}
    if "replace" in inspect.signature(ConfigStore.store).parameters
    else {}
)
ConfigStore.instance().store(
    group="hydra/sweeper",
    name="local_test",
    node=builds(LocalBasicSweeper),
    **_replace,
)
