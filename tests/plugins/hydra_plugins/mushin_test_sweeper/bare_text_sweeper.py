# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A grid sweeper that writes each job's override as Hydra's Optuna sweeper
does, ``f"{key}={value}"`` of each value as Hydra's parser reads it
(``hydra_optuna_sweeper/_impl.py``: ``sweep_iterator`` with
``Transformer.encode``, then ``_configure_trials``), and is otherwise Hydra's
basic one: the same batches, ``multirun.yaml`` and job results, which run()
assembles. So a swept ``'true'`` reaches its job as ``true``, which the job
reads as True, and ``"it's"`` does not parse there, as under Optuna; a comma
sweep keeps no quotes either.

`tests/test_override_grid.py` runs ``hydra/sweeper=bare_text`` for what a
sweeper other than the basic one does to a swept string. Defined under the
``hydra_plugins`` namespace, as Hydra admits a sweeper only there.
"""

import inspect
import itertools

# The module, not the class: Hydra's plugin scan registers each Plugin class
# a plugin module holds, and BasicSweeper is registered where Hydra defines
# it.
from hydra._internal.core_plugins import basic_sweeper
from hydra.core.config_store import ConfigStore
from hydra.core.override_parser.types import Transformer


class BareTextSweeper(basic_sweeper.BasicSweeper):
    @staticmethod
    def split_arguments(overrides, max_batch_size):
        lists = []
        for override in overrides:
            key = override.get_key_element()
            if override.is_sweep_override():
                values = list(override.sweep_iterator(transformer=Transformer.encode))
            else:
                values = [override.get_value_element_as_str()]
            lists.append([f"{key}={value}" for value in values])
        return [[list(batch) for batch in itertools.product(*lists)]]


# A plain dict, not a dataclass of this module: a submitit job unpickles the
# driver's ConfigStore (Hydra's launcher hands each job the singletons'
# state), and a structured node would name its class, which a job cannot
# import, since only pytest puts `tests/plugins` on the path.
_CONF = {
    "_target_": "hydra_plugins.mushin_test_sweeper.bare_text_sweeper.BareTextSweeper",
    "max_batch_size": None,
    "params": None,
}

# As local_basic_sweeper.py stores its entry: Hydra 1.4 warns of a name
# stored twice unless told to replace it; Hydra 1.3 has no `replace=`.
_replace = (
    {"replace": True}
    if "replace" in inspect.signature(ConfigStore.store).parameters
    else {}
)
ConfigStore.instance().store(
    group="hydra/sweeper", name="bare_text", node=_CONF, **_replace
)
