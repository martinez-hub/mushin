# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The one place mushin depends on how a given Hydra, OmegaConf or hydra-zen
behaves inside, rather than on their public API.

mushin reaches past those libraries' public surface in a few places, and their
releases have broken it there: hydra-core 1.3.6 and 1.3.7 with hydra-zen
0.17.0 (pyproject.toml's floors), and hydra-core 1.4 with the omegaconf 2.4.1
it requires. Each such use is either here, as a helper whose behaviour
across versions is tested, or listed in ``tests/test_upstream_internals.py``
with the reason it stays where it is, so the next upstream release has one
list to check.

Imports nothing heavy at module level: `import mushin` loads it.
"""

from __future__ import annotations

import functools
import os
from typing import Any

#: Hydra's basic sweeper, as a config's ``hydra.sweeper._target_`` names it.
#: mushin models the way it writes each job's overrides, and counts its grid.
BASIC_SWEEPER = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"

#: SPIKE (swept values as data): mushin's sweeper for a sweep with token axes
#: (`mushin._token_axes`), Hydra's basic sweeper with each job's tokens
#: applied as values at composition. It writes its jobs as the basic sweeper
#: does, so every check of "the basic sweeper" takes it too.
MUSHIN_BASIC_SWEEPER = "hydra_plugins.mushin_sweeper.sweeper.MushinBasicSweeper"
BASIC_SWEEPERS = frozenset({BASIC_SWEEPER, MUSHIN_BASIC_SWEEPER})


def basic_sweeper(**params: Any) -> Any:
    """SPIKE: an instance of Hydra's basic sweeper, which mushin's sweeper
    plugin wraps. Its module is private (``hydra._internal``); the plugin
    module, which Hydra imports in every app, imports nothing of it."""
    from hydra._internal.core_plugins.basic_sweeper import BasicSweeper

    return BasicSweeper(**params)


def apply_value_overrides(entries: Any, cfg: Any) -> None:
    """SPIKE: apply ``entries`` (``(key, value, add)`` triples, ``value`` a
    Python value) to the composed config ``cfg`` exactly as Hydra applies a
    parsed override's value: through ``ConfigLoaderImpl._apply_overrides_to_config``,
    with an ``Override`` of type ADD (``+key=``) or CHANGE (``key=``) holding the
    value itself rather than the text it would parse from. So a typed field
    validates and converts it as it does a value from text, and a missing key
    is added under ``+`` as Hydra adds it. ``Override`` is public, but its
    value field (``_value``) and the applier are not: pinned in
    ``tests/test_token_axes.py`` for each Hydra mushin supports."""
    from hydra._internal.config_loader_impl import ConfigLoaderImpl
    from hydra.core.override_parser.types import Override, OverrideType, ValueType

    overrides = [
        Override(
            type=OverrideType.ADD if add else OverrideType.CHANGE,
            key_or_group=key,
            value_type=ValueType.ELEMENT,
            _value=value,
            # What Hydra's messages quote: the key and the value as data.
            input_line=f"{'+' if add else ''}{key}={value!r}",
        )
        for key, value, add in entries
    ]
    ConfigLoaderImpl._apply_overrides_to_config(overrides, cfg)


@functools.cache
def hydra_at_least_14() -> bool:
    """Whether the installed hydra-core is 1.4 or later (pre-releases
    included). A version check rather than feature detection: what changes at
    1.4 is a policy (``version_base`` is deprecated, a ConfigStore name stored
    twice warns), not one API to probe, and Hydra 1.5 keeps the policy while
    renaming the warning class."""
    import re

    import hydra

    major, minor = (int(n) for n in re.findall(r"\d+", hydra.__version__)[:2])
    return (major, minor) >= (1, 4)


def not_set() -> Any:
    """hydra-zen's private marker for "do not pass this to Hydra", which its
    ``launch`` accepts as ``version_base``."""
    from hydra_zen._launch import _NotSet

    return _NotSet


def zen_resolves(task: Any) -> bool:
    """Whether ``task`` is a hydra-zen ``zen`` wrapper that resolves the job's
    config in place before calling (``zen``'s default), so the job's config
    holds the values its task ran with. ``Zen._resolve`` is private; a wrapper
    without it (a raw task, ``task_fn_wrapper=None``) counts as one that may
    not, which is the cautious reading."""
    return getattr(task, "_resolve", False) is True


class _VersionBaseDefault(str):
    """``run()``'s default ``version_base``: ``"1.3"`` as a string, so
    ``help()`` and any comparison see what it means on Hydra 1.3, but told
    apart from a ``"1.3"`` a caller passes. On Hydra 1.4, which deprecates the
    parameter and warns whenever it is given, the default is not passed at all
    (`resolve_version_base`)."""

    __slots__ = ()


#: ``run()``'s default ``version_base``. Hydra 1.3 needs it: without one it
#: warns and falls back to 1.1's defaults (`hydra.job.chdir` among them).
VERSION_BASE_DEFAULT = _VersionBaseDefault("1.3")


def resolve_version_base(version_base: Any) -> Any:
    """The ``version_base`` to hand hydra-zen's ``launch`` for what a caller
    passed to ``run()``: as given on Hydra 1.3 (the default being "1.3"); on
    Hydra 1.4, `not_set()` for the default and for None, which there means
    the same as omitting it and warns as any value does. An explicit version
    is passed on: Hydra 1.4 warns that the parameter is deprecated, and raises
    for one it no longer supports (such as "1.1"), which is the caller's to
    see. On 1.4, leaving it out changes only ``hydra.runtime.version_base`` in
    each job's hydra.yaml ('1.4' for '1.3'): 1.4 has no older defaults left to
    choose."""
    if not hydra_at_least_14():
        return (
            str(version_base) if version_base is VERSION_BASE_DEFAULT else version_base
        )
    if version_base is VERSION_BASE_DEFAULT or version_base is None:
        return not_set()
    return version_base


def version_base_kwargs(version_base: Any) -> dict[str, Any]:
    """Keyword arguments for Hydra's own ``initialize`` or ``hydra.main``,
    which do not know hydra-zen's marker: ``version_base`` as
    `resolve_version_base` gives it, or nothing when it is not set."""
    resolved = resolve_version_base(version_base)
    return {} if resolved is not_set() else {"version_base": resolved}


def store_config(name: str, node: Any) -> None:
    """Store ``node`` in Hydra's ConfigStore under ``name``, replacing what is
    there. Hydra 1.3 replaced it silently; Hydra 1.4 warns
    (Hydra15MigrationWarning, a UserWarning shown by default) when a name is
    stored twice without ``replace=`` and says 1.5 will raise, and 1.3 has no
    ``replace=``. Dropping the entry first gives the same end state on every
    version, with no warning."""
    from hydra.core.config_store import ConfigStore

    forget_config(name)
    ConfigStore.instance().store(name=name, node=node)


def forget_config(name: str) -> None:
    """Drop ``name`` from Hydra's ConfigStore, if it is there, right before
    hydra-zen's ``launch`` stores the task config under it: ``launch`` stores
    without ``replace=``, so a second ``run()`` in one process would warn on
    Hydra 1.4 (and raise on 1.5). The store keys a top-level config as
    ``<name>.yaml``, as ``ConfigStore.store`` does; ``repo`` is its table in
    every Hydra mushin supports."""
    from hydra.core.config_store import ConfigStore

    key = name if name.endswith(".yaml") else f"{name}.yaml"
    ConfigStore.instance().repo.pop(key, None)


def omegaconf_yaml_loader_factory() -> Any:
    """OmegaConf 2.2-2.3's private ``get_yaml_loader``, which the fast
    hydra.yaml read (`mushin._hydra_yaml`) models, or None. OmegaConf 2.4.1
    moved it to ``omegaconf._yaml`` and rewrote it (it parses with libyaml,
    and limits alias expansion); the fast read does not model that one, so
    every file goes to ``OmegaConf.load``, which is then already faster."""
    try:
        from omegaconf import _utils

        return _utils.get_yaml_loader
    except (ImportError, AttributeError):
        return None


#: The node limit mushin passes when it reads back a YAML file of a sweep, on
#: OmegaConf 2.4.1 and later. OmegaConf's default (10,000 nodes) refuses a
#: config that merely holds a long list, so a sweep that ran could not be
#: reloaded. A number, not None: OmegaConf applies its alias-expansion ratio
#: check only under a limit, and a sweep dir may come from elsewhere (the MCP
#: server reads such dirs).
YAML_READ_NODE_LIMIT = 10_000_000

_NODE_LIMIT_ENV = "OMEGACONF_MAX_YAML_EXPANDED_NODES"


#: A YAML file nested deeper than this is refused with RecursionError before
#: OmegaConf reads it. OmegaConf builds a config by recursion and raises
#: RecursionError past about 110 levels, on every version mushin supports; but
#: OmegaConf 2.4.1 first composes the file in C, which on a file nested some
#: 30,000 levels deep crashes the process (SIGSEGV) instead. So the error is
#: the one OmegaConf gives, without the crash, for a file of any depth.
YAML_MAX_NESTING = 1_000


def load_yaml(path: Any) -> Any:
    """``OmegaConf.load(path)`` (as hydra-zen's ``load_from_yaml`` calls it),
    with `YAML_READ_NODE_LIMIT` on an OmegaConf that limits nodes, unless the
    user set ``OMEGACONF_MAX_YAML_EXPANDED_NODES``, which then decides; and a
    file nested deeper than `YAML_MAX_NESTING` refused first."""
    from pathlib import Path

    from omegaconf import OmegaConf

    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError, TypeError):
        text = None  # OmegaConf.load raises its own error, or reads it
    if text is not None:
        check_yaml_nesting(text, path)
    if os.environ.get(_NODE_LIMIT_ENV) is None and _load_takes_node_limit():
        return OmegaConf.load(path, max_yaml_expanded_nodes=YAML_READ_NODE_LIMIT)
    return OmegaConf.load(path)


def check_yaml_nesting(text: str, where: Any) -> None:
    """Raise RecursionError if ``text`` nests deeper than `YAML_MAX_NESTING`.
    Counts YAML's events, which libyaml's parser produces without recursing,
    so the check itself cannot overflow. Text that does not parse is left to
    the reader, which raises its own error."""
    import yaml

    loader = getattr(yaml, "CBaseLoader", None) or yaml.BaseLoader
    opening = (yaml.MappingStartEvent, yaml.SequenceStartEvent)
    closing = (yaml.MappingEndEvent, yaml.SequenceEndEvent)
    depth = 0
    try:
        for event in yaml.parse(text, Loader=loader):
            if isinstance(event, opening):
                depth += 1
                if depth > YAML_MAX_NESTING:
                    raise RecursionError(
                        f"{where}: YAML nested more than {YAML_MAX_NESTING} "
                        "levels deep, deeper than OmegaConf can build a config"
                    )
            elif isinstance(event, closing):
                depth -= 1
    except yaml.YAMLError:
        return


@functools.cache
def _load_takes_node_limit() -> bool:
    import inspect

    from omegaconf import OmegaConf

    try:
        return "max_yaml_expanded_nodes" in inspect.signature(OmegaConf.load).parameters
    except (TypeError, ValueError):
        return False
