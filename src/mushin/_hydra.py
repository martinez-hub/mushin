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


def job_return_value(job: Any) -> Any:
    """What a Hydra ``JobReturn`` holds, read without its ``return_value``
    property, which re-raises a failed job's exception: the task's return, or
    the exception a failed job stored. ``_return_value`` is private, and None
    on a JobReturn that holds neither."""
    return getattr(job, "_return_value", None)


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
    # By type, not identity: a copy or an unpickled default is still one.
    default = isinstance(version_base, _VersionBaseDefault)
    if not hydra_at_least_14():
        return str(version_base) if default else version_base
    if default or version_base is None:
        return not_set()
    return version_base


def version_base_kwargs(version_base: Any) -> dict[str, Any]:
    """Keyword arguments for Hydra's own ``initialize`` or ``hydra.main``,
    which do not know hydra-zen's marker: ``version_base`` as
    `resolve_version_base` gives it, or nothing when it is not set."""
    resolved = resolve_version_base(version_base)
    return {} if resolved is not_set() else {"version_base": resolved}


def execution_whitelist(targets: Any) -> Any:
    """A context in which Hydra may instantiate the config targets named in
    ``targets`` (a target, a list of them, ``"pkg.*"`` for a package):
    Hydra 1.4's ``hydra.utils.execution_whitelist``, which warns of a target
    instantiated outside one (Hydra 1.5 refuses it), and does so for
    ``hydra.callbacks``; nothing on Hydra 1.3, which has no such check. The
    launch carries the whitelist into each job."""
    import contextlib

    import hydra.utils

    allow = getattr(hydra.utils, "execution_whitelist", None)
    return contextlib.nullcontext() if allow is None else allow(targets)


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
    every file goes to ``OmegaConf.load``. That is about 8 ms a hydra.yaml
    there, against about 2 ms for the fast read on 2.3 (and 10 ms for
    ``OmegaConf.load`` on 2.3): modelling 2.4.1's loader would win it back."""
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

#: The variable through which a user sets OmegaConf's node limit (2.4.1 on).
NODE_LIMIT_ENV = "OMEGACONF_MAX_YAML_EXPANDED_NODES"


#: A YAML file nested deeper than this is refused with RecursionError before
#: OmegaConf reads it. OmegaConf builds a config by recursion and raises
#: RecursionError past about 80 levels of mappings (110 of lists), on every
#: version mushin supports; but OmegaConf 2.4.1 first composes the file in C,
#: which on a file nested some 30,000 levels deep crashes the process
#: (SIGSEGV) instead. So the error is the one OmegaConf gives, without the
#: crash, for a file of any depth. Below the 1,000 levels from which libyaml
#: 0.2.6 (PyYAML 6.0.4) refuses nesting itself (`check_yaml_nesting`).
YAML_MAX_NESTING = 500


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
    if os.environ.get(NODE_LIMIT_ENV) is None and _load_takes_node_limit():
        return OmegaConf.load(path, max_yaml_expanded_nodes=YAML_READ_NODE_LIMIT)
    return OmegaConf.load(path)


def check_yaml_nesting(text: str, where: Any) -> None:
    """Raise RecursionError if ``text``'s first document nests deeper than
    `YAML_MAX_NESTING`. Counts YAML's events, which libyaml's parser produces
    without recursing, so the check itself cannot overflow. It stops where
    the reader would: at text libyaml cannot parse, and at a second
    document; the reader raises its own error for either. Text that nests
    too deep before such an error is refused here first."""
    import yaml

    loader = getattr(yaml, "CBaseLoader", None) or yaml.BaseLoader
    opening = (yaml.MappingStartEvent, yaml.SequenceStartEvent)
    closing = (yaml.MappingEndEvent, yaml.SequenceEndEvent)
    depth = documents = 0
    try:
        for event in yaml.parse(text, Loader=loader):
            if isinstance(event, yaml.DocumentStartEvent):
                # The reader takes one document and refuses a second with its
                # own error, before composing anything past it.
                documents += 1
                if documents > 1:
                    return
            elif isinstance(event, opening):
                depth += 1
                if depth > YAML_MAX_NESTING:
                    raise RecursionError(
                        f"{where}: YAML nested more than {YAML_MAX_NESTING} "
                        "levels deep, deeper than OmegaConf can build a config"
                    )
            elif isinstance(event, closing):
                depth -= 1
    except yaml.YAMLError as e:
        # libyaml 0.2.6 (PyYAML 6.0.4) refuses nesting from 1,000 levels with
        # an error of its own, which its scanner can raise before yielding any
        # event counted above; it means the same as the limit here.
        if "maximum nesting depth" in str(e):
            raise RecursionError(
                f"{where}: YAML nested more than {YAML_MAX_NESTING} levels "
                "deep, deeper than OmegaConf can build a config"
            ) from e
        return


@functools.cache
def _load_takes_node_limit() -> bool:
    import inspect

    from omegaconf import OmegaConf

    try:
        return "max_yaml_expanded_nodes" in inspect.signature(OmegaConf.load).parameters
    except (TypeError, ValueError):
        return False
