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

import contextlib
import functools
import os
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator, Sequence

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


class NotSet:
    """The ``version_base`` that means "leave it out": Hydra is then called
    without one, and picks its own default (Hydra 1.3 warns, and picks
    1.1's). Like hydra-zen's ``_NotSet``, which it stands in for now that
    mushin launches on its own (`launch`), the class itself is the marker; a
    caller who still passes hydra-zen's gets the same
    (`resolve_version_base`), and ``run()``'s annotation (``type[Any]``)
    takes either."""


def _is_hydra_zens_not_set(value: Any) -> bool:
    """Whether ``value`` is hydra-zen's private ``_NotSet``, which ``run()``
    handed on to hydra-zen's ``launch`` before mushin launched on its own.
    Looked up rather than imported: a caller who holds it has imported it,
    and this way the check does not import hydra-zen."""
    import sys

    module = sys.modules.get("hydra_zen._launch")
    # Not `value is getattr(...)` alone: a hydra-zen without the name would
    # make a caller's None its marker.
    marker = getattr(module, "_NotSet", None)
    return marker is not None and value is marker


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
    """The ``version_base`` to give Hydra for what a caller passed to
    ``run()``: as given on Hydra 1.3 (the default being "1.3"); on Hydra 1.4,
    `NotSet` for the default and for None, which there means the same as
    omitting it and warns as any value does. An explicit version is passed
    on: Hydra 1.4 warns that the parameter is deprecated, and raises for one
    it no longer supports (such as "1.1"), which is the caller's to see. On
    1.4, leaving it out changes only ``hydra.runtime.version_base`` in each
    job's hydra.yaml ('1.4' for '1.3'): 1.4 has no older defaults left to
    choose. hydra-zen's ``_NotSet`` is `NotSet`, on every version."""
    if version_base is NotSet or _is_hydra_zens_not_set(version_base):
        return NotSet
    # By type, not identity: a copy or an unpickled default is still one.
    default = isinstance(version_base, _VersionBaseDefault)
    if not hydra_at_least_14():
        return str(version_base) if default else version_base
    if default or version_base is None:
        return NotSet
    return version_base


def version_base_kwargs(version_base: Any) -> dict[str, Any]:
    """Keyword arguments for anything that reads a missing ``version_base`` as
    "Hydra's own default" (Hydra's ``initialize`` and ``hydra.main``, and
    hydra-zen's ``launch``, which tests call): ``version_base`` as
    `resolve_version_base` gives it, or nothing when that is `NotSet`."""
    resolved = resolve_version_base(version_base)
    return {} if resolved is NotSet else {"version_base": resolved}


@functools.cache
def _store_takes_replace() -> bool:
    import inspect

    from hydra.core.config_store import ConfigStore

    try:
        return "replace" in inspect.signature(ConfigStore.store).parameters
    except (TypeError, ValueError):
        return False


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
    there. Hydra 1.4 warns (Hydra15MigrationWarning, a UserWarning shown by
    default) when a name is stored twice without ``replace=`` and says 1.5
    will raise, so it is told to replace. Hydra 1.3 has no ``replace=``, and
    replaced silently; there the entry is dropped first, which gives the same
    end state."""
    from hydra.core.config_store import ConfigStore

    # By the parameter, not the version: what matters is whether this store
    # takes `replace=`, which Hydra 1.5 needs on a collision.
    if _store_takes_replace():
        ConfigStore.instance().store(name=name, node=node, replace=True)
    else:
        forget_config(name)
        ConfigStore.instance().store(name=name, node=node)


def forget_config(name: str) -> None:
    """Drop ``name`` from Hydra's ConfigStore, if it is there: what
    `store_config` does on a Hydra without ``replace=``, and what tests do
    after hydra-zen's ``launch``, which stores without ``replace=`` (so its
    next store under that name would warn on Hydra 1.4, and raise on 1.5).
    The store keys a top-level config as ``<name>.yaml``, as
    ``ConfigStore.store`` does; ``repo`` is its table in every Hydra mushin
    supports."""
    from hydra.core.config_store import ConfigStore

    key = name if name.endswith(".yaml") else f"{name}.yaml"
    ConfigStore.instance().repo.pop(key, None)


def _task_config(config: Any, to_dictconfig: bool) -> Any:
    """``config`` as `launch` stores it. With ``to_dictconfig``, a dataclass
    (type or instance) becomes a plain ``DictConfig`` of its values, without
    the types a structured config checks overrides against; anything else is
    stored as given, as hydra-zen's ``launch`` did."""
    import dataclasses

    if to_dictconfig and dataclasses.is_dataclass(config):
        from omegaconf import OmegaConf

        return OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(config)))
    return config


@contextlib.contextmanager
def initialized(
    config: Any,
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> Iterator[Any]:
    """Hydra set up to compose ``config`` as `launch` composes it: stored
    (`_task_config`, `store_config`) under ``config_name``, and Hydra
    initialized with no config dir, ``job_name`` and ``version_base`` (what a
    caller passed to ``run()``; `version_base_kwargs`). Yields
    ``GlobalHydra.instance()``; ``initialize`` clears Hydra's global state on
    the way out. The config stays stored, for the next store to replace."""
    from hydra import initialize
    from hydra.core.global_hydra import GlobalHydra

    store_config(config_name, _task_config(config, to_dictconfig))
    with initialize(
        config_path=None, job_name=job_name, **version_base_kwargs(version_base)
    ):
        yield GlobalHydra.instance()


def launch(
    config: Any,
    task_function: Callable[[Any], Any],
    *,
    overrides: Sequence[str],
    version_base: Any,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    with_log_configuration: bool,
) -> Any:
    """Run ``task_function`` over the sweep ``overrides`` describe, on
    ``config``, as ``python app.py --multirun <overrides>`` would: Hydra's own
    multirun (``Hydra.multirun``) composes the config (`initialized`), runs
    the callbacks, and builds the sweeper through its plugin registry.
    Returns what the sweeper returns: for Hydra's basic sweeper, a list of
    batches, each a list of ``JobReturn``.

    In place of hydra-zen's ``launch``, which repeats those steps itself,
    through Hydra internals of its own, and so lacks what Hydra has added to
    them since. On Hydra 1.4, ``Hydra.multirun`` installs the sweep's own
    config while the sweeper and launcher run, so a ``${hydra:...}`` in a
    raw ``hydra.sweep.dir`` override resolves (``run()`` refuses one in
    ``working_dir``, which it reads before the launch), and it calls the
    callbacks' ``on_multirun_end`` even when a job raises. ``Hydra.multirun``
    is internal, but takes the same arguments in every Hydra mushin supports
    (1.3.7 to 1.4)."""
    import dataclasses

    # A dataclass config can come back from a sweep emptied: cloudpickle
    # before 3.0 resets the fields of a class defined at run time
    # (`make_config`, `builds`) when it unpickles that class in the process
    # that defined it (cloudpipe/cloudpickle#386), as the driver does with
    # what the submitit launchers' jobs send back. Checked through
    # `submitit_local`: cloudpickle 2.2.1 empties it, 3.0.0 does not.
    # submitit accepts cloudpickle 1.2.1 and later, so a user can still have
    # it, and the next run() of that config then fails on parameters it says
    # no config provides, far from the cause. hydra-zen's `launch` warned of
    # it, and so does this: two counts of a dataclass's fields.
    fields_before = (
        len(dataclasses.fields(config)) if dataclasses.is_dataclass(config) else 0
    )
    with initialized(
        config,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
    ) as global_hydra:
        hydra = global_hydra.hydra
        assert hydra is not None  # set by `initialize`
        jobs = hydra.multirun(
            config_name=config_name,
            task_function=task_function,
            overrides=list(overrides),
            with_log_configuration=with_log_configuration,
        )
    if fields_before and not dataclasses.fields(config):
        import warnings

        warnings.warn(
            "The sweep emptied its dataclass config: cloudpickle older than "
            "3.0, which the submitit launchers use, clears the fields of a "
            "dataclass defined at run time (make_config's, builds') when it "
            "unpickles it in the process that defined it "
            "(https://github.com/cloudpipe/cloudpickle/issues/386). This "
            "process cannot run that config again. Upgrade cloudpickle, or "
            "pass run(to_dictconfig=True), which stores a DictConfig in its "
            "place.",
            stacklevel=2,
        )
    return jobs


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
