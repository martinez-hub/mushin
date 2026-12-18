# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The leak guard: a test that leaves process-global state changed fails.

A test that changes the working directory, an environment variable, Hydra's
global state, OmegaConf's resolvers, PyYAML's tables, a logger (its level,
handlers, filters, ``propagate`` or ``disabled``, or ``logging.disable``'s
level), torch's default process group, or mushin's record of the variables
a HydraDDP/HydraFSDP launch exported, and does not put it back, changes
what every later test in that process runs against. The suite then passes only in
the order it happens to run in, and a shuffled run (pytest-random-order, in
one CI leg and the nightly workflow) fails a test far from the cause. The
autouse fixture here compares that state after each test with what it was
before and fails the test that changed it, naming each change.

It is a pytest plugin (``pytest_plugins`` in ``conftest.py``), not a fixture
of ``conftest.py`` itself: a plugin's autouse fixtures are set up before
those of a conftest below the rootdir (``tests/conftest.py`` is one; pytest
before 8 would set up a rootdir conftest's first) and of any test module, so
this one is torn down after all of them, ``monkeypatch`` and the other
autouse fixtures included, and judges what the test leaves once its own
fixtures have put back what they changed.
Importable as ``_global_state`` because pytest puts ``tests/`` on
``sys.path`` (``pythonpath`` in ``pyproject.toml``).

Only changes some import or first use makes once in a process, and that no
test can avoid, are allowed; each is listed below with the evidence for it
and the modules that make it. An allowance can outlive its cause (a library
stops setting its variable), so the guard records the allowances that
excused a change, and ``--check-allowances`` (the nightly workflow's full
run passes it) fails the run on one whose module was imported but whose
change never happened: remove that entry. Only the guard's own judgement
of a test records an allowance: a test of the guard that judges snapshots it
made up must not make an allowance look live.
"""

from __future__ import annotations

import contextlib
import copy
import logging
import os
import sys
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import pytest


class Allowed(NamedTuple):
    """Why a change is allowed, and the modules whose import or use makes
    it: the staleness check judges an allowance only once one of them has
    been imported."""

    reason: str
    setters: tuple[str, ...]


#: Environment variables a test may leave changed, each with the reason.
ENVIRON_ALLOWED: dict[str, Allowed] = {
    "PYTEST_CURRENT_TEST": Allowed(
        "pytest sets it to the running test's id and phase and removes it "
        "after the test",
        ("pytest",),
    ),
    "NO_MKDOCS_2_WARNING": Allowed(
        "mkdocs-material sets it to 'true' when its theme is first imported, "
        "so that its notice prints once (material/templates/__init__.py), "
        "whatever it was: where it was set to '1', as that notice says to "
        "set it, it changes too. The docs tests load the theme through "
        "mkdocs's config",
        ("material.templates",),
    ),
}

#: Environment variables a test may leave set where they were unset (and
#: only that), each with the reason: a library sets each once per process,
#: when it is first imported or used, and only where it is unset, so the
#: test that happens to import or use it first cannot avoid it.
ENVIRON_SET_ALLOWED: dict[str, Allowed] = {
    "TORCHINDUCTOR_CACHE_DIR": Allowed(
        "importing torch._dynamo, which torch does lazily on first use, sets "
        "it to its cache directory (torch/_dynamo/package.py calls "
        "torch/_inductor/runtime/cache_dir_utils.py's cache_dir())",
        ("torch._dynamo",),
    ),
    "KMP_DUPLICATE_LIB_OK": Allowed(
        "scikit-learn and threadpoolctl set it with os.environ.setdefault "
        "when imported (sklearn/__init__.py, threadpoolctl.py)",
        ("sklearn", "threadpoolctl"),
    ),
    "KMP_INIT_AT_FORK": Allowed(
        "scikit-learn and joblib set it with os.environ.setdefault when "
        "imported (sklearn/__init__.py, joblib/__init__.py)",
        ("sklearn", "joblib"),
    ),
    "HDF5_PLUGIN_PATH": Allowed(
        "netCDF4 points it at the plugins its wheel ships, where it is unset, "
        "when imported (netCDF4/__init__.py)",
        ("netCDF4",),
    ),
    "PYTORCH_NVML_BASED_CUDA_CHECK": Allowed(
        "Lightning sets it when imported, which mushin does lazily "
        "(lightning_fabric/__init__.py)",
        ("lightning_fabric",),
    ),
    "PYDEVD_USE_FRAME_EVAL": Allowed(
        "debugpy sets it, where it is unset, when imported "
        "(debugpy/_vendored/force_pydevd.py), which ipykernel 6.4 (the dev "
        "group's floor) does when the notebook tests start a kernel",
        ("debugpy._vendored.force_pydevd",),
    ),
    "OMP_NUM_THREADS": Allowed(
        "Lightning's DDP launchers set it, where it is unset, at the first "
        "launch in a process, with torch's thread count "
        "(lightning_fabric/utilities/distributed.py, "
        "_set_num_threads_if_needed)",
        ("pytorch_lightning.strategies.launchers.subprocess_script",),
    ),
}


def _setup_globals_resolvers() -> tuple[str, ...]:
    """The resolvers the installed Hydra's `setup_globals` registers, read
    by running it against an empty table, which is then put back: Hydra 1.4
    added ``hydra_override_dirname`` and
    ``hydra_deprecated_override_dirname`` to 1.3's three, and an allowance
    the installed Hydra never fires is one ``--check-allowances`` fails
    the nightly run on. Hydra's own pytest plugin (an entry point, so
    loaded before any conftest) has imported hydra.core.utils already."""
    from hydra.core.utils import setup_globals
    from omegaconf.basecontainer import BaseContainer

    table = BaseContainer._resolvers
    BaseContainer._resolvers = {}
    try:
        setup_globals()
        return tuple(BaseContainer._resolvers)
    finally:
        BaseContainer._resolvers = table


def _instantiate_override_resolver() -> str | None:
    """The resolver Hydra 1.4's ``instantiate`` registers when it is given
    overrides, by the name Hydra keeps it under; None on Hydra 1.3, which
    has none."""
    from hydra._internal.instantiate import _instantiate2

    return getattr(_instantiate2, "_INSTANTIATE_OVERRIDE_RESOLVER", None)


#: OmegaConf resolvers a test may leave registered or replaced, each with
#: the reason: those the installed Hydra registers, and only those.
RESOLVERS_ALLOWED: dict[str, Allowed] = {
    name: Allowed(
        "Hydra's `setup_globals` (hydra/core/utils.py) registers it, with "
        "replace=True, at every launch and every job",
        ("hydra.core.utils",),
    )
    for name in _setup_globals_resolvers()
}
_OVERRIDE_RESOLVER = _instantiate_override_resolver()
if _OVERRIDE_RESOLVER is not None:
    RESOLVERS_ALLOWED[_OVERRIDE_RESOLVER] = Allowed(
        "Hydra 1.4's `instantiate` registers it, with replace=True, whenever "
        "it is given overrides (hydra/_internal/instantiate/_instantiate2.py, "
        "_copy_config_with_override_interpolations), as every launch does "
        "when it instantiates the sweeper and the launcher with their "
        "`_target_` (hydra/core/plugins.py, Plugins._instantiate)",
        ("hydra._internal.instantiate._instantiate2",),
    )

#: PyYAML table entries, as ``(table, repr(key))``, that a test may leave
#: added (and only that) on any class that sees the table, each with the
#: reason.
YAML_ADDED_ALLOWED: dict[tuple[str, str], Allowed] = {
    ("yaml_representers", "<class 'nbformat.notebooknode.NotebookNode'>"): Allowed(
        "jupytext adds it to SafeRepresenter when imported "
        "(jupytext/header.py, jupytext/myst.py), which mkdocs-jupyter does "
        "when mkdocs loads the docs' config (tests/test_llms_full.py)",
        ("jupytext",),
    ),
}

#: The ConfigStore groups under which a test may leave a config added, or
#: replaced by an equal one, each with the reason.
CONFIG_GROUPS_ALLOWED: dict[str, Allowed] = {
    "hydra/": Allowed(
        "Hydra imports its own configs and every Hydra plugin (mushin's "
        "mushin_submitit launchers, the test sweeper in tests/plugins "
        "among them) the first time a process needs them, and each module "
        "stores its configs under hydra/ when it is imported. Its plugin "
        "scan executes each plugin module again even when it is imported "
        "already (hydra/core/plugins.py, _scan_all_plugins), so a config "
        "that a plain import stored is stored again, equal, at the "
        "process's first launch",
        ("hydra.core.plugins",),
    ),
}


#: Loggers a library configures (a level, a handler, ``propagate`` off)
#: when it is first imported, each with the reason: the test that happens
#: to import it first cannot avoid it. Allowed only where the logger was
#: absent, or as `logging.getLogger` first makes it.
LOGGING_ALLOWED: dict[str, Allowed] = {
    "submitit": Allowed(
        "submitit configures it with `logging.config.dictConfig` when "
        "imported (submitit/core/logger.py): the level SUBMITIT_LOG_LEVEL "
        "names, else INFO, and a handler to stdout and one to stderr",
        ("submitit.core.logger",),
    ),
    "parso": Allowed(
        "IPython sets its level to WARNING when IPython.core.logger is "
        "imported (IPython/core/logger.py), which an IPython shell, and so "
        "the notebook tests, does",
        ("IPython.core.logger",),
    ),
    "traitlets": Allowed(
        "traitlets.log.get_logger gives it a NullHandler the first time it "
        "is called while no traitlets Application is running, and keeps it "
        "for the rest of the process (traitlets/log.py): a "
        "LoggingConfigurable's `log` with no parent calls it, as "
        "jupyter_client's KernelManager in the notebook tests does",
        ("traitlets.log",),
    ),
    "botocore": Allowed(
        "botocore gives it a NullHandler when imported "
        "(botocore/__init__.py), as the logging HOWTO tells a library to; "
        "inspect_ai.log imports botocore, which the Inspect AI adapter "
        "tests do",
        ("botocore",),
    ),
}


def _registries() -> dict[str, dict[Any, Allowed]]:
    """Each registry by the name its allowances are recorded under."""
    return {
        "os.environ": ENVIRON_ALLOWED,
        "os.environ (set where unset)": ENVIRON_SET_ALLOWED,
        "OmegaConf resolvers": RESOLVERS_ALLOWED,
        "PyYAML tables": YAML_ADDED_ALLOWED,
        "ConfigStore": CONFIG_GROUPS_ALLOWED,
        "logging": LOGGING_ALLOWED,
    }


#: The allowances that excused a change a test made in this process, as
#: ``(registry, key)``: recorded by the guard's fixture alone (``leaks(...,
#: record=True)``), never by a test that calls `leaks` on made-up snapshots.
FIRED: set[tuple[str, Any]] = set()


def _flatten(tree: dict, prefix: tuple[str, ...] = ()) -> Iterator[tuple]:
    for name, value in tree.items():
        if isinstance(value, dict):
            yield from _flatten(value, (*prefix, name))
        else:
            yield (*prefix, name), value


def _instance(cls: Any) -> Any:
    """Hydra's singleton of ``cls`` if one exists, without creating it: the
    guard must not be what first creates Hydra's state."""
    from hydra.core.singleton import Singleton

    return Singleton._instances.get(cls)


_YAML_TABLES = (
    "yaml_implicit_resolvers",
    "yaml_path_resolvers",
    "yaml_constructors",
    "yaml_multi_constructors",
    "yaml_representers",
    "yaml_multi_representers",
)


def _yaml_classes() -> dict[str, type]:
    """PyYAML's loaders, dumpers, and the constructor, representer and
    resolver classes they inherit their tables from: an entry is added to
    whichever of them a caller names (``yaml.add_constructor`` gives the
    loader a copy of its own table first), so all are compared."""
    import yaml

    modules = [yaml.loader, yaml.dumper, yaml.constructor, yaml.representer]
    modules += [yaml.resolver, getattr(yaml, "cyaml", None)]
    return {
        f"{cls.__module__}.{cls.__qualname__}": cls
        for module in filter(None, modules)
        for cls in vars(module).values()
        if isinstance(cls, type) and any(hasattr(cls, t) for t in _YAML_TABLES)
    }


def _yaml_tables() -> dict[tuple[str, str, Any], Any]:
    """Each entry of each class's tables as the class sees them, its own or
    inherited, keyed ``(class, table, key)``: by entry, so that one a
    library adds can be allowed alone, and as seen, so that a class taking
    its own copy of a table (as PyYAML's ``add_*`` do first) changes
    nothing. A resolver list is copied: PyYAML appends to it in place."""
    return {
        (name, table, key): tuple(value) if isinstance(value, list) else value
        for name, cls in _yaml_classes().items()
        for table in _YAML_TABLES
        for key, value in getattr(cls, table, {}).items()
    }


def _torch_distributed() -> Any:
    """``torch.distributed`` if something imported it: the guard does not
    import torch for a test that never did."""
    return sys.modules.get("torch.distributed")


def _process_group_initialized() -> bool:
    dist = _torch_distributed()
    return bool(dist is not None and dist.is_available() and dist.is_initialized())


#: The facet of `_exported_variables`.
EXPORTED = "mushin.lightning.launchers"


def _exported_variables() -> dict[str, tuple]:
    """mushin's record of the variables a HydraDDP/HydraFSDP launch exported
    (``exported``, `launchers._MUSHIN_SET_ENV`) and of what each held before
    (``earlier``, `launchers._EARLIER_ENV`), which a launch's teardown
    (`launchers._teardown`) puts back; empty, as an import leaves it, where
    the module was not imported. A launch acts on a record a test left: a
    NODE_RANK of 1 left in ``earlier``, put back between a Trainer's two
    stages in the next test, made the second stage start its ranks as node
    1 of a one-node run, which waited out the strategy's 30-minute timeout
    (the nightly's shuffled run of 2026-12-18)."""
    launchers = sys.modules.get("mushin.lightning.launchers")
    if launchers is None:
        return {"exported": (), "earlier": ()}
    return {
        "exported": tuple(sorted(launchers._MUSHIN_SET_ENV)),
        "earlier": tuple(sorted(launchers._EARLIER_ENV.items())),
    }


def _restore_exported_variables(key: str, was: tuple) -> None:
    launchers = sys.modules["mushin.lightning.launchers"]
    if key == "exported":
        launchers._MUSHIN_SET_ENV.clear()
        launchers._MUSHIN_SET_ENV.update(was)
    else:
        launchers._EARLIER_ENV.clear()
        launchers._EARLIER_ENV.update(was)


#: A logger as `logging.getLogger` first makes it: level, ``propagate``,
#: ``disabled``, handlers, filters. A logger a test made and left so is no
#: leak, as one a library makes on import is not either: getting it again
#: gives a logger that behaves the same.
NEW_LOGGER = (logging.NOTSET, True, False, (), ())

#: The key of `logging.disable`'s level in the ``logging`` facet. No logger
#: is so named: the root logger is under ``root``.
LOGGING_DISABLE = "logging.disable()"


def _pytests_phase_handler(handler: logging.Handler) -> bool:
    """One of the handlers pytest's logging plugin (caplog's, and the one
    its report shows) puts on the root logger, and on every logger that
    does not propagate, as each phase of a test starts (setup, call,
    teardown), and takes off as it ends. Which loggers carry them depends on
    when the phase started, not on what the test left: a logger a fixture
    or the test made non-propagating gets them at the next phase."""
    from _pytest.logging import LogCaptureHandler

    return isinstance(handler, LogCaptureHandler)


def _logger_state(logger: logging.Logger) -> tuple:
    return (
        logger.level,
        logger.propagate,
        logger.disabled,
        tuple(h for h in logger.handlers if not _pytests_phase_handler(h)),
        tuple(logger.filters),
    )


def _logging() -> dict[str, Any]:
    """Each logger's state (`NEW_LOGGER`'s fields), the root logger's under
    ``root`` (`logging.getLogger("root")` is the root logger), and
    `logging.disable`'s level. A placeholder, which `logging` keeps for the
    parent of a logger until that parent is asked for, is no logger yet."""
    manager = logging.Logger.manager
    state: dict[str, Any] = {
        "root": _logger_state(logging.root),
        LOGGING_DISABLE: manager.disable,
    }
    for name, logger in list(manager.loggerDict.items()):
        if isinstance(logger, logging.Logger):
            state[name] = _logger_state(logger)
    return state


def snapshot() -> dict[str, dict[Any, Any]]:
    """The process-global state the guard compares, facet by facet, each a
    mapping of key to value. Values are compared by identity except the
    working directory's and the environment's, which are strings."""
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig
    from omegaconf.basecontainer import BaseContainer

    hydra_config = _instance(HydraConfig)
    global_hydra = _instance(GlobalHydra)
    store = _instance(ConfigStore)
    return {
        "working directory": {"cwd": os.getcwd()},
        "os.environ": dict(os.environ),
        "HydraConfig": {"cfg": None if hydra_config is None else hydra_config.cfg},
        "GlobalHydra": {
            "initialized": global_hydra is not None and global_hydra.is_initialized()
        },
        "ConfigStore": {} if store is None else dict(_flatten(store.repo)),
        "OmegaConf resolvers": dict(BaseContainer._resolvers),
        "PyYAML tables": _yaml_tables(),
        "torch.distributed": {"initialized": _process_group_initialized()},
        "logging": _logging(),
        EXPORTED: _exported_variables(),
    }


#: A logger's state holds its handlers and filters, which compare as
#: themselves (`is`), in tuples that compare by value.
_BY_VALUE = {
    "working directory",
    "os.environ",
    "GlobalHydra",
    "PyYAML tables",
    "torch.distributed",
    "logging",
    EXPORTED,
}
_MISSING = object()


def _allowance(facet: str, key: Any, before: Any, after: Any) -> tuple | None:
    """The allowance, as ``(registry, key)``, that excuses the change of
    ``key`` in ``facet``, or None."""
    if facet == "os.environ":
        if before is _MISSING and key in ENVIRON_SET_ALLOWED:
            return ("os.environ (set where unset)", key)
        if key in ENVIRON_ALLOWED:
            return ("os.environ", key)
    if facet == "OmegaConf resolvers" and key in RESOLVERS_ALLOWED:
        return (facet, key)
    if facet == "PyYAML tables" and before is _MISSING:
        _, table, entry = key
        if (table, repr(entry)) in YAML_ADDED_ALLOWED:
            return (facet, (table, repr(entry)))
    if facet == "logging" and key in LOGGING_ALLOWED:
        if before is _MISSING or before == NEW_LOGGER:
            return (facet, key)
    if facet == "ConfigStore" and after is not _MISSING:
        if before is _MISSING or before == after:
            path = "/".join(key)
            for group in CONFIG_GROUPS_ALLOWED:
                if path.startswith(group):
                    return (facet, group)
    return None


def _allowed(
    facet: str, key: Any, before: Any, after: Any, *, record: bool = False
) -> str | None:
    """Why the change of ``key`` in ``facet`` is not a leak, or None; with
    ``record``, the allowance that says so is recorded as fired."""
    found = _allowance(facet, key, before, after)
    if found is None:
        return None
    if record:
        FIRED.add(found)
    registry, name = found
    return _registries()[registry][name].reason


def leaks(
    before: dict, after: dict, *, record: bool = False
) -> list[tuple[str, Any, Any, Any]]:
    """Each ``(facet, key, value before, value after)`` that changed and is
    not allowed; ``_MISSING`` stands for an absent key. ``record`` records
    each allowance that excused a change as fired (`FIRED`): only the
    guard's fixture passes it, as only its snapshots are of the live state.
    A test of the guard judges snapshots it made up, and an allowance they
    excuse would otherwise look live to ``--check-allowances`` while no
    library makes its change any more."""
    found = []
    for facet, old in before.items():
        new = after[facet]
        for key in old.keys() | new.keys():
            was, now = old.get(key, _MISSING), new.get(key, _MISSING)
            same = was == now if facet in _BY_VALUE else was is now
            if facet == "logging" and NEW_LOGGER in (was, now):
                # A logger made and left as made, or one as made that was
                # taken out of `logging`'s table: getting it gives the same.
                same = same or _MISSING in (was, now)
            if not same and _allowed(facet, key, was, now, record=record) is None:
                found.append((facet, key, was, now))
    return sorted(found, key=lambda leak: (leak[0], str(leak[1])))


def _describe(facet: str, key: Any, was: Any, now: Any) -> str:
    def show(value: Any) -> str:
        if value is _MISSING:
            return "absent"
        plain = value is None or isinstance(value, str | bool) or facet == EXPORTED
        text = repr(value) if plain else type(value).__name__
        # An environment variable can be long (PATH); a directory is shown
        # whole, as it is the clue to which test changed it.
        if facet == "os.environ" and len(text) > 120:
            return text[:117] + "..."
        return text

    if facet == "logging" and key != LOGGING_DISABLE:
        return f"  logging: {key}: {_show_logger(was)} -> {_show_logger(now)}"
    if facet == "logging":  # logging.disable's level: a number
        return f"  logging: {key}: {was!r} -> {now!r}"
    if facet == "PyYAML tables":
        name = f"{key[0]}.{key[1]}[{key[2]!r}]"
    else:
        name = "/".join(key) if isinstance(key, tuple) else key
    return f"  {facet}: {name}: {show(was)} -> {show(now)}"


def _show_logger(state: Any) -> str:
    if state is _MISSING:
        return "absent"
    level, propagate, disabled, handlers, filters = state
    return (
        f"level={logging.getLevelName(level)} propagate={propagate} "
        f"disabled={disabled} "
        f"handlers=[{', '.join(type(h).__name__ for h in handlers)}] "
        f"filters=[{', '.join(type(f).__name__ for f in filters)}]"
    )


def _restore_logger(name: str, state: Any) -> None:
    """``name``'s logger put back to ``state`` (as `logging` first makes it,
    where ``state`` is absent), keeping the handlers pytest has on it for
    this phase, which it takes off itself as the phase ends."""
    if name == LOGGING_DISABLE:
        logging.disable(state)
        return
    logger = logging.root if name == "root" else logging.getLogger(name)
    level, propagate, disabled, handlers, filters = (
        NEW_LOGGER if state is _MISSING else state
    )
    pytests = [h for h in logger.handlers if _pytests_phase_handler(h)]
    logger.setLevel(level)  # clears every logger's cached level too
    logger.propagate = propagate
    logger.disabled = disabled
    logger.handlers[:] = [*handlers, *pytests]
    logger.filters[:] = filters


@contextlib.contextmanager
def logging_kept() -> Iterator[None]:
    """Every logger put back on exit as it was on entry, and each handler
    taken off one closed where no logger holds it then.

    For a test that runs Hydra's own logging setup in this process (Hydra's
    or hydra-zen's ``launch`` called directly, a child rank's entry point,
    which runs in a process of its own outside the tests): Hydra configures
    the root logger and the loggers its configs name with
    `logging.config.dictConfig` and puts nothing back, as mushin's run()
    does. Requested through the ``logging_put_back`` fixture
    (``tests/conftest.py``)."""
    before = _logging()
    try:
        yield
    finally:
        after = _logging()
        changed = [
            name
            for name in before.keys() | after.keys()
            if before.get(name, _MISSING) != after.get(name, _MISSING)
        ]
        dropped = {
            handler
            for name in changed
            if name != LOGGING_DISABLE and name in after
            for handler in after[name][3]
        }
        for name in changed:
            _restore_logger(name, before.get(name, _MISSING))
        held = {
            handler
            for state in _logging().values()
            if isinstance(state, tuple)
            for handler in state[3]
        }
        for handler in dropped - held:
            handler.close()


def _restore_config(path: tuple[str, ...], node: Any) -> None:
    from hydra.core.config_store import ConfigStore

    store = _instance(ConfigStore)
    if store is None:
        return
    groups = [store.repo]
    for name in path[:-1]:
        groups.append(groups[-1].setdefault(name, {}))
    if node is _MISSING:
        groups[-1].pop(path[-1], None)
        # Drop the groups the leak created and left empty.
        for name, parent in zip(reversed(path[:-1]), reversed(groups[:-1])):
            if parent.get(name) == {}:
                del parent[name]
    else:
        groups[-1][path[-1]] = node


def _restore(found: list[tuple[str, Any, Any, Any]]) -> None:
    """Put back each leaked change, so that the tests after the one that
    leaked run against the state they would have had."""
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig
    from omegaconf.basecontainer import BaseContainer

    setters: dict[str, Callable[[Any, Any], None]] = {
        "working directory": lambda _, cwd: os.chdir(cwd),
        "os.environ": lambda name, value: (
            os.environ.pop(name, None)
            if value is _MISSING
            else os.environ.__setitem__(name, value)
        ),
        "HydraConfig": lambda _, cfg: setattr(HydraConfig.instance(), "cfg", cfg),
        "GlobalHydra": lambda _, was: None if was else GlobalHydra.instance().clear(),
        "ConfigStore": _restore_config,
        "logging": _restore_logger,
        EXPORTED: _restore_exported_variables,
        "OmegaConf resolvers": lambda name, resolver: (
            BaseContainer._resolvers.pop(name, None)
            if resolver is _MISSING
            else BaseContainer._resolvers.__setitem__(name, resolver)
        ),
    }

    def yaml_entry(key: tuple[str, str, Any], value: Any) -> None:
        name, table, entry = key
        cls = _yaml_classes()[name]
        if table not in vars(cls):  # an own copy first, as PyYAML's add_* do
            setattr(cls, table, copy.deepcopy(getattr(cls, table)))
        if value is _MISSING:
            vars(cls)[table].pop(entry, None)
        else:
            vars(cls)[table][entry] = (
                list(value)
                if isinstance(value, tuple) and (table == "yaml_implicit_resolvers")
                else value
            )

    setters["PyYAML tables"] = yaml_entry
    setters["torch.distributed"] = lambda _, was: (
        None if was else _torch_distributed().destroy_process_group()
    )
    for facet, key, was, _ in found:
        setters[facet](key, was)


@pytest.fixture(autouse=True)
def _no_global_state_leaks() -> Iterator[None]:
    before = snapshot()
    yield
    found = leaks(before, snapshot(), record=True)
    if found:
        _restore(found)
        pytest.fail(
            "the test left process-global state changed (tests/_global_state.py):\n"
            + "\n".join(_describe(*leak) for leak in found)
            + "\nPut it back in the test (monkeypatch, a fixture's teardown, a "
            "try/finally). The guard has restored it for the tests that follow.",
            pytrace=False,
        )


# --- the staleness check (--check-allowances) --------------------------------

#: What the allowances could add, as it stood when the session started.
_START: dict[str, set] = {}
#: The judgements of the xdist workers, gathered by the controller.
_WORKERS: list[dict[str, list[str]]] = []
#: The stale allowances this run found, for the terminal summary.
_STALE: list[str] = []


def _present() -> dict[str, set]:
    """What each kind of allowance could add, as it stands, read without
    importing anything that is not imported yet."""
    present: dict[str, set] = {"os.environ": set(os.environ)}
    base = sys.modules.get("omegaconf.basecontainer")
    present["OmegaConf resolvers"] = (
        set() if base is None else set(base.BaseContainer._resolvers)
    )
    present["PyYAML tables"] = (
        {(table, repr(entry)) for _, table, entry in _yaml_tables()}
        if "yaml" in sys.modules
        else set()
    )
    present["logging"] = {
        name
        for name, state in _logging().items()
        if name != LOGGING_DISABLE and state != NEW_LOGGER
    }
    store = None
    if "hydra.core.config_store" in sys.modules:
        store = _instance(sys.modules["hydra.core.config_store"].ConfigStore)
    present["ConfigStore"] = (
        set() if store is None else {"/".join(p) for p, _ in _flatten(store.repo)}
    )
    return present


def _judged() -> dict[str, list[str]]:
    """The allowances this process can judge (one of their modules was
    imported, and what they allow was not there before the session), and
    those of them that are live: they excused a change (`FIRED`), or what
    they allow appeared during the session, while collecting tests too,
    which no test's snapshot sees."""
    end = _present()
    applicable, live = [], []
    for registry, entries in _registries().items():
        facet = "os.environ" if registry.startswith("os.environ") else registry
        before, after = _START.get(facet, set()), end[facet]
        for key, allowed in entries.items():
            if not any(module in sys.modules for module in allowed.setters):
                continue
            if registry == "ConfigStore":
                appeared = any(path.startswith(key) for path in after - before)
            elif registry == "os.environ":  # changed by pytest at every test
                # One set before the session may already hold what its
                # library writes over it (mkdocs-material's 'true'), so it
                # need not change: judged only where it did.
                if key in before and (registry, key) not in FIRED:
                    continue
                appeared = False
            elif key in before:
                continue
            else:
                appeared = key in after
            name = f"{registry}: {key}"
            applicable.append(name)
            if (registry, key) in FIRED or appeared:
                live.append(name)
    return {"applicable": applicable, "live": live}


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--check-allowances",
        action="store_true",
        default=False,
        help="fail the run on a leak-guard allowance (tests/_global_state.py) "
        "whose module was imported but whose change never happened",
    )


def pytest_configure(config: pytest.Config) -> None:
    _START.update(_present())


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node: Any, error: Any) -> None:
    """pytest-xdist's controller: a worker's judgement."""
    judged = getattr(node, "workeroutput", {}).get("mushin_allowances")
    if judged is not None:
        _WORKERS.append(judged)


def pytest_sessionfinish(session: pytest.Session) -> None:
    config = session.config
    if not config.getoption("check_allowances"):
        return
    judged = _judged()
    if hasattr(config, "workerinput"):  # an xdist worker: the controller judges
        config.workeroutput["mushin_allowances"] = judged
        return
    if config.pluginmanager.getplugin("dsession") is not None:
        # The xdist controller runs no test: only its workers' records count.
        judged = {
            part: [name for worker in _WORKERS for name in worker[part]]
            for part in ("applicable", "live")
        }
    _STALE[:] = sorted(set(judged["applicable"]) - set(judged["live"]))
    if _STALE and session.exitstatus == pytest.ExitCode.OK:
        session.exitstatus = pytest.ExitCode.TESTS_FAILED


def pytest_terminal_summary(terminalreporter: Any) -> None:
    if _STALE:
        terminalreporter.section("stale leak-guard allowances", sep="=", red=True)
        terminalreporter.line(
            "Their module was imported, but nothing they allow happened: "
            "remove each from tests/_global_state.py."
        )
        for name in _STALE:
            terminalreporter.line(f"  {name}")
