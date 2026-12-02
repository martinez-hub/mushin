# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The leak guard: a test that leaves process-global state changed fails.

A test that changes the working directory, an environment variable, Hydra's
global state, OmegaConf's resolvers, PyYAML's tables or torch's default
process group and does not put it back changes what every later test in
that process runs against. The suite then passes only in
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
test can avoid, are allowed; each is listed below with the evidence for it.
"""

from __future__ import annotations

import copy
import os
import sys
from collections.abc import Callable, Iterator
from typing import Any

import pytest

#: Environment variables a test may leave changed, each with the reason.
ENVIRON_ALLOWED: dict[str, str] = {
    "PYTEST_CURRENT_TEST": (
        "pytest sets it to the running test's id and phase and removes it "
        "after the test"
    ),
}

#: Environment variables a test may leave set where they were unset (and
#: only that), each with the reason: a library sets each once per process,
#: when it is first imported or used, and only where it is unset, so the
#: test that happens to import or use it first cannot avoid it.
ENVIRON_SET_ALLOWED: dict[str, str] = {
    "TORCHINDUCTOR_CACHE_DIR": (
        "importing torch._dynamo, which torch does lazily on first use, sets "
        "it to its cache directory (torch/_dynamo/package.py calls "
        "torch/_inductor/runtime/cache_dir_utils.py's cache_dir())"
    ),
    "KMP_DUPLICATE_LIB_OK": (
        "scikit-learn and threadpoolctl set it with os.environ.setdefault "
        "when imported (sklearn/__init__.py, threadpoolctl.py)"
    ),
    "KMP_INIT_AT_FORK": (
        "scikit-learn and joblib set it with os.environ.setdefault when "
        "imported (sklearn/__init__.py, joblib/__init__.py)"
    ),
    "HDF5_PLUGIN_PATH": (
        "netCDF4 points it at the plugins its wheel ships, where it is unset, "
        "when imported (netCDF4/__init__.py)"
    ),
    "PYTORCH_NVML_BASED_CUDA_CHECK": (
        "Lightning sets it when imported, which mushin does lazily "
        "(lightning_fabric/__init__.py)"
    ),
    "NO_MKDOCS_2_WARNING": (
        "mkdocs-material sets it when its theme is first imported, so that "
        "its notice prints once (material/templates/__init__.py); the docs "
        "tests load the theme through mkdocs's config"
    ),
    "PYDEVD_USE_FRAME_EVAL": (
        "debugpy sets it, where it is unset, when imported "
        "(debugpy/_vendored/force_pydevd.py), which ipykernel 6.4 (the dev "
        "group's floor) does when the notebook tests start a kernel"
    ),
    "OMP_NUM_THREADS": (
        "Lightning's DDP launchers set it, where it is unset, at the first "
        "launch in a process, with torch's thread count "
        "(lightning_fabric/utilities/distributed.py, "
        "_set_num_threads_if_needed)"
    ),
}

#: OmegaConf resolvers a test may leave registered or replaced, each with
#: the reason.
RESOLVERS_ALLOWED: dict[str, str] = {
    name: (
        "Hydra's `setup_globals` (hydra/core/utils.py) registers it, with "
        "replace=True, at every launch and every job"
    )
    for name in ("hydra", "now", "python_version")
}

#: PyYAML table entries, as ``(table, repr(key))``, that a test may leave
#: added (and only that) on any class that sees the table, each with the
#: reason.
YAML_ADDED_ALLOWED: dict[tuple[str, str], str] = {
    ("yaml_representers", "<class 'nbformat.notebooknode.NotebookNode'>"): (
        "jupytext adds it to SafeRepresenter when imported "
        "(jupytext/header.py, jupytext/myst.py), which mkdocs-jupyter does "
        "when mkdocs loads the docs' config (tests/test_llms_full.py)"
    ),
}

#: The ConfigStore groups under which a test may leave a config added, or
#: replaced by an equal one, each with the reason.
CONFIG_GROUPS_ALLOWED: dict[str, str] = {
    "hydra/": (
        "Hydra imports its own configs and every Hydra plugin (mushin's "
        "mushin_submitit launchers, the test sweeper in tests/plugins "
        "among them) the first time a process needs them, and each module "
        "stores its configs under hydra/ when it is imported. Its plugin "
        "scan executes each plugin module again even when it is imported "
        "already (hydra/core/plugins.py, _scan_all_plugins), so a config "
        "that a plain import stored is stored again, equal, at the "
        "process's first launch"
    ),
}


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
    resolver classes they inherit their tables from. A table is changed on
    the class it is added to (``yaml.add_constructor`` gives the loader a
    copy of its own), so each class's own tables are compared."""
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
    }


_BY_VALUE = {
    "working directory",
    "os.environ",
    "GlobalHydra",
    "PyYAML tables",
    "torch.distributed",
}
_MISSING = object()


def _allowed(facet: str, key: Any, before: Any, after: Any) -> str | None:
    """Why the change of ``key`` in ``facet`` is not a leak, or None."""
    if facet == "os.environ":
        if before is _MISSING and key in ENVIRON_SET_ALLOWED:
            return ENVIRON_SET_ALLOWED[key]
        return ENVIRON_ALLOWED.get(key)
    if facet == "OmegaConf resolvers":
        return RESOLVERS_ALLOWED.get(key)
    if facet == "PyYAML tables" and before is _MISSING:
        _, table, entry = key
        return YAML_ADDED_ALLOWED.get((table, repr(entry)))
    if facet == "ConfigStore" and after is not _MISSING:
        if before is _MISSING or before == after:
            path = "/".join(key)
            for group, reason in CONFIG_GROUPS_ALLOWED.items():
                if path.startswith(group):
                    return reason
    return None


def leaks(before: dict, after: dict) -> list[tuple[str, Any, Any, Any]]:
    """Each ``(facet, key, value before, value after)`` that changed and is
    not allowed; ``_MISSING`` stands for an absent key."""
    found = []
    for facet, old in before.items():
        new = after[facet]
        for key in old.keys() | new.keys():
            was, now = old.get(key, _MISSING), new.get(key, _MISSING)
            same = was == now if facet in _BY_VALUE else was is now
            if not same and _allowed(facet, key, was, now) is None:
                found.append((facet, key, was, now))
    return sorted(found, key=lambda leak: (leak[0], str(leak[1])))


def _describe(facet: str, key: Any, was: Any, now: Any) -> str:
    def show(value: Any) -> str:
        if value is _MISSING:
            return "absent"
        plain = value is None or isinstance(value, str | bool)
        text = repr(value) if plain else type(value).__name__
        # An environment variable can be long (PATH); a directory is shown
        # whole, as it is the clue to which test changed it.
        if facet == "os.environ" and len(text) > 120:
            return text[:117] + "..."
        return text

    if facet == "PyYAML tables":
        name = f"{key[0]}.{key[1]}[{key[2]!r}]"
    else:
        name = "/".join(key) if isinstance(key, tuple) else key
    return f"  {facet}: {name}: {show(was)} -> {show(now)}"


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
    found = leaks(before, snapshot())
    if found:
        _restore(found)
        pytest.fail(
            "the test left process-global state changed (tests/_global_state.py):\n"
            + "\n".join(_describe(*leak) for leak in found)
            + "\nPut it back in the test (monkeypatch, a fixture's teardown, a "
            "try/finally). The guard has restored it for the tests that follow.",
            pytrace=False,
        )
