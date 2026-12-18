# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The leak guard (tests/_global_state.py) fails a test that leaves
process-global state changed, and only such a test.

A guard that never fires passes every suite, so each kind of leak is made
on purpose in a separate pytest process (pytester), and that run must fail
the leaking test, name the change, and put it back for the next test. So
must it pass a test whose fixtures restore what it changed, whichever
fixture it was: the guard judges after every other fixture is torn down.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pytest
from _pytest.logging import LogCaptureHandler

import _global_state
from _global_state import _MISSING, leaks

TESTS = Path(__file__).resolve().parent

_CONFTEST = f"""
import os
import sys

import pytest

sys.path.insert(0, {str(TESTS)!r})
pytest_plugins = ["_global_state"]


# Puts back, at its teardown, what a test sets. Its name sorts before the
# guard's, and the guard must still judge after it is torn down.
@pytest.fixture(autouse=True)
def _aaa_restores_what_the_test_sets():
    yield
    os.environ.pop("MUSHIN_GUARD_CONFTEST", None)
"""

_LEAKY = """
import os

import pytest


@pytest.fixture(autouse=True)
def module_fixture_that_restores():
    yield
    os.environ.pop("MUSHIN_GUARD_MODULE", None)


def test_environ_leak():
    os.environ["MUSHIN_GUARD_PROBE"] = "1"


def test_environ_leak_was_put_back():
    assert "MUSHIN_GUARD_PROBE" not in os.environ


def test_cwd_leak(tmp_path):
    os.chdir(tmp_path)


def test_config_store_leak():
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(group="mushin_guard", name="probe", node={"a": 1})


def test_config_store_leak_was_put_back():
    from hydra.core.config_store import ConfigStore

    assert "mushin_guard" not in ConfigStore.instance().repo


def test_resolver_leak():
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("mushin_guard_probe", lambda: 1)


def test_hydra_config_leak():
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import OmegaConf

    HydraConfig.instance().cfg = OmegaConf.create({"hydra": {"job": {}}})


def test_global_hydra_leak():
    from hydra import initialize

    from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs

    # Not version_base=None: Hydra 1.4 deprecates the parameter, an error
    # under HYDRA_DEPRECATION_WARNINGS_AS_ERRORS (the prerelease leg).
    initialize(  # never exited
        config_path=None, **version_base_kwargs(VERSION_BASE_DEFAULT)
    )


def test_global_hydra_leak_was_put_back():
    from hydra.core.global_hydra import GlobalHydra

    assert not GlobalHydra.instance().is_initialized()


def test_yaml_table_leak():
    import yaml

    yaml.SafeLoader.add_constructor("!mushin_guard", lambda loader, node: 1)


def test_yaml_table_leak_was_put_back():
    import yaml

    assert "!mushin_guard" not in yaml.SafeLoader.yaml_constructors


def test_process_group_leak():
    # A stand-in for torch.distributed with a group left initialized, as
    # Lightning leaves one: the real one needs a second rank.
    import sys
    import types

    group = {"initialized": True}
    dist = types.ModuleType("torch.distributed")
    dist.is_available = lambda: True
    dist.is_initialized = lambda: group["initialized"]
    dist.destroy_process_group = lambda: group.update(initialized=False)
    sys.modules["torch.distributed"] = dist


def test_process_group_leak_was_put_back():
    import sys

    assert not sys.modules["torch.distributed"].is_initialized()


def test_logging_leak():
    import logging

    logging.getLogger().addHandler(logging.NullHandler())
    logging.getLogger("mushin_guard.probe").propagate = False


def test_logging_leak_was_put_back():
    import logging

    # pytest's live-logging handler is a NullHandler too: the type itself.
    assert logging.NullHandler not in map(type, logging.getLogger().handlers)
    assert logging.getLogger("mushin_guard.probe").propagate


def test_logging_disable_leak():
    import logging

    logging.disable(logging.CRITICAL)


def test_logging_disable_leak_was_put_back():
    import logging

    assert logging.root.manager.disable == logging.NOTSET


def test_exported_variables_leak():
    # A record of a variable a HydraDDP/HydraFSDP launch exported, and of
    # what it held before, left for a later launch's teardown to put back;
    # in a stand-in for mushin.lightning.launchers, as the real one imports
    # torch.distributed, which a stand-in above has replaced.
    import sys
    import types

    launchers = types.ModuleType("mushin.lightning.launchers")
    launchers._MUSHIN_SET_ENV = set()
    launchers._EARLIER_ENV = {}
    sys.modules["mushin.lightning.launchers"] = launchers
    launchers._MUSHIN_SET_ENV.add("MUSHIN_GUARD_PROBE")
    launchers._EARLIER_ENV["NODE_RANK"] = "1"


def test_exported_variables_leak_was_put_back():
    import sys

    launchers = sys.modules["mushin.lightning.launchers"]
    assert launchers._MUSHIN_SET_ENV == set()
    assert launchers._EARLIER_ENV == {}


def test_a_logger_made_and_left_as_made_passes():
    import logging

    logging.getLogger("mushin_guard.new").info("made by this test")


def test_a_level_caplog_puts_back_passes(caplog):
    import logging

    caplog.set_level(logging.DEBUG, logger="mushin_guard.caplog")
    caplog.set_level(logging.DEBUG)


def test_monkeypatched_environ_passes(monkeypatch):
    monkeypatch.setenv("MUSHIN_GUARD_PROBE", "2")
    monkeypatch.chdir("/")


def test_state_a_conftest_fixture_restores_passes():
    os.environ["MUSHIN_GUARD_CONFTEST"] = "1"


def test_state_a_module_fixture_restores_passes():
    os.environ["MUSHIN_GUARD_MODULE"] = "1"


def test_restored_state_passes():
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver("mushin_guard_probe", lambda: 1)
    OmegaConf.clear_resolver("mushin_guard_probe")
"""


@pytest.fixture
def leaky_run(pytester):
    """The leaky tests, laid out as the suite is: the conftest in `tests/`,
    below the rootdir. pytest before 8 sets up a rootdir conftest's autouse
    fixtures before a plugin's, and the suite's conftest is not one."""
    tests = pytester.mkdir("tests")
    (tests / "conftest.py").write_text(_CONFTEST, encoding="utf-8")
    (tests / "test_leaky.py").write_text(_LEAKY, encoding="utf-8")
    return pytester.runpytest_subprocess("-p", "no:cacheprovider", "-rE", "tests")


def test_the_guard_fails_each_test_that_leaks_and_only_those(leaky_run):
    """Eleven leaks, one per kind of state (two of logging's), each an error
    at its teardown.
    The tests whose change a fixture puts back (``monkeypatch``, a
    conftest's autouse fixture, a module's) pass, so the guard judges after
    every fixture's teardown; and the checks after each leak pass, so the
    guard put each leak back."""
    leaky_run.assert_outcomes(passed=25, errors=11)
    errors = {
        line.split("::")[1].split(" ")[0]
        for line in leaky_run.outlines
        if line.startswith("ERROR tests/test_leaky.py::")
    }
    assert errors == {
        "test_environ_leak",
        "test_cwd_leak",
        "test_config_store_leak",
        "test_resolver_leak",
        "test_hydra_config_leak",
        "test_global_hydra_leak",
        "test_yaml_table_leak",
        "test_process_group_leak",
        "test_logging_leak",
        "test_logging_disable_leak",
        "test_exported_variables_leak",
    }
    leaky_run.stdout.fnmatch_lines_random(
        [
            "*os.environ: MUSHIN_GUARD_PROBE: absent -> '1'",
            "*working directory: cwd: '*' -> '*test_cwd_leak*'",
            "*ConfigStore: mushin_guard/probe.yaml: absent -> ConfigNode",
            "*OmegaConf resolvers: mushin_guard_probe: absent -> function",
            "*HydraConfig: cfg: None -> DictConfig",
            "*GlobalHydra: initialized: False -> True",
            "*torch.distributed: initialized: False -> True",
            "*logging: mushin_guard.probe: absent -> level=NOTSET propagate=False *",
            "*logging: logging.disable(): 0 -> 50",
            "*mushin.lightning.launchers: exported: () -> ('MUSHIN_GUARD_PROBE',)",
            "*mushin.lightning.launchers: earlier: () -> (('NODE_RANK', '1'),)",
        ]
    )
    # pytest's own handlers are on the root logger too, as the test found it;
    # the one the test added is a NullHandler (pytest's is a subclass). The
    # teardown error prints the line, and with CI set (as on GitHub's runners)
    # the short summary repeats the whole message: one line, maybe twice.
    (root,) = {line for line in leaky_run.outlines if "  logging: root: " in line}
    was, now = (
        side.split("handlers=[")[1].split("]")[0].split(", ")
        for side in root.split(" -> ")
    )
    assert "NullHandler" not in was, root
    assert now == [*was, "NullHandler"], root
    # Not a pattern: fnmatch reads its brackets as a character set.
    yaml_leak = (
        "  PyYAML tables: yaml.loader.SafeLoader.yaml_constructors"
        "['!mushin_guard']: absent -> function"
    )
    assert yaml_leak in leaky_run.outlines


def test_the_suite_runs_under_the_guard(request):
    """Registered for the whole suite (conftest.py's ``pytest_plugins``), and
    the first function-scoped fixture of every test, so the last torn down."""
    assert request.config.pluginmanager.has_plugin("_global_state")
    defs = request.node._fixtureinfo.name2fixturedefs
    function_scoped = [
        name
        for name in request.fixturenames
        if name in defs and defs[name][-1].scope == "function"
    ]
    assert function_scoped[0] == "_no_global_state_leaks", request.fixturenames


# --- what the guard allows -------------------------------------------------------


def _snapshot(**facets):
    empty = {
        "working directory": {"cwd": "/"},
        "os.environ": {},
        "HydraConfig": {"cfg": None},
        "GlobalHydra": {"initialized": False},
        "ConfigStore": {},
        "OmegaConf resolvers": {},
        "PyYAML tables": {},
        "torch.distributed": {"initialized": False},
        "logging": {},
        _global_state.EXPORTED: {"exported": (), "earlier": ()},
    }
    return {**empty, **facets}


def test_a_lazy_first_set_variable_is_allowed_only_when_first_set():
    name = "TORCHINDUCTOR_CACHE_DIR"
    assert name in _global_state.ENVIRON_SET_ALLOWED
    before = _snapshot()
    assert leaks(before, _snapshot(**{"os.environ": {name: "/a"}})) == []
    changed = leaks(
        _snapshot(**{"os.environ": {name: "/a"}}),
        _snapshot(**{"os.environ": {name: "/b"}}),
    )
    assert changed == [("os.environ", name, "/a", "/b")]
    removed = leaks(_snapshot(**{"os.environ": {name: "/a"}}), before)
    assert removed == [("os.environ", name, "/a", _MISSING)]


def test_mkdocs_materials_notice_variable_may_be_set_or_overwritten():
    """mkdocs-material writes 'true' over the value it finds. Regression: the
    guard allowed it only where the variable was unset, so a contributor who
    set it to '1', as material's notice says to, got an error from each
    docs test that first loaded the theme."""
    name = "NO_MKDOCS_2_WARNING"
    unset, set_by_hand = _snapshot(), _snapshot(**{"os.environ": {name: "1"}})
    by_material = _snapshot(**{"os.environ": {name: "true"}})
    assert leaks(unset, by_material) == []
    assert leaks(set_by_hand, by_material) == []


def test_hydras_own_resolvers_may_be_registered_and_replaced():
    def resolver():
        return 1

    for name in ("hydra", "now", "python_version"):
        new = _snapshot(**{"OmegaConf resolvers": {name: resolver}})
        assert leaks(_snapshot(), new) == []
        replaced = _snapshot(**{"OmegaConf resolvers": {name: lambda: 2}})
        assert leaks(new, replaced) == []
    other = _snapshot(**{"OmegaConf resolvers": {"other": resolver}})
    assert leaks(_snapshot(), other) == [
        ("OmegaConf resolvers", "other", _MISSING, resolver)
    ]


def test_the_resolver_allowances_are_those_a_sweep_makes_on_this_hydra(tmp_path):
    """The resolvers the guard allows are exactly those a sweep registers
    or replaces on the installed Hydra (Hydra 1.4 registers three that 1.3
    does not): one this Hydra never registers would be stale, and fail the
    nightly run's --check-allowances, and one missing would fail every test
    that sweeps."""
    from omegaconf.basecontainer import BaseContainer

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    class Sweep(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return dict(y=float(x))

    allowed = set(_global_state.RESOLVERS_ALLOWED)
    table = dict(BaseContainer._resolvers)
    try:
        # Unregistered first, so that the sweep registering one is seen
        # whether or not an earlier test in this process did.
        for name in allowed:
            BaseContainer._resolvers.pop(name, None)
        before = dict(BaseContainer._resolvers)
        Sweep().run(x=multirun([1, 2]), working_dir=str(tmp_path))
        after = dict(BaseContainer._resolvers)
    finally:
        BaseContainer._resolvers.clear()
        BaseContainer._resolvers.update(table)
    changed = {
        name
        for name in before.keys() | after.keys()
        if before.get(name) is not after.get(name)
    }
    assert changed == allowed


def test_configs_may_be_added_or_stored_again_under_hydra_only():
    from hydra.core.config_store import ConfigNode
    from omegaconf import OmegaConf

    def node(**values):
        return ConfigNode(
            name="probe.yaml",
            node=OmegaConf.create(values),
            group="hydra/launcher",
            package=None,
            provider=None,
        )

    plugin = ("hydra", "launcher", "probe.yaml")
    first, again, other = node(a=1), node(a=1), node(a=2)
    assert leaks(_snapshot(), _snapshot(ConfigStore={plugin: first})) == []
    stored_again = leaks(
        _snapshot(ConfigStore={plugin: first}),
        _snapshot(ConfigStore={plugin: again}),
    )
    assert stored_again == []
    # Replaced by another config, or removed, under hydra/ is a leak; so is
    # one added elsewhere.
    replaced = leaks(
        _snapshot(ConfigStore={plugin: first}),
        _snapshot(ConfigStore={plugin: other}),
    )
    assert replaced == [("ConfigStore", plugin, first, other)]
    assert leaks(_snapshot(ConfigStore={plugin: first}), _snapshot()) == [
        ("ConfigStore", plugin, first, _MISSING)
    ]
    elsewhere = ("mushin_workflow.yaml",)
    assert leaks(_snapshot(), _snapshot(ConfigStore={elsewhere: first})) == [
        ("ConfigStore", elsewhere, _MISSING, first)
    ]


def test_pytests_own_variable_is_allowed():
    before = _snapshot(**{"os.environ": {"PYTEST_CURRENT_TEST": "t (setup)"}})
    after = _snapshot(**{"os.environ": {"PYTEST_CURRENT_TEST": "t (teardown)"}})
    assert leaks(before, after) == []


def test_a_logger_made_and_left_as_made_is_no_leak_and_one_configured_is():
    new = _global_state.NEW_LOGGER
    configured = (logging.INFO, True, False, (), ())
    before = _snapshot()
    assert leaks(before, _snapshot(logging={"a": new})) == []
    # Taken out of logging's table as made: getting it again gives the same.
    assert leaks(_snapshot(logging={"a": new}), before) == []
    assert leaks(before, _snapshot(logging={"a": configured})) == [
        ("logging", "a", _MISSING, configured)
    ]
    assert leaks(_snapshot(logging={"a": new}), _snapshot(logging={"a": configured}))
    assert leaks(_snapshot(logging={"a": configured}), before)


def test_a_library_logger_is_allowed_only_where_it_was_absent_or_as_made(
    monkeypatch,
):
    monkeypatch.setitem(
        _global_state.LOGGING_ALLOWED,
        "mushin_guard.library",
        _global_state.Allowed("a probe", ("mushin_guard",)),
    )
    configured = (logging.INFO, False, False, (logging.NullHandler(),), ())
    other = (logging.DEBUG, False, False, (), ())
    name = "mushin_guard.library"
    for was in [_MISSING, _global_state.NEW_LOGGER]:
        before = _snapshot(logging={} if was is _MISSING else {name: was})
        assert leaks(before, _snapshot(logging={name: configured})) == []
    reconfigured = leaks(
        _snapshot(logging={name: configured}), _snapshot(logging={name: other})
    )
    assert reconfigured == [("logging", name, configured, other)]


def test_the_snapshot_reads_the_live_state():
    """Guards the checks above: they judge snapshots, so a snapshot that
    missed the live state would make the guard pass everything."""
    state = _global_state.snapshot()
    assert state["working directory"] == {"cwd": os.getcwd()}
    assert state["os.environ"] == dict(os.environ)
    root = logging.getLogger()
    # caplog's handlers are on it during the call, and the snapshot leaves
    # them out: pytest puts them on and takes them off with each phase.
    caplogs = [h for h in root.handlers if isinstance(h, LogCaptureHandler)]
    assert caplogs
    assert state["logging"]["root"] == (
        root.level,
        root.propagate,
        root.disabled,
        tuple(h for h in root.handlers if h not in caplogs),
        tuple(root.filters),
    )
    assert state["logging"][_global_state.LOGGING_DISABLE] == root.manager.disable
    assert set(state) == set(_snapshot())


def test_the_snapshot_reads_the_launchers_record(monkeypatch):
    """The record of the variables a launch exported, as the module holds
    it, in an order of its own (a set's is not)."""
    from mushin.lightning import launchers

    monkeypatch.setattr(launchers, "_MUSHIN_SET_ENV", {"NODE_RANK", "MASTER_PORT"})
    monkeypatch.setattr(launchers, "_EARLIER_ENV", {"NODE_RANK": "1"})
    assert _global_state.snapshot()[_global_state.EXPORTED] == {
        "exported": ("MASTER_PORT", "NODE_RANK"),
        "earlier": (("NODE_RANK", "1"),),
    }


def test_only_the_listed_yaml_entries_may_be_added():
    """By entry: jupytext's import-time representer may be left added, on
    any class that sees the table, not replaced or removed, and no other
    entry may be."""
    from nbformat.notebooknode import NotebookNode

    def tables(entries):
        return _snapshot(**{"PyYAML tables": entries})

    def represent(dumper, data):
        return None

    def other(dumper, data):
        return None

    listed = ("yaml.dumper.SafeDumper", "yaml_representers", NotebookNode)
    assert ("yaml_representers", repr(NotebookNode)) in (
        _global_state.YAML_ADDED_ALLOWED
    )
    assert leaks(tables({}), tables({listed: represent})) == []
    replaced = leaks(tables({listed: represent}), tables({listed: other}))
    assert replaced == [("PyYAML tables", listed, represent, other)]
    unlisted = (*listed[:2], dict)
    assert leaks(tables({}), tables({unlisted: represent})) == [
        ("PyYAML tables", unlisted, _MISSING, represent)
    ]


# --- an allowance that never fires (--check-allowances) -----------------------

_ALLOWANCES_CONFTEST = f"""
import sys

sys.path.insert(0, {str(TESTS)!r})
pytest_plugins = ["_global_state"]

import _global_state as guard

# Only these, so that the run judges nothing but them (pytest's own
# variable stays: it changes at every test).
for registry in (
    guard.ENVIRON_SET_ALLOWED,
    guard.RESOLVERS_ALLOWED,
    guard.YAML_ADDED_ALLOWED,
    guard.CONFIG_GROUPS_ALLOWED,
):
    registry.clear()
guard.ENVIRON_SET_ALLOWED.update(
    MUSHIN_GUARD_FIRES=guard.Allowed("a test sets it", ("json",)),
    MUSHIN_GUARD_AT_IMPORT=guard.Allowed("collection sets it", ("json",)),
    MUSHIN_GUARD_STALE=guard.Allowed("nothing sets it any more", ("json",)),
    MUSHIN_GUARD_UNJUDGED=guard.Allowed(
        "its module is never imported", ("mushin_guard_never_imported",)
    ),
)
"""

_ALLOWANCES_TESTS = """
import json  # noqa: F401 - the modules of the allowances
import os

# Set while collecting, before any test's snapshot: no test sees it change.
os.environ["MUSHIN_GUARD_AT_IMPORT"] = "1"


def test_sets_a_variable_once():
    os.environ.setdefault("MUSHIN_GUARD_FIRES", "1")


def test_another():
    pass
"""


@pytest.fixture
def allowances_run(pytester, monkeypatch):
    for name in ("FIRES", "AT_IMPORT", "STALE", "UNJUDGED"):
        monkeypatch.delenv(f"MUSHIN_GUARD_{name}", raising=False)
    tests = pytester.mkdir("tests")
    (tests / "conftest.py").write_text(_ALLOWANCES_CONFTEST, encoding="utf-8")
    (tests / "test_allowances.py").write_text(_ALLOWANCES_TESTS, encoding="utf-8")

    def run(*args):
        return pytester.runpytest_subprocess("-p", "no:cacheprovider", *args, "tests")

    return run


@pytest.mark.parametrize("workers", [[], ["-n", "2"]], ids=["serial", "xdist"])
def test_the_check_fails_the_run_on_an_allowance_that_never_fired(
    allowances_run, workers
):
    """An allowance whose module was imported but whose change never
    happened, in a test or while collecting, fails the run and is named;
    one that fired, one whose change happened at collection, and one whose
    module was never imported pass. Under xdist the workers' records are
    joined."""
    result = allowances_run("--check-allowances", *workers)
    result.assert_outcomes(passed=2)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    stale = [
        line.strip() for line in result.outlines if line.startswith("  os.environ")
    ]
    assert stale == ["os.environ (set where unset): MUSHIN_GUARD_STALE"], (
        result.outlines
    )


def test_without_the_option_no_allowance_is_judged(allowances_run):
    result = allowances_run()
    result.assert_outcomes(passed=2)
    assert result.ret == pytest.ExitCode.OK


_OVERWRITES_TESTS = """
import os


def test_writes_what_the_variable_holds():
    os.environ["MUSHIN_GUARD_HELD"] = "true"


def test_writes_over_the_variable():
    os.environ["MUSHIN_GUARD_OVERWRITTEN"] = "true"
"""


def test_a_variable_that_already_held_what_is_written_over_it_is_not_stale(
    allowances_run, pytester, monkeypatch
):
    """mkdocs-material writes 'true' over `NO_MKDOCS_2_WARNING`, whatever it
    holds. Set to 'true' before the session, it never changes, so its
    allowance never fires: that is not stale. Set to '1', it changes, and
    the allowance fires as before.

    Regression: an allowance of `ENVIRON_ALLOWED` was judged in every run
    that imported its module, so such a run reported it stale."""
    monkeypatch.setenv("MUSHIN_GUARD_HELD", "true")
    monkeypatch.setenv("MUSHIN_GUARD_OVERWRITTEN", "1")
    tests = pytester.path / "tests"
    conftest = tests / "conftest.py"
    conftest.write_text(
        conftest.read_text(encoding="utf-8")
        + "guard.ENVIRON_ALLOWED.update(\n"
        + "    MUSHIN_GUARD_HELD=guard.Allowed('written over', ('json',)),\n"
        + "    MUSHIN_GUARD_OVERWRITTEN=guard.Allowed('written over', ('json',)),\n"
        + ")\n",
        encoding="utf-8",
    )
    (tests / "test_overwrites.py").write_text(_OVERWRITES_TESTS, encoding="utf-8")
    result = allowances_run("--check-allowances")
    result.assert_outcomes(passed=4)
    stale = [
        line.strip() for line in result.outlines if line.startswith("  os.environ")
    ]
    assert stale == ["os.environ (set where unset): MUSHIN_GUARD_STALE"], (
        result.outlines
    )


# A test of the guard, as those above are: it judges snapshots it made up,
# in which the stale allowance excuses a change, in the run's own process.
_JUDGES_SNAPSHOTS = """
from _global_state import leaks


def test_judges_made_up_snapshots():
    before = {"os.environ": {}}
    after = {"os.environ": {"MUSHIN_GUARD_STALE": "1"}}
    assert leaks(before, after) == []
"""


def test_a_test_that_judges_made_up_snapshots_fires_no_allowance(
    allowances_run, pytester
):
    """A test that calls `leaks` in the checked run's process, on snapshots
    whose change an allowance excuses (as this module's tests of what the
    guard allows do), does not make that allowance live: no library made
    the change, so the check still names it stale.

    Regression: unreleased (K4): every call of `leaks` recorded the
    allowances that excused a change, so in the nightly run, which runs
    this module, the tests above kept five allowances (TORCHINDUCTOR_CACHE_DIR,
    Hydra's three resolvers and the hydra/ ConfigStore group) from ever being
    reported stale."""
    tests = pytester.path / "tests"
    (tests / "test_judges.py").write_text(_JUDGES_SNAPSHOTS, encoding="utf-8")
    result = allowances_run("--check-allowances")
    result.assert_outcomes(passed=3)
    assert result.ret == pytest.ExitCode.TESTS_FAILED
    stale = [
        line.strip() for line in result.outlines if line.startswith("  os.environ")
    ]
    assert stale == ["os.environ (set where unset): MUSHIN_GUARD_STALE"], (
        result.outlines
    )
