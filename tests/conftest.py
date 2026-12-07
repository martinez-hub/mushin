# Adapted from MASSACHUSETTS INSTITUTE OF TECHNOLOGY's responsible-ai-toolbox
# (tests/conftest.py). Copyright 2023 MIT. SPDX-License-Identifier: MIT
import logging
import os

import matplotlib

matplotlib.use("Agg")  # headless backend for all tests; set before pyplot import

import pytest
from hypothesis import HealthCheck, Verbosity, settings

# The leak guard (tests/_global_state.py): an autouse fixture that fails a
# test which leaves the working directory, the environment, Hydra's global
# state, OmegaConf's resolvers, PyYAML's tables, a logger or torch's process
# group changed. A plugin rather than a fixture
# here, so that it is torn down after every other fixture of the test.
# pytester: tests/test_global_state_guard.py runs leaking tests in a pytest
# process of their own, to see the guard fail them.
pytest_plugins = ["_global_state", "pytester"]

# usage:
#   pytest tests --hypothesis-profile <profile-name>
settings.register_profile("ci", deadline=None)
# deadline=None: CI runners are noisy-neighbor machines; Hypothesis's default
# 200ms per-example deadline turns load spikes into flaky DeadlineExceeded
# failures for any @given test that forgets a per-test override.
settings.register_profile("fast", max_examples=10, deadline=None)
settings.register_profile("debug", max_examples=10, verbosity=Verbosity.verbose)
# The nightly property run (.github/workflows/nightly.yml): many more
# examples than a PR's `fast` run, a fresh random draw each night, and a
# failure saved to the example database, which the workflow keeps between
# nights so that the failing example is replayed first until it is fixed.
# Its parent is Hypothesis's "default" profile, not the current default:
# under CI (the CI variable set, as on GitHub's runners) Hypothesis loads
# its built-in "ci" profile, which derandomizes and turns the database off,
# and a profile registered without a parent inherits from whichever is
# loaded. derandomize is named anyway, as the point of the run. too_slow
# is suppressed as the "ci" profile suppresses it, and for the reason the
# deadline is off: it times the runner as much as the test.
# max_examples is sized so the slowest leg fits its step's 225 minutes with
# an hour to spare, for shrinking a failure. Measured on GitHub's 4-core
# runners on the first night, at 1000: Python 3.15 took 197 minutes and
# Windows 181, of which the suite at 10 examples is about 15 (a PR's leg
# then ran it serially in 58), and Python 3.11 ran 1.7 to 1.9 times slower
# than 3.15 throughout and hit the limit half done. At 400, the examples' share
# scales to at most 72 minutes, so about 87 on 3.15 and 165 on a 3.11
# runner as slow. Check the nightly run's durations before raising it.
settings.register_profile(
    "nightly",
    parent=settings.get_profile("default"),
    max_examples=400,
    deadline=None,
    derandomize=False,
    print_blob=True,
    suppress_health_check=[HealthCheck.too_slow],
)


_SUITE_EXTRAS = "the test suite needs the eval and lightning extras: uv sync --extra eval --extra lightning"


def pytest_sessionstart(session):
    """Stop, saying why, when the `eval` or `lightning` extra is missing: the
    suite imports mushin's evaluation layer throughout (the registry fixture
    below, for every test), and torch and Lightning in most modules, so
    without them every test would fail on its own. The suite is run with
    both (`uv sync --extra eval --extra lightning`); what a core install
    needs is checked by the core-only CI job's script. scipy probes `eval`
    (its other module, torchmetrics, comes with pytorch-lightning), and
    pytorch_lightning, which brings torch, probes `lightning`: a core
    dependency for this release only."""
    try:
        import pytorch_lightning  # noqa: F401
        import scipy  # noqa: F401
    except ImportError:
        pytest.exit(_SUITE_EXTRAS, returncode=4)


def pytest_sessionfinish(session, exitstatus):
    """Stop the workers of joblib's process pool (loky's reusable executor,
    which a `launcher="joblib"` sweep starts) when the session ends. loky
    stops them from an atexit hook, which a process ended by `os._exit`
    never runs, and mutmut's fork server ends every mutant's pytest session
    that way (.github/workflows/mutation.yml). Each session then left its
    workers behind, idle until joblib's five-minute timeout, some of them
    750 MB once their task had imported torch. The workflows leg's runner,
    whose tests run joblib sweeps, was shut down partway through its run;
    the leg run locally held 6.9 GB in such workers after 1,800 mutants.

    The workers are killed, not waited on: a session's end must not hang on
    one that a test left busy. loky keeps the executor in a module global,
    and its public `get_reusable_executor` makes one where there is none,
    so the global is read; tests/test_conftest.py fails if a joblib release
    moves it, which would leave this hook doing nothing."""
    import sys

    reusable = sys.modules.get("joblib.externals.loky.reusable_executor")
    executor = getattr(reusable, "_executor", None)
    if executor is not None:
        executor.shutdown(wait=True, kill_workers=True)


@pytest.fixture()
def cleandir(tmp_path):
    """Run function in a temporary directory."""
    old_dir = os.getcwd()  # get current working directory (cwd)
    os.chdir(tmp_path)  # change cwd to the temp-directory
    yield tmp_path  # yields control to the test to be run
    os.chdir(old_dir)
    logging.shutdown()


@pytest.fixture(autouse=True)
def _restore_task_registry():
    """Snapshot and restore the global task registry around every test so that
    tests which call register_task() don't leak entries into other tests."""
    from mushin.benchmark._tasks import _TASKS

    snapshot = dict(_TASKS)
    yield
    _TASKS.clear()
    _TASKS.update(snapshot)


@pytest.fixture(autouse=True)
def _forget_zen_launch_config():
    """Tests that call hydra-zen's `launch` directly store their config under
    its default name, `zen_launch`, without `replace=`, and leave it stored.
    Removed after each test, as the leak guard requires: left there, the
    next such test in the process would store it again without `replace=`,
    which Hydra 1.4 warns of (and raises under
    HYDRA_DEPRECATION_WARNINGS_AS_ERRORS)."""
    from mushin._hydra import forget_config

    yield
    forget_config("zen_launch")


@pytest.fixture
def logging_put_back():
    """Every logger as the test found it, after a test that runs Hydra's own
    logging setup in this process (Hydra's or hydra-zen's ``launch`` called
    directly, a child rank's entry point): Hydra configures logging there and
    puts nothing back, where mushin's run() does. The leak guard fails a
    test that leaves a logger changed (tests/_global_state.py's
    ``logging_kept``)."""
    import _global_state

    with _global_state.logging_kept():
        yield


@pytest.fixture
def restore_config_group(request):
    """Remove a user-stored top-level ConfigStore group after the test so it
    does not leak into the session. A blanket snapshot/restore is unsafe —
    Hydra lazily registers its built-in ``sweeper``/``launcher`` groups during
    a sweep, and restoring an earlier snapshot would drop them. Pass the group
    name(s) via ``@pytest.mark.config_group("model")``.

    A path names one entry inside a group, which goes alone: an option the
    test stored in a group Hydra holds (``"hydra/sweeper/my_sweeper"``, the
    option ``my_sweeper`` of ``hydra/sweeper``), which must not take Hydra's
    own options with it, or a group nested in another."""
    from hydra.core.config_store import ConfigStore

    groups = [g for m in request.node.iter_markers("config_group") for g in m.args]
    yield
    forget_config_entries(ConfigStore.instance().repo, groups)


def forget_config_entries(repo: dict, paths: list[str]) -> None:
    """Remove from the ConfigStore's ``repo`` each entry `restore_config_group`
    is given: a top-level group whole, and under a group the entry a path
    names, a nested group or an option (held by its file name). The leak
    guard excuses a config left under ``hydra/`` (Hydra's plugins store
    theirs there on first import), so this is tested on its own
    (tests/test_conftest.py)."""
    for path in paths:
        *parents, name = path.split("/")
        node = repo
        for part in parents:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict):
            continue
        node.pop(name, None)
        if parents:
            node.pop(f"{name}.yaml", None)
