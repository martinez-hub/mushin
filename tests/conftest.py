# Adapted from MASSACHUSETTS INSTITUTE OF TECHNOLOGY's responsible-ai-toolbox
# (tests/conftest.py). Copyright 2023 MIT. SPDX-License-Identifier: MIT
import importlib.util
import logging
import os
from pathlib import Path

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
# an hour to spare, for shrinking a failure. At 400, on 2 workers (`-n
# auto` counts physical cores: 2 of GitHub's 4-vCPU runners'), the nights
# of 9 to 18 December 2026 took 72 to 105 minutes on Python 3.15, 152 to
# 192 on Windows, and 103 to 208 on Python 3.11, which on the 18th ran out
# its 225 minutes 92% done (about 245 at that pace). Python 3.11 runs the
# sweeps these properties make (OmegaConf, YAML, config copies) 1.7 times
# slower than 3.15 on one machine, and 1.1 to 3.2 times slower on GitHub's
# runners on the same night. The legs now run 4 workers (`-n logical`, as
# a PR's fixed-order legs do) and 300 examples: that slowest night's time,
# scaled by 300/400 and by a cautious 1/1.2 for the two more workers (a
# PR's leg ran 2 to 3 times faster on 4 than serially), comes to about 160.
# Check the nightly run's durations before raising it.
settings.register_profile(
    "nightly",
    parent=settings.get_profile("default"),
    max_examples=300,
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
    stops them from an atexit hook, which waits on a worker a test left busy
    and which a process ended by `os._exit` never runs at all. mutmut's fork
    server, which mushin's weekly mutation run used, ended every session
    that way, and each session left its workers behind, idle until joblib's
    five-minute timeout, some of them 750 MB once their task had imported
    torch.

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
def alexnet_weights():
    """AlexNet's weights, which an LPIPS metric loads, in torch's download cache.

    pytest-xdist's workers share that cache, and torch does not keep two of them
    from downloading one file at once: each moves its copy into place. On Windows
    a file cannot be renamed onto one that exists, so ``shutil.move`` copies over
    it instead, and a worker that opens the file meanwhile finds it corrupted, or
    may not open it (``PermissionError``). So one worker at a time fetches it
    here, and the test then finds it there. Without torchvision there is nothing
    to fetch, and the test says what it does then."""
    if importlib.util.find_spec("torchvision") is None:
        return
    import torch
    from filelock import FileLock  # a dependency of torch
    from torchvision.models import AlexNet_Weights

    cache = Path(torch.hub.get_dir())
    cache.mkdir(parents=True, exist_ok=True)
    with FileLock(cache / "mushin-tests-alexnet.lock"):
        AlexNet_Weights.DEFAULT.get_state_dict(progress=False, check_hash=True)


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
