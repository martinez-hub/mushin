# Adapted from MASSACHUSETTS INSTITUTE OF TECHNOLOGY's responsible-ai-toolbox
# (tests/conftest.py). Copyright 2023 MIT. SPDX-License-Identifier: MIT
import logging
import os

import matplotlib

matplotlib.use("Agg")  # headless backend for all tests; set before pyplot import

import pytest
from hypothesis import Verbosity, settings

# usage:
#   pytest tests --hypothesis-profile <profile-name>
settings.register_profile("ci", deadline=None)
# deadline=None: CI runners are noisy-neighbor machines; Hypothesis's default
# 200ms per-example deadline turns load spikes into flaky DeadlineExceeded
# failures for any @given test that forgets a per-test override.
settings.register_profile("fast", max_examples=10, deadline=None)
settings.register_profile("debug", max_examples=10, verbosity=Verbosity.verbose)


def pytest_sessionstart(session):
    """Stop, saying why, when the `eval` extra is missing: the suite imports
    mushin's evaluation layer throughout (the registry fixture below, for
    every test), so without it every test would fail on its own. The suite
    is run with the extra (`uv sync --extra eval`); what a core install
    needs is checked by the core-only CI job's script. scipy is the probe:
    the extra's other module, torchmetrics, comes with pytorch-lightning, a
    core dependency."""
    try:
        import scipy  # noqa: F401
    except ImportError:
        pytest.exit(
            "the test suite needs the eval extra: uv sync --extra eval", returncode=4
        )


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
    its default name, `zen_launch`, without `replace=`, which Hydra 1.4 warns
    of on the next such test in the process (and raises under
    HYDRA_DEPRECATION_WARNINGS_AS_ERRORS). `run()` itself replaces its own
    entry (`mushin._hydra.store_config`)."""
    from mushin._hydra import forget_config

    forget_config("zen_launch")
    yield


@pytest.fixture
def restore_config_group(request):
    """Remove a user-stored top-level ConfigStore group after the test so it
    does not leak into the session. A blanket snapshot/restore is unsafe —
    Hydra lazily registers its built-in ``sweeper``/``launcher`` groups during
    a sweep, and restoring an earlier snapshot would drop them. Pass the group
    name(s) via ``@pytest.mark.config_group("model")``."""
    from hydra.core.config_store import ConfigStore

    groups = [g for m in request.node.iter_markers("config_group") for g in m.args]
    yield
    repo = ConfigStore.instance().repo
    for g in groups:
        repo.pop(g, None)


@pytest.fixture
def load_yaml_contract(monkeypatch):
    """`mushin._hydra.load_yaml` held to its contract: a file that cannot be
    read raises ``OSError``, and anything else that keeps it from being a
    config raises `YamlReadError` from the parser's own error, whatever type
    the parser raised. A reader of a sweep dir catches exactly those two, so
    a test of what it does with a damaged file holds whatever the installed
    PyYAML and OmegaConf raise. Patched where the readers look it up: the
    `_hydra` attribute (read at call time) and the modules that bind it at
    import."""
    import mushin._utils
    import mushin.mcp.server
    import mushin.workflows
    from mushin import _hydra
    from mushin._hydra import YamlReadError

    real = _hydra.load_yaml

    def load_yaml(path):
        try:
            return real(path)
        except (OSError, YamlReadError, MemoryError):
            raise
        except Exception as error:
            raise YamlReadError(
                f"{path}: not a config ({type(error).__name__}: {error})"
            ) from error

    monkeypatch.setattr(_hydra, "load_yaml", load_yaml)
    for module in (mushin._utils, mushin.mcp.server, mushin.workflows):
        monkeypatch.setattr(module, "load_from_yaml", load_yaml)
    return load_yaml
