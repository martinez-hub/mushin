# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The suite's own hooks, in tests/conftest.py."""

import pytest


def test_the_session_end_stops_joblibs_workers():
    """`pytest_sessionfinish` stops the workers of joblib's process pool,
    which a joblib sweep starts and loky would stop only at interpreter
    exit: mutation testing ends each session with `os._exit`, which skips
    that, and the workers each session left behind piled up. It fails,
    too, when a joblib release no longer keeps the pool where the hook
    looks for it, which would leave the hook doing nothing."""
    joblib = pytest.importorskip("joblib")
    from joblib.externals.loky import reusable_executor

    import conftest  # tests/conftest.py: tests/ is on the suite's pythonpath

    squares = joblib.Parallel(n_jobs=2)(joblib.delayed(pow)(i, 2) for i in range(4))
    assert squares == [0, 1, 4, 9]
    executor = reusable_executor._executor
    assert executor is not None, "joblib keeps its pool elsewhere: see the hook"
    workers = list(executor._processes.values())
    assert workers and all(worker.is_alive() for worker in workers)

    conftest.pytest_sessionfinish(session=None, exitstatus=0)

    assert not any(worker.is_alive() for worker in workers)
    assert executor._flags.shutdown


def test_restore_config_group_removes_what_each_path_names_and_only_that():
    """A top-level name removes its group whole; a path removes the one
    entry it names inside a group, so a test that stored an option in a
    group Hydra holds (`hydra/sweeper`) takes away that option and none of
    Hydra's. The leak guard excuses a config left under `hydra/`, so it
    would not see an option this left there."""
    import conftest  # tests/conftest.py: tests/ is on the suite's pythonpath

    repo = {
        "model": {"small.yaml": 1},
        "hydra": {
            "sweeper": {"basic.yaml": 2, "mine.yaml": 3},
            "launcher": {"basic.yaml": 4},
            "extra": {"deep": {"a.yaml": 5}},
        },
        "mine.yaml": 6,
    }
    conftest.forget_config_entries(
        repo,
        ["model", "hydra/sweeper/mine", "hydra/extra/deep", "hydra/absent/x", "nope"],
    )
    assert repo == {
        "hydra": {
            "sweeper": {"basic.yaml": 2},
            "launcher": {"basic.yaml": 4},
            "extra": {},
        },
        "mine.yaml": 6,
    }
