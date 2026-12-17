# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What ``on_error="raise"`` runs before it raises, as the resilience guide
and ``run()``'s docstrings say: every job of the failing cell's batch, and,
when ``hydra.sweeper.max_batch_size`` splits the sweep, no later batch (a
resume runs those)."""

from __future__ import annotations

import pytest

from mushin import MultiRunMetricsWorkflow, multirun

# The cells the task ran and the ones it fails, set by `_workflow`. Module
# state, not values the task closes over: a task's fingerprint covers those,
# as they are when the run starts, so a resume after `fail` lost a cell would
# take the task for another and run every cell again.
_STATE: dict = {}


def _workflow(ran, fail):
    _STATE.update(ran=ran, fail=fail)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            _STATE["ran"].append(x)
            if x in _STATE["fail"]:
                _STATE["fail"].discard(x)
                raise RuntimeError(f"cell {x} failed")
            return dict(v=float(x))

    return W


def test_one_batch_runs_every_cell_then_raises(tmp_path):
    ran = []
    W = _workflow(ran, {1})
    with pytest.raises(RuntimeError, match="cell 1 failed"):
        W().run(x=multirun([0, 1, 2, 3]), working_dir=tmp_path)
    assert sorted(ran) == [0, 1, 2, 3]


def test_batches_after_the_failing_one_do_not_run(tmp_path):
    """Regression for the docs: they said every cell runs under "raise",
    but Hydra's sweeper raises at the end of the batch that held the
    failure, so with ``max_batch_size=2`` cells 2 and 3 never ran."""
    ran = []
    W = _workflow(ran, {1})
    batched = ["hydra.sweeper.max_batch_size=2"]
    with pytest.raises(RuntimeError, match="cell 1 failed"):
        W().run(x=multirun([0, 1, 2, 3]), working_dir=tmp_path, overrides=batched)
    assert sorted(ran) == [0, 1]

    # A resume reuses cell 0 and runs the rest, the unrun batch included.
    ran.clear()
    wf = W()
    wf.run(
        x=multirun([0, 1, 2, 3]), working_dir=tmp_path, overrides=batched, resume=True
    )
    assert sorted(ran) == [1, 2, 3]
    assert wf.to_xarray()["v"].values.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_nan_runs_every_batch(tmp_path):
    ran = []
    W = _workflow(ran, {1})
    with pytest.warns(UserWarning, match="failed"):
        W().run(
            x=multirun([0, 1, 2, 3]),
            working_dir=tmp_path,
            overrides=["hydra.sweeper.max_batch_size=2"],
            on_error="nan",
        )
    assert sorted(ran) == [0, 1, 2, 3]
