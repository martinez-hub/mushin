# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A pre-launch cell-count gate: `confirm_above=` (per call) and the
`MUSHIN_MAX_CELLS` environment default refuse an over-large sweep before it
launches, so an accidentally huge grid fails fast instead of burning compute."""

from __future__ import annotations

import pytest

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _counting_workflow(counter):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr=0.1, seed=0):
            counter["n"] += 1
            return dict(v=float(lr))

    return W


def test_confirm_above_blocks_oversized_sweep(tmp_path):
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    with pytest.raises(ValueError, match="cell") as exc:
        wf.run(
            lr=multirun([0.1, 0.2, 0.3]),
            seed=multirun([0, 1]),  # 6 cells
            confirm_above=4,
            working_dir=str(tmp_path / "s"),
        )
    assert counter["n"] == 0  # nothing launched
    assert "6" in str(exc.value) and "4" in str(exc.value)


def test_confirm_above_allows_sweep_at_or_below_limit(tmp_path):
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    wf.run(
        lr=multirun([0.1, 0.2, 0.3]),
        seed=multirun([0, 1]),  # 6 cells
        confirm_above=6,
        working_dir=str(tmp_path / "s"),
    )
    assert counter["n"] == 6


def test_max_cells_env_blocks_oversized_sweep(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSHIN_MAX_CELLS", "4")
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    with pytest.raises(ValueError, match="MUSHIN_MAX_CELLS"):
        wf.run(
            lr=multirun([0.1, 0.2, 0.3]),
            seed=multirun([0, 1]),  # 6 cells
            working_dir=str(tmp_path / "s"),
        )
    assert counter["n"] == 0


def test_explicit_confirm_above_overrides_env(tmp_path, monkeypatch):
    # An explicit confirm_above wins over the environment default (both ways).
    monkeypatch.setenv("MUSHIN_MAX_CELLS", "2")
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    wf.run(
        lr=multirun([0.1, 0.2, 0.3]),
        seed=multirun([0, 1]),  # 6 cells
        confirm_above=100,  # explicit, roomy -> runs despite env=2
        working_dir=str(tmp_path / "s"),
    )
    assert counter["n"] == 6


@pytest.mark.parametrize(
    "value", ["not-a-number", "1e4", "10,000", "5k", "-1", "4.0", " 4x"]
)
def test_a_malformed_env_is_refused_not_ignored(tmp_path, monkeypatch, value):
    """MUSHIN_MAX_CELLS is the gate a shared profile sets against an
    accidental blow-up: a value that is not a whole number of cells raises,
    naming it, before anything launches. Read as no gate (as it was, up to
    this release), it let through the sweep it was set to stop."""
    monkeypatch.setenv("MUSHIN_MAX_CELLS", value)
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    with pytest.raises(ValueError, match=r"MUSHIN_MAX_CELLS=.* is not a number"):
        wf.run(lr=multirun([0.1, 0.2]), working_dir=str(tmp_path / "s"))
    assert counter["n"] == 0


@pytest.mark.parametrize("value", ["", "  "])
def test_an_empty_env_means_no_ceiling(tmp_path, monkeypatch, value):
    monkeypatch.setenv("MUSHIN_MAX_CELLS", value)
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    wf.run(lr=multirun([0.1, 0.2]), working_dir=str(tmp_path / "s"))
    assert counter["n"] == 2


def test_an_env_with_surrounding_space_is_read(tmp_path, monkeypatch):
    monkeypatch.setenv("MUSHIN_MAX_CELLS", " 1 ")
    wf = _counting_workflow({"n": 0})()
    with pytest.raises(ValueError, match="above the MUSHIN_MAX_CELLS limit of 1"):
        wf.run(lr=multirun([0.1, 0.2]), working_dir=str(tmp_path / "s"))


def test_dry_run_bypasses_the_gate(tmp_path):
    # dry_run is exactly how you'd preview an over-limit sweep, so the gate must
    # not block it.
    counter = {"n": 0}
    wf = _counting_workflow(counter)()
    summary = wf.run(
        lr=multirun([0.1, 0.2, 0.3]),
        seed=multirun([0, 1]),  # 6 cells
        confirm_above=1,
        dry_run=True,
        working_dir=str(tmp_path / "s"),
    )
    assert counter["n"] == 0
    assert summary["num_cells"] == 6


def test_gate_applies_to_decorator_sweep(tmp_path):
    counter = {"n": 0}

    @mushin.sweep
    def exp(lr=0.1, seed=0):
        counter["n"] += 1
        return dict(v=float(lr))

    with pytest.raises(ValueError, match="cell"):
        exp.run(
            lr=multirun([0.1, 0.2, 0.3]),
            seed=multirun([0, 1]),  # 6 cells
            confirm_above=4,
            working_dir=str(tmp_path / "s"),
        )
    assert counter["n"] == 0


def test_gate_fires_on_full_grid_even_with_sample(tmp_path):
    """`sample=` limits COMPUTE, not launch: Hydra still enumerates and
    launches every grid cell (a job dir, composed config, and — under
    submitit — a scheduler submission per cell). The gate exists to catch a
    typo'd grid before that launch cost, so it must fire on the FULL grid
    size, and its message must say why sample= doesn't exempt the sweep."""
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(m=float(a))

    wf = W()
    with pytest.raises(
        ValueError, match="sample.*not the grid: all 6 cells are still composed"
    ):
        wf.run(
            a=multirun([1, 2, 3, 4, 5, 6]),
            sample=2,
            confirm_above=3,
            working_dir=str(tmp_path / "s"),
        )
    assert not (tmp_path / "s" / "0").exists()  # nothing launched
