# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`to_xarray(coord_from_metrics=...)`: the coordinate a metric's leading
dimension gets from a metric every cell logs. It comes from the first
completed cell, and is checked against every other completed cell, in the
run and in a reload."""

from __future__ import annotations

import tempfile
import warnings
from pathlib import Path

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings

from mushin import hydra_list, multirun
from mushin.workflows import MultiRunMetricsWorkflow


class _Logging(MultiRunMetricsWorkflow):
    """Each cell logs `step`, the coordinate (`base` + 1 where its cell is
    `shifted`), and `loss`, one value per step (its cell's number), or
    fails where its cell is `failing`."""

    @staticmethod
    def task(cell, base, shifted, failing):
        if cell in failing:
            raise RuntimeError(f"cell {cell} fails")
        steps = np.asarray(base) + (1 if cell in shifted else 0)
        return dict(step=steps, loss=np.zeros(len(base)) + cell)


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    n=st.integers(2, 4),
    # Two steps or more: a length-1 metric reads back as a scalar, which has
    # no leading dimension to label.
    base=st.lists(st.integers(0, 9), min_size=2, max_size=3),
    data=st.data(),
)
@example(n=3, base=[0, 1], data=None).via(
    "E-core-08: cell 1 logged other steps, and its data was labeled with cell 0's"
)
def test_the_coordinate_is_every_completed_cells_or_refused(tmp_path, n, base, data):
    """For any sweep whose cells log a coordinate metric, some of them
    failing and some logging other values of the same length: when every
    completed cell logged the same values, those are the coordinate (a
    failed cell, the first included, plays no part) and each cell's data
    sits at its own slot; otherwise `to_xarray` raises a ValueError naming
    `coord_from_metrics` and the first completed cell (in grid order) whose
    values differ from the first completed cell's. The same in the run and
    in a reload.

    Regression: unreleased (E-core-08): the coordinate was cell 0's values,
    assumed shared ("assume this coord was repeated across experiments"),
    so cells that logged other steps were labeled with cell 0's.
    """
    cells = list(range(n))
    if data is None:  # the example: cell 1 shifted, none failing
        shifted, failing = [1], []
    else:
        shifted = data.draw(st.lists(st.sampled_from(cells), unique=True))
        failing = data.draw(
            st.lists(st.sampled_from(cells), unique=True, max_size=n - 1)
        )
    completed = [c for c in cells if c not in failing]
    first = completed[0]
    differing = [c for c in completed[1:] if (c in shifted) != (first in shifted)]
    wd = Path(tempfile.mkdtemp(dir=tmp_path))
    wf = _Logging()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the failed cells' warning
        wf.run(
            cell=multirun(cells),
            base=hydra_list(base),
            shifted=hydra_list(shifted),
            failing=hydra_list(failing),
            on_error="nan",
            working_dir=str(wd),
        )
    loaded = _Logging().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        if differing:
            with pytest.raises(ValueError) as refused:
                w.to_xarray(coord_from_metrics="step")
            message = str(refused.value)
            assert "coord_from_metrics='step'" in message
            assert f"Cell {{'cell': {differing[0]}}}" in message
            continue
        ds = w.to_xarray(coord_from_metrics="step")
        expected = np.asarray(base) + (1 if first in shifted else 0)
        assert ds["step"].values.tolist() == expected.tolist()
        for c in cells:
            loss = ds["loss"].sel(cell=c).values
            if c in failing:
                assert np.isnan(loss).all()
            else:
                assert loss.tolist() == [float(c)] * len(base)


def test_a_failed_first_cell_leaves_the_coordinate_to_a_completed_one(tmp_path):
    """Cell 0 fails under on_error="nan": the coordinate comes from cell 1,
    the first that completed, and cell 0's data is NaN at its own slot, in
    the run and in a reload."""
    wd = tmp_path / "s"
    wf = _Logging()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the failed cell's warning
        wf.run(
            cell=multirun([0, 1, 2]),
            base=hydra_list([3, 5, 7]),
            shifted=hydra_list([]),
            failing=hydra_list([0]),
            on_error="nan",
            working_dir=str(wd),
        )
    loaded = _Logging().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        ds = w.to_xarray(coord_from_metrics="step")
        assert ds["step"].values.tolist() == [3, 5, 7]
        assert np.isnan(ds["loss"].sel(cell=0).values).all()
        assert ds["loss"].sel(cell=1).values.tolist() == [1.0, 1.0, 1.0]
        assert ds["loss"].sel(cell=2).values.tolist() == [2.0, 2.0, 2.0]
