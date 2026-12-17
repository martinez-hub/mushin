# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What run() returns is what a reload of the same sweep gives: each cell's
result as its metrics file holds it, whether the cell computed it, a resume
reused it or a ``cache_dir`` held it. A cell without a value of a metric
holds a missing value that leaves the other cells' values as they were, and
a metric whose length differs between cells is padded to its longest."""

from __future__ import annotations

import datetime
import inspect
import json
import pickle
import threading
from pathlib import Path

import numpy as np
import pytest
import torch
import xarray as xr
from omegaconf import OmegaConf

import mushin
from mushin import multirun
from mushin._zen import zen
from mushin.workflows import (
    MultiRunMetricsWorkflow,
    _as_coordinate,
    _prepare_task,
    _same_values,
)


def _reload(working_dir, metrics_filename="mushin_metrics.json", cls=None):
    cls = cls or MultiRunMetricsWorkflow
    return cls().load_from_dir(working_dir, metrics_filename).to_xarray()


def _assert_same(ran: xr.Dataset, back: xr.Dataset) -> None:
    """The two datasets are one: `identical` holds, and each variable has
    the same dtype (`identical` calls float32 and float64 values equal, and
    None equal to NaN)."""
    xr.testing.assert_identical(ran, back)
    for name in ran.variables:
        assert ran[name].dtype == back[name].dtype, name


def test_a_result_the_task_changes_later_is_held_as_its_cell_ended(tmp_path):
    """Regression: run() kept each task's own result object and read it once
    every cell had run, while each cell's metrics file was written when the
    cell ended. A task returning a summary it keeps updating (a tracker's
    live dict) gave run() the last cell's value in every cell, [3, 3, 3],
    and a reload [1, 2, 3]."""
    summary = {}

    def task(x: int):
        summary["score"] = float(x)
        return summary

    ran = mushin.sweep(task).run(x=multirun([1, 2, 3]), working_dir=tmp_path)
    assert ran["score"].values.tolist() == [1.0, 2.0, 3.0]
    _assert_same(ran, _reload(tmp_path))


def test_a_list_the_task_keeps_growing_is_held_as_its_cell_ended(tmp_path):
    """Regression: every cell held the final, full list in run(), and a
    reload of the same sweep raised numpy's inhomogeneous-shape error."""
    seen = []

    def task(x: int):
        seen.append(float(x))
        return {"seen": seen}

    ran = mushin.sweep(task).run(x=multirun([1, 2, 3]), working_dir=tmp_path)
    np.testing.assert_array_equal(
        ran["seen"].values,
        [[1.0, np.nan, np.nan], [1.0, 2.0, np.nan], [1.0, 2.0, 3.0]],
    )
    _assert_same(ran, _reload(tmp_path))


#: Metric values a file does not hold as the task returned them, and what
#: run() and a reload both hold of each: (value of cell x, dims, dtype).
_KINDS = {
    "a length-1 array": (lambda x: np.array([0.5 * x]), ("x",), np.float64),
    "a length-1 tuple": (lambda x: (0.5 * x,), ("x",), np.float64),
    "a length-1 tensor": (lambda x: torch.tensor([0.5 * x]), ("x",), np.float64),
    "a float32": (lambda x: np.float32(0.5) * x, ("x",), np.float64),
    "a float32 tensor": (lambda x: torch.tensor(0.5 * x), ("x",), np.float64),
    "a grad tensor": (
        lambda x: torch.tensor(0.5, requires_grad=True) * x,
        ("x",),
        np.float64,
    ),
    "None": (lambda x: None, ("x",), np.float64),
    "a list holding None": (lambda x: [1.0, None], ("x", "m_dim0"), np.float64),
    "a datetime": (
        lambda x: datetime.datetime(2026, 1, x),
        ("x",),
        np.dtype("<U19"),
    ),
}


@pytest.mark.parametrize("kind", sorted(_KINDS))
def test_run_holds_each_metric_value_as_a_reload_reads_it(tmp_path, kind):
    """Regression: run() built its dataset from each value as the task
    returned it, a reload from the metrics file: a length-1 array, tuple or
    tensor had a dimension of its own in run() only, a float32 stayed
    float32, None was an object None rather than NaN, a datetime a
    datetime64 rather than its text, and a tensor that tracks gradients
    made run() raise once every cell had run (numpy cannot read it), though
    its file had been written."""
    make, dims, dtype = _KINDS[kind]

    def task(x: int):
        return {"m": make(x)}

    ran = mushin.sweep(task).run(x=multirun([1, 2]), working_dir=tmp_path)
    assert ran["m"].dims == dims
    assert ran["m"].dtype == dtype
    _assert_same(ran, _reload(tmp_path))


def test_metric_names_are_their_text_in_run_as_in_a_reload(tmp_path):
    """Regression: a metric keyed by an int (a per-class score) was named
    ``0`` in run() and ``'0'`` in a reload, where ``ds[0]`` raised."""

    def task(x: int):
        return {0: 0.1 * x, 1: 0.2 * x}

    ran = mushin.sweep(task).run(x=multirun([1, 2]), working_dir=tmp_path)
    assert list(ran.data_vars) == ["0", "1"]
    _assert_same(ran, _reload(tmp_path))


def _length_1_array(x: int):
    if x == 2 and not Path("../ok").exists():
        raise RuntimeError("fails on the first run")
    return {"m": np.array([0.5 * x])}


def test_a_resume_mixes_reused_and_computed_cells_into_one_dataset(tmp_path):
    """Regression: a resume handed the dataset each reused cell's result as
    its file holds it (a list) and each computed one's as the task returned
    it (an array), and run() raised numpy's inhomogeneous-shape error once
    every cell had run."""
    sweep = mushin.sweep(_length_1_array)
    first = sweep.run(x=multirun([1, 2]), working_dir=tmp_path, on_error="nan")
    assert first["m"].dims == ("x",)
    (tmp_path / "ok").touch()  # the cells' dirs are tmp_path/0 and tmp_path/1
    ran = sweep.run(x=multirun([1, 2]), working_dir=tmp_path, resume=True)
    assert ran["m"].values.tolist() == [0.5, 1.0]
    _assert_same(ran, _reload(tmp_path))


def test_a_warm_cache_mixes_cached_and_computed_cells_into_one_dataset(tmp_path):
    """Regression: a ``cache_dir`` hit's result came from its file, a
    computed cell's as the task returned it, and run() raised once every
    cell had run."""

    def task(x: int):
        return {"m": np.array([0.5 * x])}

    sweep = mushin.sweep(task)
    cache = tmp_path / "cache"
    sweep.run(x=multirun([1]), working_dir=tmp_path / "warm", cache_dir=cache)
    ran = sweep.run(x=multirun([1, 2]), working_dir=tmp_path / "s", cache_dir=cache)
    assert ran["m"].values.tolist() == [0.5, 1.0]
    _assert_same(ran, _reload(tmp_path / "s"))


class _History(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x: int):
        Path("history.json").write_text(json.dumps({"val_loss": [1.0 / x, 0.5 / x]}))
        return {"final": float(x)}


def test_to_xarray_of_a_ran_workflow_loads_the_metrics_file_it_names(tmp_path):
    """Regression: `to_xarray(metrics_filename=...)` on the workflow that ran
    loaded the file into `metrics` and built the dataset from what the
    tasks had returned, ignoring it; a reload built it from the file."""
    wf = _History()
    wf.run(x=multirun([1, 2]), working_dir=tmp_path)
    ran = wf.to_xarray(metrics_filename="history.json")
    assert list(ran.data_vars) == ["val_loss"]
    _assert_same(ran, _reload(tmp_path, "history.json", _History))


def _mixed(x: int):
    if x == 2:
        raise RuntimeError("cell x=2 fails")
    return {
        "label": f"run{x}",
        "stamp": 2**60 + x,  # a time.time_ns() stamp, a hash, a byte count
        "ok": x == 1,
        "count": x,
        "when": float(x),
    }


def test_a_cell_without_a_result_is_missing_and_changes_no_other(tmp_path):
    """Regression: a failed cell was filled with a float NaN and numpy chose
    one dtype for the column: a string metric's failed cell held the string
    'nan', which `isnull()` does not see, an int past 2**53 was rounded in
    every cell (two distinct values became one), and a bool became 1.0 or
    0.0. A float holds a small int exactly, so such a column stays float."""
    ran = mushin.sweep(_mixed).run(
        x=multirun([1, 2, 3]), working_dir=tmp_path, on_error="nan"
    )
    for name in ("label", "stamp", "ok", "count", "when"):
        assert ran[name].isnull().values.tolist() == [False, True, False], name
    assert ran["label"].sel(x=[1, 3]).values.tolist() == ["run1", "run3"]
    stamps = ran["stamp"].sel(x=[1, 3]).values.tolist()
    assert stamps == [2**60 + 1, 2**60 + 3]
    assert all(type(s) is int for s in stamps)
    oks = ran["ok"].sel(x=[1, 3]).values.tolist()
    assert oks == [True, False] and all(type(o) is bool for o in oks)
    assert ran["count"].dtype == np.float64
    assert ran["when"].dtype == np.float64
    _assert_same(ran, _reload(tmp_path))


def _logs_none(x: int):
    """A cell that logs each metric as None (x == 2), among cells that log a
    string, a large int, a bool, a series and a list of strings."""
    if x == 2:
        return {"label": None, "stamp": None, "ok": None, "series": None}
    return {
        "label": f"run{x}",
        "stamp": 2**60 + x,
        "ok": x == 1,
        "series": [float(x)] * x,
        "tags": ["a", None] if x == 1 else ["b", "c"],
    }


def test_a_metric_a_cell_logs_as_none_is_missing_there(tmp_path):
    """Regression (review of the fix above): a metric a cell logged as None,
    which its metrics file holds as NaN, was a value of the column, so numpy
    gave the column one type for it and the others: a string metric held
    the string 'nan' there, which `isnull()` does not see, an int past 2**53
    was rounded in every cell, a bool became a float, and a series one cell
    logged as None was refused for its dimensions. Inside a list of
    strings, a None was the string 'nan' too."""
    ran = mushin.sweep(_logs_none).run(x=multirun([1, 2, 3]), working_dir=tmp_path)
    for name in ("label", "stamp", "ok"):
        assert ran[name].isnull().values.tolist() == [False, True, False], name
    assert ran["label"].sel(x=[1, 3]).values.tolist() == ["run1", "run3"]
    stamps = ran["stamp"].sel(x=[1, 3]).values.tolist()
    assert stamps == [2**60 + 1, 2**60 + 3]
    assert all(type(s) is int for s in stamps)
    oks = ran["ok"].sel(x=[1, 3]).values.tolist()
    assert oks == [True, False] and all(type(o) is bool for o in oks)
    np.testing.assert_array_equal(
        ran["series"].values,
        [[1.0, np.nan, np.nan], [np.nan] * 3, [3.0, 3.0, 3.0]],
    )
    tags = ran["tags"]
    assert tags.dtype == object
    assert tags.isnull().values.tolist() == [
        [False, True],
        [True, True],
        [False, False],
    ]
    assert tags.sel(x=1).values.tolist()[0] == "a"
    assert tags.sel(x=3).values.tolist() == ["b", "c"]
    _assert_same(ran, _reload(tmp_path))


def _early_stopping(patience: int):
    epochs = patience  # each cell stops at its own epoch
    return {
        "final": 0.1 * patience,
        "val_loss": [1.0 / (e + 1) for e in range(epochs)],
        "phase": ["warm"] * epochs,
    }


def test_a_metric_whose_length_differs_between_cells_is_padded(tmp_path):
    """Regression: a per-epoch series under early stopping made run() raise
    numpy's inhomogeneous-shape error, naming no metric, once every cell
    had run, and lose the other metrics with it. A length-1 series is one
    among the others, not a number."""
    ran = mushin.sweep(_early_stopping).run(
        patience=multirun([1, 3, 2]), working_dir=tmp_path
    )
    assert ran["val_loss"].dims == ("patience", "val_loss_dim0")
    np.testing.assert_array_equal(
        ran["val_loss"].values,
        [[1.0, np.nan, np.nan], [1.0, 0.5, 1 / 3], [1.0, 0.5, np.nan]],
    )
    assert ran["phase"].dtype == object
    assert ran["phase"].sel(patience=2).values.tolist()[:2] == ["warm", "warm"]
    assert ran["phase"].isnull().sum() == 3
    assert ran["final"].values.tolist() == [0.1, 0.30000000000000004, 0.2]
    _assert_same(ran, _reload(tmp_path))


def _rank_differs(x: int):
    return {"m": 1.0 if x == 1 else [1.0, 2.0]}


def test_a_metric_whose_dimensions_differ_between_cells_is_refused(tmp_path):
    """Regression: the error was numpy's, naming neither the metric nor the
    cells. No one array holds a number in one cell and a list in another."""
    with pytest.raises(ValueError) as caught:
        mushin.sweep(_rank_differs).run(x=multirun([1, 2]), working_dir=tmp_path)
    message = str(caught.value)
    assert "metric 'm'" in message
    assert "cell {'x': 1}" in message and "cell {'x': 2}" in message
    assert "mushin.show(" in message


def _ragged_inside(x: int):
    return {"m": [[1.0, 2.0], [3.0]]}


def test_a_metric_of_unequal_lists_in_one_cell_is_refused_naming_it(tmp_path):
    with pytest.raises(ValueError, match=r"cell \{'x': 1\} logged metric 'm'"):
        mushin.sweep(_ragged_inside).run(x=multirun([1, 2]), working_dir=tmp_path)


class _Eval(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x: int):
        Path("eval.json").write_text(json.dumps({"acc": 0.5 * x, "status": "ok"}))


def test_a_metrics_pattern_takes_no_record_of_mushins_for_metrics(tmp_path):
    """Regression: ``"*.json"`` loaded each cell's status and provenance
    records too: their fields (``status``, ``config``, ``git``, ...) became
    data variables, and a metric of the task's named like one of them was
    replaced by the record's value."""
    _Eval().run(x=multirun([1, 2]), working_dir=tmp_path)
    back = _reload(tmp_path, "*.json", _Eval)
    assert sorted(back.data_vars) == ["acc", "status"]
    assert back["status"].values.tolist() == ["ok", "ok"]
    named = _Eval().load_from_dir(tmp_path, "mushin_cell_status.json")
    assert named.metrics["status"] == ["completed", "completed"]


def _sparse(x: int):
    if x == 2:
        raise RuntimeError("fails")
    out = {"a": 10 * x}
    if x == 3:
        out["b"] = 100 * x  # only the last cell logs b
    return out


def test_the_metrics_attribute_holds_one_value_per_job(tmp_path):
    """Regression: `metrics` left out a cell without a result and a cell
    that did not log a metric, so its lists no longer lined up with the
    jobs, nor with each other: b's 300 was paired with a's 10 (x=1)."""
    sweep = mushin.sweep(_sparse)
    sweep.run(x=multirun([1, 2, 3]), working_dir=tmp_path, on_error="nan")
    expected = {"a": [10, np.nan, 30], "b": [np.nan, np.nan, 300]}
    for wf in (
        sweep.workflow,
        MultiRunMetricsWorkflow().load_from_dir(tmp_path, "mushin_metrics.json"),
    ):
        assert list(wf.metrics) == ["a", "b"]
        for name, values in expected.items():
            np.testing.assert_array_equal(wf.metrics[name], values)


@pytest.mark.parametrize(
    "values", [[None, float("nan"), 2], [float("nan"), None], [{"k": 1}, float("nan")]]
)
def test_same_values_takes_a_nan_among_other_values_for_itself(values):
    """Regression: an object array holding a NaN (beside a None or a text)
    was unequal to itself, so `coord_from_metrics` refused two cells that
    logged the same coordinate."""
    assert _same_values(_as_coordinate(values), _as_coordinate(list(values)))
    other = [*values[:-1], "other"]
    assert not _same_values(_as_coordinate(values), _as_coordinate(other))


#: A default that does not pickle.
_LOCK = threading.Lock()


def _resumable(x: int, mushin_resume=None, lock=_LOCK):
    with lock:
        return {"v": float(x), "resumed": mushin_resume is not None}


def _plain(x: int, lock=_LOCK):
    with lock:
        return {"v": float(x)}


@pytest.mark.parametrize("task", [_resumable, _plain])
def test_a_wrapped_task_pickles_whenever_the_task_does(task):
    """Regression: the wrappers run() puts around a task pickled its
    signature (`_ResumeInjector`) and its defaults (``zen``) by value, so a
    default that does not pickle (a lock) kept a task that pickles by
    reference (a module's function) from a parallel launcher's workers.
    Each reads them from the task again once unpickled."""
    prepared, wants = _prepare_task(task)
    assert wants is (task is _resumable)
    wrapper = pickle.loads(pickle.dumps(zen(prepared)))
    assert wrapper(OmegaConf.create({"x": 2}))["v"] == 2.0
    if wants:
        unpickled = pickle.loads(pickle.dumps(prepared))
        assert list(inspect.signature(unpickled).parameters) == ["x", "lock"]
