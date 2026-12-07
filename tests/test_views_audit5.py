# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The offline views (``show``, ``best``, ``diff``, the export) read a sweep
the same way, and say what is true of it.

Each test is a regression for one disagreement:

- ``best`` and ``diff`` ignored a one-value list metric, which ``show``, the
  export and the dataset read as its scalar (a one-epoch fit's
  ``MetricsCallback`` series), and ``diff`` then raised on a nested one;
- ``diff(metrics=...)`` ignored a name that is no metric, where ``show`` and
  the export raise;
- the export wrote ``[3 values]`` for a per-epoch series;
- the progress line counted two cells of an interpolated axis whose values
  resolve alike as one, while the table and the dataset keep both, and
  then gave both the verdict of whichever the run recorded last;
- ``diff`` listed seeds 1, 10, 2, by the text of their keys;
- ``best(over=)`` said a finished ``sample=`` sweep had not finished;
- a warning of the dir readers named a line of mushin's, not the caller's.
"""

from __future__ import annotations

import csv
import io
import json
import warnings
from pathlib import Path

import pytest

import mushin
import mushin.export
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class _Series(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, seed):
        return dict(acc=lr, one=[lr + seed], curve=[lr, lr / 2, lr / 4])


def _series(wd, lrs=(0.1, 0.2), seeds=(0,)):
    _Series().run(lr=multirun(list(lrs)), seed=multirun(list(seeds)), working_dir=wd)


def test_best_reads_a_one_value_list_as_its_scalar(tmp_path):
    _series(tmp_path / "s")
    r = mushin.best(tmp_path / "s", "one")
    assert (r.combo, r.value) == ({"lr": 0.2, "seed": 0}, 0.2)
    r = mushin.best(tmp_path / "s", "one", mode="min")
    assert r.value == 0.1


def test_best_over_means_a_one_value_list(tmp_path):
    _series(tmp_path / "s", seeds=(0, 1))
    r = mushin.best(tmp_path / "s", "one", over="seed")
    assert r.combo == {"lr": 0.2}
    assert r.value == pytest.approx(0.7)  # (0.2 + 1.2) / 2
    assert r.metrics["one"] == pytest.approx(0.7)


def test_a_series_is_still_no_scalar(tmp_path):
    _series(tmp_path / "s")
    with pytest.raises(ValueError, match=r"Available scalar metrics: acc, one\."):
        mushin.best(tmp_path / "s", "curve")


def test_diff_compares_a_one_value_list(tmp_path):
    _series(tmp_path / "a")

    class Shifted(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, seed):
            return dict(acc=lr, one=[lr + seed + 1.0])

    Shifted().run(
        lr=multirun([0.1, 0.2]), seed=multirun([0]), working_dir=tmp_path / "b"
    )
    d = mushin.diff(tmp_path / "a", tmp_path / "b")
    assert [r["deltas"]["one"][2] for r in d.rows] == pytest.approx([1.0, 1.0])
    assert [r["deltas"]["one"][:2] for r in d.rows] == [(0.1, 1.1), (0.2, 1.2)]


def test_diff_leaves_out_a_nested_one_value_list(tmp_path):
    """Review of #493: ``diff`` unwrapped ``[[0.1]]`` twice to judge it a
    number, then subtracted the lists and raised ``TypeError``. Like
    ``best``, it now leaves the nested value out and compares the rest."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            return dict(acc=lr, nested=[[lr]])

    for name in ("a", "b"):
        W().run(lr=multirun([0.1, 0.2]), working_dir=tmp_path / name)
    d = mushin.diff(tmp_path / "a", tmp_path / "b")
    assert [list(r["deltas"]) for r in d.rows] == [["acc"], ["acc"]]


def test_diff_refuses_a_name_that_is_no_metric(tmp_path):
    _series(tmp_path / "a")
    _series(tmp_path / "b")
    with pytest.raises(ValueError, match=r"'nope' not found; available metrics"):
        mushin.diff(tmp_path / "a", tmp_path / "b", metrics=["nope"])


def test_diff_keeps_the_callers_metric_order(tmp_path):
    _series(tmp_path / "a")
    _series(tmp_path / "b")
    d = mushin.diff(tmp_path / "a", tmp_path / "b", metrics=["one", "acc", "one"])
    assert all(list(r["deltas"]) == ["one", "acc"] for r in d.rows)


def test_diff_lists_cells_in_numeric_order(tmp_path):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(v=float(seed))

    W().run(seed=multirun([2, 10, 1, 3]), working_dir=tmp_path / "a")
    W().run(seed=multirun([1, 10, 2]), working_dir=tmp_path / "b")
    d = mushin.diff(tmp_path / "a", tmp_path / "b")
    assert [r["seed"] for r in d.rows] == [1, 2, 10]
    assert d.only_in_a == [{"seed": 3}]


def test_the_export_keeps_a_series(tmp_path):
    _series(tmp_path / "s")
    rows = list(csv.DictReader(io.StringIO(mushin.export.table(tmp_path / "s"))))
    assert [json.loads(r["curve"]) for r in rows] == [
        [0.1, 0.05, 0.025],
        [0.2, 0.1, 0.05],
    ]
    assert [r["one"] for r in rows] == ["0.1", "0.2"]  # one value: the scalar


def test_the_export_writes_a_non_finite_series_json_reads(tmp_path):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return dict(curve=[1.0, float("nan"), float("inf")])

    W().run(x=multirun([0]), working_dir=tmp_path / "s")
    (row,) = csv.DictReader(io.StringIO(mushin.export.table(tmp_path / "s")))
    values = json.loads(row["curve"])
    assert values[0] == 1.0 and values[1] != values[1] and values[2] == float("inf")


def test_progress_counts_every_cell_of_an_interpolated_axis(tmp_path):
    from hydra_zen import make_config

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, base_lr):
            return dict(v=lr)

    wf = W(make_config(base_lr=0.1, lr=0.5))
    wf.run(lr=multirun(["${base_lr}", 0.1]), working_dir=tmp_path / "s")
    assert wf.to_xarray().sizes["lr"] == 2
    r = mushin.show(tmp_path / "s")
    assert len(r.rows) == 2
    p = r.progress
    assert (p.cells, p.completed, p.finished) == (2, 2, True)
    assert "2 of 2 cells done" in str(p)


def test_progress_counts_cells_alike_by_their_own_statuses(tmp_path):
    """Review of #493: the two cells of an interpolated axis whose values
    resolve alike share one manifest entry, whose verdict is the cell the
    run recorded last. Weighting it by the rows counted a failed cell as
    completed; each row now counts as the table shows it."""
    from hydra_zen import make_config

    calls = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, base_lr):
            calls.append(lr)
            if len(calls) == 1:
                raise RuntimeError("the first cell fails")
            return dict(v=lr)

    with pytest.warns(UserWarning, match="failed"):
        W(make_config(base_lr=0.1, lr=0.5)).run(
            lr=multirun(["${base_lr}", 0.1]),
            working_dir=tmp_path / "s",
            on_error="nan",
        )
    r = mushin.show(tmp_path / "s")
    assert sorted(row["status"] for row in r.rows) == ["completed", "failed"]
    p = r.progress
    assert (p.cells, p.completed, p.failed, p.finished) == (2, 1, 1, True)


def test_best_over_says_a_finished_sample_left_cells_out(tmp_path):
    @mushin.sweep
    def exp(lr, seed):
        return dict(acc=lr + seed / 10)

    exp.run(
        lr=multirun([0.1, 0.2, 0.3]),
        seed=multirun([0, 1]),
        working_dir=tmp_path / "s",
        sample=4,
        sample_seed=3,
    )
    assert mushin.show(tmp_path / "s").progress.finished
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            mushin.best(tmp_path / "s", "acc", over="seed")
        except ValueError as error:  # no complete group: the notes are here
            text = str(error)
        else:
            text = " ".join(str(w.message) for w in caught)
    assert "2 cell(s) recorded as skipped were left out of the run" in text
    assert "has not finished" not in text


def test_a_dir_readers_warning_names_the_callers_line(tmp_path):
    import shutil

    _series(tmp_path / "s")
    root = tmp_path / "s"
    shutil.copytree(root / "0", root / "9")  # a copy of a cell dir
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mushin.show(root)
    (held,) = [w for w in caught if "held by more than one dir" in str(w.message)]
    assert Path(held.filename) == Path(__file__)
