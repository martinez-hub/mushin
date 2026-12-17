# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.export.table(root)` writes a dependency-free CSV of a sweep — one row
per cell (swept params, status, metrics) — for pandas/spreadsheet users."""

from __future__ import annotations

import csv
import io
from pathlib import Path

import pytest

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _run(wd):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, seed):
            return dict(acc=float(lr) + float(seed), loss=float(seed))

    W().run(lr=multirun([0.1, 0.2]), seed=multirun([0, 1]), working_dir=str(wd))


def _parse(text):
    return list(csv.DictReader(io.StringIO(text)))


def test_export_table_returns_csv_string(tmp_path):
    wd = tmp_path / "s"
    _run(wd)
    text = mushin.export.table(wd)
    rows = _parse(text)
    assert len(rows) == 4
    header = set(rows[0].keys())
    assert {"lr", "seed", "status", "acc", "loss"} <= header
    r = next(row for row in rows if row["lr"] == "0.2" and row["seed"] == "1")
    assert r["status"] == "completed"
    assert float(r["acc"]) == pytest.approx(1.2)

    # path= writes the file (outside the sweep dir) and returns its Path
    out = tmp_path / "table.csv"
    ret = mushin.export.table(wd, path=out)
    assert Path(ret) == out
    assert out.exists()
    rows = _parse(out.read_text())
    assert len(rows) == 4
    assert {"lr", "seed", "status", "acc", "loss"} <= set(rows[0].keys())

    # metrics= limits the metric columns
    rows = _parse(mushin.export.table(wd, metrics=["acc"]))
    header = set(rows[0].keys())
    assert "acc" in header
    assert "loss" not in header


def test_export_table_columns_keep_sweep_and_metric_order(tmp_path):
    """The swept params, then ``status``, then the metrics, each in the order
    the sweep produced them (not sorted)."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed, lr):
            return dict(loss=float(seed), acc=float(lr))

    wd = tmp_path / "s"
    W().run(seed=multirun([0, 1]), lr=multirun([0.1]), working_dir=str(wd))
    header = next(csv.reader(io.StringIO(mushin.export.table(wd))))
    assert header == ["seed", "lr", "status", "loss", "acc"]


def test_export_table_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mushin.export.table(tmp_path / "nope")


def test_export_unwraps_a_one_value_list_once_as_the_dataset_does(tmp_path):
    """A one-value list is the dataset's scalar, and a one-value list inside
    it the dataset's one-value array: the export writes each as the dataset
    holds it, the scalar bare and the array as its JSON text, which reads
    back as the dataset's values.

    Regression: the export unwrapped one-value lists at every depth, so
    ``[[0.5]]``, a one-value array in the dataset, was written as the
    scalar ``0.5``."""
    import json

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            return dict(flat=[lr], nested=[[lr]], deeper=[[[lr]]])

    wd = tmp_path / "s"
    W().run(lr=multirun([0.5]), working_dir=str(wd))
    ds = W().load_from_dir(wd, "mushin_metrics.json").to_xarray()
    (row,) = _parse(mushin.export.table(wd))
    assert float(row["flat"]) == ds["flat"].item() == 0.5
    for name in ("nested", "deeper"):
        held = ds[name].sel(lr=0.5).values.tolist()
        assert json.loads(row[name]) == held
    assert row["nested"] == "[0.5]"
    assert row["deeper"] == "[[0.5]]"
