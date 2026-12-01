# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The completed cells a resume sets aside before it launches, and the map
of prior cells it reads them by.

A resume reads each completed cell it reuses from an entry of its own under
``<working_dir>/.mushin/displaced/``, set aside before any job runs, so no
job reads a reused result from a dir another job of the resume writes (the
sweep-level properties are in ``test_regressions_resume_io_reload.py``).
Here: what an entry holds, that the map a resume builds never names a dir
holding another cell's record for a cell, what a resume does when an entry
cannot be made, and that no reader of a sweep's cell dirs takes an entry
for a cell."""

from __future__ import annotations

import json
import os
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import mushin
from mushin import _sweep_io, export, multirun
from mushin._resume import STATUS_FILE, write_cell_status
from mushin._sweep_io import (
    MANIFEST_FILE,
    METRICS_FILE,
    Manifest,
    combo_key,
    displaced_records,
    set_aside,
    write_metrics_sidecar,
)
from mushin.workflows import MultiRunMetricsWorkflow, _PriorCells

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _cell(root: Path, name: str, x, status="completed", value=None) -> Path:
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    digest = None
    if value is not None:
        digest = write_metrics_sidecar(d, {"v": value})
    write_cell_status(d, status=status, combo={"x": x}, attempt=1, metrics=digest)
    return d


# --------------------------------------------------------------------------
# The prior map: a seeded entry whose dir holds another cell's record (N11).


@_SETTINGS
@given(
    seeded=st.dictionaries(st.integers(0, 3), st.sampled_from("0123"), max_size=4),
    records=st.dictionaries(
        st.sampled_from("0123"),
        st.tuples(st.integers(0, 3), st.sampled_from(["completed", "failed"])),
        max_size=4,
    ),
)
@example(seeded={1: "0"}, records={"0": (3, "completed")})  # the reported case
@example(seeded={1: "0"}, records={})  # a sweep from before records
def test_the_prior_map_never_names_a_dir_holding_another_cells_record(
    tmp_path, seeded, records
):
    """Whatever an earlier run's manifest names (each cell's dir, completed)
    and whatever records the dirs hold now, the map a resume builds gives
    each cell a dir that holds that cell's record, or no record at all (a
    sweep from before records, whose manifest alone says so); the records
    themselves always count.

    Regression: unreleased: a run that raised, or was killed, saves no
    manifest, and the earlier one named a dir that run had given another
    cell, which a resume then read as this cell's."""
    root = _fresh(tmp_path)
    for name, (x, status) in records.items():
        _cell(root, name, x, status)
    cells = {
        combo_key({"x": x}): {"dir": d, "status": "completed"}
        for x, d in seeded.items()
    }
    (root / MANIFEST_FILE).write_text(
        json.dumps({"schema": 1, "params": ["x"], "cells": cells})
    )
    m = Manifest.from_cell_status(root, ["x"])
    for name, (x, status) in records.items():
        key = combo_key({"x": x})
        assert key in m.cells
    for key, entry in m.cells.items():
        held = records.get(entry["dir"])
        assert held is None or combo_key({"x": held[0]}) == key, (key, entry)


# --------------------------------------------------------------------------
# An entry.


@pytest.mark.parametrize("links", [True, False], ids=["hard-link", "copy"])
def test_an_entry_keeps_the_cell_as_it_was_set_aside(tmp_path, monkeypatch, links):
    """An entry holds the cell's record and metrics as they were when it was
    set aside, whether the filesystem links or copies them, however the dir
    is rewritten after (a record replaced, a metrics file removed, as the
    job that takes the dir does); the dir keeps its files."""
    if not links:

        def no_link(*args, **kwargs):
            raise OSError("this filesystem does not link")

        monkeypatch.setattr(os, "link", no_link)
    root = _fresh(tmp_path)
    d = _cell(root, "0", 1, value=1.5)
    key = combo_key({"x": 1})
    where = set_aside(root, key, "0")
    assert _sweep_io.is_displaced(where)
    assert (d / STATUS_FILE).exists() and (d / METRICS_FILE).exists()
    write_cell_status(d, status="running", combo={"x": 2}, attempt=1)
    (d / METRICS_FILE).unlink()
    entry = root / where
    assert json.loads((entry / METRICS_FILE).read_text()) == {"v": 1.5}
    assert json.loads((entry / STATUS_FILE).read_text())["combo"] == {"x": 1}
    assert displaced_records(root) == {key: where}
    # Set aside again (a later resume): the entry is replaced, not doubled.
    _cell(root, "0", 1, value=2.5)
    assert set_aside(root, key, "0") == where
    assert json.loads((entry / METRICS_FILE).read_text()) == {"v": 2.5}
    assert len(list(entry.parent.iterdir())) == 1


def test_only_complete_entries_of_completed_cells_are_read(tmp_path):
    """An entry is read only whole (not one a kill left half made, under
    its temporary name) and only for a cell that completed."""
    root = _fresh(tmp_path)
    store = root.joinpath(*_sweep_io.DISPLACED_DIR)
    _cell(store, "abc.123.tmp", 1)
    _cell(store, "failed", 2, status="failed")
    store.joinpath("empty").mkdir()
    _cell(store, "done", 3)
    assert displaced_records(root) == {
        combo_key({"x": 3}): Path(*_sweep_io.DISPLACED_DIR, "done").as_posix()
    }


def test_a_cell_that_cannot_be_set_aside_runs_again_with_a_warning(
    tmp_path, monkeypatch
):
    """A completed cell whose entry cannot be made is not reused (a job
    taking its dir could rewrite it before its own job reads it): it runs,
    and a warning says why."""
    root = _fresh(tmp_path)
    _cell(root, "0", 1, value=1.5)
    _cell(root, "1", 2, value=2.5)
    real = _sweep_io.set_aside

    def fail_for_one(root_, key, where):
        if key == combo_key({"x": 1}):
            raise OSError("no space left on device")
        return real(root_, key, where)

    monkeypatch.setattr(_sweep_io, "set_aside", fail_for_one)
    with pytest.warns(UserWarning, match="could not be set aside"):
        prior = _PriorCells.for_resume(root, ["x"])
    assert set(prior.completed) == {combo_key({"x": 2})}
    assert _sweep_io.is_displaced(prior.completed[combo_key({"x": 2})])


# --------------------------------------------------------------------------
# No reader of a sweep's cells takes an entry for a cell.


class _W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=x + 0.5)


def _views(root: Path) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "show": [(r["x"], r["status"], r.get("v")) for r in mushin.show(root).rows],
            "export": export.table(root),
            "diff": [r["x"] for r in mushin.diff(root, root).rows],
            "best": mushin.best(root, "v").value,
            "reload": _W()
            .load_from_dir(root, METRICS_FILE)
            .to_xarray()["v"]
            .values.tolist(),
            "experiments": sorted(e.working_dir for e in mushin.load_experiment(root)),
        }


def test_no_reader_of_a_sweep_takes_a_set_aside_entry_for_a_cell(tmp_path):
    """Every view of a sweep dir, a reload of it, and the experiments it
    holds read the same whether or not a resume left entries set aside in
    it (one that raised, or was killed): an entry is not a cell."""
    root = tmp_path / "s"
    _W().run(x=multirun([1, 2]), working_dir=str(root))
    before = _views(root)
    set_aside(root, combo_key({"x": 1}), "0")
    set_aside(root, combo_key({"x": 7}), "1")  # another sweep's cell
    assert (root / ".mushin").exists()
    assert _views(root) == before


# --------------------------------------------------------------------------
# The reuse itself: only the cell's own record (N11, at its seam).


def _runner(prior: _PriorCells):
    """The task runner as `_settle` reads it, resuming ``prior``."""
    from mushin.workflows import _TaskRunner

    runner = object.__new__(_TaskRunner)
    runner.sampled_indices, runner.prior_manifest = None, prior
    runner.swept_names, runner.code_hash = ("x",), None
    runner.code_roots, runner.code_body_roots = (), ()
    runner._code_token, runner.script_entries = "t", {}
    runner.cache_dir, runner.cache_ok = None, True
    return runner


@_SETTINGS
@given(
    recorded=st.one_of(st.none(), st.integers(0, 3), st.just("unreadable")),
    fingerprinted=st.booleans(),
)
@example(recorded=3, fingerprinted=False)  # the reported case
def test_a_resume_reuses_a_cell_only_from_its_own_record(
    tmp_path, recorded, fingerprinted
):
    """Whatever record the dir the prior map names for cell x=1 holds
    (another cell's, x=1's own, an unreadable one, or none, as in a sweep
    from before records, whose manifest alone said it completed), the cell
    is reused exactly when it is x=1's own or there is none, with or without
    fingerprints to compare."""
    from omegaconf import OmegaConf

    from mushin.workflows import _COMPUTE

    root = _fresh(tmp_path)
    d = root / "0"
    d.mkdir()
    write_metrics_sidecar(d, {"v": 9.0})
    if recorded == "unreadable":
        (d / STATUS_FILE).write_text("{ cut short")
    elif recorded is not None:
        write_cell_status(
            d,
            status="completed",
            combo={"x": recorded},
            attempt=1,
            config_hash="c" if fingerprinted else None,
        )
    key = combo_key({"x": 1})
    runner = _runner(_PriorCells(str(root), ("x",), {key: "0"}))
    cwd = root / "new"
    cwd.mkdir()
    value, _, record = runner._settle(
        OmegaConf.create({"x": 1}), cwd, {"x": 1}, "c", 0, write_cell_status
    )
    if recorded in (1, None):
        assert value == {"v": 9.0} and record is not None
    else:
        assert value is _COMPUTE and record is None


def test_a_cell_from_before_records_set_aside_is_found_again(tmp_path):
    """A cell of a sweep from before records (its manifest alone says it
    completed, and its dir holds only its metrics) is found again in its
    entry by a later resume, as a kill may leave it: the entry names its
    key."""
    root = _fresh(tmp_path)
    d = root / "0"
    d.mkdir()
    write_metrics_sidecar(d, {"v": 1.5})
    key = combo_key({"x": 1})
    where = set_aside(root, key, "0")
    assert displaced_records(root) == {key: where}
