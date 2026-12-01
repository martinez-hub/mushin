# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Which dirs of a reused working_dir are its latest run's
(`mushin._sweep_io.latest_run_dirs`), the one rule `load_from_dir` and the
views scope a sweep by.

A run names itself in its multirun.yaml, in each job's snapshot and in each
record its cells write; an earlier run's dirs stay beside the latest run's
(a narrower grid, or cells that came out in other dirs) and are not its
cells. A sweep from before runs were named falls back to its manifest, then
to its grid's size."""

from __future__ import annotations

import json
import math
import tempfile
import warnings
from pathlib import Path

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import multirun
from mushin._resume import STATUS_FILE
from mushin._sweep_io import MANIFEST_FILE, METRICS_FILE, latest_run_dirs
from mushin.workflows import MultiRunMetricsWorkflow

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
_GRIDS = st.lists(st.integers(0, 4), min_size=1, max_size=3, unique=True)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


class _Killed(BaseException):
    """A kill: nothing in mushin or Hydra catches it, so the run stops."""


_KILL_AT: set = set()


class _Grid(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, k):
        if x in _KILL_AT:
            raise _Killed
        return dict(v=x + 100.0 * k)


def _run(wd: Path, grid, k, kill=()):
    _KILL_AT.clear()
    _KILL_AT.update(kill)
    wf = _Grid()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wf.run(x=multirun(grid), k=k, working_dir=str(wd))
    except _Killed:
        return None
    finally:
        _KILL_AT.clear()
    return wf


def _reloaded(wd: Path) -> dict:
    ds = _Grid().load_from_dir(wd, METRICS_FILE).to_xarray()
    v = ds["v"].values.tolist() if "v" in ds else [math.nan] * ds.sizes["x"]
    return dict(zip(ds["x"].values.tolist(), v, strict=True))


def _cell_dirs(wd: Path) -> list[Path]:
    return sorted(
        (d for d in wd.iterdir() if (d / ".hydra").is_dir()),
        key=lambda d: int(d.name),
    )


@_SETTINGS
@given(earlier=_GRIDS, later=_GRIDS, kill=st.integers(0, 3))
@example(earlier=[3, 1], later=[1], kill=3)  # the reported case, not killed
@example(earlier=[3, 1, 2], later=[1, 2], kill=1)  # killed after x=1
def test_a_reload_after_a_killed_run_takes_none_of_an_earlier_runs_cells(
    tmp_path, earlier, later, kill
):
    """A run into a working_dir an earlier run used, killed at any cell (so
    it saved no manifest), reloads as that run: each cell its jobs completed
    with that run's value, every other cell of its grid without one, and no
    cell with the earlier run's value, wherever the earlier run left it."""
    wd = _fresh(tmp_path)
    _run(wd, earlier, k=0)
    killed = later[kill] if kill < len(later) else None
    _run(wd, later, k=1, kill={killed} - {None})
    reloaded = _reloaded(wd)
    assert sorted(reloaded) == sorted(later)
    done = later if killed is None else later[: later.index(killed)]
    for x, v in reloaded.items():
        if x in done:
            assert v == x + 100.0, (x, v)
        else:
            assert math.isnan(v), (x, v)


def _strip_run_ids(wd: Path) -> None:
    """Make the sweep dir one from before runs were named."""
    for path in [wd / "multirun.yaml", *wd.glob("*/.hydra/hydra.yaml")]:
        lines = path.read_text().splitlines(keepends=True)
        path.write_text("".join(ln for ln in lines if "mushin_run_id" not in ln))
    for path in wd.glob(f"*/{STATUS_FILE}"):
        record = json.loads(path.read_text())
        record.pop("run_id", None)
        path.write_text(json.dumps(record))
    manifest = wd / MANIFEST_FILE
    if manifest.exists():
        data = json.loads(manifest.read_text())
        data.pop("run_id", None)
        manifest.write_text(json.dumps(data))


@_SETTINGS
@given(earlier=_GRIDS, later=_GRIDS, manifest=st.booleans(), records=st.booleans())
@example(earlier=[3, 1], later=[1], manifest=True, records=True)
@example(earlier=[3, 1], later=[1], manifest=False, records=True)
@example(earlier=[3, 1], later=[1], manifest=True, records=False)
def test_a_sweep_from_before_runs_were_named_is_scoped_by_its_manifest_or_grid(
    tmp_path, earlier, later, manifest, records
):
    """With no run named anywhere, the latest run's dirs are those its
    manifest lists for the combos they hold (any dir it lists, when the dirs
    have no records); with no manifest either, those whose job number is
    below the grid's size; a reload then gives the latest run's values."""
    wd = _fresh(tmp_path)
    _run(wd, earlier, k=0)
    _run(wd, later, k=1)
    _strip_run_ids(wd)
    if not manifest:
        (wd / MANIFEST_FILE).unlink()
    if not records:
        for path in wd.glob(f"*/{STATUS_FILE}"):
            path.unlink()
    dirs = _cell_dirs(wd)
    # The manifest lists the later run's dirs; without one, the records' or
    # else the snapshots' job numbers fall below the later grid's size.
    assert latest_run_dirs(wd, dirs) == [wd / str(i) for i in range(len(later))]
    assert _reloaded(wd) == {x: x + 100.0 for x in later}


def test_a_run_named_by_multirun_yaml_keeps_only_its_own_dirs(tmp_path):
    """Its records and snapshots name it; a dir whose record names another
    run but whose snapshot names this one (its job died before its first
    record) is this run's; one naming no run is not."""
    wd = tmp_path / "s"
    _run(wd, [1, 2, 3], k=0)
    _run(wd, [2], k=1)
    dirs = _cell_dirs(wd)
    assert latest_run_dirs(wd, dirs) == [wd / "0"]
    assert latest_run_dirs(wd, dirs, run_id="no such run") == []
    # Dir 1's job died after its snapshot: its record is the earlier run's.
    latest = (wd / "0" / ".hydra" / "hydra.yaml").read_text()
    (wd / "1" / ".hydra" / "hydra.yaml").write_text(latest)
    assert latest_run_dirs(wd, dirs) == [wd / "0", wd / "1"]


def test_with_no_run_named_the_manifest_decides_before_the_grid(tmp_path):
    """Hand-written cells of a sweep from before runs were named: the
    manifest keeps the dir it lists for the combo the dir's record holds
    (not a dir whose record holds another combo than it lists there, nor
    one it does not list); with no manifest and no grid to count, every
    dir is kept."""
    from mushin._resume import write_cell_status
    from mushin._sweep_io import combo_key

    dirs = []
    for i in range(3):
        d = tmp_path / str(i)
        write_cell_status(d, status="completed", combo={"x": i}, attempt=1)
        dirs.append(d)
    cells = {
        combo_key({"x": 1}): {"dir": "1", "status": "completed"},
        combo_key({"x": 9}): {"dir": "2", "status": "completed"},
    }
    (tmp_path / MANIFEST_FILE).write_text(json.dumps({"schema": 1, "cells": cells}))
    assert latest_run_dirs(tmp_path, dirs) == [dirs[1]]
    (tmp_path / MANIFEST_FILE).unlink()
    assert latest_run_dirs(tmp_path, dirs) == dirs
