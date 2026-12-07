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

import pytest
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


@pytest.mark.parametrize("manifest", [True, False], ids=["manifest", "no manifest"])
def test_a_stray_dir_in_a_sweep_from_before_runs_were_named_is_no_cell(
    tmp_path, manifest
):
    """Dirs beside the cells that hold neither a Hydra snapshot nor a status
    record (a `plots/` dir, an empty numbered one), in a sweep from before
    runs were named, scoped by its manifest or by its grid's size (which
    keeps a dir whose job number is not known): no reader takes either for
    a cell. The reload, which reads a cell by its record alone where its
    snapshot is lost (#465), reads the same cells as `mushin.show`."""
    import mushin

    wd = tmp_path / "s"
    _run(wd, [1, 2], k=0)
    _strip_run_ids(wd)
    if not manifest:
        (wd / MANIFEST_FILE).unlink()
    (wd / "plots").mkdir()
    (wd / "plots" / "v.png").write_bytes(b"")
    (wd / "7").mkdir()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert _reloaded(wd) == {1: 1.0, 2: 2.0}
        rows = [(r["x"], r["status"], r["v"]) for r in mushin.show(wd).rows]
    assert rows == [(1, "completed", 1.0), (2, "completed", 2.0)]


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


# --- A damaged file is said to be, never taken in silence --------------------


def _legacy(tmp_path, grid=(1, 2), later=(1,)) -> Path:
    """A reused dir of two sweeps from before runs were named, with no
    manifest: its dirs are scoped by its grid's size."""
    wd = tmp_path / "s"
    _run(wd, list(grid), k=0)
    _run(wd, list(later), k=1)
    _strip_run_ids(wd)
    (wd / MANIFEST_FILE).unlink()
    return wd


def test_an_unreadable_multirun_yaml_names_no_run_and_says_so(tmp_path):
    """One that is there and cannot be read (here, cut short) is warned
    about, naming it, and the sweep is scoped as one from before runs were
    named; one that is not there is no sweep's, in silence."""
    wd = _legacy(tmp_path)
    dirs = _cell_dirs(wd)
    (wd / "multirun.yaml").write_text("hydra: {sweeper: [", encoding="utf-8")
    with pytest.warns(UserWarning, match=r"multirun\.yaml' could not be read") as w:
        assert latest_run_dirs(wd, dirs) == dirs
    assert "YamlReadError" in str(w[0].message)
    (wd / "multirun.yaml").unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert latest_run_dirs(wd, dirs) == dirs


def test_a_bug_reading_multirun_yaml_is_raised(tmp_path, monkeypatch):
    """Only what `load_yaml`'s contract raises (OSError, YamlReadError) is
    a file that cannot be read; any other error is a bug, and propagates."""
    from mushin import _hydra

    wd = _legacy(tmp_path)

    def broken(path):
        raise NameError("a bug in the reader")

    monkeypatch.setattr(_hydra, "load_yaml", broken)
    with pytest.raises(NameError, match="a bug in the reader"):
        latest_run_dirs(wd, _cell_dirs(wd))


def test_a_damaged_grid_is_warned_about_and_another_sweeper_skips_the_step(
    tmp_path,
):
    """A multirun.yaml that names no sweeper holds no grid that can be
    counted: every dir is taken, with a warning saying why, as collect
    refuses it. Another sweeper decides its own cells, so the job-number
    step is skipped for it, in silence."""
    wd = _legacy(tmp_path)
    dirs = _cell_dirs(wd)
    text = (wd / "multirun.yaml").read_text()
    basic = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"
    assert basic in text
    assert latest_run_dirs(wd, dirs) == dirs[:1]
    (wd / "multirun.yaml").write_text(text.replace(basic, "my_pkg.MySweeper"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert latest_run_dirs(wd, dirs) == dirs
    (wd / "multirun.yaml").write_text(text.replace("_target_: " + basic, "x: 1"))
    with pytest.warns(UserWarning, match="names no sweeper"):
        assert latest_run_dirs(wd, dirs) == dirs


def test_a_snapshot_with_no_job_number_keeps_its_dir_and_says_so(tmp_path):
    """With no record of the job number, a dir's snapshot gives it; one that
    cannot be read, or holds no int there, leaves the dir's number unknown
    (kept), named in one warning with why. A bug in the reader propagates."""
    wd = _legacy(tmp_path, grid=(1, 2, 3), later=(1,))
    dirs = _cell_dirs(wd)
    for path in wd.glob(f"*/{STATUS_FILE}"):
        path.unlink()  # a sweep from before records
    assert latest_run_dirs(wd, dirs) == dirs[:1]
    (dirs[1] / ".hydra" / "hydra.yaml").write_text("hydra: [", encoding="utf-8")
    (dirs[2] / ".hydra" / "hydra.yaml").write_text("hydra:\n  job:\n    num: two\n")
    with pytest.warns(UserWarning, match="job number of 2 cell dir") as w:
        assert latest_run_dirs(wd, dirs) == dirs
    message = str(w[0].message)
    assert "YamlReadError" in message and "'two', not an int" in message


def test_a_bug_reading_a_snapshot_is_raised(tmp_path, monkeypatch):
    from mushin import _hydra_yaml

    wd = _legacy(tmp_path)
    for path in wd.glob(f"*/{STATUS_FILE}"):
        path.unlink()

    def broken(path):
        raise NameError("a bug in the reader")

    monkeypatch.setattr(_hydra_yaml, "read_hydra_job", broken)
    with pytest.raises(NameError, match="a bug in the reader"):
        latest_run_dirs(wd, _cell_dirs(wd))


def test_one_dir_per_cell_tells_a_copy_from_two_cells_of_one_value(tmp_path):
    """A copy of a cell dir copies its record's job number; two elements of
    an interpolated axis that resolve to one value are two cells, of two job
    numbers, and both are kept, with no warning (#386). Of a copy and its
    original, the manifest's dir is read, else the newest record, ties by
    dir name."""
    import os

    from mushin._resume import write_cell_status
    from mushin._sweep_io import combo_key, one_dir_per_cell

    def cell(name, num):
        d = tmp_path / name
        write_cell_status(
            d, status="completed", combo={"x": 0}, attempt=1, job_num=num, choices={}
        )
        return d

    two = [cell("0", 0), cell("1", 1)]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert one_dir_per_cell(tmp_path, two) == two
    copy = cell("00", 0)
    t = (two[0] / STATUS_FILE).stat().st_mtime_ns
    os.utime(copy / STATUS_FILE, ns=(t, t))
    dirs = [*two, copy]
    with pytest.warns(UserWarning, match="held by more than one dir"):
        assert one_dir_per_cell(tmp_path, dirs) == two  # a tie: "0" first
    os.utime(copy / STATUS_FILE, ns=(t + 10**9, t + 10**9))
    with pytest.warns(UserWarning, match="'00' over '0'"):
        assert one_dir_per_cell(tmp_path, dirs) == [two[1], copy]  # newest
    manifest = {"schema": 1, "cells": {combo_key({"x": 0}): {"dir": "0"}}}
    (tmp_path / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.warns(UserWarning, match="'0' over '00'"):
        assert one_dir_per_cell(tmp_path, dirs) == two  # the manifest's


def test_judge_record_is_the_one_judgement_of_a_record_beside_its_snapshot(
    tmp_path,
):
    """A record older than its dir's snapshot, and another run's, does not
    stand (its job died before its first record); a newer record of a run
    beside another run's snapshot stands and keys the cell (a driver that
    recorded a dead job could not write the snapshot); a snapshot that names
    no run, or no snapshot, judges nothing."""
    import os

    from mushin._resume import write_cell_status
    from mushin._sweep_io import judge_record

    d = tmp_path / "0"
    write_cell_status(d, status="failed", combo={"x": 0}, attempt=1, run_id="a" * 32)
    snapshot = d / ".hydra" / "hydra.yaml"
    snapshot.parent.mkdir()

    def stamped(run, newer):
        line = f"    mushin_run_id: {run}\n" if run else ""
        snapshot.write_text(f"hydra:\n  job:\n    name: t\n{line}")
        t = (d / STATUS_FILE).stat().st_mtime_ns + (10**9 if newer else -(10**9))
        os.utime(snapshot, ns=(t, t))
        judged = judge_record(d, snapshot)
        return judged.stands, judged.keyed_by_record

    assert stamped("b" * 32, newer=True) == (False, False)
    assert stamped("b" * 32, newer=False) == (True, True)
    assert stamped("a" * 32, newer=True) == (True, False)
    assert stamped(None, newer=True) == (True, False)
    judged = judge_record(d, None)
    assert (judged.stands, judged.keyed_by_record) == (True, False)
    assert judged.record["combo"] == {"x": 0}
