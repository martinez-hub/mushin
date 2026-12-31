# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in what a cell leaves in its dir and in
the dataset when it fails or is skipped: the metrics file of an earlier
attempt, `diff`'s deltas beside such a file, the traceback, the resume
context, the project-code record, and the failed cells' attr through
netCDF.

Every sweep here runs on Hydra's in-process launcher, into a fresh directory
under the test's tmp_path."""

from __future__ import annotations

import json
import tempfile
import types
import warnings
from pathlib import Path
from unittest import mock

import xarray as xr
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import mushin
from _sweep_files import split_error_file
from mushin import _resume, multirun
from mushin import workflows as _workflows
from mushin._resume import read_cell_status
from mushin._sweep_io import METRICS_FILE, combo_key
from mushin.workflows import MultiRunMetricsWorkflow

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _quietly(run, **kwargs):
    """Run a sweep with its warnings recorded rather than shown."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run(**kwargs)
    return [str(w.message) for w in caught]


# --------------------------------------------------------------------------
# What a failing cell leaves in its dir.

_outcomes = st.sampled_from(["ok", "fail", "pre_task"])


class _Requeued(MultiRunMetricsWorkflow):
    """A task that may fail in its body or in `pre_task`, per a plan."""

    plan: dict = {}

    @staticmethod
    def pre_task(x):
        if _Requeued.plan[x] == "pre_task":
            raise RuntimeError(f"setup of x={x} fails")

    @staticmethod
    def task(x):
        if _Requeued.plan[x] == "fail":
            raise RuntimeError(f"x={x} fails")
        return dict(v=x + 0.5)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    later=st.lists(_outcomes, min_size=3, max_size=3),
)
@example(grid=[1], later=["fail", "ok", "ok"])
@example(grid=[1], later=["pre_task", "ok", "ok"])
def test_a_failing_attempt_drops_the_metrics_an_earlier_attempt_wrote(
    tmp_path, monkeypatch, grid, later
):
    """A cell that completed and is then attempted again in the same run (a
    requeued job), failing in its task or in `pre_task`, keeps no metrics
    file: no offline view can list the earlier attempt's metrics as its
    result.

    Regression: 0.10.1 (b0ae7e0, #145): a failing cell kept the metrics file
    of a prior successful attempt, and `show`, `best` and `diff` listed it."""
    # One run id for both launches: the second is a requeue of the first's
    # cells, so the removal of another run's metrics at a cell's start
    # (#360) does not apply and the failure path's own removal is tested.
    same = types.SimpleNamespace(hex="a-requeued-run")
    monkeypatch.setattr(_workflows, "uuid", types.SimpleNamespace(uuid4=lambda: same))
    wd = _fresh(tmp_path)
    _Requeued.plan = {x: "ok" for x in grid}
    _quietly(_Requeued().run, x=multirun(grid), working_dir=str(wd))
    _Requeued.plan = dict(zip(grid, later, strict=False))
    _quietly(_Requeued().run, x=multirun(grid), working_dir=str(wd), on_error="nan")
    for i, x in enumerate(grid):
        d = wd / str(i)
        failed = _Requeued.plan[x] != "ok"
        assert read_cell_status(d)["status"] == ("failed" if failed else "completed")
        assert (d / METRICS_FILE).exists() is not failed, (x, _Requeued.plan[x])
    shown = {r["x"]: r for r in mushin.show(wd).rows}
    for x in grid:
        if _Requeued.plan[x] != "ok":
            assert shown[x].get("v") is None, shown[x]


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    a=st.lists(_outcomes, min_size=3, max_size=3),
    b=st.lists(_outcomes, min_size=3, max_size=3),
)
@example(grid=[1, 2], a=["ok", "ok", "ok"], b=["fail", "ok", "ok"])
def test_diff_reports_deltas_only_between_two_completed_cells(tmp_path, grid, a, b):
    """`diff` of two sweeps over one grid gives a delta for a cell exactly
    when it completed on both sides, equal to their metrics' difference,
    even where a failed cell's dir still holds a metrics file (a removal is
    best-effort: on Windows a reader can hold the file past the wait).

    Regression: 0.10.1 (b0ae7e0, #145): `diff` computed deltas from failed or
    skipped cells' stale metrics files."""
    dirs = {}
    for side, outcomes in (("a", a), ("b", b)):
        wd = _fresh(tmp_path)
        _Requeued.plan = dict(zip(grid, outcomes, strict=False))
        _quietly(_Requeued().run, x=multirun(grid), working_dir=str(wd), on_error="nan")
        for i, x in enumerate(grid):
            if _Requeued.plan[x] != "ok":
                (wd / str(i) / METRICS_FILE).write_text(json.dumps({"v": 99.0}))
        dirs[side] = wd
    rows = {r["x"]: r["deltas"] for r in mushin.diff(dirs["a"], dirs["b"]).rows}
    for i, x in enumerate(grid):
        both = a[i] == "ok" and b[i] == "ok"
        assert rows[x] == ({"v": (x + 0.5, x + 0.5, 0.0)} if both else {}), (x, rows)


_messages = st.text(
    st.characters(exclude_categories=("Cs",)), min_size=1, max_size=30
).filter(lambda m: m.strip())


class _Raising(MultiRunMetricsWorkflow):
    message = ""

    @staticmethod
    def task(x):
        raise ValueError(_Raising.message)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(message=_messages)
@example(message="loss diverged")
@example(message="déjà vu — ✓")
# Newlines of its own: Windows' text mode wrote "\r\n" for each "\n"
# (found on CI's Windows legs; no other platform can show it).
@example(message="0\n")
@example(message="line one\r\nline two\rthree")
def test_a_fail_soft_cell_keeps_its_whole_traceback(tmp_path, message):
    """A cell that fails under `on_error="nan"` leaves `mushin_error.txt` in
    its dir holding the full traceback, the exception's message included,
    whatever text the message holds.

    Regression: 0.9.0 (78e8386, #109): only `repr(exc)` was kept, in the
    manifest; the traceback was lost."""
    _Raising.message = message
    wd = _fresh(tmp_path)
    _quietly(_Raising().run, x=multirun([1]), working_dir=str(wd), on_error="nan")
    # Bytes decoded, not read_text: a "\r" in the message must not be turned
    # into a newline on the way back.
    raw = (wd / "0" / "mushin_error.txt").read_bytes().decode("utf-8")
    # Its first line names the run that wrote it (`split_error_file`).
    run, text = split_error_file(raw)
    # Written as it is (newline=""), so "\n" on every platform: Windows' text
    # mode once made it "\r\n", the message's own newlines included.
    assert run is not None and raw.startswith(f"mushin run: {run}\n")
    assert text.startswith("Traceback (most recent call last):")
    assert f"ValueError: {message}" in text
    assert "raise ValueError(_Raising.message)" in text


_REAL_WRITE = _resume.write_cell_status


class _Seen(MultiRunMetricsWorkflow):
    seen: list = []

    @staticmethod
    def task(x, mushin_resume=None):
        _Seen.seen.append((x, mushin_resume, _resume.current_resume()))
        return dict(v=float(x))


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=4, unique=True),
    fails=st.lists(st.booleans(), min_size=4, max_size=4),
)
@example(grid=[1, 2], fails=[True, False, False, False])
def test_a_failed_running_write_leaks_no_resume_context(tmp_path, grid, fails):
    """Whichever cells' 'running' record cannot be written, each cell that
    runs sees its own resume context and no other, and once the sweep is
    over no resume context is current.

    Regression: 0.10.0 (313bed0, #118): the context was set before the
    'running' write, so a write that raised left it set, leaking into later
    cells and the caller."""
    failing = {x for x, fail in zip(grid, fails, strict=False) if fail}

    def write(cell_dir, *, status, combo, **kwargs):
        if status == "running" and combo.get("x") in failing:
            raise OSError("disk full")
        return _REAL_WRITE(cell_dir, status=status, combo=combo, **kwargs)

    _Seen.seen = []
    wd = _fresh(tmp_path)
    # Patched for this example alone: the runner looks the writer up in
    # `_resume` at each cell.
    with mock.patch.object(_resume, "write_cell_status", write):
        _quietly(_Seen().run, x=multirun(grid), working_dir=str(wd), on_error="nan")
    assert _resume.current_resume() is None
    assert [x for x, _, _ in _Seen.seen] == [x for x in grid if x not in failing]
    for _, given_rc, current in _Seen.seen:
        assert current is given_rc


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    outcomes=st.lists(
        st.sampled_from(["ok", "fail", "pre_task"]), min_size=3, max_size=3
    ),
    sample=st.none() | st.integers(1, 3),
)
@example(grid=[1, 2], outcomes=["ok", "fail", "ok"], sample=None)
def test_every_record_of_an_attempt_holds_the_project_code_record(
    tmp_path, grid, outcomes, sample
):
    """Whatever ends a cell (completed, failed in its task or `pre_task`,
    left out by `sample=`), its record holds the project-code record (the
    files a resume compares) exactly when an attempt of it ran, from the
    attempt's start.

    Regression: 0.18.0 (#276): only a completed cell's record held it, to
    keep the others small, so a checkpoint that an attempt killed or failed
    under an old module had left could not be told from one of the new, and
    the next attempt was handed it."""
    wd = _fresh(tmp_path)
    _Requeued.plan = dict(zip(grid, outcomes, strict=False))
    _Peeks.running = []
    kwargs = dict(x=multirun(grid), working_dir=str(wd), on_error="nan")
    if sample is not None:
        kwargs["sample"] = sample
    _quietly(_Peeks().run, **kwargs)
    # The 'running' record each task found in its dir while it ran.
    assert all(isinstance(r.get("code_deps"), dict) for r in _Peeks.running)
    for i in range(len(grid)):
        record = read_cell_status(wd / str(i))
        if record["status"] == "skipped":  # no attempt ran
            assert "code_deps" not in record, record
        else:
            assert isinstance(record.get("code_deps"), dict), record


class _Peeks(_Requeued):
    """`_Requeued`, whose task first notes the record its cell has while it
    runs."""

    running: list = []

    @staticmethod
    def task(x):
        _Peeks.running.append(read_cell_status(Path.cwd()))
        return _Requeued.task(x)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    outcomes=st.lists(_outcomes, min_size=3, max_size=3),
    engine=st.sampled_from(["netcdf4", "scipy"]),
)
@example(grid=[1, 2], outcomes=["fail", "ok", "ok"], engine="netcdf4")
def test_a_datasets_failed_and_skipped_cells_survive_a_netcdf_round_trip(
    tmp_path, grid, outcomes, engine
):
    """A fail-soft sweep's dataset, written to netCDF with either engine and
    read back, still names every failed cell in `mushin_failures`, as JSON,
    one cell or many.

    Regression: 0.9.0 (78e8386, #109): the attr was a list of strings, which
    the scipy engine rejects and netCDF4 reads back as a bare string when it
    holds one cell, so `compare_methods` counted its characters."""
    wd = _fresh(tmp_path)
    _Requeued.plan = dict(zip(grid, outcomes, strict=False))
    wf = _Requeued()
    _quietly(wf.run, x=multirun(grid), working_dir=str(wd), on_error="nan")
    path = _fresh(tmp_path) / "sweep.nc"
    wf.to_xarray().to_netcdf(path, engine=engine)
    with xr.open_dataset(path, engine=engine) as back:
        failures = json.loads(back.attrs.get("mushin_failures", "[]"))
    want = [combo_key({"x": x}) for x in grid if _Requeued.plan[x] != "ok"]
    # A list of cells, not a bare string whose characters would be counted.
    assert isinstance(failures, list) and sorted(failures) == sorted(want)
