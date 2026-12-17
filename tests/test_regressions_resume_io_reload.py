# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in reloading a sweep from its directory:
over any sequence of sweeps, resumes, failures, `sample=` and budget skips
into one working_dir, `load_from_dir` gives what the run gave, and both give
what a model of the sweep says; a job that died after Hydra's snapshot, a
config-group axis, a missing config and a reused loader are covered too.

Every sweep here runs on Hydra's in-process launcher, into a fresh directory
under the test's tmp_path."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import sys
import tempfile
import types
import warnings
from collections import UserDict
from dataclasses import dataclass, field
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from omegaconf import OmegaConf

from mushin import multirun
from mushin._resume import STATUS_FILE, read_cell_status
from mushin._sweep_io import MANIFEST_FILE, METRICS_FILE, combo_key
from mushin.workflows import MultiRunMetricsWorkflow

# Sweeps cost a fraction of a second each; an example runs several.
_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


# What each cell's task does in the sweep about to run: set before each run,
# read by the task in the same process (Hydra's local launcher runs jobs
# in-process). One task, so its source (the code fingerprint) never changes.
_PLAN: dict[int, str] = {}
_CALLS: list[int] = []


def _value(x: int) -> float:
    """The metric of cell x: different for every cell, so a value read for
    the wrong cell is seen."""
    return x + 0.5


class _Killed(BaseException):
    """A kill, as the run sees it: no handler in mushin or Hydra catches it,
    so the run stops there, saving nothing more."""


class _Planned(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        _CALLS.append(x)
        outcome = _PLAN[x]
        if outcome == "kill":
            raise _Killed
        if outcome == "fail":
            raise RuntimeError(f"planned failure of x={x}")
        if outcome == "none":
            return None
        return dict(v=_value(x))


_POOL = tuple(range(6))
_OUTCOMES = ("ok", "ok", "none", "fail")


@dataclass
class _Step:
    grid: list[int]
    outcomes: dict[int, str]
    resume: bool = False
    sample: int | None = None
    budget: bool = False


@dataclass
class _Cell:
    """What a cell's directory holds after a run: whose record, its status,
    and its metric (None for a completed cell whose task returned None)."""

    x: int
    status: str
    value: float | None = None


@dataclass
class _Model:
    """The sweep as the docs describe it. Every sweep has the same number of
    cells, so each run rewrites every cell dir (dir i holds job i's cell).
    ``held`` are the results a resume set aside that no dir records
    completed any more (another cell's job took the dir): a later resume
    reuses them too."""

    dirs: list[_Cell] = field(default_factory=list)
    held: dict[int, _Cell] = field(default_factory=dict)

    def run(self, step: _Step) -> list[int]:
        """Apply ``step``; return the cells whose task it calls, in order."""
        n = len(step.grid)
        sampled = None
        if step.sample is not None and step.sample < n:
            # `run`'s documented draw: seeded on (cells, sample, sample_seed),
            # so a later resume can tell which cells were left out.
            rng = random.Random(f"{n}:{step.sample}:0")
            sampled = set(rng.sample(range(n), step.sample))
        # A resume sets aside, and reuses, each cell its prior run
        # completed, wherever the resume's grid puts it, and each an earlier
        # resume set aside that no dir has recorded completed since.
        if step.resume:
            self.held.update({c.x: c for c in self.dirs if c.status == "completed"})
        completed = dict(self.held) if step.resume else {}
        calls, started, new = [], False, []
        for i, x in enumerate(step.grid):
            if sampled is not None and i not in sampled:
                new.append(_Cell(x, "skipped"))
            elif x in completed:
                new.append(_Cell(x, "completed", completed[x].value))
            elif step.budget and started:
                # The first computed cell starts the clock; a budget of a
                # microsecond is then spent, and every later one is skipped.
                new.append(_Cell(x, "skipped"))
            else:
                started = True
                calls.append(x)
                outcome = step.outcomes[x]
                if outcome == "fail":
                    new.append(_Cell(x, "failed"))
                else:
                    value = None if outcome == "none" else _value(x)
                    new.append(_Cell(x, "completed", value))
        self.dirs = new
        # What was set aside goes once a dir records its cell completed.
        self.held = {
            x: c
            for x, c in self.held.items()
            if not any(d.x == x and d.status == "completed" for d in new)
        }
        return calls


@st.composite
def _sweeps(draw, max_steps=4):
    """Sweeps of n cells into one working_dir. A resume may change the grid
    (a=[1,2,3] then a=[3,5,6], #124), keeping any of the earlier values, in
    any order: a value moved later in the grid is read from a dir an earlier
    job of the resume rewrites, unless the resume set it aside first.

    Every sweep has the same n, so each run rewrites every cell dir, which
    the model relies on: a resume reuses the cells its prior run completed,
    in dirs that run wrote."""
    n = draw(st.integers(1, 3))
    steps: list[_Step] = []
    for _ in range(draw(st.integers(1, max_steps))):
        prev = steps[-1].grid if steps else None
        resume = prev is not None and draw(st.booleans())
        if resume:
            pool = draw(st.permutations(sorted(set(_POOL) | set(prev))))
            grid = draw(
                st.lists(st.sampled_from(pool), min_size=n, max_size=n, unique=True)
            )
        else:
            grid = draw(
                st.lists(st.sampled_from(_POOL), min_size=n, max_size=n, unique=True)
            )
        steps.append(
            _Step(
                grid=grid,
                outcomes={x: draw(st.sampled_from(_OUTCOMES)) for x in grid},
                resume=resume,
                # `sample=` with `resume=True` is refused (#140).
                sample=None if resume else draw(st.none() | st.integers(1, n)),
                budget=draw(st.booleans()),
            )
        )
    return steps


def _launch(wd: Path, step: _Step, workflow=_Planned, overrides=()):
    _PLAN.clear()
    _PLAN.update(step.outcomes)
    _CALLS.clear()
    wf = workflow()
    kwargs = dict(x=multirun(step.grid), working_dir=str(wd), on_error="nan")
    if overrides:
        kwargs["overrides"] = list(overrides)
    if step.resume:
        kwargs["resume"] = True
    if step.sample is not None:
        kwargs["sample"] = step.sample
    if step.budget:
        kwargs["max_total_seconds"] = 1e-6
    with warnings.catch_warnings():
        # Failed and skipped cells warn; that is not what is checked here.
        warnings.simplefilter("ignore")
        wf.run(**kwargs)
    return wf


def _seen(wf, grid) -> dict:
    """What a workflow reports for each cell: its metric (NaN when it has
    none), and the cells it records failed and not run."""
    ds = wf.to_xarray()
    values = {
        x: (float(ds["v"].sel(x=x)) if "v" in ds.data_vars else math.nan) for x in grid
    }
    return dict(
        values=values,
        failed={f["combo"] for f in wf.failures},
        skipped={s["combo"] for s in wf.skipped},
        complete=wf.is_complete,
    )


def _expected(model: _Model) -> dict:
    key = lambda c: combo_key({"x": c.x})  # noqa: E731
    return dict(
        values={c.x: c.value if c.value is not None else math.nan for c in model.dirs},
        failed={key(c) for c in model.dirs if c.status == "failed"},
        skipped={key(c) for c in model.dirs if c.status == "skipped"},
        complete=all(c.status == "completed" for c in model.dirs),
    )


def _same_report(got: dict, want: dict) -> bool:
    nan = lambda v: isinstance(v, float) and math.isnan(v)  # noqa: E731
    return (
        got["values"].keys() == want["values"].keys()
        and all(
            (nan(got["values"][x]) and nan(want["values"][x]))
            or got["values"][x] == want["values"][x]
            for x in got["values"]
        )
        and got["failed"] == want["failed"]
        and got["skipped"] == want["skipped"]
        and got["complete"] == want["complete"]
    )


def _check_dirs(wd: Path, model: _Model) -> None:
    """Each cell dir describes its own cell: its record names the cell and
    its status, and it holds a metrics file exactly when that cell completed
    with metrics, holding that cell's metric."""
    for i, cell in enumerate(model.dirs):
        d = wd / str(i)
        record = read_cell_status(d)
        assert record is not None and record["combo"] == {"x": cell.x}, (i, record)
        assert record["status"] == cell.status, (i, record, cell)
        metrics = d / METRICS_FILE
        if cell.status == "completed" and cell.value is not None:
            assert json.loads(metrics.read_text())["v"] == cell.value, (i, cell)
        else:
            assert not metrics.exists(), (i, cell, metrics.read_text())


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(steps=_sweeps())
@example(  # #360: an earlier sweep's metrics in a cell whose task returns None
    steps=[_Step([1], {1: "ok"}), _Step([2], {2: "none"})]
)
@example(  # #374: a completed cell whose task returned None, reloaded
    steps=[_Step([1, 2], {1: "ok", 2: "none"})]
)
@example(  # #145: a fail-soft, sampled and budget-skipped sweep, reloaded
    steps=[_Step([1, 2, 3], {1: "ok", 2: "fail", 3: "ok"}, sample=2, budget=True)]
)
@example(  # #145: a failing cell drops the metrics of an earlier success
    steps=[_Step([1, 2], {1: "ok", 2: "ok"}), _Step([1, 2], {1: "fail", 2: "ok"})]
)
@example(  # #124: a resume reusing dirs a prior sweep filled with other cells
    steps=[
        _Step([1, 2, 3], {1: "ok", 2: "ok", 3: "ok"}),
        _Step([3, 5, 4], {3: "fail", 5: "ok", 4: "ok"}, resume=True),
    ]
)
@example(  # a resume that moves every completed cell later in the grid
    steps=[
        _Step([1, 2], {1: "ok", 2: "none"}),
        _Step([5, 1], {5: "ok", 1: "fail"}, resume=True),
        _Step([2, 5], {2: "fail", 5: "fail"}, resume=True),
    ]
)
@example(  # #388: a resume reuses a completed cell whose task returned None
    steps=[
        _Step([1, 2], {1: "ok", 2: "none"}),
        _Step([1, 2], {1: "fail", 2: "fail"}, resume=True),
    ]
)
@example(  # #254: a reloaded sweep reports its failed and skipped cells
    steps=[_Step([1, 2, 3], {1: "ok", 2: "fail", 3: "ok"}, budget=True)]
)
@example(  # a resume leaves cells out, whose dirs other cells take; a later
    # resume brings them back, and reuses what the first set aside (R03)
    steps=[
        _Step([1, 2], {1: "ok", 2: "ok"}),
        _Step([3, 4], {3: "ok", 4: "fail"}, resume=True),
        _Step([4, 1], {4: "ok", 1: "fail"}, resume=True),
    ]
)
def test_a_reload_gives_what_the_run_gave_over_any_sequence_of_sweeps(tmp_path, steps):
    """Over any sequence of sweeps of one grid size into one working_dir
    (fresh runs and resumes, cells that complete, return None or fail, cells
    `sample=` leaves out or past the budget), every run calls exactly the
    cells it must compute, its cell dirs each describe their own cell, and
    its dataset, failures, skipped cells and completeness equal the model's;
    so does a reload of the directory with `load_from_dir`.

    A resume never loses a completed result: one it set aside stays until a
    dir records its cell completed again.

    Regression: 0.20.0 (f88fe4f, #360): an earlier sweep's metrics stayed in
    a cell whose task returned None, and a reload took them. Regression:
    0.20.0 (853c3e7, #374): a reload raised FileNotFoundError for a cell whose
    task returned None. Regression: 0.20.0 (af2033e, #388): a resume re-ran
    such a cell. Regression: 0.16.0 (9b59420, #254): a reload reported no
    failed or skipped cell. Regression: 0.10.1 (b0ae7e0, #145): a reload of a
    fail-soft, sampled or budget-skipped sweep raised or took a stale metrics
    file, and a failing cell kept an earlier success's. Regression: 0.10.0
    (d6674b3, #124): a resume that reused a cell left the job dir's earlier
    metrics, and a reload keyed them under the reused cell."""
    wd = _fresh(tmp_path)
    model = _Model()
    for step in steps:
        wf = _launch(wd, step)
        calls = model.run(step)
        want = _expected(model)
        assert _CALLS == calls, (step, _CALLS, calls)
        assert _same_report(_seen(wf, step.grid), want), (step, _seen(wf, step.grid))
        _check_dirs(wd, model)
        back = _Planned().load_from_dir(wd, METRICS_FILE)
        assert _same_report(_seen(back, step.grid), want), (
            step,
            _seen(back, step.grid),
        )


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 10))
@given(
    grid=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
    added=st.lists(st.sampled_from(range(10, 13)), min_size=1, max_size=2, unique=True),
    order=st.randoms(use_true_random=False),
)
@example(grid=[1, 2, 3], added=[10], order=random.Random(0))
def test_a_resume_reuses_every_completed_cell_wherever_the_grid_moves_it(
    tmp_path, grid, added, order
):
    """A resume whose grid adds values to an axis and reorders it, so that
    every completed cell may land in a dir another cell's job writes first,
    runs only the added cells: the completed ones are reused, whatever their
    new positions, each with its own result, and nothing is left set aside
    once the run has saved its manifest.

    Regression: unreleased (found by the property above): a resume read a
    completed cell's result from the dir its record was in, but ran its
    cells in grid order, each job writing its 'running' record into its own
    dir first; a completed cell moved later in the grid (a value prepended
    to an axis) found its dir rewritten, and was re-run with a false
    'completed under a different config' warning."""
    wd = _fresh(tmp_path)
    _launch(wd, _Step(grid, {x: "ok" for x in grid}))
    resumed = [*added, *grid]
    order.shuffle(resumed)
    wf = _launch(wd, _Step(resumed, {x: "ok" for x in resumed}, resume=True))
    assert sorted(_CALLS) == sorted(added)
    assert _seen(wf, resumed)["values"] == {x: _value(x) for x in resumed}
    assert not (wd / ".mushin").exists()


# Where a resume can be killed while it has completed cells set aside: in a
# job of its own (one that computes), while the driver sets them aside,
# before any file write of the run (a record, a metrics file, the manifest:
# between a reused cell's metrics file and its record, say), and after the
# run saved its manifest but before the entries went. `_atomic_write_text`
# is the one function every record, metrics file and manifest is written by.
_KILL_POINTS = st.sampled_from(["job", "set_aside", "write", "clear_displaced"])
_KILLED_AT = {"set_aside": "set_aside", "write": "_atomic_write_text"}


def _completed_on_disk(wd: Path, x: int) -> bool:
    """Whether a cell dir of ``wd`` holds a completed record of cell x."""
    return any(
        (record := read_cell_status(d)) is not None
        and record.get("status") == "completed"
        and record.get("combo") == {"x": x}
        for d in wd.iterdir()
        if d.name.isdigit()
    )


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 10))
@given(
    grid=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
    added=st.lists(st.sampled_from(range(10, 13)), min_size=1, max_size=2, unique=True),
    order=st.randoms(use_true_random=False),
    point=_KILL_POINTS,
    nth=st.integers(0, 16),
)
@example(grid=[1, 2], added=[10], order=random.Random(0), point="job", nth=0)
# R02: x=1 moves into dir 1, which holds x=2's record; the resume is killed
# between the files of x=1's reuse there (its grid stays [10, 1, 2]).
@example(grid=[1, 2], added=[10], order=random.Random(5), point="write", nth=4)
@example(grid=[1, 2], added=[10], order=random.Random(5), point="write", nth=5)
def test_a_resume_killed_with_cells_set_aside_loses_none_of_them(
    tmp_path, monkeypatch, grid, added, order, point, nth
):
    """A resume that moves completed cells in the grid, killed at any point
    while it holds them set aside (in a job, while setting them aside,
    before any of its file writes, or after saving its manifest), loses none
    of them and gives none another's result: the next resume of the same
    grid runs only the added cells that did not complete before the kill,
    gives every cell its own result, and leaves nothing set aside once it
    has saved its manifest.

    Regression: unreleased (R02): a kill between a reused cell's metrics
    file and its record, in a dir that held another cell's completed record,
    left that record beside the reused cell's metrics; the next resume set
    them aside over the other cell's good entry, and reused them as that
    cell's result, for that run and every reload after it."""
    from mushin import _sweep_io

    wd = _fresh(tmp_path)
    _launch(wd, _Step(grid, {x: "ok" for x in grid}))
    resumed = [*added, *grid]
    order.shuffle(resumed)
    plan = {x: "ok" for x in resumed}
    calls_before = 0  # calls of the killed function before the kill
    if point == "job":
        killed = [x for x in resumed if x in added][min(nth, len(added) - 1)]
        plan[killed] = "kill"
    else:
        name = _KILLED_AT.get(point, point)
        real = getattr(_sweep_io, name)

        def kill_at_nth(*args, **kwargs):
            nonlocal calls_before
            if calls_before >= nth:
                raise _Killed
            calls_before += 1
            return real(*args, **kwargs)

        monkeypatch.setattr(_sweep_io, name, kill_at_nth)
    killed_run = _Step(resumed, plan, resume=True)
    try:
        _launch(wd, killed_run)
    except _Killed:
        pass
    monkeypatch.undo()
    # The added cells the killed run completed, as its dirs record them.
    done = [x for x in added if _completed_on_disk(wd, x)]

    _launch(wd, _Step(resumed, {x: "ok" for x in resumed}, resume=True))
    assert sorted(_CALLS) == sorted(x for x in added if x not in done)
    back = _Planned().load_from_dir(wd, METRICS_FILE)
    assert _seen(back, resumed)["values"] == {x: _value(x) for x in resumed}
    assert not (wd / ".mushin").exists()


# --------------------------------------------------------------------------
# A job that died after Hydra's snapshot, before its first record (#362).


def _files(d: Path) -> dict[str, bytes]:
    return {
        name: (d / name).read_bytes()
        for name in (STATUS_FILE, METRICS_FILE)
        if (d / name).exists()
    }


def _older_than(path: Path, files: list[Path]) -> None:
    """Give ``files`` a time a second before ``path``'s: written earlier."""
    t = path.stat().st_mtime_ns - 10**9
    for f in files:
        os.utime(f, ns=(t, t))


@st.composite
def _two_grids(draw):
    """Two grids of one size, and a non-empty set of cell positions."""
    n = draw(st.integers(1, 3))
    grid = st.lists(st.sampled_from(_POOL), min_size=n, max_size=n, unique=True)
    return draw(grid), draw(grid), draw(st.sets(st.integers(0, n - 1), min_size=1))


def _newer_than(path: Path, files: list[Path]) -> None:
    """Give ``files`` a time a second after ``path``'s, as a copy that does
    not keep file times (``cp -r``) can, when it copies them after it."""
    t = path.stat().st_mtime_ns + 10**9
    for f in files:
        os.utime(f, ns=(t, t))


def test_a_dir_keyed_by_its_record_gives_that_cell_its_metrics(tmp_path):
    """The latest run's completed record beside an earlier run's Hydra
    snapshot (a config of another cell), the record the newer: the dir holds
    the cell its record names, by the one judgement every reader takes
    (`judge_record`), so a reload gives that cell the dir's metrics, as
    `show` lists it, and counts it run, never NaN and run at once.

    Regression: unreleased (R09): the reload counted the record's cell as
    run, but keyed the dir's metrics by the snapshot's config, so the cell
    read NaN while the sweep read complete."""
    import mushin

    wd = _fresh(tmp_path)
    _launch(wd, _Step([1, 2], {1: "ok", 2: "ok"}))
    earlier = wd.parent / f"{wd.name}-hydra"
    shutil.copytree(wd / "1" / ".hydra", earlier)
    _launch(wd, _Step([3, 4], {3: "ok", 4: "ok"}))
    shutil.rmtree(wd / "1" / ".hydra")
    shutil.copytree(earlier, wd / "1" / ".hydra")
    _newer_than(wd / "1" / ".hydra" / "hydra.yaml", [wd / "1" / STATUS_FILE])

    back = _Planned().load_from_dir(wd, METRICS_FILE)
    got = _seen(back, [3, 4])
    assert got["values"] == {3: _value(3), 4: _value(4)}, got
    assert got["skipped"] == set() and got["failed"] == set() and got["complete"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        rows = mushin.show(wd).rows
    assert {r["x"]: r["v"] for r in rows} == {3: _value(3), 4: _value(4)}
    # The MCP server never pairs the snapshot's config (x=2) with the
    # record's metrics (x=4's): they are different cells.
    served = _mcp_pairs(wd)
    if served is not None:
        assert served == {(3, _value(3))}, served


def test_the_mcp_server_says_whose_config_a_dir_keyed_by_its_record_pairs(
    tmp_path,
):
    """The latest run's completed record of a cell beside an earlier run's
    snapshot of the same cell (a driver that could not replace it): the MCP
    server pairs that config with the record's metrics, as `show` lists the
    cell, and its `errors` say, under the config, that the config is the
    earlier run's snapshot, compared with the record on the swept values
    alone, so its other values may differ.

    Regression: unreleased (J1): the pairing was served without saying so."""
    try:
        from mushin.mcp import server
    except ImportError:
        pytest.skip("the `mcp` extra is not installed")
    from mushin._resume import snapshot_run_stamp

    wd = _fresh(tmp_path)
    _launch(wd, _Step([1, 2], {1: "ok", 2: "ok"}))
    earlier = wd.parent / f"{wd.name}-hydra"
    shutil.copytree(wd / "1" / ".hydra", earlier)
    _launch(wd, _Step([1, 2], {1: "ok", 2: "ok"}))
    latest = read_cell_status(wd / "1")["run_id"]
    shutil.rmtree(wd / "1" / ".hydra")
    shutil.copytree(earlier, wd / "1" / ".hydra")
    _newer_than(wd / "1" / ".hydra" / "hydra.yaml", [wd / "1" / STATUS_FILE])
    stamp = snapshot_run_stamp(wd / "1" / ".hydra" / "hydra.yaml")
    assert stamp is not None and stamp != latest

    assert _mcp_pairs(wd) == {(1, _value(1)), (2, _value(2))}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = {int(r.cfg.x): r for r in server._load_runs(wd)}
    note = runs[2].errors[".hydra/config.yaml"]
    assert repr(stamp) in note and repr(latest) in note, note
    assert "may differ" in note
    assert ".hydra/config.yaml" not in runs[1].errors


#: A run whose jobs write no Hydra snapshot: a dir it reuses keeps the one
#: an earlier run wrote there, perhaps of another cell, beside its record.
_NO_SNAPSHOT = ("hydra.output_subdir=null",)


def test_a_later_run_leaves_a_record_beside_another_cells_snapshot_unpaired(
    tmp_path,
):
    """A run with `hydra.output_subdir=null` over a reordered grid leaves its
    record of x=1 in dir 1 beside the first run's snapshot of x=2. The MCP
    server serves that config without the record's metrics, saying they are
    another cell's, and still does after a third run that rewrites only dir
    0: a later run changes neither file, so not whose cell dir 1 holds.

    Regression: unreleased (K1): a record beside another run's snapshot was
    keyed by the cell it names only while its run was the latest, so after
    the third run the server served x=2's config with x=1's metrics."""
    try:
        from mushin.mcp import server
    except ImportError:
        pytest.skip("the `mcp` extra is not installed")

    def served() -> dict:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return {int(r.cfg.x): r for r in server._load_runs(wd)}

    wd = _fresh(tmp_path)
    _launch(wd, _Step([1, 2], {1: "ok", 2: "ok"}))
    _launch(wd, _Step([2, 1], {1: "ok", 2: "ok"}), overrides=_NO_SNAPSHOT)
    assert read_cell_status(wd / "1")["combo"] == {"x": 1}
    for later in (None, [3]):
        if later is not None:
            _launch(wd, _Step(later, {x: "ok" for x in later}))
        runs = served()
        assert set(runs) == ({1, 2} if later is None else {3, 2}), runs
        dir_1 = runs[2]
        assert "mushin_metrics" not in dir_1.metrics, (later, dir_1.metrics)
        assert "of another cell" in dir_1.errors[METRICS_FILE], dir_1.errors


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 15))
@given(
    runs=st.lists(
        st.tuples(
            st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
            st.booleans(),  # the run writes no snapshot (`_NO_SNAPSHOT`)
        ),
        min_size=1,
        max_size=3,
    )
)
@example(runs=[([1, 2], False), ([2, 1], True), ([3], False)])  # K1
@example(runs=[([1, 2], False), ([2, 1], True), ([1, 2], True)])
def test_the_mcp_server_pairs_a_config_only_with_its_own_cells_metrics(tmp_path, runs):
    """Run any sweeps into one working_dir, any of them writing no Hydra
    snapshot: after each run, the MCP server serves a run's metrics only
    with the config of the cell that computed them, and a run it serves
    without its metrics file says why, whichever run is the latest.

    Regression: unreleased (K1): see the test above."""
    try:
        from mushin.mcp import server
    except ImportError:
        pytest.skip("the `mcp` extra is not installed")
    wd = _fresh(tmp_path)
    for grid, bare in runs:
        step = _Step(grid, {x: "ok" for x in grid})
        _launch(wd, step, overrides=_NO_SNAPSHOT if bare else ())
        if not any(wd.glob("*/.hydra")):
            continue  # no snapshot yet: the server finds no run to serve
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            served = server._load_runs(wd)
        for r in served:
            if "mushin_metrics" in r.metrics:
                assert r.metrics["mushin_metrics"]["v"] == _value(int(r.cfg.x))
            else:
                assert METRICS_FILE in r.errors, (r.cfg, r.errors)


def _mcp_pairs(wd: Path) -> set | None:
    """The (x, v) pairs the MCP server serves for ``wd``'s runs: each run's
    config with its metrics (None without the `mcp` extra)."""
    try:
        from mushin.mcp import server
    except ImportError:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        runs = server._load_runs(wd)
    return {
        (int(r.cfg.x), r.metrics["mushin_metrics"]["v"])
        for r in runs
        if "mushin_metrics" in r.metrics
    }


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(case=_two_grids(), copied=st.booleans(), unnamed=st.booleans())
@example(case=([1], [2], {0}), copied=False, unnamed=False)  # another cell's
@example(case=([1, 2], [1, 2], {1}), copied=False, unnamed=False)  # earlier
@example(case=([1, 2], [3, 4], {1}), copied=True, unnamed=False)  # R09
@example(case=([1, 2], [1, 2], {1}), copied=True, unnamed=False)
@example(case=([1, 2], [3, 4], {1}), copied=True, unnamed=True)  # E2
@example(case=([1, 2], [1, 2], {1}), copied=True, unnamed=True)
def test_a_cell_whose_job_died_after_its_snapshot_reloads_as_not_run(
    tmp_path, case, copied, unnamed
):
    """In a working_dir a second sweep reused, a cell whose job died after
    Hydra wrote its snapshot and before the cell recorded anything (the
    earlier sweep's record and metrics still there, older than the
    snapshot, or newer, as a copy of the sweep that did not keep file
    times leaves them) reloads as NaN and not run, while every other cell
    keeps its result; `show` lists the same cells of the latest run, with
    the same values, and the earlier record, when it is the newer, as a row
    of another run (as it lists a late job's record), never the latest
    run's, while `best`, `diff` and the export read the latest run's cells
    alone. So too when the earlier sweep's record names no run, as one of a
    mushin from before runs were named does (``unnamed``): the latest run
    stamps every record it writes.

    Regression: 0.20.0 (a839f9f, #362): the reload took the earlier sweep's
    record and metrics as the dead cell's, keyed under its config.
    Regression: unreleased (R09): copied without file times, the reload
    gave the dead cell the earlier record's metrics, and when that record
    was another cell's listed the dead cell as not run in the same breath,
    while `show` listed the earlier sweep's cell as the latest run's.
    Regression: unreleased (E2): the same, for an earlier record that names
    no run, which was judged by its age alone. Regression: unreleased (N-A):
    the MCP server judged the record by its age alone, so a copy without
    file times served the dead cell's config with the earlier record's
    metrics. Regression: unreleased (L4): `best`, `diff` and the export took
    the newer earlier record for one of the latest run's cells."""
    import mushin
    from mushin import export

    first, second, dead = case
    n = len(first)
    wd = _fresh(tmp_path)
    _launch(wd, _Step(first, {x: "ok" for x in first}))
    if unnamed:
        # The earlier sweep's records as a mushin from before run ids wrote
        # them: no run named.
        for i in range(n):
            record = read_cell_status(wd / str(i))
            record.pop("run_id", None)
            (wd / str(i) / STATUS_FILE).write_text(json.dumps(record))
    earlier = {i: _files(wd / str(i)) for i in range(n)}
    manifest = (wd / MANIFEST_FILE).read_bytes()
    _launch(wd, _Step(second, {x: "ok" for x in second}))

    # The driver was killed too, so the manifest is the earlier sweep's.
    (wd / MANIFEST_FILE).write_bytes(manifest)
    for i in dead:
        d = wd / str(i)
        for name in (STATUS_FILE, METRICS_FILE):
            (d / name).unlink(missing_ok=True)
        for name, content in earlier[i].items():
            (d / name).write_bytes(content)
        age = _newer_than if copied else _older_than
        age(d / ".hydra" / "hydra.yaml", [d / n_ for n_ in earlier[i]])
    _older_than(wd / "0" / ".hydra" / "hydra.yaml", [wd / MANIFEST_FILE])

    back = _Planned().load_from_dir(wd, METRICS_FILE)
    got = _seen(back, second)
    for i, x in enumerate(second):
        if i in dead:
            assert math.isnan(got["values"][x]), (i, x, got)
            assert combo_key({"x": x}) in got["skipped"]
        else:
            assert got["values"][x] == _value(x), (i, x, got)
    assert got["failed"] == set()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
    late = [first[i] for i in dead] if copied else []
    assert sorted((r["x"], r["v"]) for r in shown.rows) == sorted(
        [(x, _value(x)) for i, x in enumerate(second) if i not in dead]
        + [(x, _value(x)) for x in late]
    )
    assert shown.progress.earlier == len(late)
    assert shown.progress.completed == len(second) - len(dead)
    # The earlier record is labelled another run's, in a `run` column only
    # then; `best`, `diff` and the export read the latest run's cells
    # alone, as a reload does (L4).
    assert any("run" in r for r in shown.rows) == bool(late)
    live = {x: _value(x) for i, x in enumerate(second) if i not in dead}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        compared = mushin.diff(wd, wd)
        exported = export.table(wd).splitlines()[1:]
        try:
            top = mushin.best(wd, "v").value
        except ValueError:  # no completed cell
            top = None
    assert sorted(r["x"] for r in compared.rows) == sorted(live)
    assert sorted(exported) == sorted(f"{x},completed,{v}" for x, v in live.items())
    assert top == (max(live.values()) if live else None)
    # The MCP server serves the same cells of the latest run with the same
    # values, a reload's, and never pairs a dead cell's config with the
    # earlier record beside it.
    served = _mcp_pairs(wd)
    if served is not None:
        assert served == set(live.items()), served


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
    outcomes=st.lists(st.sampled_from(_OUTCOMES), min_size=3, max_size=3),
)
def test_a_sweep_copied_without_its_files_times_reloads_every_result(
    tmp_path, grid, outcomes
):
    """A sweep copied without its files' times (every record now older than
    its snapshot) reloads as it ran: the records name the run their
    snapshots do, so none is taken for an earlier run's.

    Regression: 0.20.0 (a839f9f, #362): the guard is by the run each file
    names, not by age alone, which would drop every result of such a copy."""
    wd = _fresh(tmp_path)
    step = _Step(grid, dict(zip(grid, outcomes, strict=False)))
    wf = _launch(wd, step)
    copy = _fresh(tmp_path) / "copy"
    shutil.copytree(wd, copy)  # copy2 keeps times; set them as a copy may not
    for i in range(len(grid)):
        d = copy / str(i)
        _older_than(
            d / ".hydra" / "hydra.yaml", [p for p in d.iterdir() if p.is_file()]
        )
    back = _Planned().load_from_dir(copy, METRICS_FILE)
    assert _same_report(_seen(back, grid), _seen(wf, grid))


# --------------------------------------------------------------------------
# Config-group axes, a missing config, a reused loader, Mapping results.

_option_names = st.from_regex(r"[a-z][a-z0-9_]{0,5}", fullmatch=True).filter(
    lambda s: s not in {"true", "false", "null", "yes", "no", "on", "off", "nan", "inf"}
)


@pytest.mark.config_group("model")
@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    widths=st.dictionaries(_option_names, st.integers(1, 99), min_size=1, max_size=3),
    seeds=st.lists(st.integers(0, 9), min_size=1, max_size=2, unique=True),
    legacy=st.booleans(),
)
@example(widths={"small": 4, "big": 8}, seeds=[0], legacy=False)
@example(widths={"small": 4, "big": 8}, seeds=[0, 1], legacy=True)
def test_a_config_group_sweep_reloads_as_it_ran(
    tmp_path, restore_config_group, widths, seeds, legacy
):
    """A sweep over a config group's options (and a value axis) reloads with
    the values it ran with, keyed by option name: from the cells' records,
    and from each cell's hydra.yaml for a sweep whose records predate the
    choices being recorded there.

    Regression: 0.10.1 (b0ae7e0, #145): load_from_dir did not recover each
    cell's config-group choice, so a finished group sweep reloaded all-NaN."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    cs = ConfigStore.instance()
    # Stored afresh in each example, which Hypothesis runs several of within
    # the one test: a name stored again warns on Hydra 1.4 (raises under
    # HYDRA_DEPRECATION_WARNINGS_AS_ERRORS, and on Hydra 1.5).
    cs.repo.pop("model", None)
    for name, width in widths.items():
        cs.store(group="model", name=name, node={"width": width})

    class Grouped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(model, seed):
            return dict(w=float(model["width"]) + seed / 100)

    wd = _fresh(tmp_path)
    wf = Grouped(make_config(model=None, seed=0))
    wf.run(working_dir=str(wd), model=multirun(list(widths)), seed=multirun(seeds))
    if legacy:
        for record in wd.glob(f"*/{STATUS_FILE}"):
            data = json.loads(record.read_text())
            data.pop("job_num", None), data.pop("choices", None)
            record.write_text(json.dumps(data))
    back = Grouped(make_config(model=None, seed=0)).load_from_dir(wd, METRICS_FILE)
    ds = back.to_xarray()
    for name, width in widths.items():
        for seed in seeds:
            got = float(ds["w"].sel(model=name, seed=seed))
            assert got == width + seed / 100, (name, seed, got)
    assert back.is_complete


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(case=_two_grids())
@example(case=([1, 2], [1, 2], {1}))
def test_a_cell_without_its_config_is_reported_as_a_missing_file(tmp_path, case):
    """A reload of a sweep any of whose cells lost its `.hydra/config.yaml`,
    and its status record, raises FileNotFoundError naming a lost file,
    under `python -O` too. (A cell whose record stands is read by it, #465.)

    Regression: 0.10.0 (313bed0, #118): a bare assert stood in for the
    check, an AssertionError (and nothing at all under -O)."""
    grid, _, lost = case
    wd = _fresh(tmp_path)
    _launch(wd, _Step(grid, {x: "ok" for x in grid}))
    for i in lost:
        (wd / str(i) / ".hydra" / "config.yaml").unlink()
        (wd / str(i) / STATUS_FILE).unlink()
    with pytest.raises(FileNotFoundError) as raised:
        _Planned().load_from_dir(wd, METRICS_FILE)
    assert any(f"{os.sep}{i}{os.sep}.hydra" in str(raised.value) for i in lost)


class _TwoAxes(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, y):
        return dict(v=x * 10.0 + y)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    first=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
    second=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
    ys=st.lists(st.integers(0, 3), min_size=1, max_size=2, unique=True),
)
@example(first=[0, 1, 2], second=[3], ys=[0, 1])
def test_a_loader_reused_for_another_sweep_reads_it_as_a_fresh_one_does(
    tmp_path, first, second, ys
):
    """One workflow object that loads a sweep, then another (a different
    grid, a different axis), gives the second's dataset exactly as a fresh
    object loading only the second does.

    Regression: 0.4.0 (cf10162, #49): load_from_dir kept the overrides it had
    memoized from the first directory, so the second loaded with the first's
    grid."""
    a, b = _fresh(tmp_path), _fresh(tmp_path)
    _launch(a, _Step(first, {x: "ok" for x in first}))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _TwoAxes().run(x=multirun(second), y=multirun(ys), working_dir=str(b))
    reused = _TwoAxes()
    reused.load_from_dir(a, METRICS_FILE).to_xarray()
    got = reused.load_from_dir(b, METRICS_FILE).to_xarray()
    want = _TwoAxes().load_from_dir(b, METRICS_FILE).to_xarray()
    assert got.identical(want), (got, want)


_mappings = st.sampled_from([dict, UserDict, types.MappingProxyType, OmegaConf.create])


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    wrap=_mappings,
    grid=st.lists(st.sampled_from(_POOL), min_size=1, max_size=3, unique=True),
)
@example(wrap=UserDict, grid=[1, 2])
def test_any_mapping_a_task_returns_reloads_as_its_metrics(tmp_path, wrap, grid):
    """Whatever Mapping a task returns as its metrics (a dict, a UserDict, a
    MappingProxyType, a DictConfig), its cell writes a metrics file, and a
    reload gives the values the run gave.

    Regression: 0.20.0 (c3b578c, #387): only a dict was written, so a reload
    raised FileNotFoundError for a sweep the run had finished."""

    class Wrapped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return wrap({"v": _value(x), "nested": {"w": float(x)}})

    wd = _fresh(tmp_path)
    wf = Wrapped()
    wf.run(x=multirun(grid), working_dir=str(wd))
    back = Wrapped().load_from_dir(wd, METRICS_FILE)
    assert _same_report(_seen(back, grid), _seen(wf, grid))
    assert all(back.to_xarray()["v"].sel(x=x) == _value(x) for x in grid)


class _FailsOnOdd(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        if a % 2:
            raise RuntimeError("odd")
        return dict(v=float(a))


def _failed_and_dirs(wf):
    """The failures' cells and dirs, and each cell's dir, as the dataset
    names it, of a run or a reload."""
    ds = wf.to_xarray(include_working_subdirs_as_data_var=True)
    return (
        ds.attrs["mushin_failures"],
        [(f["combo"], f["working_dir"]) for f in wf.failures],
        ds["working_subdir"].values.tolist(),
        str(wf.working_dir),
    )


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_working_dir_through_a_symlink_names_each_dir_alike(tmp_path):
    """A working_dir reached through a symlink (a cluster's /scratch link,
    macOS's /tmp): the run names each cell's dir as its reload does, by the
    path the link leads to, as both name the sweep's `working_dir`.

    Regression: the run's `working_subdir` and failures named each dir by
    the link, and its reload by the path the link leads to."""
    real = tmp_path / "real"
    real.mkdir()
    (tmp_path / "link").symlink_to(real, target_is_directory=True)
    wd = tmp_path / "link" / "sweep"
    wf = _FailsOnOdd()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the failed cell's warning
        wf.run(a=multirun([1, 2]), working_dir=str(wd), on_error="nan")
    back = _FailsOnOdd().load_from_dir(wd, METRICS_FILE)
    assert _failed_and_dirs(wf) == _failed_and_dirs(back)
    assert str(wf.working_dir) == str(wd.resolve())


def test_a_shuffled_sweep_lists_its_failures_in_grid_order(tmp_path, monkeypatch):
    """Hydra runs a `shuffle()` sweep's jobs in a random order (reversed
    here): the run lists its failures in the grid's order, as its reload
    and its dataset do.

    Regression: the run listed them in the order its jobs ran, so its
    ``mushin_failures`` and its reload's named the same cells in two
    orders."""
    import hydra.core.override_parser.types as override_types

    monkeypatch.setattr(override_types, "shuffle", lambda cells: cells.reverse())
    wd = _fresh(tmp_path)
    wf = _FailsOnOdd()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the failed cells' warning
        wf.run(overrides=["+a=shuffle(1,2,3,4)"], working_dir=str(wd), on_error="nan")
    assert [cfg.a for cfg in wf.cfgs] == [4, 3, 2, 1]  # the jobs ran reversed
    back = _FailsOnOdd().load_from_dir(wd, METRICS_FILE)
    assert _failed_and_dirs(wf) == _failed_and_dirs(back)
    assert json.loads(wf.to_xarray().attrs["mushin_failures"]) == ["a=1", "a=3"]
