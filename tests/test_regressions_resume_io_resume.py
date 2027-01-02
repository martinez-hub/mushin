# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in a resume's and a cache's reuse decisions:
the config and task-code fingerprints, a changed grid shape, a `cache_dir`
spelled relative, and `sample=` with `resume=True`. What a failing cell
leaves behind is in ``test_regressions_resume_io_failures.py``.

Every sweep here runs on Hydra's in-process launcher, into a fresh directory
under the test's tmp_path."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import tempfile
import textwrap
import types
import uuid
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import _resume, multirun
from mushin._resume import STATUS_FILE, read_cell_status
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


def _values(wf, name="v", **sel) -> list[float]:
    da = wf.to_xarray()[name]
    return [float(v) for v in (da.sel(**sel) if sel else da).values.ravel()]


# --------------------------------------------------------------------------
# The config fingerprint (#111), and keeping it through a reuse (#400).

_CALLS: list = []
_UNSET = "MUSHIN_REGRESS_UNSET_VARIABLE"


class _ByLr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        _CALLS.append((x, lr))
        return dict(v=float(lr) + x / 100)


# A fixed lr, or one whose interpolation cannot be resolved (its variable is
# unset), so the resume has no config fingerprint of its own.
_lrs = st.sampled_from([0.1, 0.2, 0.3, None])


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=2, unique=True),
    first=st.sampled_from([0.1, 0.2, 0.3]),
    resumes=st.lists(_lrs, min_size=1, max_size=4),
)
@example(grid=[1], first=0.1, resumes=[0.2])  # a changed non-swept value
@example(grid=[1], first=0.1, resumes=[None, 0.1])  # #396; the failed run kept 0.1
@example(grid=[1], first=0.1, resumes=[None, 0.2])
def test_a_resume_reuses_a_cell_only_under_the_config_that_computed_it(
    tmp_path, monkeypatch, grid, first, resumes
):
    """Over any sequence of resumes under changed, unchanged or unresolvable
    configs, a completed cell is reused exactly when the config that
    computed it is the resume's, and otherwise runs: under a config that
    cannot be resolved it runs and fails (its task cannot resolve it
    either), with a warning that it was not reused, and its earlier result
    stays set aside, so a later resume under the config that computed it
    reuses it; the dataset always holds the result of the last config, or
    NaN where that config failed.

    Regression: 0.9.0 (5cb4062, #111): a resume reused a cell whose
    non-swept config had changed, mixing two configs in one dataset.
    Regression: 0.20.0 (d578aaf, #400): a reuse under an unresolvable config
    dropped the cell's fingerprint, and the next resume under another config
    reused it unchecked. Regression: unreleased (E-core-04): a resume under
    an unresolvable config reused the cell in silence, a result its config
    could not be checked against."""
    monkeypatch.delenv(_UNSET, raising=False)
    wd = str(_fresh(tmp_path))
    computed = first  # the lr of the cells' last result, kept through failures
    _CALLS.clear()
    _quietly(_ByLr().run, x=multirun(grid), lr=first, working_dir=wd)
    for lr in resumes:
        _CALLS.clear()
        wf = _ByLr()
        given_lr = lr if lr is not None else "${oc.env:" + _UNSET + "}"
        said = _quietly(
            wf.run,
            x=multirun(grid),
            lr=given_lr,
            working_dir=wd,
            resume=True,
            on_error="nan",
        )
        if lr is None:
            assert _CALLS == []  # the cells ran, and failed resolving lr
            assert all(math.isnan(v) for v in _all_values(wf, len(grid)))
            assert any("its config could not be resolved" in m for m in said)
            continue
        rerun = lr != computed
        assert _CALLS == ([(x, lr) for x in grid] if rerun else []), (lr, computed)
        computed = lr
        assert _values(wf) == [computed + x / 100 for x in grid], (lr, computed)


def _all_values(wf, n: int, name="v") -> list[float]:
    """`_values`, NaN for every cell when no cell gave the variable."""
    ds = wf.to_xarray()
    return _values(wf, name) if name in ds.data_vars else [math.nan] * n


_SOURCE = """
CALLS = []


def task(x):
    CALLS.append(x)
    {comment}
    return dict(v=x * {scale} + {shift})
"""

_versions = st.tuples(
    st.integers(1, 3),  # scale
    st.integers(0, 2),  # shift
    st.sampled_from(["pass", "# tuned", "pass  # same result"]),
)


def _task_module(where: Path, version, name: str) -> types.ModuleType:
    """The module ``name`` defining `task` at the given version, imported from
    its own file (the task's source is what its fingerprint reads)."""
    scale, shift, comment = version
    file = _fresh(where) / f"{name}.py"
    file.write_text(
        textwrap.dedent(_SOURCE).format(scale=scale, shift=shift, comment=comment)
    )
    spec = importlib.util.spec_from_file_location(name, file)
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    before=_versions,
    after=_versions,
)
@example(grid=[1, 2], before=(1, 0, "pass"), after=(2, 0, "pass"))
@example(grid=[1], before=(1, 0, "pass"), after=(1, 0, "# tuned"))
# The record of the module's file is the same: only the task's source tells.
@example(grid=[1], before=(1, 0, "pass"), after=(1, 0, "pass  # same result"))
def test_a_resume_after_the_task_was_edited_runs_the_edited_task(
    tmp_path, grid, before, after
):
    """A resume after the task's source changed, in any way, gives what a
    fresh run of the edited task gives, and runs every cell; one whose
    source did not change runs none.

    Regression: 0.10.0 (b124eda, #122): an edited task body (same config, same
    swept values) was not re-run: the resume returned the old body's
    results."""

    def workflow(mod):
        class Edited(MultiRunMetricsWorkflow):
            task = staticmethod(mod.task)

        return Edited()

    # One name for both versions: a task whose module has another name runs
    # again whatever its source (tests/test_resume_moved_code.py).
    name = f"_regress_task_{uuid.uuid4().hex}"
    try:
        wd = str(_fresh(tmp_path))
        old = _task_module(tmp_path, before, name)
        _quietly(workflow(old).run, x=multirun(grid), working_dir=wd)
        new = _task_module(tmp_path, after, name)
        wf = workflow(new)
        _quietly(wf.run, x=multirun(grid), working_dir=wd, resume=True)
    finally:
        sys.modules.pop(name, None)
    scale, shift, _ = after
    assert _values(wf) == [x * scale + shift for x in grid]
    assert new.CALLS == (grid if before != after else [])
    record = read_cell_status(Path(wd) / "0")
    assert record["code_hash"] == _resume.code_fingerprint(new.task)


class _Shaped(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, y=0):
        _CALLS.append((x, y))
        return dict(v=x * 10.0 + y)


def _unchecked_cells(wd: Path) -> set[int]:
    """The cells x whose completed records in ``wd`` (its cell dirs and
    what a resume set aside, as a resume reads them) all lack a config
    fingerprint: a resume may reuse such a cell's result unchecked."""
    from mushin._sweep_io import Manifest
    from mushin.workflows import _PriorCells

    prior = _PriorCells.from_manifest(Manifest.from_cell_status(wd, ["x"]))
    cells = set()
    for key in prior.completed:
        records = [
            read_cell_status(wd / where) or {} for where in prior.candidates(key)
        ]
        if not any(r.get("config_hash") is not None for r in records):
            cells.add(int(key.removeprefix("x=")))
    return cells


def _legacy(wd: Path) -> None:
    """Strip the fingerprints from every cell record: a sweep from before
    they were recorded, which has nothing else to tell a cell by. Its
    records had no ``format`` either (0.22.0), which a record without a
    fingerprint has only where its run had none (`lacked_fingerprints`)."""
    for record in wd.glob(f"*/{STATUS_FILE}"):
        data = json.loads(record.read_text())
        for key in ("config_hash", "code_hash", "code_deps", "format"):
            data.pop(key, None)
        record.write_text(json.dumps(data))


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    xs=st.lists(st.integers(0, 4), min_size=1, max_size=2, unique=True),
    ys=st.lists(st.integers(1, 3), min_size=1, max_size=2, unique=True),
    added=st.booleans(),
    legacy=st.booleans(),
)
@example(xs=[1, 2], ys=[1, 2], added=True, legacy=True)
def test_a_resume_over_another_grid_shape_gives_a_fresh_runs_dataset(
    tmp_path, xs, ys, added, legacy
):
    """A resume that adds a swept axis (x, then x by y) or removes one (x by
    y, then x) gives the dataset a fresh run of the new grid gives, running
    every cell of it, with one warning that the grid changed; for a sweep
    whose records have no fingerprints too.

    Regression: 0.10.0 (386bc04, #123): reuse was keyed on the prior sweep's
    axes, so with legacy records each new cell reused the old cell it
    projected onto, the new axis vanished and the sweep reported complete."""
    wd = _fresh(tmp_path)
    old = dict(x=multirun(xs)) if added else dict(x=multirun(xs), y=multirun(ys))
    new = dict(x=multirun(xs), y=multirun(ys)) if added else dict(x=multirun(xs))
    _quietly(_Shaped().run, working_dir=str(wd), **old)
    if legacy:
        _legacy(wd)
    _CALLS.clear()
    resumed = _Shaped()
    caught = _quietly(resumed.run, working_dir=str(wd), resume=True, **new)
    ran = len(_CALLS)
    fresh = _Shaped()
    _quietly(fresh.run, working_dir=str(_fresh(tmp_path)), **new)
    assert resumed.to_xarray()["v"].equals(fresh.to_xarray()["v"])
    assert ran == len(xs) * (len(ys) if added else 1)
    assert sum("grid changed" in m for m in caught) == 1


# --------------------------------------------------------------------------
# cache_dir spelled relative to the launch dir, or to the home dir (#140).


class _Cached(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        _CALLS.append(x)
        return dict(v=x + 0.5)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    spelling=st.sampled_from(["cache", "./cache", "sub/../cache", "~/cache"]),
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
)
@example(spelling="cache", grid=[1, 2])
@example(spelling="~/cache", grid=[1])
def test_a_cache_dir_spelled_relative_is_hit_from_any_working_dir(
    tmp_path, monkeypatch, spelling, grid
):
    """A `cache_dir` written relative to the launch dir or to `~`, shared by
    two sweeps of one config into different working_dirs, lets the second
    reuse every cell: it runs no task and gives the first's dataset.

    Regression: 0.10.0 (39bfef2, #140): the path was read inside each cell's
    job dir, where Hydra had moved, so the cache never hit."""
    launch = _fresh(tmp_path)
    (launch / "sub").mkdir()
    monkeypatch.chdir(launch)
    # `~` is HOME on POSIX and USERPROFILE on Windows (Path.expanduser).
    monkeypatch.setenv("HOME", str(launch))
    monkeypatch.setenv("USERPROFILE", str(launch))
    first, second = _Cached(), _Cached()
    first.run(x=multirun(grid), working_dir=str(_fresh(tmp_path)), cache_dir=spelling)
    _CALLS.clear()
    second.run(x=multirun(grid), working_dir=str(_fresh(tmp_path)), cache_dir=spelling)
    assert _CALLS == []
    assert _values(second) == _values(first)
    assert (launch / "cache").is_dir()


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=2, max_size=3, unique=True),
    sample=st.integers(1, 3),
)
@example(grid=[1, 2, 3], sample=1)
def test_a_resume_with_sample_is_refused_before_it_touches_a_cell(
    tmp_path, grid, sample
):
    """`resume=True` with `sample=` is refused with a ValueError before any
    cell runs or any record changes, whatever the grid and sample size.

    Regression: 0.10.0 (39bfef2, #140): the combination ran, and sampling
    (by job index) recorded completed cells skipped, discarding their
    results."""
    wd = _fresh(tmp_path)
    _quietly(_Cached().run, x=multirun(grid), working_dir=str(wd))
    before = {p: p.read_bytes() for p in wd.glob("*/mushin_*.json")}
    _CALLS.clear()
    with pytest.raises(ValueError, match="cannot be combined"):
        _Cached().run(x=multirun(grid), working_dir=str(wd), resume=True, sample=sample)
    assert _CALLS == []
    assert {p: p.read_bytes() for p in wd.glob("*/mushin_*.json")} == before


_STEP_LRS = (0.1, 0.2, None)  # None: an lr whose interpolation cannot resolve


class _Stopped(BaseException):
    """What a kill looks like to the run: not an Exception, so nothing in
    mushin or Hydra catches it, and the jobs after it never start."""


class _Stops(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        if x == _STOP:
            raise RuntimeError("the run stops here, before it saves its manifest")
        if x == _KILL:
            raise _Stopped
        return dict(v=float(lr) + x / 100)


_STOP, _KILL = 98, 99


class _Lr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        _CALLS.append((x, lr))
        return dict(v=float(lr) + x / 100)


def _strip(wd: Path, keys) -> None:
    """Drop ``keys`` from every cell record: one written before mushin took
    those fingerprints, so before records had a ``format`` (0.22.0), which a
    record without a fingerprint has only where its run had none
    (`lacked_fingerprints`)."""
    for record in wd.glob(f"*/{STATUS_FILE}"):
        data = json.loads(record.read_text())
        for key in (*keys, "format"):
            data.pop(key, None)
        record.write_text(json.dumps(data))


_TAKEN = "has a result recorded before mushin fingerprinted"


@pytest.mark.parametrize(
    ("stripped", "named"),
    [
        (
            ("config_hash", "code_hash", "code_deps"),
            "config, task code and project code",
        ),
        (("config_hash",), "config"),
        (("code_hash",), "task code"),
        (("code_deps",), "project code"),
    ],
)
def test_a_resume_says_when_it_takes_on_fingerprints(tmp_path, stripped, named):
    """A resume that reuses a result whose record lacks a fingerprint (one
    from before mushin took it) says so, naming each it lacked, and records
    the cell under this run's from then on: the next resume under the same
    config reuses it without a word, and one under another runs it, warning
    of the mismatch.

    Regression: unreleased (found by the resume properties): the reuse took
    this run's fingerprints on without a word, so a result never checked
    against them read as checked from then on."""
    wd = _fresh(tmp_path)
    run = dict(x=multirun([0]), working_dir=str(wd))
    _quietly(_Lr().run, lr=0.1, **run)
    _strip(wd, stripped)
    _CALLS.clear()
    said = _quietly(_Lr().run, lr=0.1, resume=True, **run)
    assert _CALLS == []
    taken = [m for m in said if _TAKEN in m]
    assert len(taken) == 1, said
    assert taken[0].startswith(f"resume: cell 'x=0' {_TAKEN} its {named}; "), taken
    record = read_cell_status(wd / "0")
    assert all(record.get(key) is not None for key in stripped), record

    said = _quietly(_Lr().run, lr=0.1, resume=True, **run)
    assert _CALLS == []
    assert not [m for m in said if _TAKEN in m], said

    said = _quietly(_Lr().run, lr=0.2, resume=True, **run)
    assert _CALLS == [(0, 0.2)]
    assert any("completed under a different config" in m for m in said), said


@st.composite
def _stopped_runs(draw):
    """Runs into one working_dir: each over its own grid (cells may move,
    appear and go), fresh or a resume, under an lr that resolves or not;
    each may stop before saving its manifest, after every job ran (a cell
    raised) or part way (a kill), and its records may then lose their
    fingerprints (a sweep from before them)."""
    steps = []
    for _ in range(draw(st.integers(2, 4))):
        grid = draw(st.lists(st.integers(0, 4), min_size=1, max_size=3, unique=True))
        stop = draw(st.sampled_from([None, _STOP, _KILL]))
        if stop is not None:
            grid.insert(draw(st.integers(0, len(grid))), stop)
        # A run that a cell stops raises that cell's error (on_error="raise"):
        # under an lr that resolves, so that it is the error it raises.
        lrs = _STEP_LRS if stop != _STOP else _STEP_LRS[:2]
        steps.append(
            (
                grid,
                draw(st.sampled_from(lrs)),
                bool(steps) and draw(st.booleans()),  # resume
                draw(st.booleans()),  # legacy records afterwards
            )
        )
    return steps


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 15))
@given(steps=_stopped_runs())
@example(  # the reported case: a run that raised left x=3 in x=1's dir
    steps=[
        ([1], 0.1, False, False),
        ([3, _STOP], 0.1, False, False),
        ([1], None, True, False),
    ]
)
@example(
    steps=[
        ([1], 0.1, False, False),
        ([3, _STOP], 0.1, False, True),
        ([1], 0.1, True, False),
    ]
)
@example(  # killed part way: x=3's job took x=1's dir, x=1's never ran
    steps=[
        ([1, 2], 0.1, False, False),
        ([3, _KILL, 1], 0.2, True, True),
        ([2, 1], 0.1, True, False),
    ]
)
@example(  # R06: a sweep from before fingerprints, narrowed, then its lr changed
    steps=[
        ([2, 3, 4], 0.1, False, True),
        ([4], 0.1, True, False),
        ([4], 0.2, True, False),
    ]
)
@example(  # a reuse of a record without fingerprints stamped this run's on it
    steps=[
        ([0], 0.1, False, True),
        ([0], 0.2, True, False),
        ([0], 0.2, True, False),
    ]
)
def test_a_resume_never_takes_another_cells_result_for_its_own(
    tmp_path, monkeypatch, steps
):
    """Over any sequence of runs into one working_dir, some stopped before
    they save their manifest (a cell raised, or the run was killed part
    way), some resumed, some under an lr that cannot resolve, and some
    leaving records without fingerprints: every value a run gives a cell is
    NaN or the cell's own result under an lr it ran with, never another
    cell's; and a run under an lr that resolves gives exactly that lr's
    result to every cell it ran or reused, but for one whose only records
    are without fingerprints (a sweep from before them, which a resume
    reuses unchecked), and one whose result such a reuse took on since (it
    records the run's fingerprints from then on, so a later resume under
    them reuses it, and one under others runs it). Each such reuse is warned
    of, at the run that takes it on.

    Regression: unreleased (found by the properties above): a resume took a
    cell's prior dir from the manifest an earlier run left (a later run
    that raised, or was killed, saved none) and never checked that the
    record in that dir was the cell's: when it could not compare
    fingerprints (an unresolvable config, or records from before them) it
    returned another cell's metrics as this cell's. Regression: unreleased
    (R06): a record without fingerprints was reused after the cell's record
    with one was refused, so a resume under a changed lr gave the old lr's
    result, with no warning."""
    monkeypatch.delenv(_UNSET, raising=False)
    wd = _fresh(tmp_path)
    ran: dict[int, set] = {}  # x -> the lrs it was computed under
    # The cells whose result a resume took on unchecked (a record from before
    # fingerprints): until a run gives one its own lr's result, it may hold
    # another lr's under this run's fingerprints.
    taken_on: set[int] = set()
    for grid, lr, resume, strip in steps:
        given_lr = lr if lr is not None else "${oc.env:" + _UNSET + "}"
        unchecked = _unchecked_cells(wd) if resume else set()
        wf = _Stops()
        on_error = "raise" if _STOP in grid else "nan"
        kwargs = dict(working_dir=str(wd), on_error=on_error, resume=resume)
        # A kill is the task's: under an lr that cannot resolve, no task
        # runs, and every cell fails instead.
        stopped = _STOP in grid or (_KILL in grid and lr is not None)
        if stopped:
            with pytest.raises((_Stopped, RuntimeError)):
                _quietly(wf.run, x=multirun(grid), lr=given_lr, **kwargs)
            said = []
        else:
            said = _quietly(wf.run, x=multirun(grid), lr=given_lr, **kwargs)
        cells = grid if _KILL not in grid else grid[: grid.index(_KILL)]
        if stopped:
            # Whether a cell before the stop was reused is not seen: take
            # each that could have been as taken on.
            taken_on |= unchecked & set(cells)
        if lr is not None:
            for x in cells:
                if x != _STOP:
                    ran.setdefault(x, set()).add(lr)
        if not stopped:
            values = dict(zip(grid, _all_values(wf, len(grid)), strict=True))
            for x, v in values.items():
                own = {lr_ + x / 100 for lr_ in ran.get(x, ())}
                assert math.isnan(v) or v in own, (x, v, own)
                if lr is not None and x not in unchecked | taken_on:
                    assert v == lr + x / 100, (x, v, lr)
                if lr is None:
                    continue
                if v == lr + x / 100:
                    taken_on.discard(x)  # its own result, under its own lr
                elif x in unchecked:
                    taken_on.add(x)  # another lr's, reused unchecked
                    warned = f"resume: cell 'x={x}' has a result recorded before"
                    assert any(m.startswith(warned) for m in said), (x, said)
        if strip:
            _legacy(wd)
