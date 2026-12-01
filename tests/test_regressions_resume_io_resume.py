# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in a resume's and a cache's reuse decisions:
the config and task-code fingerprints, a changed grid shape, a `cache_dir`
spelled relative, and `sample=` with `resume=True`. What a failing cell
leaves behind is in ``test_regressions_resume_io_failures.py``.

Every sweep here runs on Hydra's in-process launcher, into a fresh directory
under the test's tmp_path."""

from __future__ import annotations

import importlib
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
@example(grid=[1], first=0.1, resumes=[None, 0.2])  # #396's sequence
def test_a_resume_reuses_a_cell_only_under_the_config_that_computed_it(
    tmp_path, monkeypatch, grid, first, resumes
):
    """Over any sequence of resumes under changed, unchanged or unresolvable
    configs, a completed cell is reused exactly when the config that
    computed it is the resume's or the resume's cannot be resolved, and
    otherwise re-run: the dataset always holds the result of the last config
    that could be resolved.

    Regression: 0.9.0 (5cb4062, #111): a resume reused a cell whose
    non-swept config had changed, mixing two configs in one dataset.
    Regression: 0.20.0 (d578aaf, #400): a reuse under an unresolvable config
    dropped the cell's fingerprint, and the next resume under another config
    reused it unchecked."""
    monkeypatch.delenv(_UNSET, raising=False)
    wd = str(_fresh(tmp_path))
    computed = first
    _CALLS.clear()
    _quietly(_ByLr().run, x=multirun(grid), lr=first, working_dir=wd)
    for lr in resumes:
        _CALLS.clear()
        wf = _ByLr()
        given_lr = lr if lr is not None else "${oc.env:" + _UNSET + "}"
        _quietly(wf.run, x=multirun(grid), lr=given_lr, working_dir=wd, resume=True)
        rerun = lr is not None and lr != computed
        assert _CALLS == ([(x, lr) for x in grid] if rerun else []), (lr, computed)
        if rerun:
            computed = lr
        assert _values(wf) == [computed + x / 100 for x in grid], (lr, computed)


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


def _task_module(where: Path, version) -> types.ModuleType:
    """A module defining `task` at the given version, imported from its own
    file (the task's source is what its fingerprint reads)."""
    scale, shift, comment = version
    name = f"_regress_task_{uuid.uuid4().hex}"
    (where / f"{name}.py").write_text(
        textwrap.dedent(_SOURCE).format(scale=scale, shift=shift, comment=comment)
    )
    return importlib.import_module(name)


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    grid=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    before=_versions,
    after=_versions,
)
@example(grid=[1, 2], before=(1, 0, "pass"), after=(2, 0, "pass"))
@example(grid=[1], before=(1, 0, "pass"), after=(1, 0, "# tuned"))
def test_a_resume_after_the_task_was_edited_runs_the_edited_task(
    tmp_path, monkeypatch, grid, before, after
):
    """A resume after the task's source changed, in any way, gives what a
    fresh run of the edited task gives, and runs every cell; one whose
    source did not change runs none.

    Regression: 0.10.0 (b124eda, #122): an edited task body (same config, same
    swept values) was not re-run: the resume returned the old body's
    results."""
    where = _fresh(tmp_path)
    monkeypatch.syspath_prepend(str(where))

    def workflow(mod):
        # Each version is its own module, so only the task's own source
        # tells them apart: the project-code record of one module's file is
        # never compared with another's.
        class Edited(MultiRunMetricsWorkflow):
            task = staticmethod(mod.task)

        return Edited()

    old, new = _task_module(where, before), _task_module(where, after)
    try:
        wd = str(_fresh(tmp_path))
        _quietly(workflow(old).run, x=multirun(grid), working_dir=wd)
        wf = workflow(new)
        _quietly(wf.run, x=multirun(grid), working_dir=wd, resume=True)
    finally:
        sys.modules.pop(old.__name__, None), sys.modules.pop(new.__name__, None)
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


def _legacy(wd: Path) -> None:
    """Strip the fingerprints from every cell record: a sweep from before
    they were recorded, which has nothing else to tell a cell by."""
    for record in wd.glob(f"*/{STATUS_FILE}"):
        data = json.loads(record.read_text())
        for key in ("config_hash", "code_hash", "code_deps"):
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


class _Stops(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, lr):
        if x == _STOP:
            raise RuntimeError("the run stops here, before it saves its manifest")
        return dict(v=float(lr) + x / 100)


_STOP = 99


@pytest.mark.xfail(
    strict=True,
    reason="new bug: a resume takes a cell's prior dir from the manifest an "
    "earlier run left (a later run that raised, or was killed, saved none) "
    "and never checks that the record now in that dir is the cell's: when "
    "it cannot compare fingerprints (an unresolvable config, or records from "
    "before them) it returns another cell's metrics as this cell's",
)
@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 10))
@given(
    first=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    second=st.lists(st.integers(0, 5), min_size=1, max_size=3, unique=True),
    unresolvable=st.booleans(),
)
@example(first=[1], second=[3], unresolvable=True)
@example(first=[1], second=[3], unresolvable=False)
def test_a_resume_never_takes_another_cells_result_for_its_own(
    tmp_path, monkeypatch, first, second, unresolvable
):
    """After a run into the working_dir stops before saving its manifest (it
    raised), a resume of the earlier grid gives each cell its own result or,
    where it must re-run and cannot, NaN: never the result of the cell the
    stopped run left in that cell's dir. Found while writing the properties
    above; not a fixed bug."""
    monkeypatch.delenv(_UNSET, raising=False)
    wd = _fresh(tmp_path)
    _quietly(_Stops().run, x=multirun(first), lr=0.1, working_dir=str(wd))
    with pytest.raises(RuntimeError):
        _quietly(
            _Stops().run, x=multirun([*second, _STOP]), lr=0.1, working_dir=str(wd)
        )
    if not unresolvable:
        _legacy(wd)
    lr = "${oc.env:" + _UNSET + "}" if unresolvable else 0.1
    wf = _Stops()
    _quietly(
        wf.run,
        x=multirun(first),
        lr=lr,
        working_dir=str(wd),
        resume=True,
        on_error="nan",
    )
    for x, v in zip(first, _values(wf), strict=True):
        assert math.isnan(v) or v == 0.1 + x / 100, (x, v)
