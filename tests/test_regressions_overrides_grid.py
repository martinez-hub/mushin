# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs in how a sweep's overrides become its
grid: the cells the dry-run preview, the ``confirm_above`` gate and
``sample=`` count; how each cell keys back into that grid (``combo_key``,
dotted and config-group axes, batched jobs); and the caches and lineage a
workflow object carries from one ``run()`` or ``load_from_dir`` to the next.

The companion files hold the properties of what a value is written as and
what run() refuses (`test_regressions_overrides.py`), and of interpolated
values (`test_regressions_overrides_interpolation.py`).
"""

from __future__ import annotations

import dataclasses
import math
import string
import tempfile
import warnings
from pathlib import Path
from typing import Any

import hypothesis.strategies as st
import pytest
import xarray as xr
from hypothesis import HealthCheck, example, given, settings

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it (`_fresh`): function-scoped, hence the suppression.
_TMP = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


class _Any(MultiRunMetricsWorkflow):
    """A task taking any override name (no typo check)."""

    @staticmethod
    def task(**_):
        return dict(v=0.0)


class _Times(MultiRunMetricsWorkflow):
    """A result that names its cell: 10 times the swept `a`."""

    @staticmethod
    def task(a):
        return dict(v=10.0 * a)


def _values(wf, name="v") -> list:
    return wf.to_xarray()[name].values.tolist()


# --------------------------------------------------------------------------
# The grid the preview, the gate and sample= count
# --------------------------------------------------------------------------

_AXIS_FORMS = st.sampled_from(["kwarg", "hydra_named", "raw_comma", "raw_range"])


@settings(**_TMP)
@given(
    axes=st.lists(st.tuples(_AXIS_FORMS, st.integers(1, 3)), min_size=1, max_size=3),
    sample=st.none() | st.integers(1, 30),
    suffix=st.text(string.ascii_lowercase + "_", min_size=1, max_size=4),
)
@example(axes=[("hydra_named", 3), ("kwarg", 2)], sample=None, suffix="ulic")
@example(axes=[("raw_comma", 3), ("kwarg", 2)], sample=2, suffix="x")
@example(axes=[("raw_range", 3)], sample=2, suffix="x")
def test_the_preview_the_gate_and_sample_count_every_axis(
    tmp_path, axes, sample, suffix
):
    """However each axis is passed (a keyword, a keyword named like
    `hydraulic`, a raw comma sweep, a raw `range(...)`), the dry run counts
    the product of every axis's length, reports `sample=` as the cells that
    would compute, and `confirm_above` one below that product refuses the
    sweep before anything is written, with `sample=` or without. Regression:
    0.10.0 (39bfef2, #140): an axis passed through `overrides=` was not
    counted; 0.10.1 (2aa2ff1, #147): a param named `hydra...` was dropped as
    Hydra's own, and the preview did not report `sample=`; and 0.9.0
    (78e8386, #109): a `range(...)` sweep failed with an AttributeError."""
    kwargs, overrides, names, num_cells = {}, [], set(), 1
    for i, (form, n) in enumerate(axes):
        num_cells *= n
        if form == "kwarg":
            kwargs[f"p{i}"] = multirun(list(range(n)))
            names.add(f"p{i}")
        elif form == "hydra_named":
            kwargs[f"hydra{suffix}{i}"] = multirun(list(range(n)))
            names.add(f"hydra{suffix}{i}")
        elif form == "raw_comma":
            # One value is no comma sweep; Hydra's choice() is one of one.
            values = ",".join(map(str, range(n)))
            overrides.append(f"+r{i}=" + (values if n > 1 else f"choice({values})"))
            names.add(f"r{i}")
        else:
            overrides.append(f"+g{i}=range({-i},{-i + 2 * n},2)")
            names.add(f"g{i}")
    summary = _Any().run(overrides=overrides, dry_run=True, sample=sample, **kwargs)
    assert summary["num_cells"] == num_cells
    assert set(summary["axes"]) == names
    assert ("sample" in summary) == (sample is not None)
    if sample is not None:
        assert summary["sample"] == min(sample, num_cells)
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=rf"this sweep has {num_cells} cells, above"):
        _Any().run(
            overrides=overrides,
            confirm_above=num_cells - 1,
            sample=sample,
            working_dir=str(wd),
            **kwargs,
        )
    assert not wd.exists()


@given(
    name=st.text(string.ascii_lowercase, min_size=1, max_size=5),
    plus=st.booleans(),
    syntax=st.sampled_from(
        ["glob(*)", "glob([a,b])", "glob(*,exclude=b)", "interval(0,1)"]
    ),
)
@example(name="model", plus=True, syntax="glob(*)")
def test_a_sweep_that_lists_no_values_is_refused_by_its_name(name, plus, syntax):
    """A `glob(...)` or `interval(...)` sweep, with `+` or without, is
    refused before launch with a ValueError that names the parameter as the
    task knows it (no `+`) and that syntax. Regression: 0.18.1 (feb58af,
    #320): a glob's error named `'+model'` and blamed only interval(...)
    syntax; 0.9.0 (78e8386, #109): an interval raised an AttributeError."""
    kind = syntax.split("(")[0]
    with pytest.raises(ValueError) as refused:
        _Any().run(overrides=[f"{'+' if plus else ''}{name}={syntax}"], dry_run=True)
    assert f"unsupported sweep override for {name!r}:" in str(refused.value)
    assert f"`{kind}(...)`" in str(refused.value)


_DELIMITED = st.text(st.sampled_from("ab=,%"), max_size=4)


@given(
    a=st.dictionaries(_DELIMITED, _DELIMITED, max_size=3),
    b=st.dictionaries(_DELIMITED, _DELIMITED, max_size=3),
)
@example(a={"a": "1,b=2"}, b={"a": "1", "b": "2"})
@example(a={"a=b": "c"}, b={"a": "b=c"})
def test_combo_key_tells_every_two_combos_apart(a, b):
    """Two swept-parameter combinations share a cell key only when they are
    the same combination, whatever '=', ',' or '%' their names and values
    hold. Regression: 0.10.0 (548fcc7, #114): the key joined the values
    unescaped, so {'a': '1,b=2'} keyed as {'a': '1', 'b': '2'}, corrupting
    the manifest and the resume lookup."""
    from mushin._sweep_io import combo_key

    assert (combo_key(a) == combo_key(b)) == (a == b)


# --------------------------------------------------------------------------
# Each cell keys back into the grid
# --------------------------------------------------------------------------


@settings(**_TMP)
@given(n=st.integers(1, 4), batch=st.integers(1, 4))
@example(n=3, batch=1)
def test_a_batched_sweep_returns_every_cell_once_in_order(tmp_path, n, batch):
    """A sweep whose sweeper launches it in batches of any size runs every
    cell once, and each result keys under its own value. Regression: 0.10.0
    (548fcc7, #114): only a one-batch job list was unwrapped, so a sweep of
    several batches failed with an AssertionError after every job had run."""
    wf = _Times()
    wf.run(
        a=multirun(list(range(n))),
        overrides=[f"hydra.sweeper.max_batch_size={batch}"],
        working_dir=str(_fresh(tmp_path) / "s"),
    )
    assert [j.hydra_cfg.hydra.job.num for j in wf.jobs] == list(range(n))
    assert _values(wf) == [10.0 * a for a in range(n)]


@dataclasses.dataclass
class _Model:
    width: int = 0
    depth: int = 7


@dataclasses.dataclass
class _WithModel:
    model: _Model = dataclasses.field(default_factory=_Model)


class _Shaped(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model=None):
        # A structured config arrives as its dataclass, an appended one as a
        # dict.
        if isinstance(model, dict):
            return dict(w=float(model["width"]), d=float(model.get("depth", -1)))
        return dict(w=float(model.width), d=float(model.depth))


@settings(**_TMP)
@given(
    widths=st.lists(st.integers(1, 64), min_size=1, max_size=3, unique=True),
    existing=st.booleans(),
)
@example(widths=[4, 8], existing=True)
def test_a_dotted_axis_sweeps_its_nested_field(tmp_path, widths, existing):
    """A dotted axis (`model.width`) sweeps that nested field, whether the
    config already has it (its siblings kept) or not: each cell gets its
    value, and keys under it. Regression: 0.10.0 (548fcc7, #114): an
    existing nested field was `+`-appended, which Hydra refuses; and 0.9.0
    (78e8386, #109): every job read `cfg['model.width']` literally and
    failed."""
    wf = _Shaped(_WithModel if existing else None)
    wf.run(**{"model.width": multirun(widths)}, working_dir=str(_fresh(tmp_path)))
    ds = wf.to_xarray()
    assert ds["model.width"].values.tolist() == widths
    assert ds["w"].values.tolist() == [float(w) for w in widths]
    assert ds["d"].values.tolist() == [7.0 if existing else -1.0] * len(widths)


_OPTION_NAMES = st.text(string.ascii_lowercase, min_size=2, max_size=6).filter(
    lambda s: s not in {"true", "false", "null", "nan", "inf"}
)


class _Grouped(MultiRunMetricsWorkflow):
    @staticmethod
    def task(regress_model=None):
        return dict(w=float(regress_model["width"]))


@pytest.mark.config_group("regress_model")
@settings(**_TMP)
@given(
    options=st.dictionaries(_OPTION_NAMES, st.integers(1, 99), min_size=1, max_size=3)
)
@example(options={"small": 4, "big": 8})
def test_a_config_group_axis_keys_by_its_option_names(
    tmp_path, restore_config_group, options
):
    """Sweeping a config group keys each cell by the name of the option it
    chose, so every result sits under its own option, in the run and in a
    reload. Regression: 0.9.0 (78e8386, #109): a group axis keyed by the
    composed sub-config, which no coordinate equals: an all-NaN dataset."""
    from hydra.core.config_store import ConfigStore

    # The group is stored afresh in each example: a name stored again warns
    # on Hydra 1.4 (raises under HYDRA_DEPRECATION_WARNINGS_AS_ERRORS, and
    # on Hydra 1.5).
    ConfigStore.instance().repo.pop("regress_model", None)
    for name, width in options.items():
        ConfigStore.instance().store(
            group="regress_model", name=name, node={"width": width}
        )
    names = list(options)
    wd = _fresh(tmp_path)
    # The group's field must exist for Hydra to compose into it.
    wf = _Grouped(dataclasses.make_dataclass("C", [("regress_model", Any, None)]))
    wf.run(regress_model=multirun(names), working_dir=str(wd))
    loaded = _Grouped().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        ds = w.to_xarray()
        assert [str(c) for c in ds["regress_model"].values] == names
        assert ds["w"].values.tolist() == [float(options[n]) for n in names]


# --------------------------------------------------------------------------
# What a workflow object carries from one call to the next
# --------------------------------------------------------------------------


class _FailsBelowZero(MultiRunMetricsWorkflow):
    """10 times the swept `a`, and a failed cell (NaN under
    `on_error="nan"`) below zero: a loaded object's failed cells are what a
    reset placed before the dry run wiped (#145's review)."""

    @staticmethod
    def task(a):
        if a < 0:
            raise RuntimeError("below zero")
        return dict(v=10.0 * a)


# "seed" runs a sweep with another object, which this one may then load.
_STEPS = st.sampled_from(["run", "seed", "load", "dry_run", "refused"])
_SMALL_AXES = st.lists(st.integers(-5, 5), min_size=1, max_size=3, unique=True)
# The reported cases, as (step, axis or the index of the sweep to load).
_REPORTED = {
    # #145: a second run() on one object.
    "rerun": [("run", [1, 2]), ("run", [3, 4])],
    # #49: an object reused to load another directory; then a preview and a
    # refused call on the loaded object, which must leave it loaded (#145).
    "reload": [
        ("run", [1, -2, 3]),
        ("run", [3]),
        ("load", 0),
        ("dry_run", [5]),
        ("refused", None),
        ("load", 1),
    ],
    # #145's review: an object that only loaded, then previewed and refused.
    "loaded": [("seed", [1, -2, 3]), ("load", 0), ("dry_run", [5]), ("refused", None)],
}


@settings(**_TMP)
@given(steps=st.lists(_STEPS, min_size=1, max_size=4), data=st.data())
@example(steps=["rerun"], data=None)
@example(steps=["reload"], data=None)
@example(steps=["loaded"], data=None)
def test_a_reused_workflow_reads_the_sweep_it_last_ran_or_loaded(tmp_path, steps, data):
    """Through any sequence of runs, reloads (of any sweep run so far), dry
    runs and refused runs on one workflow object, its dataset is always the
    sweep it last ran or loaded: that sweep's values, each cell's own result.
    Regression: 0.10.1 (b0ae7e0, #145): a second run() reused the first's
    cached overrides, NaN-filling the new grid, and its review: a preview or
    a refused call on a loaded object wiped what its next read needed; and
    0.4.0 (cf10162, #49): load_from_dir reused the previous directory's."""
    if data is None:
        plan = _REPORTED[steps[0]]
        # Look after each step, but read the loaded-only object once, at the
        # end, as #145's review found it (a read in between rebuilds what a
        # misplaced reset wipes).
        looks = [steps[0] != "loaded" or i == len(plan) - 1 for i in range(len(plan))]
    else:
        first = data.draw(st.sampled_from(["run", "seed"]))
        plan = [(first, data.draw(_SMALL_AXES))]
        for step in steps:
            if step in ("run", "seed", "dry_run"):
                plan.append((step, data.draw(_SMALL_AXES)))
            elif step == "load":
                runs = sum(s in ("run", "seed") for s, _ in plan)
                plan.append((step, data.draw(st.integers(0, runs - 1))))
            else:
                plan.append((step, None))
        looks = [data.draw(st.booleans()) for _ in plan[:-1]] + [True]
    base = _fresh(tmp_path)
    wf = _FailsBelowZero()
    ran: list[tuple[Path, list[int]]] = []
    current_dir, current = None, None
    for i, ((step, arg), look) in enumerate(zip(plan, looks, strict=True)):
        if step in ("run", "seed"):
            wd = base / str(i)
            who = wf if step == "run" else _FailsBelowZero()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")  # the failed cells' warning
                who.run(a=multirun(arg), working_dir=str(wd), on_error="nan")
            ran.append((wd, arg))
            if step == "run":
                current_dir, current = wd, arg
        elif step == "load":
            wf.load_from_dir(ran[arg][0], "mushin_metrics.json")
            current_dir, current = ran[arg]
        elif step == "dry_run":
            wf.run(a=multirun(arg), dry_run=True)
        else:  # refused before launch: a duplicate value
            with pytest.raises(ValueError, match="duplicate"):
                wf.run(a=multirun([1, 1]), working_dir=str(base / f"no{i}"))
        if current is None or not look:  # nothing run or loaded yet; or later
            continue
        ds = wf.to_xarray()
        # As a fresh object reads that sweep: values, results and failures.
        fresh = _FailsBelowZero().load_from_dir(current_dir, "mushin_metrics.json")
        xr.testing.assert_equal(ds, fresh.to_xarray())
        assert ds.attrs.get("mushin_failures") == fresh.to_xarray().attrs.get(
            "mushin_failures"
        )
        assert ds["a"].values.tolist() == current
        if "v" in ds:  # a sweep whose every cell failed has no result at all
            got = [None if math.isnan(v) else v for v in ds["v"].values.tolist()]
            assert got == [10.0 * a if a >= 0 else None for a in current]


class _Tagged(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, tag):
        return dict(v=float(x))


class _OverDirs(MultiRunMetricsWorkflow):
    @staticmethod
    def task(job_dir):
        return dict(v=0.0)


# Paths Hydra writes unquoted into each job's override, '=' and ',' among
# them (a '#' or a quote is refused for a target dir, by design, #319). Not
# only dots: Windows drops a name's trailing dots, so "..." is the
# directory it is in there, as "." and ".." are everywhere.
_UNQUOTED_DIR = st.text(
    st.sampled_from(string.ascii_letters + string.digits + "=,_-."),
    min_size=1,
    max_size=6,
).filter(lambda s: s.strip("."))


# Each example runs two sweeps.
@settings(**_TMP, max_examples=5)
@given(
    values=st.lists(st.integers(-9, 9), min_size=1, max_size=3, unique=True),
    tag=st.text(st.sampled_from("ab =,:"), max_size=5),
    dir_name=_UNQUOTED_DIR,
)
@example(values=[1, 2], tag="a=b", dir_name="lr=0.1")
@example(values=[1], tag="a,b", dir_name="x,y")
def test_target_dir_overrides_read_each_dirs_own_values(
    tmp_path, values, tag, dir_name
):
    """A sweep over an earlier sweep's job dirs reads back each dir's own
    overrides, whatever '=' or ',' the dirs' paths or the earlier values
    hold. Regression: 0.4.0 (cf10162, #49): the job-dir sweep was read by
    splitting its text on '=' and ',', which crashed on a value holding '='
    and split a path holding ','."""
    base = _fresh(tmp_path) / dir_name
    first = _Tagged()
    first.run(x=multirun(values), tag=tag, working_dir=str(base / "a"))
    second = _OverDirs()
    second.run(target_job_dirs=first.multirun_working_dirs, working_dir=str(base / "b"))
    assert second.target_dir_multirun_overrides == {
        "x": values,
        "tag": [tag] * len(values),
    }


_NOTES = st.none() | st.text(string.ascii_letters + " ", max_size=5)
_TAGS = st.none() | st.lists(
    st.text(string.ascii_lowercase, min_size=1, max_size=3), max_size=2
)


# Each example runs up to three sweeps, each reloaded.
@settings(**_TMP, max_examples=5)
@given(steps=st.lists(st.tuples(_NOTES, _TAGS, st.booleans()), min_size=1, max_size=3))
@example(steps=[("why", ["a"], False), (None, None, False)])
@example(steps=[("why", ["a"], False), (None, [], True)])
def test_a_sweeps_notes_and_tags_are_its_own_or_its_resumed_runs(tmp_path, steps):
    """Over any sequence of runs into one working_dir, each fresh or a
    resume, passing notes and tags or not: a run records what it was passed;
    a resume that passes none keeps what it resumes; a fresh run that passes
    none records none; `tags=[]` clears. A reload reads the same. Regression:
    0.10.1 (2aa2ff1, #147): a fresh run reusing a working_dir inherited the
    earlier sweep's notes and tags, and `tags=[]` on a resume kept them."""
    wd = _fresh(tmp_path) / "s"
    notes_then, tags_then = None, []
    for notes, tags, resume in steps:
        wf = _Times()
        wf.run(
            a=multirun([1, 2]),
            working_dir=str(wd),
            notes=notes,
            tags=tags,
            resume=resume,
        )
        expected_notes = (
            notes if notes is not None else (notes_then if resume else None)
        )
        expected_tags = tags if tags is not None else (tags_then if resume else [])
        loaded = _Times().load_from_dir(wd, "mushin_metrics.json")
        for w in (wf, loaded):
            assert (w.notes, w.tags) == (expected_notes, expected_tags)
        notes_then, tags_then = expected_notes, expected_tags


@given(calls=st.lists(st.sampled_from(["preview", "refused"]), min_size=1, max_size=4))
def test_a_sweep_handle_exposes_the_instance_of_its_latest_call(calls):
    """After any sequence of `@mushin.sweep` calls, `.workflow` is the
    instance its latest call made, whether that call returned or raised.
    Regression: 0.10.1 (2aa2ff1, #147): it was set only after the run
    returned, so a failing call left the previous call's instance there."""

    @mushin.sweep
    def experiment(a=0):
        return dict(v=float(a))

    seen = []
    for call in calls:
        if call == "preview":
            experiment.run(a=multirun([1, 2]), dry_run=True)
        else:
            with pytest.raises(ValueError, match="duplicate"):
                experiment.run(a=multirun([1, 1]), dry_run=True)
        assert isinstance(experiment.workflow, experiment.workflow_cls)
        assert all(experiment.workflow is not earlier for earlier in seen)
        seen.append(experiment.workflow)
