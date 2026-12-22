# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs in how ``run()``'s arguments become
Hydra overrides: which arguments are refused before launch, and what a
value is written as, so what reaches the task.

Each test quantifies over the inputs its bug lived in and pins the reported
input with ``@example``. Most read the sweep at the cheapest faithful seam,
the ``dry_run=True`` summary: its axes and fixed values are Hydra's own
parse of the overrides mushin writes, the same text each job parses. A test
launches a sweep only where the bug lived in the jobs (what a task
receives), always under a fresh ``tempfile.mkdtemp`` below ``tmp_path``.
The companion files hold the properties of the grid
(`test_regressions_overrides_grid.py`) and of interpolated and non-finite
values (`test_regressions_overrides_interpolation.py`).
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import difflib
import functools
import inspect
import json
import keyword
import math
import pickle
import re
import string
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from omegaconf import MISSING, DictConfig, OmegaConf, open_dict
from omegaconf.errors import MissingMandatoryValue

from mushin import hydra_list, multirun
from mushin.workflows import MultiRunMetricsWorkflow

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it (`_fresh`): function-scoped, hence the suppression.
_TMP = dict(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
_SHARED_TMP = settings(**_TMP)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


class _Echo(MultiRunMetricsWorkflow):
    """Keeps the config its task was called with, resolved as the task sees
    it, in its cell's dir (Hydra chdirs each job there). ``**_`` accepts any
    override name (no typo check); ``zen_cfg`` is the whole config. Pickled,
    not JSON: JSON would turn an int dict key or a tuple into something else
    and hide exactly the changes these tests look for."""

    @staticmethod
    def task(zen_cfg=None, **_):
        from omegaconf import OmegaConf

        seen = OmegaConf.to_container(zen_cfg, resolve=True)
        Path("seen.pkl").write_bytes(pickle.dumps(seen))
        return dict(v=0.0)


def _seen(working_dir: Path, job: int = 0) -> dict:
    return pickle.loads((working_dir / str(job) / "seen.pkl").read_bytes())


# Strings Hydra's grammar can hold in a quoted value, `$` aside: a string
# holding `${` is an interpolation, read by OmegaConf with escapes of its own
# (`_quoted`), and has properties of its own below.
_TEXT = st.text(
    st.sampled_from(string.ascii_letters + string.digits + " ,=:'\"\\#~()[]{}*?!.-_/"),
    max_size=8,
)
# Strings a swept or fixed value is likely to collide with: Hydra's tokens
# and the delimiters of its grammar.
_TOKENS = st.sampled_from(
    ["true", "false", "null", "None", "1", "1.5", "1e3", "nan", "inf", "a,b", "a=b", ""]
)
_STRINGS = _TOKENS | _TEXT
# Distinct by text: values of one text key one cell (`combo_key`), and run()
# refuses them as duplicates, which is its own property below.
_SCALARS = st.one_of(st.integers(-5, 5), _STRINGS)


def _axis(values, min_size=1, max_size=3):
    return st.lists(values, min_size=min_size, max_size=max_size, unique_by=str)


# --------------------------------------------------------------------------
# Refused before launch, a dry run included
# --------------------------------------------------------------------------


@_SHARED_TMP
@given(
    others=_axis(_SCALARS.filter(lambda v: v != "???"), min_size=0),
    at=st.integers(0, 3),
    dry_run=st.booleans(),
)
@example(others=["x"], at=1, dry_run=True)
@example(others=[], at=0, dry_run=False)
# Beside 0 and 'false', which the duplicate guard compares in the config it
# composes, where '???' reads as None, as 'null' does.
@example(others=[0, "false", "null"], at=0, dry_run=False)
# Beside two values that reach the task as one (both 1.5): '???' is named
# first, whatever else the axis holds.
@example(others=["1.5", "1.50"], at=2, dry_run=True)
def test_a_swept_missing_marker_is_refused_before_anything_is_written(
    tmp_path, others, at, dry_run
):
    """Wherever '???' stands in an axis, beside any other values, run() and
    its dry run refuse it with a ValueError naming the key, and write nothing.
    Regression: 0.21.0 (f9da33e, #435): OmegaConf read a swept '???' as a
    missing value, so its cell ran with the key unset and the run raised a
    KeyError after launching; a dry run previewed it as if it would run.
    Unreleased (round 12): the guard on values that reach the task as one
    ran first, and refused '???' beside 'null' as a duplicate (both None)."""
    axis = [*others]
    axis.insert(min(at, len(axis)), "???")
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=r"`a` sweeps the string '\?\?\?'"):
        _Echo().run(a=multirun(axis), working_dir=str(wd), dry_run=dry_run)
    assert not wd.exists()


def test_a_missing_marker_is_no_value_the_duplicate_guard_compares(tmp_path):
    """A raw sweep's '???', which run() leaves to Hydra, is not compared by
    the guard on values that reach the task as one: in the config Hydra
    composes it reads as no value (None), as 'null' does, but it is
    OmegaConf's marker of a missing value, not a value two cells share.
    Regression: unreleased (round 12): the guard refused it as a duplicate
    of 'null'."""
    wd = _fresh(tmp_path) / "s"
    try:
        _Echo().run(
            overrides=["+a=choice('???',0,'false','null')"],
            working_dir=str(wd),
            dry_run=True,
        )
    except ValueError as error:
        assert "duplicate sweep values" not in str(error)


def _advised_overrides(message: str) -> list[str]:
    """The ``overrides=[...]`` list a refusal advises, as Python reads it."""
    found = re.search(r"`overrides=(\[.*\])`", message)
    assert found, message
    return ast.literal_eval(found.group(1))


@_SHARED_TMP
@given(
    # A string reading as None's text would key None's cell: not this bug.
    # '???', which run() refuses before launch, is its own property
    # (tests/test_regressions_overrides_values.py).
    others=_axis(_SCALARS.filter(lambda v: str(v) not in ("None", "???")), min_size=0),
    at=st.integers(0, 3),
    dry_run=st.booleans(),
)
@example(others=[1, "x"], at=0, dry_run=True)
@example(others=[1, "x"], at=0, dry_run=False)
@example(others=["null", "true", ""], at=1, dry_run=False)
@example(others=[], at=0, dry_run=False)
def test_a_swept_none_reaches_its_job_or_is_refused_with_advice_that_runs(
    tmp_path, others, at, dry_run
):
    """An axis holding None beside other values, anywhere among them, is a
    comma sweep, which writes it ``null``: a dry run previews the axis as
    given, and each job gets its own value, None included. None alone, which
    only Hydra's choice() keeps swept, is refused before anything is
    written, a dry run included, and the raw override the error names fixes
    it. Regression: unreleased (39ebbe3, #438): Hydra's choice() takes no
    null, so the sweep failed with Hydra's parse error, in a dry run too;
    run() then refused every such axis, naming a raw comma sweep."""
    axis = [*others]
    axis.insert(min(at, len(axis)), None)
    wd = _fresh(tmp_path) / "s"
    if len(axis) == 1:
        with pytest.raises(ValueError, match=r"`a` sweeps None") as refused:
            _Echo().run(a=multirun(axis), working_dir=str(wd), dry_run=dry_run)
        assert not wd.exists()
        preview = _Echo().run(
            overrides=_advised_overrides(str(refused.value)), dry_run=True
        )
        assert preview["fixed"] == {"a": None} and preview["axes"] == {}
        return
    if dry_run:
        assert _Echo().run(a=multirun(axis), dry_run=True)["axes"] == {"a": axis}
        return
    _Echo().run(a=multirun(axis), working_dir=str(wd))
    assert [_seen(wd, job)["a"] for job in range(len(axis))] == axis


@_SHARED_TMP
@given(
    values=st.lists(st.integers(-9, 9), min_size=1, max_size=4, unique=True),
    as_tuple=st.booleans(),
)
@example(values=[0.1, 0.2], as_tuple=False)
def test_a_bare_list_is_refused_with_advice_that_runs(tmp_path, values, as_tuple):
    """A bare list or tuple passed as a value is refused with a TypeError
    that spells out both fixes, and the `multirun(...)` it spells out previews
    an axis of exactly those values. Regression: 0.7.0 (f694f4b, #93): the
    common slip of forgetting `multirun` got only the generic type-list
    error, naming neither."""
    bare = tuple(values) if as_tuple else list(values)
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(TypeError) as refused:
        _Echo().run(lr=bare, working_dir=str(wd))
    assert not wd.exists()
    message = str(refused.value)
    assert f"`lr=mushin.multirun({list(values)!r})`" in message
    assert f"`mushin.hydra_list({list(values)!r})`" in message
    advised = re.search(r"`lr=mushin\.multirun\((\[.*?\])\)`", message).group(1)
    preview = _Echo().run(lr=multirun(ast.literal_eval(advised)), dry_run=True)
    assert preview["axes"] == {"lr": list(values)}


@_SHARED_TMP
@given(
    value=st.one_of(
        st.dictionaries(st.sampled_from("abc"), st.integers(), max_size=2),
        st.sets(st.integers(), max_size=2),
        st.binary(max_size=2),
        st.just(None),
    )
)
@example(value={"a": 1})
def test_a_value_of_another_type_is_refused_before_launch(tmp_path, value):
    """A value run() does not take (a dict, a set, bytes, None) is refused
    with a TypeError naming the key, before anything is written.
    Regression: 0.4.0 (cf10162, #49): a dict was advertised and accepted,
    then written as its Python repr, which Hydra cannot parse."""
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(TypeError, match=r"^`x` must be of type"):
        _Echo().run(x=value, working_dir=str(wd))
    assert not wd.exists()


# run()'s own keywords (`sample`, `resume`, `tags`...) are run()'s, not the
# task's: a task parameter so named is passed through `overrides=` (#345).
_RUN_KEYWORDS = set(inspect.signature(MultiRunMetricsWorkflow.run).parameters)


def _hydra_top_level_keys() -> frozenset[str]:
    """The keys at the top of a config Hydra composes from an empty one,
    asked of Hydra (as `launch` composes): its own nodes, which no override
    can set for a task."""
    from hydra.types import RunMode

    from mushin._hydra import VERSION_BASE_DEFAULT, forget_config, initialized

    name = "mushin_test_top_level"
    try:
        with initialized(
            {},
            to_dictconfig=False,
            config_name=name,
            job_name=name,
            version_base=VERSION_BASE_DEFAULT,
        ) as global_hydra:
            composed = global_hydra.hydra.compose_config(
                config_name=name,
                overrides=[],
                run_mode=RunMode.MULTIRUN,
                from_shell=False,
                with_log_configuration=False,
            )
    finally:
        forget_config(name)
    return frozenset(composed)


#: Hydra's own top-level keys, each refused as a task parameter (below).
_HYDRA_TOP_LEVEL = _hydra_top_level_keys()

# A task parameter named neither like one of run()'s keywords nor like
# Hydra's own nodes, which each have their own property.
_NAMES = st.text(string.ascii_lowercase, min_size=3, max_size=8).filter(
    lambda s: (
        s not in _RUN_KEYWORDS
        and s not in _HYDRA_TOP_LEVEL
        and not keyword.iskeyword(s)
    )
)


def _one_edit(name: str, data) -> str:
    """``name`` with one character inserted, deleted, replaced, or two
    swapped: the shape of a typo."""
    i = data.draw(st.integers(0, len(name) - 1))
    c = data.draw(st.sampled_from(string.ascii_lowercase))
    kind = data.draw(st.sampled_from(["insert", "delete", "replace", "swap"]))
    if kind == "insert":
        return name[:i] + c + name[i:]
    if kind == "delete":
        return name[:i] + name[i + 1 :]
    if kind == "replace":
        return name[:i] + c + name[i + 1 :]
    j = min(i + 1, len(name) - 1)
    return name[:i] + name[j] + name[i + 1 : j] + name[i] + name[j + 1 :]


def _workflow_of(names: list[str], var_keyword: bool = False):
    """A workflow whose task takes exactly ``names`` (each with a default,
    so no parameter is required), or ``**kwargs`` too."""

    def task(**kwargs):
        return dict(v=0.0)

    params = [
        inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=0) for n in names
    ]
    if var_keyword:
        params.append(inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD))
    task.__signature__ = inspect.Signature(params)
    return type("W", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})


@_SHARED_TMP
@given(names=st.lists(_NAMES, min_size=1, max_size=3, unique=True), data=st.data())
@example(names=["lr"], data=None)  # the reported `lrate` for `lr`, below
def test_a_typod_override_name_is_refused_and_a_real_one_is_not(tmp_path, names, data):
    """An override name one typo away from a task parameter is refused
    before launch, naming a parameter; every real parameter name previews
    as an axis. So is a near miss for a task taking **kwargs under mushin's
    `zen`, which passes **kwargs no field; under a wrapper that fills it
    (hydra-zen's `zen(unpack_kwargs=True)`) any name previews as an axis.
    Regression: 0.10.0 (d8fbe17, #126): `run(lrate=multirun(...))` for a
    parameter `lr` ran to completion with a phantom constant `lrate`
    dimension."""
    from hydra_zen import zen as hydra_zens_zen

    if data is None:
        typo = "lrate"
    else:
        typo = _one_edit(data.draw(st.sampled_from(names)), data)
    # `job_dir` is a real target of every MultiRunMetricsWorkflow too.
    assume(
        typo not in names
        and typo != "job_dir"
        and typo not in _RUN_KEYWORDS
        and typo not in _HYDRA_TOP_LEVEL
    )
    W = _workflow_of(names)
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=rf"override `{typo}` .*did you mean"):
        W().run(**{typo: multirun([1, 2])}, working_dir=str(wd))
    assert not wd.exists()
    real = W().run(**{n: multirun([1, 2]) for n in names}, dry_run=True)
    assert set(real["axes"]) == set(names)
    loose = _workflow_of(names, var_keyword=True)
    with pytest.raises(
        ValueError, match=rf"(?s)override `{typo}` .*`\*\*kwargs` would not take it"
    ):
        loose().run(**{typo: multirun([1, 2])}, dry_run=True)
    unpacked = loose().run(
        **{typo: multirun([1, 2])},
        dry_run=True,
        task_fn_wrapper=functools.partial(hydra_zens_zen, unpack_kwargs=True),
    )
    assert set(unpacked["axes"]) == {typo}
    # The refusal is a near-miss of some target, by the rule it names.
    near = difflib.get_close_matches(typo, [*names, "job_dir"], n=1, cutoff=0.5)
    assert near


class _Whole(MultiRunMetricsWorkflow):
    """Its task is set per example (`_with_zen_cfg`)."""


def _with_zen_cfg(names: list[str], defaults: list[bool], at: int):
    """A task taking ``names`` (each with a default or not) and, at position
    ``at``, `zen`'s ``zen_cfg`` with no default, which keeps the keyword
    arguments it got and the config's keys in its cell's dir."""

    def task(**kwargs):
        cfg = kwargs.pop("zen_cfg")
        Path("seen.pkl").write_bytes(pickle.dumps((kwargs, sorted(cfg))))
        return dict(v=0.0)

    params = [
        inspect.Parameter(
            n,
            inspect.Parameter.KEYWORD_ONLY,
            default=0 if has_default else inspect.Parameter.empty,
        )
        for n, has_default in zip(names, defaults, strict=False)
    ]
    params.insert(at, inspect.Parameter("zen_cfg", inspect.Parameter.KEYWORD_ONLY))
    task.__signature__ = inspect.Signature(params)
    return type("W", (_Whole,), {"task": staticmethod(task)})


@_SHARED_TMP
@given(
    names=st.lists(_NAMES, min_size=1, max_size=3, unique=True),
    defaults=st.lists(st.booleans(), min_size=3, max_size=3),
    at=st.integers(0, 3),
)
@example(names=["xyz"], defaults=[False, False, False], at=1)
# CI's Hydra pre-release job drew it: the task's `items` got the bound
# method `DictConfig.items` for its value (every such name: below).
@example(names=["items"], defaults=[False, False, False], at=0)
def test_a_task_taking_zen_cfg_runs_and_receives_the_config(
    tmp_path, names, defaults, at
):
    """A task whose signature mixes ordinary parameters (with defaults or
    without) with `zen_cfg`, which mushin's `zen` documents as receiving the
    whole config, runs: each cell's task gets every parameter's value, and
    a config holding every override. Regression: none, a new bug (found by
    the coordinator, unreleased): `_required_params` takes `zen_cfg` for a
    parameter the config must provide, so run() refuses such a task before
    launch, naming 'zen_cfg'."""
    W = _with_zen_cfg(names, defaults, min(at, len(names)))
    wd = _fresh(tmp_path) / "s"
    swept, *fixed = names
    W().run(**{swept: multirun([1, 2])}, **{n: 7 for n in fixed}, working_dir=str(wd))
    for job, value in enumerate([1, 2]):
        kwargs, keys = pickle.loads((wd / str(job) / "seen.pkl").read_bytes())
        assert kwargs == {swept: value, **{n: 7 for n in fixed}}
        assert keys == sorted(names)


def _wrappers():
    """`run()`'s task wrappers by name: zen's that fill `zen_cfg` with the
    whole config (mushin's and hydra-zen's, as functions and with options),
    and two that do not (none, and one of the caller's own)."""
    import hydra_zen

    from mushin._zen import zen

    def own(task):
        return lambda cfg: task(**cfg)

    return {
        "zen": (zen, True),
        "zen_options": (zen(resolve_pre_call=False), True),
        "hydra_zen": (hydra_zen.zen, True),
        "hydra_zen_options": (hydra_zen.zen(resolve_pre_call=False), True),
        "none": (None, False),
        "own": (own, False),
    }


@pytest.mark.parametrize(
    "wrapper",
    ["zen", "zen_options", "hydra_zen", "hydra_zen_options", "none", "own"],
)
def test_zen_cfg_is_exempt_only_for_a_wrapper_that_fills_it(tmp_path, wrapper):
    """`zen_cfg` is no config field only when the task's wrapper is a `zen`
    (mushin's or hydra-zen's), which fills it with the whole config: then
    the task runs. With no wrapper, each cell calls the task with the
    config alone (`task(cfg)`), which a task of keywords only cannot take,
    so run() refuses it before launch. Another wrapper calls the task as it
    likes, so run() judges no parameter of it missing: this one passes the
    fields by name, and the task's own error is the cell's."""
    wrap, fills = _wrappers()[wrapper]
    W = _with_zen_cfg(["a"], [False], 1)
    wd = _fresh(tmp_path) / "s"
    run = lambda: W().run(  # noqa: E731
        a=multirun([1]), working_dir=str(wd), task_fn_wrapper=wrap
    )
    if fills:
        run()
    elif wrapper == "none":
        with pytest.raises(ValueError, match=r"`task_fn_wrapper=None`.*task\(cfg\)"):
            run()
        assert not wd.exists()
    else:
        with pytest.raises(KeyError, match="zen_cfg"):
            run()


class _TakesTheConfig(MultiRunMetricsWorkflow):
    """With no wrapper, its pre_task and task each take the job's config,
    and its task returns the field it reads."""

    @staticmethod
    def pre_task(cfg):
        assert cfg.lr in (1, 2)

    @staticmethod
    def task(cfg):
        return dict(v=float(cfg.lr))


def test_a_function_run_with_no_wrapper_takes_the_config(tmp_path):
    """With `task_fn_wrapper=None` and `pre_task_fn_wrapper=None`, each cell
    calls the task and pre_task with the job's config alone (`task(cfg)`):
    a parameter they take is the config, not a field of it.

    Regression: found in an audit of the zen wrapper. run() judged their
    parameters as zen fills them, by name from the config's fields, and
    refused this sweep before launch as missing a field `cfg` ("the task
    requires parameter(s) 'cfg'"), pre_task's as the task's."""
    wf = _TakesTheConfig()
    wf.run(
        lr=multirun([1, 2]),
        working_dir=str(_fresh(tmp_path) / "s"),
        task_fn_wrapper=None,
        pre_task_fn_wrapper=None,
    )
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]


@pytest.mark.parametrize("which", ["task", "pre_task"])
def test_a_function_run_with_no_wrapper_must_take_the_config(tmp_path, which):
    """With no wrapper, a function that cannot take the config alone (it
    takes keywords only, or requires two arguments) failed every cell after
    launch; run() refuses it before, naming the function and its wrapper's
    keyword."""

    def two(a, b):
        return dict(v=0.0)

    W = type(
        "W",
        (_TakesTheConfig,),
        {which: staticmethod(two)},
    )
    wd = _fresh(tmp_path) / "s"
    keyword = f"{which}_fn_wrapper"
    label = "the task" if which == "task" else "pre_task"
    with pytest.raises(ValueError, match=rf"`{keyword}=None`, {label} is called"):
        W().run(lr=multirun([1]), working_dir=str(wd), **{keyword: None})
    assert not wd.exists()


def test_only_the_task_is_handed_mushin_resume(tmp_path):
    """run() passes `mushin_resume` to a task that takes it, never to
    pre_task. A pre_task run with no wrapper whose one parameter is named
    `mushin_resume` takes the job's config there, and runs; one under
    `zen` reads a field of that name, which run() refuses a sweep that
    gives none for, as it does any required field.

    Regression: found in review of #501 (Codex): both checks set the name
    aside for pre_task as for the task, so the first sweep was refused as
    one whose pre_task cannot take the config, and the second launched
    every cell to fail."""
    seen = []

    class Raw(_TakesTheConfig):
        @staticmethod
        def pre_task(mushin_resume):
            seen.append(mushin_resume.lr)

    Raw().run(
        lr=multirun([1, 2]),
        working_dir=str(_fresh(tmp_path) / "raw"),
        task_fn_wrapper=None,
        pre_task_fn_wrapper=None,
    )
    assert sorted(seen) == [1, 2]

    class Zenned(MultiRunMetricsWorkflow):
        @staticmethod
        def pre_task(mushin_resume):
            pass

        @staticmethod
        def task(lr):
            return dict(v=float(lr))

    wd = _fresh(tmp_path) / "zen"
    with pytest.raises(
        ValueError, match=r"pre_task requires parameter\(s\) 'mushin_resume'"
    ):
        Zenned().run(lr=multirun([1]), working_dir=str(wd))
    assert not wd.exists()


def test_a_wrapper_of_ones_own_may_supply_a_parameter(tmp_path):
    """A wrapper other than `zen` calls the task as it likes: one that hands
    the task a parameter no config field holds (a logger it makes) runs.

    Regression: found in an audit of the zen wrapper. run() refused it
    before launch as missing that parameter, as if zen called the task."""

    def with_logger(task):
        def call(cfg):
            return task(lr=cfg.lr, logger=[])

        return call

    class Logs(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, logger):
            logger.append(lr)
            return dict(v=float(lr), logged=float(len(logger)))

    wf = Logs()
    wf.run(
        lr=multirun([1, 2]),
        working_dir=str(_fresh(tmp_path) / "s"),
        task_fn_wrapper=with_logger,
    )
    assert wf.to_xarray()["logged"].values.tolist() == [1.0, 1.0]


def test_a_parameter_pre_task_requires_is_named_as_its(tmp_path):
    """A parameter no field or override provides is named as that of the
    function that requires it: pre_task's was refused as the task's."""

    class Seeds(MultiRunMetricsWorkflow):
        @staticmethod
        def pre_task(seed):
            pass

        @staticmethod
        def task(lr):
            return dict(v=float(lr))

    with pytest.raises(ValueError, match=r"^pre_task requires parameter\(s\) 'seed'"):
        Seeds().run(lr=multirun([1]), working_dir=str(_fresh(tmp_path) / "s"))

    class Both(Seeds):
        @staticmethod
        def task(lr, steps):
            return dict(v=float(lr))

    with pytest.raises(
        ValueError,
        match=r"^the task and pre_task require parameter\(s\) 'seed', 'steps'",
    ):
        Both().run(lr=multirun([1]), working_dir=str(_fresh(tmp_path) / "s"))


def _copies_seed_to_x(cfg):
    """Writes the field `x` the task requires, from the swept `seed`."""
    with open_dict(cfg):
        cfg.x = cfg.seed * 10


class _NeedsX(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed, x):
        return dict(v=float(x))


@pytest.mark.parametrize(
    "writer",
    ["an unwrapped pre_task", "a pre_task taking zen_cfg", "the task's pre_call"],
)
def test_a_parameter_a_pre_task_or_pre_call_may_write_is_not_refused(tmp_path, writer):
    """A required parameter of the task that no field or override provides
    is not refused before launch where a pre_task or `pre_call` that can
    write any field runs before the task: it may write it, as it may write
    `_args_`. Each cell gets what it wrote.

    Regression: 0.21.0 (found in review of audit 12): run() refused the
    sweep as missing `x`, though each cell ran."""
    from mushin._zen import zen

    kwargs = {}
    if writer == "an unwrapped pre_task":
        W = type(
            "W",
            (_NeedsX,),
            {"pre_task": staticmethod(lambda cfg: _copies_seed_to_x(cfg))},
        )
        kwargs["pre_task_fn_wrapper"] = None
    elif writer == "a pre_task taking zen_cfg":

        def pre_task(zen_cfg):
            _copies_seed_to_x(zen_cfg)

        W = type("W", (_NeedsX,), {"pre_task": staticmethod(pre_task)})
    else:
        W = _NeedsX
        kwargs["task_fn_wrapper"] = lambda task: zen(task, pre_call=_copies_seed_to_x)
    wf = W()
    wf.run(seed=multirun([1, 2]), working_dir=str(_fresh(tmp_path) / "s"), **kwargs)
    assert wf.to_xarray()["v"].values.tolist() == [10.0, 20.0]


def test_a_parameter_no_pre_task_writes_fails_each_cell_naming_it(tmp_path):
    """Where such a pre_task writes nothing, each cell fails, with an error
    that names the parameter and where it could come from (OmegaConf's
    named the config's class: "Key 'x' not in '_EmptyConfig'"). A dry run
    previews the sweep, as it cannot know what the pre_task writes."""

    class Seeds(_NeedsX):
        @staticmethod
        def pre_task(zen_cfg):
            pass

    Seeds().run(
        seed=multirun([1]), working_dir=str(_fresh(tmp_path) / "d"), dry_run=True
    )
    with pytest.raises(
        AttributeError,
        match=r"task\(\) requires `x`, which its config does not hold: no config "
        r"field or override gave it, and no pre_task or pre_call wrote it\.",
    ):
        Seeds().run(
            seed=multirun([1]),
            working_dir=str(_fresh(tmp_path) / "s"),
            on_error="raise",
        )


def test_the_tasks_own_zen_cfg_does_not_excuse_a_missing_parameter(tmp_path):
    """A task that takes `zen_cfg` reads the config only once zen has read
    its fields, so it writes none of them: its own missing parameter is
    still refused before launch."""

    class Whole(MultiRunMetricsWorkflow):
        @staticmethod
        def task(zen_cfg, x):
            return dict(v=float(x))

    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=r"^the task requires parameter\(s\) 'x'"):
        Whole().run(seed=multirun([1]), working_dir=str(wd))
    assert not wd.exists()


def test_a_near_miss_under_a_reader_is_refused_with_its_ways_out(tmp_path):
    """A near miss of a parameter of a task with a closed signature
    (`lrate=` for `lr`) is refused as a typo even where a `pre_call` or
    pre_task can read any field: a typo would otherwise run every cell at
    the parameter's default, silently. There the refusal names the two ways
    to keep a name such a function reads, and each runs: declaring it in
    eval_task_cfg, or reading it into the parameter (`lr="${lrate}"`). A
    typo with no such function keeps the short refusal."""
    from mushin._zen import zen

    def copy_lr(cfg):
        with open_dict(cfg):
            cfg.lr = cfg.lrate

    class Lr(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            return dict(v=float(lr))

    reads = dict(task_fn_wrapper=lambda task: zen(task, pre_call=copy_lr))
    ways = (
        r"If `lrate` is meant to be read from the whole config \(by a pre_task or "
        r"pre_call: `cfg\.lr = cfg\.lrate`\), declare `lrate` in the workflow's "
        r'eval_task_cfg, or pass `lr="\$\{lrate\}"` beside it, which reads it\.$'
    )
    with pytest.raises(ValueError, match=ways):
        Lr().run(
            lrate=multirun([1, 2]), working_dir=str(_fresh(tmp_path) / "s"), **reads
        )
    with pytest.raises(ValueError, match="if that was intended.$"):
        Lr().run(lrate=multirun([1, 2]), working_dir=str(_fresh(tmp_path) / "s"))
    declared = Lr(OmegaConf.create({"lrate": 0}))
    declared.run(
        lrate=multirun([1, 2]), working_dir=str(_fresh(tmp_path) / "d"), **reads
    )
    aliased = Lr()
    aliased.run(
        lrate=multirun([1, 2]), lr="${lrate}", working_dir=str(_fresh(tmp_path) / "a")
    )
    for wf in (declared, aliased):
        assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]


# --- a task parameter named like one of DictConfig's methods ------------------------

#: The names a DictConfig answers attribute access with before its keys: its
#: public methods (`items`, `keys`, `get`, ...).
_DICTCONFIG_METHODS = sorted(
    name for name in dir(DictConfig) if not name.startswith("_")
)

#: How the task's parameter gets its value: swept or fixed by run(), onto a
#: config that lacks the key (an override `+name=...`) or holds it
#: (`name=...`); from the config alone, a value or `???`; or from neither,
#: the parameter's default standing in, or none.
_WAYS = {
    "swept": [1, 2],
    "config swept": [1, 2],
    "fixed": [7],
    "config fixed": [7],
    "config": [5],
    "config ???": None,
    "default": [9],
    "unprovided": None,
}


def _taking(name: str, has_default: bool):
    """A workflow whose task takes ``name`` (with the default 9, or none)
    and ``other``, and keeps the value it got for ``name`` in its cell's
    dir."""

    def task(**kwargs):
        Path("seen.pkl").write_bytes(pickle.dumps(kwargs[name]))
        return dict(v=0.0)

    default = 9 if has_default else inspect.Parameter.empty
    task.__signature__ = inspect.Signature(
        [
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default),
            inspect.Parameter("other", inspect.Parameter.KEYWORD_ONLY),
        ]
    )
    return type("W", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})


@settings(**_TMP, max_examples=25)  # each example runs a sweep
@given(
    name=st.sampled_from(_DICTCONFIG_METHODS),
    way=st.sampled_from(sorted(_WAYS)),
    kind=st.sampled_from(["DictConfig", "dict"]),
)
@example(name="items", way="swept", kind="DictConfig")
@example(name="keys", way="config fixed", kind="dict")
@example(name="get", way="config ???", kind="DictConfig")
@example(name="values", way="default", kind="dict")
@example(name="pop", way="unprovided", kind="DictConfig")
def test_a_task_parameter_named_like_a_dictconfig_method_gets_its_value(
    tmp_path, name, way, kind
):
    """A task parameter named like a method of OmegaConf's DictConfig, run
    over a config given as a DictConfig or a dict, gets its value in each
    cell whichever way it is provided: swept or fixed by run() over a
    config that lacks the key or holds it, from the config alone, or its
    default; a `???` in the config fails the cell with
    MissingMandatoryValue naming it, and a parameter nothing provides is
    refused before launch, as for a parameter of any other name.
    Regression: every release: zen read the job's config by attribute,
    which finds the class's method first, so the task got the DictConfig's
    bound method (a `???` passed unnoticed); and run() decided its override's
    `+` by attribute too, so it wrote `items=...` onto a DictConfig lacking
    `items`, and `+keys=...` onto a dict holding `keys` (any key of a dict),
    each of which Hydra refuses."""
    held = {"config swept": 0, "config fixed": 0, "config": 5, "config ???": "???"}
    fields = {"other": 0, **({name: held[way]} if way in held else {})}
    cfg = OmegaConf.create(fields) if kind == "DictConfig" else fields
    passed = {
        "swept": multirun([1, 2]),
        "config swept": multirun([1, 2]),
        "fixed": 7,
        "config fixed": 7,
    }
    wd = _fresh(tmp_path) / "s"
    run = lambda: _taking(name, has_default=way == "default")(cfg).run(  # noqa: E731
        **({name: passed[way]} if way in passed else {}), working_dir=str(wd)
    )
    if way == "unprovided":
        with pytest.raises(ValueError, match=rf"requires parameter\(s\) '{name}'"):
            run()
        assert not wd.exists()
    elif way == "config ???":
        with pytest.raises(MissingMandatoryValue, match=f"value: {name}\n"):
            run()
    else:
        run()
        assert [_seen(wd, job) for job in range(len(_WAYS[way]))] == _WAYS[way]


@given(
    name=st.sampled_from(_DICTCONFIG_METHODS),
    held=st.sampled_from(["absent", "value", "None", "???", "interpolation"]),
    kind=st.sampled_from(["dict", "DictConfig", "a struct DictConfig"]),
)
@example(name="items", held="absent", kind="DictConfig")
@example(name="items", held="value", kind="dict")
def test_an_override_is_appended_exactly_when_the_config_lacks_its_key(
    name, held, kind
):
    """run() writes an override of a top-level key with Hydra's `+` (append)
    exactly when the config it runs on lacks the key or holds None there:
    Hydra refuses to append onto a key that holds a value, and to override
    one the config lacks. Decided by the config's keys, for a key named like
    a method of DictConfig too; a `???` or an interpolation is held and not
    read (reading raises for each, and for an interpolation of a key that
    only another override adds). Regression: every release: decided by
    attribute, the method stood for the key in a DictConfig, and a dict's
    keys were never found."""
    from mushin.workflows import _cfg_missing_or_none

    fields = {"other": 1}
    if held != "absent":
        values = {"value": 1, "None": None, "???": "???", "interpolation": "${nope}"}
        fields[name] = values[held]
    cfg = fields
    if kind != "dict":
        cfg = OmegaConf.create(fields)
        OmegaConf.set_struct(cfg, kind == "a struct DictConfig")
    assert _cfg_missing_or_none(cfg, name) is (held in ("absent", "None"))


# --- a field a dataclass config declares, whatever its default ---------------------

#: What a test sets a declared field to, by type: the two values it sweeps
#: (the first is the one it fixes), the field's default, and its type.
_FIELD_VALUES = {
    "int": (1, 2, 0, int),
    "float": (0.5, 1.5, 0.25, float),
    "str": ("a", "b", "z", str),
    "bool": (True, False, True, bool),
    "list": ([1, 2], [3], [0], list[int]),
}

#: Each kind of default a dataclass field can have: a value, a factory, `???`
#: (OmegaConf's MISSING), None, or none at all (a required field).
_DEFAULTS = ["plain", "factory", "???", "None", "none"]


def _declaring(default: str, of: str, typed: bool, maker: str):
    """A config declaring ``width`` (its default of the kind ``default``,
    a value of type ``of``; the field typed so when ``typed``, else
    ``Any``) and ``other: 0``: a dataclass type, an instance of one, or
    hydra-zen's ``make_config`` (which makes a list's default a factory,
    and types every field ``Any``)."""
    from hydra_zen import make_config
    from omegaconf import MISSING

    dflt, kind = _FIELD_VALUES[of][2], _FIELD_VALUES[of][3]
    if maker == "make_config":
        if default == "none":
            return make_config("width", other=0)
        value = {"plain": dflt, "factory": [dflt], "???": MISSING, "None": None}
        return make_config(width=value[default], other=0)
    # Keyword-only, so a required field may come before one with a default.
    if default == "factory":
        factory = lambda: copy.copy(dflt)  # noqa: E731
        field = dataclasses.field(default_factory=factory, kw_only=True)
    elif default == "none":
        field = dataclasses.field(kw_only=True)
    else:
        held = {"plain": dflt, "???": MISSING, "None": None}[default]
        field = dataclasses.field(default=held, kw_only=True)
    annotation = (kind | None if default == "None" else kind) if typed else Any
    Config = dataclasses.make_dataclass(
        "Config",
        [
            ("width", annotation, field),
            ("other", Any, dataclasses.field(default=0, kw_only=True)),
        ],
    )
    if maker == "instance":
        return Config(width=MISSING) if default == "none" else Config()
    return Config


def _job_overrides(working_dir: Path, cell_dir: int | str) -> list[str]:
    """The overrides the job in ``working_dir / cell_dir`` ran with, as its
    snapshot holds them."""
    from mushin._sweep_io import job_override_texts

    texts, errors = job_override_texts(working_dir / str(cell_dir) / ".hydra")
    assert texts is not None, errors
    return texts


@settings(**_TMP, max_examples=25)  # each example runs a sweep
@given(
    default=st.sampled_from(_DEFAULTS),
    of=st.sampled_from(sorted(_FIELD_VALUES)),
    typed=st.booleans(),
    swept=st.booleans(),
    maker=st.sampled_from(["dataclass", "instance", "make_config"]),
)
# The reported input: "Could not append to config. An item is already at".
@example(default="factory", of="str", typed=False, swept=False, maker="make_config")
@example(default="factory", of="int", typed=True, swept=True, maker="dataclass")
@example(default="none", of="list", typed=False, swept=False, maker="make_config")
@example(default="None", of="bool", typed=True, swept=True, maker="instance")
def test_a_field_the_config_declares_is_overridden_not_appended(
    tmp_path, default, of, typed, swept, maker
):
    """A field a dataclass config declares (a type, an instance, or
    hydra-zen's `make_config`), swept or fixed by run(), reaches each cell's
    task as given, whatever its default (a value, a factory, `???`, None,
    or none), its type, and the value's type; its override is written as
    one of a key the config holds, `width=...`, but onto None, which is
    appended as before (`+width=...`; Hydra takes either there).
    Regression: every release: the `+` was decided by the class's
    attributes, and a field with a default_factory or no default has none,
    so `make_config(width=[64, 64])` then `run(width="a")` failed with
    Hydra's "Could not append to config", and a required field's override
    was written as one of a key the config lacks."""
    assume(not (default == "plain" and of == "list" and maker != "make_config"))
    one, two = _FIELD_VALUES[of][:2]
    passed = multirun([one, two]) if swept else hydra_list(one) if of == "list" else one
    wd = _fresh(tmp_path) / "s"
    _taking("width", has_default=False)(_declaring(default, of, typed, maker)).run(
        width=passed, working_dir=str(wd)
    )
    values = [one, two] if swept else [one]
    seen = [_seen(wd, job) for job in range(len(values))]
    assert [(type(v), v) for v in seen] == [(type(v), v) for v in values]
    for job in range(len(values)):
        (text,) = [
            t for t in _job_overrides(wd, job) if t.lstrip("+").startswith("width=")
        ]
        assert text.startswith("+") is (default == "None"), text


@given(
    default=st.sampled_from([*_DEFAULTS, "undeclared"]),
    maker=st.sampled_from(["dataclass", "instance", "make_config"]),
)
def test_a_dataclass_config_holds_every_field_it_declares(default, maker):
    """A dataclass config (a type, an instance, or `make_config`'s) holds
    every field it declares, whatever its default, for the `+` decision:
    one is appended only when it is not declared, or holds None.
    Regression: every release: a field with a default_factory or no default
    has no class attribute, and was taken for absent."""
    from mushin.workflows import _cfg_missing_or_none

    if default == "undeclared":
        cfg = _declaring("plain", "int", False, maker)
        assert _cfg_missing_or_none(cfg, "depth") is True
    else:
        cfg = _declaring(default, "int", False, maker)
        assert _cfg_missing_or_none(cfg, "width") is (default == "None")


@dataclasses.dataclass
class _Interpolating:
    """`opt` holds a dict whose `adam` interpolates `base`, untyped."""

    base: Any = dataclasses.field(default_factory=lambda: {"lr": 0.1})
    opt: Any = dataclasses.field(default_factory=lambda: {"adam": "${base}"})
    other: Any = 0


def _holding_opt(held: str):
    """A config holding a dict at `opt` (and `other: 0`), as ``held`` says."""
    from hydra_zen import make_config

    return {
        "a field whose default a factory makes": lambda: make_config(
            opt={"adam": {"lr": 0.1}}, other=0
        ),
        "a dict another field interpolates": lambda: _Interpolating,
        "a DictConfig's key": lambda: OmegaConf.create(
            {"opt": {"adam": {"lr": 0.1}}, "other": 0}
        ),
    }[held]()


@pytest.mark.parametrize(
    "held",
    [
        "a field whose default a factory makes",
        "a dict another field interpolates",
        "a DictConfig's key",
    ],
)
def test_a_dict_swept_onto_a_key_the_config_holds_adds_the_keys_it_lacks(
    tmp_path, held
):
    """A dict swept onto a key the config holds a dict at merges into that
    dict in each job, as Hydra merges it, a key the dict there lacks added,
    one inside a dict an interpolation there names too: its override is
    written `++opt=...`, which merges with struct mode off.

    Regression: unreleased (9331d5a, found in review of bb00b4c): the
    override of a field whose default a factory makes lost its `+` and was
    written `opt=...`, which Hydra merges under struct mode, so every such
    sweep failed at launch with "Could not override 'opt'" ("Key 'beta' is
    not in struct"), where it ran, written `+opt=...`; onto a DictConfig's
    key, written `opt=...`, it never ran."""
    values = [{"adam": {"beta": 0.9}}, {"adam": {"beta": 0.8}}]
    wd = _fresh(tmp_path) / "s"
    _taking("opt", has_default=False)(_holding_opt(held)).run(
        opt=multirun(values), working_dir=str(wd)
    )
    for job, beta in enumerate([0.9, 0.8]):
        seen = _seen(wd, job)
        if OmegaConf.is_config(seen):
            seen = OmegaConf.to_container(seen, resolve=True)
        assert seen == {"adam": {"lr": 0.1, "beta": beta}}
        (text,) = [
            t for t in _job_overrides(wd, job) if t.lstrip("+").startswith("opt=")
        ]
        assert text.startswith("++opt="), text


def test_a_dict_sweep_written_with_plus_resumes_every_cell(tmp_path, monkeypatch):
    """A sweep of dicts onto a field whose default a factory makes, written
    `+opt=...` as mushin wrote it before it wrote such a field's override
    without `+`, resumes with every cell reused, its overrides then written
    `++opt=...`, and reads back whole: a resume keys a cell by the combo its
    record holds, and a reload a dir by its overrides parsed, which drops
    either prefix."""
    from hydra_zen import make_config

    calls = tmp_path / "calls.txt"

    def task(opt, other):
        with calls.open("a", encoding="utf-8") as f:
            f.write(f"{opt['adam']['beta']}\n")
        return dict(v=opt["adam"]["lr"] + opt["adam"]["beta"])

    W = type("W", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})
    config = make_config(opt={"adam": {"lr": 0.1}}, other=0)
    wd = _fresh(tmp_path) / "s"

    def sweep(resume):
        W(config).run(
            opt=multirun([{"adam": {"beta": 0.9}}, {"adam": {"beta": 0.8}}]),
            working_dir=str(wd),
            resume=resume,
        )

    with monkeypatch.context() as patched:
        _appended_by_attribute(patched)
        sweep(resume=False)
    before = sorted(_job_overrides(wd, 1))
    assert before == ["+opt={adam:{beta:0.8}}"]
    sweep(resume=True)
    assert calls.read_text(encoding="utf-8").split() == ["0.9", "0.8"]
    after = sorted(_job_overrides(wd, 1))
    assert after == ["++opt={adam:{beta:0.8}}"]
    parse = MultiRunMetricsWorkflow._parse_overrides
    assert parse(before) == parse(after)
    back = W().load_from_dir(wd, "mushin_metrics.json").to_xarray()["v"]
    assert sorted(back.values.ravel().tolist()) == pytest.approx([0.9, 1.0])


# --- a key that names a config group -----------------------------------------------


def _experiment(model, other: int = 0):
    """What `builds(_experiment, populate_full_signature=True)` configures:
    a required `model`, and `other`."""


def _primary(kind: str):
    """A primary config of ``kind`` that has a `model` (a field it declares,
    a key it holds, or its defaults list's entry) and `other: 0`."""
    from hydra_zen import builds, make_config

    defaults = {
        "defaults names it": {"model": "small"},
        "defaults names it as null": {"model": None},
        "defaults names it optional": {"optional model": "small"},
        "defaults names it absolute": {"/model": "small"},
        "defaults names it at a package": {"model@model": "small"},
        "defaults overrides it": [{"model": "small"}, {"override /model": "big"}],
        "defaults loads one of its configs": "model/small",
        "defaults names a group under it": {"model/encoder": "x"},
    }
    if kind in defaults:
        entries = defaults[kind]
        entries = entries if isinstance(entries, list) else [entries]
        return make_config(model=None, other=0, hydra_defaults=["_self_", *entries])
    return {
        "a required field": lambda: make_config("model", other=0),
        "a field with a default_factory": lambda: make_config(
            model={"width": 2}, other=0
        ),
        "a field holding None": lambda: make_config(model=None, other=0),
        "a required parameter of builds": lambda: builds(
            _experiment, populate_full_signature=True
        ),
        "a dict's key": lambda: {"model": {"width": 1}, "other": 0},
        "a DictConfig's key": lambda: OmegaConf.create(
            {"model": {"width": 1}, "other": 0}
        ),
        "a dict's defaults name it": lambda: {
            "defaults": ["_self_", {"model": "small"}],
            "model": None,
            "other": 0,
        },
    }[kind]()


#: Each primary config `_primary` makes, and whether its defaults list names
#: the group `model`, so that its override is not appended.
_GROUP_PRIMARIES = {
    "a required field": False,
    "a field with a default_factory": False,
    "a field holding None": False,
    "a required parameter of builds": False,
    "a dict's key": False,
    "a DictConfig's key": False,
    "a dict's defaults name it": True,
    "defaults names it": True,
    "defaults names it as null": True,
    "defaults names it optional": True,
    "defaults names it absolute": True,
    "defaults names it at a package": True,
    "defaults overrides it": True,
    # A string entry is a config Hydra loads, not a group's entry: `+`.
    "defaults loads one of its configs": False,
    "defaults names a group under it": False,
}


def _on_a_search_path(tmp_path, options: dict[str, str]) -> str:
    """The override that puts a new config dir on Hydra's search path,
    holding each of ``options`` (``{"model/small": "width: 4"}``) as a YAML
    file: a config group Hydra finds there, and not in its ConfigStore."""
    conf = _fresh(tmp_path)
    for name, text in options.items():
        (conf / f"{name}.yaml").parent.mkdir(parents=True, exist_ok=True)
        (conf / f"{name}.yaml").write_text(f"{text}\n", encoding="utf-8")
    return f"hydra.searchpath=[file://{conf.as_posix()}]"


def _added_by_a_plugin(monkeypatch, searchpath: str) -> None:
    """Makes Hydra find a ``SearchPathPlugin`` that puts the config dir of
    ``searchpath`` (`_on_a_search_path`'s override) on every run's search
    path, as an installed plugin does. Only in the test that asks: with a
    plugin installed for the whole suite, every run would set Hydra up to
    find its groups, and the path a run without one takes would go
    untested."""
    from hydra.core.config_search_path import ConfigSearchPath
    from hydra.core.plugins import Plugins
    from hydra.plugins.search_path_plugin import SearchPathPlugin

    path = searchpath.partition("=")[2][1:-1]

    class _Conf(SearchPathPlugin):
        def manipulate_search_path(self, search_path: ConfigSearchPath) -> None:
            search_path.append(provider="mushin-test", path=path)

    discover = Plugins.discover

    def discovered(self, supertype=None):
        found = discover(self, supertype)
        return [*found, _Conf] if supertype is SearchPathPlugin else found

    monkeypatch.setattr(Plugins, "discover", discovered)


@pytest.mark.config_group("model")
@pytest.mark.parametrize(
    "source", ["the ConfigStore", "a search path", "a SearchPathPlugin"]
)
@pytest.mark.parametrize("swept", [True, False], ids=["swept", "fixed"])
@pytest.mark.parametrize("kind", list(_GROUP_PRIMARIES))
def test_a_config_group_is_swept_or_fixed_over_any_primary(
    tmp_path, restore_config_group, monkeypatch, kind, swept, source
):
    """A key that names a config group (`model`, its options in the
    ConfigStore, or in a config dir a `hydra.searchpath` override adds) is
    swept or fixed by run() over a primary config that declares a field of
    its name (required, a default_factory, None, a required parameter of
    `builds`), holds it as a dict's or DictConfig's key, or names the group
    in its defaults list in any of Hydra's forms: each cell's task gets the
    option's config. Its override appends the group (`+model=...`) unless
    the defaults list names it, where `+` would add it twice ("appears more
    than once") and the override replaces its entry. Regression: unreleased
    (found in review of the field and key look-ups above): a declared field
    or held key took the `+` away, and Hydra refused the override ("Could
    not override 'model'. No match in the defaults list"), where main ran
    it; main also appended onto a defaults list that names the group, and
    refused a DictConfig's key. Regression: 0.21.0 (#448), for a group only
    on a search path: run() decided its `+` as a field's, so most of these
    failed with one of those errors; and #464, for a group only on a path a
    SearchPathPlugin adds, which run() did not ask Hydra about."""
    from hydra.core.config_store import ConfigStore

    overrides = []
    if source == "the ConfigStore":
        store = ConfigStore.instance()
        store.store(group="model", name="small", node={"width": 4})
        store.store(group="model", name="big", node={"width": 8})
        store.store(group="model/encoder", name="x", node={"depth": 1})
    else:
        searchpath = _on_a_search_path(
            tmp_path,
            {
                "model/small": "width: 4",
                "model/big": "width: 8",
                "model/encoder/x": "depth: 1",
            },
        )
        if source == "a search path":
            overrides.append(searchpath)
        else:
            _added_by_a_plugin(monkeypatch, searchpath)
    wd = _fresh(tmp_path) / "s"
    passed = multirun(["small", "big"]) if swept else "big"
    _taking("model", has_default=False)(_primary(kind)).run(
        model=passed, working_dir=str(wd), overrides=overrides
    )
    widths = [4, 8] if swept else [8]
    seen = [_seen(wd, job) for job in range(len(widths))]
    assert [cell["width"] for cell in seen] == widths
    for job in range(len(widths)):
        (text,) = [
            t for t in _job_overrides(wd, job) if t.lstrip("+").startswith("model=")
        ]
        assert text.startswith("+") is not _GROUP_PRIMARIES[kind], text


#: The primaries whose defaults list chooses an option of `model` itself,
#: with the width it gives.
_CHOSEN_BY_DEFAULTS = {
    "defaults names it": 4,
    "defaults names it optional": 4,
    "defaults names it absolute": 4,
    "defaults names it at a package": 4,
    "defaults overrides it": 8,
}


#: Each primary with each way its option is chosen: swept or fixed by run(),
#: or by the primary's own defaults list where it names one.
_CHOSEN_HOW = [
    (kind, chosen)
    for kind in _GROUP_PRIMARIES
    for chosen in ("swept", "fixed", "by its defaults")
    if chosen != "by its defaults" or kind in _CHOSEN_BY_DEFAULTS
]


@pytest.mark.config_group("model")
@pytest.mark.parametrize("source", ["the ConfigStore", "a search path"])
@pytest.mark.parametrize("key", ["width", "depth"], ids=["held", "added"])
@pytest.mark.parametrize(
    ("kind", "chosen"), _CHOSEN_HOW, ids=[f"{k}-{c}" for k, c in _CHOSEN_HOW]
)
def test_a_key_under_a_chosen_config_group_is_set_in_each_cell(
    tmp_path, restore_config_group, kind, chosen, key, source
):
    """A key under a config group (`model.width`), given beside the group's
    option (swept or fixed by run(), or chosen by the primary's defaults
    list), reaches each cell's task set, over any primary, whether the
    option holds the key or not, and wherever Hydra finds the group.

    Regression: 0.21.0 (found in audit 12): run() decided the key's
    `+` from the primary alone, so where it lacks the key (it names the
    group in its defaults list, holds None or a dict without it) run()
    wrote `+model.width=...`, which Hydra refuses onto a key the option
    holds ("Could not append to config. An item is already at
    'model.width'"): every job failed, setting a field of a chosen option,
    Hydra's most common override. It now writes `++` there."""
    from hydra.core.config_store import ConfigStore

    overrides = []
    if source == "the ConfigStore":
        store = ConfigStore.instance()
        store.store(group="model", name="small", node={"width": 4})
        store.store(group="model", name="big", node={"width": 8})
        store.store(group="model/encoder", name="x", node={"depth": 1})
    else:
        overrides.append(
            _on_a_search_path(
                tmp_path,
                {
                    "model/small": "width: 4",
                    "model/big": "width: 8",
                    "model/encoder/x": "depth: 1",
                },
            )
        )
    wd = _fresh(tmp_path) / "s"
    given = {"swept": multirun(["small", "big"]), "fixed": "big"}
    widths = (
        {"swept": [4, 8], "fixed": [8]}[chosen]
        if chosen in given
        else [_CHOSEN_BY_DEFAULTS[kind]]
    )
    _taking("model", has_default=False)(_primary(kind)).run(
        **({"model": given[chosen]} if chosen in given else {}),
        **{f"model.{key}": 3},
        working_dir=str(wd),
        overrides=overrides,
    )
    for job, width in enumerate(widths):
        seen = _seen(wd, job)
        assert seen["width"] == (3 if key == "width" else width), seen
        assert seen[key] == 3, seen


#: A key run() sets (``key``, its path in each cell's config) that an option
#: holds wherever its package puts it, each with the primary's defaults
#: list, the keywords and the raw overrides run() is given, and the number
#: of cells. The primary holds `model: {depth: 1}` and `other: 0` too.
_HELD_ELSEWHERE = {
    "an option at another package, chosen by the defaults list": (
        [{"model@foo": "small"}],
        {"foo.width": 3},
        [],
        "foo.width",
        1,
    ),
    "an option at another package, swept": (
        [],
        {"model@foo": multirun(["small", "big"]), "foo.width": 3},
        [],
        "foo.width",
        2,
    ),
    "an `_global_` option, chosen by the defaults list": (
        [{"glob": "g"}],
        {"width": 3},
        [],
        "width",
        1,
    ),
    "an `_global_` experiment config, appended by a raw override": (
        [],
        {"model.width": 3},
        ["+experiment=e1"],
        "model.width",
        1,
    ),
    "an option placed under another group's key": (
        [{"/enc@model.encoder": "x"}],
        {"model.encoder.depth": 3},
        [],
        "model.encoder.depth",
        1,
    ),
    "a nested group's option, chosen by the defaults list": (
        [{"model/encoder": "x"}],
        {"model.encoder.depth": 3},
        [],
        "model.encoder.depth",
        1,
    ),
    "a nested group's option, swept": (
        [],
        {"model/encoder": multirun(["x", "y"]), "model.encoder.depth": 3},
        [],
        "model.encoder.depth",
        2,
    ),
}


@pytest.mark.config_group("model", "enc", "glob", "experiment")
@pytest.mark.parametrize("case", list(_HELD_ELSEWHERE))
def test_a_key_an_option_holds_wherever_its_package_puts_it_is_set(
    tmp_path, restore_config_group, case
):
    """A key the primary lacks, which an option the run composes holds
    (an option at another package, an `_global_` one, an experiment config
    a raw override appends, a nested group's), is set in each cell.

    Regression: 0.21.0 (found in review of the fix above, which wrote `++`
    only under a group chosen through its own key): run() wrote `+` for
    such a key, which Hydra refuses onto a key the option holds ("Could not
    append to config. An item is already at 'foo.width'"), so every job
    failed. It writes `++` wherever the job composes more than the task
    config and the overrides: an override chooses a group, or the defaults
    list names anything."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="model", name="small", node={"width": 4})
    store.store(group="model", name="big", node={"width": 8})
    store.store(group="model/encoder", name="x", node={"depth": 1})
    store.store(group="model/encoder", name="y", node={"depth": 2})
    store.store(group="enc", name="x", node={"depth": 1})
    store.store(group="glob", name="g", node={"width": 4}, package="_global_")
    store.store(
        group="experiment", name="e1", node={"model": {"width": 8}}, package="_global_"
    )
    defaults, keywords, overrides, key, cells = _HELD_ELSEWHERE[case]
    primary = {"model": {"depth": 1}, "other": 0}
    if defaults:
        primary = {"defaults": ["_self_", *defaults], **primary}
    wd = _fresh(tmp_path) / "s"
    _Echo(primary).run(**keywords, overrides=overrides, working_dir=str(wd))
    for job in range(cells):
        node = _seen(wd, job)
        for part in key.split("."):
            node = node[part]
        assert node == 3, (job, _seen(wd, job))
    assert not (wd / str(cells)).exists()


@pytest.mark.parametrize(
    ("key", "raw"),
    [
        ("foo", "foo=5"),
        ("foo", "+foo=5"),
        ("foo", "foo=5,6"),
        ("foo.d", "++foo.d=5"),
        ("model.depth", "+model.depth=5,6"),
    ],
)
def test_a_key_given_as_a_keyword_and_in_overrides_is_refused(tmp_path, key, raw):
    """A key given both as run()'s keyword and as a raw override is refused
    before anything launches, naming both.

    Regression: 0.21.0 (found in review of the fix above): Hydra applied
    one and dropped the other, or, with prefixes that differ (`+model.depth
    =5,6` beside run()'s `++model.depth=3`), kept both and ran a job per
    value of the raw sweep, each set to the keyword's value, while the grid
    counted one: neither said so."""
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=rf"`{re.escape(key)}` is given twice"):
        _Echo({"foo": 1, "model": {"depth": 1}, "other": 0}).run(
            **{key: 3}, overrides=[raw], working_dir=str(wd)
        )
    assert not wd.exists()


@dataclasses.dataclass
class _GroupSmall:
    width: int = 4


@dataclasses.dataclass
class _GroupBig:
    width: int = 32


@dataclasses.dataclass
class _GroupPrimary:
    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": "small"}]
    )
    model: Any = MISSING


class _GroupWidth(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        Path("seen.pkl").write_bytes(pickle.dumps({"width": model.width}))
        return dict(v=float(model.width))


@pytest.mark.config_group("model")
@pytest.mark.parametrize("where", ["s", "${oc.select:hydra.runtime.choices.model,x}"])
@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry run"])
@pytest.mark.parametrize(
    "values",
    [["big", {"width": 8}], [{"width": 8}, "big"], [{"width": 8}, {"width": 16}]],
    ids=["an option, then a dict", "a dict, then an option", "dicts"],
)
def test_a_dict_swept_onto_a_config_groups_key_is_refused(
    tmp_path, restore_config_group, values, dry_run, where
):
    """A config group's key swept over a dict, beside an option's name or
    another dict, is refused before launch, a dry run's included, naming
    the key and what to sweep instead: the dict merges into the option the
    defaults list names, whose name every reader gives the cell, so two
    such values would be one cell.

    Regression: unreleased (round 17, Q1, Q5): round 15 wrote `++model=`
    for it, which Hydra refuses for an option's name ("force-add of config
    groups is not supported: '++model=big'"); round 16 ran it, naming a
    dict's cell by the value its job received, which a fixed `++model=...`
    beside a sweep of options changed in the job's record only, and which
    a driver could not read where the option holds `${hydra:...}`. Main ran
    it, each dict's cell NaN in the dataset. A `working_dir` reading the
    group's choice, which such a sweep would not change, met another
    refusal first, that the choice is each job's (round 17, Q9)."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="model", name="small", node=_GroupSmall)
    store.store(group="model", name="big", node=_GroupBig)
    wd = _fresh(tmp_path) / where
    with pytest.raises(ValueError, match="`model` is a config group") as refused:
        _GroupWidth(_GroupPrimary).run(
            model=multirun(values), working_dir=wd.as_posix(), dry_run=dry_run
        )
    assert "`model.width=multirun([...])`" in str(refused.value)
    assert "store(group='model'" in str(refused.value)
    assert not wd.exists()


@pytest.mark.config_group("model")
@pytest.mark.parametrize("raw", ["model=big", "+model=big", "++model={width:8}"])
def test_a_group_chosen_twice_is_refused_and_a_value_merged_into_its_option_is_not(
    tmp_path, restore_config_group, raw
):
    """A config group's key given as run()'s keyword, which chooses its
    option, and as a raw override that chooses one too (`model=big`,
    `+model=big`) is refused like any key given twice; a raw `++model=
    {width:8}` sets a value on the node the chosen option fills, which
    Hydra merges into each job's option, so it runs.

    Regression: unreleased (review of the refusal above, which refused the
    merge too: a fixed dict beside a sweep of a group's options is a
    pattern the views tests pin)."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="model", name="small", node=_GroupSmall)
    store.store(group="model", name="big", node=_GroupBig)
    wd = _fresh(tmp_path) / "s"
    run = dict(model=multirun(["small", "big"]), overrides=[raw], working_dir=str(wd))
    if not raw.startswith("++"):
        with pytest.raises(ValueError, match="`model` is given twice"):
            _GroupWidth(_GroupPrimary).run(**run)
        assert not wd.exists()
        return
    _GroupWidth(_GroupPrimary).run(**run)
    for job in range(2):
        assert pickle.loads((wd / str(job) / "seen.pkl").read_bytes()) == {"width": 8}


@dataclasses.dataclass
class _GroupUnchosen:
    """`make_config(model=None)`: the task config's own defaults list
    chooses no option of the `model` group."""

    model: Any = None


@dataclasses.dataclass
class _GroupByExperiment:
    """A task config whose defaults list chooses an `experiment` option,
    whose own defaults choose `/model`'s `small`."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"experiment": "e1"}]
    )
    model: Any = None


@dataclasses.dataclass
class _GroupNamedNull:
    """A task config whose defaults list names the `model` group with no
    option (`model: null`), Hydra's place for a choice an override makes."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": None}]
    )
    model: Any = None


@dataclasses.dataclass
class _GroupDeclaresNothing:
    """A dataclass task config whose defaults list chooses `model`'s
    `small` without declaring a `model` field, which Hydra does not let
    the option add."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": "small"}]
    )


def _store_models_and_experiments() -> None:
    """The `model` group's options, `small` and `big`, and the `experiment`
    group's (`@package _global_`): `e1`, whose defaults choose `/model`'s
    `small`, and `e2`, which chooses nothing."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="model", name="small", node=_GroupSmall)
    store.store(group="model", name="big", node=_GroupBig)
    store.store(
        group="experiment",
        name="e1",
        package="_global_",
        node={"defaults": [{"/model": "small"}]},
    )
    store.store(group="experiment", name="e2", package="_global_", node={})


_DICTS = [{"width": 8}, {"width": 16}]


@pytest.mark.config_group("model", "experiment")
@pytest.mark.parametrize(
    "cfg, overrides, swept",
    [
        (_GroupByExperiment, [], {"model": multirun(_DICTS)}),
        (_GroupUnchosen, ["+experiment=e1"], {"model": multirun(_DICTS)}),
        (_GroupUnchosen, ["+experiment=e1", "model=small,{width:8}"], {}),
        (_GroupUnchosen, ["+model=small", "model={width:8},{width:16}"], {}),
        (
            _GroupUnchosen,
            [],
            {"experiment": multirun(["e2", "e1"]), "model": multirun(_DICTS)},
        ),
        (_GroupUnchosen, ["+experiment=e2,e1", "+model={width:8},{width:16}"], {}),
    ],
    ids=[
        "an experiment in the defaults list chooses it",
        "a fixed +experiment= chooses it",
        "a fixed +experiment= beside a raw sweep",
        "a fixed +model= chooses it",
        "a swept experiment chooses it in some cells",
        "a raw sweep of experiments chooses it in some cells",
    ],
)
def test_a_dict_swept_onto_a_group_chosen_outside_the_defaults_list_is_refused(
    tmp_path, restore_config_group, cfg, overrides, swept
):
    """A dict swept onto a config group's key is refused where its job
    chooses an option of the group, whatever chooses it: an option of
    another group (an `experiment` whose defaults choose `/model`), from
    the defaults list, a fixed override or a sweep of that group, or a
    fixed override of the group itself. The refusal names the option the
    dict would merge into.

    Regression: unreleased (round 18, thirteenth review): run() refused the
    dict only where the task config's own defaults list chose the group,
    and the others ran, each dict merged into `small`, which named every
    cell: two cells were one, `small`, one job's result lost and the cell
    complete in `show`, `is_complete` and `failures`, with no warning
    (`small,{width:8}` filed the dict's result under `small`). Main ran
    them, each dict's cell NaN in the dataset. Regression: unreleased
    (#449): an option a swept experiment chooses is seen only where the
    jobs are composed as each experiment's are."""
    _store_models_and_experiments()
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match="`model` is a config group") as refused:
        _GroupWidth(cfg).run(overrides=overrides, working_dir=wd.as_posix(), **swept)
    assert "the option 'small'" in str(refused.value)
    assert not wd.exists()


@pytest.mark.config_group("model", "experiment")
def test_a_dict_swept_onto_a_group_above_the_cell_count_ceiling_composes_nothing(
    tmp_path, restore_config_group, monkeypatch
):
    """The refusal of a dict on a config group composes the jobs' config
    once per combination of the options the other swept group axes choose,
    so the cell-count ceiling comes first: a blown-up grid is refused at
    the cost of counting it, as the guard on values is (round 14, M7).

    Regression: unreleased (#449): the refusal composed ahead of the
    ceiling."""
    import mushin.workflows as w

    _store_models_and_experiments()

    def composed(*args, **kwargs):
        raise AssertionError("composed before the cell-count ceiling")

    monkeypatch.setattr(w, "_composed_choices", composed)
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match="has 4 cells, above the confirm_above limit"):
        _GroupWidth(_GroupUnchosen).run(
            experiment=multirun(["e2", "e1"]),
            model=multirun(_DICTS),
            working_dir=wd.as_posix(),
            confirm_above=3,
        )
    assert not wd.exists()


class _WidthByKey(MultiRunMetricsWorkflow):
    """`_GroupWidth` for a value that reaches the task as a dict: an option
    a YAML file holds, or a dict merged into a field holding None."""

    @staticmethod
    def task(model):
        Path("seen.pkl").write_bytes(pickle.dumps({"width": model["width"]}))
        return dict(v=float(model["width"]))


@pytest.mark.config_group("model", "experiment")
@pytest.mark.parametrize(
    "cfg, overrides, swept",
    [
        (_GroupUnchosen, [], {"model": multirun(_DICTS)}),
        (_GroupUnchosen, ["+model={width:8},{width:16}"], {}),
        (_GroupNamedNull, [], {"model": multirun(_DICTS)}),
        (_GroupByExperiment, ["experiment=e2"], {"model": multirun(_DICTS)}),
        (_GroupUnchosen, ["+experiment=e2"], {"model": multirun(_DICTS)}),
    ],
    ids=[
        "nothing chooses it",
        "nothing chooses it, a raw sweep",
        "the defaults list names it with no option",
        "an override replaces the experiment that chose it",
        "the experiment chosen chooses none",
    ],
)
def test_a_dict_swept_onto_a_group_where_no_option_is_chosen_runs(
    tmp_path, restore_config_group, cfg, overrides, swept
):
    """A dict swept onto a config group's key where no option of the group
    is chosen (the task config's defaults list chooses none, names the
    group with none, or chooses an experiment that an override replaces
    with one that chooses none) runs: Hydra merges each dict into what the
    key holds, and each cell is named by its dict, in the dataset in
    process and on reload.

    Regression: unreleased (#449): run() refused a dict on any group's key,
    as it could not tell before launch whether an option would be chosen.
    Main ran the first of these, named so."""
    _store_models_and_experiments()
    wd = _fresh(tmp_path) / "s"
    workflow = _WidthByKey(cfg)
    workflow.run(overrides=overrides, working_dir=wd.as_posix(), **swept)
    assert [_seen(wd, job)["width"] for job in range(2)] == [8, 16]
    for ds in (
        workflow.to_xarray(),
        _WidthByKey().load_from_dir(wd, "mushin_metrics.json").to_xarray(),
    ):
        assert ds["model"].values.tolist() == _DICTS
        assert ds["v"].values.tolist() == [8.0, 16.0]


def _store_more_experiments() -> None:
    """The `experiment` group's `wide` (`@package _global_`), whose
    defaults choose `/model`'s `big`, and `bare`, which sets `lr` and
    chooses no model, beside `_store_models_and_experiments`'s `e1`, which
    chooses `small`, and `e2`, which chooses nothing; and the `model`
    group's `flat`, stored at `_global_`, whose `width` lands at the top of
    the config rather than under `model`."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(
        group="experiment",
        name="wide",
        package="_global_",
        node={"defaults": [{"/model": "big"}]},
    )
    store.store(group="experiment", name="bare", package="_global_", node={"lr": 0.1})
    store.store(group="model", name="flat", package="_global_", node={"width": 8})


@dataclasses.dataclass
class _GroupNullUndeclared:
    """A dataclass task config whose defaults list names `model` with no
    option and declares no `model` field."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": None}]
    )


@dataclasses.dataclass
class _GroupGlobalUndeclared:
    """A dataclass task config whose defaults list chooses `model`'s
    `flat`, stored at `_global_`, which puts no `model` in the config
    however it is declared."""

    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": "flat"}]
    )


@pytest.mark.config_group("model", "experiment")
@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry run"])
@pytest.mark.parametrize(
    "cfg, given, widths",
    [
        ({"defaults": ["_self_", {"model": "small"}]}, {}, [4]),
        ({"defaults": ["_self_", {"experiment": "e1"}]}, {}, [4]),
        ({}, {"overrides": ["+experiment=e1"]}, [4]),
        ({}, {"overrides": ["+experiment=e1,wide"]}, [4, 32]),
        ({}, {"experiment": multirun(["e1", "wide"])}, [4, 32]),
        ({}, {"experiment@_global_": multirun(["e1", "wide"])}, [4, 32]),
        ({"experiment": None}, {"experiment": multirun(["e1", "wide"])}, [4, 32]),
        (
            {"defaults": ["_self_", {"experiment": "bare"}]},
            {"experiment": multirun(["e1", "wide"])},
            [4, 32],
        ),
        (
            {"defaults": ["_self_", {"experiment@_global_": "bare"}]},
            {"experiment@_global_": multirun(["e1", "wide"])},
            [4, 32],
        ),
        (_GroupDeclaresNothing, {"to_dictconfig": True}, [4]),
    ],
    ids=[
        "a dict's defaults list chooses its option",
        "a dict's defaults list chooses an experiment that chooses it",
        "a fixed +experiment= chooses it",
        "a raw sweep of experiments chooses it",
        "a keyword sweep of experiments chooses it",
        "a keyword sweep of experiments at an @package chooses it",
        "a keyword sweep of experiments over a key that holds None",
        "a sweep replaces a defaults list's experiment that does not",
        "a sweep at an @package replaces the defaults list's experiment there",
        "a dataclass made a dict by to_dictconfig",
    ],
)
def test_a_parameter_a_config_groups_option_gives_is_not_refused(
    tmp_path, restore_config_group, cfg, given, widths, dry_run
):
    """A task parameter that no field of the task config and no override's
    key gives, but that a config group's option puts in each job's config
    (one the defaults list of a dict chooses, or an `@package _global_`
    experiment chosen by the defaults list or an override, fixed or swept,
    as Hydra's own experiment pattern does), is not refused before launch:
    each cell's task gets the option's config.

    Regression: 0.21.0: run() refused each as "the task requires
    parameter(s) 'model' that are not provided by the base config or any
    override", as it read the config's fields and the overrides' keys
    only, though Hydra composed each job with it."""
    _store_models_and_experiments()
    _store_more_experiments()
    wd = _fresh(tmp_path) / "s"
    workflow = _GroupWidth(cfg)
    workflow.run(working_dir=wd.as_posix(), dry_run=dry_run, **given)
    if dry_run:
        assert not wd.exists()
        return
    assert [_seen(wd, job)["width"] for job in range(len(widths))] == widths
    assert workflow.to_xarray()["v"].values.ravel().tolist() == widths


@pytest.mark.config_group("opt")
@pytest.mark.parametrize(
    "defaults, given, lrs",
    [
        ([{"opt@_global_": "sgd"}], {"opt@_global_": "adam"}, [0.01]),
        (
            [{"opt@_global_": "sgd"}],
            {"opt@_global_": multirun(["sgd", "adam"])},
            [0.1, 0.01],
        ),
        ([{"opt": "sgd"}], {"opt@_global_": "adam"}, [0.01]),
        ([{"opt@foo": "sgd"}], {"opt@_global_": "adam"}, [0.01]),
        ([], {"opt@_global_": multirun(["sgd", "adam"])}, [0.1, 0.01]),
    ],
    ids=[
        "the defaults list chooses it at that package",
        "swept, where the defaults list chooses it at that package",
        "the defaults list chooses it at its own package",
        "the defaults list chooses it at another package",
        "the defaults list does not choose it",
    ],
)
def test_a_keyword_choosing_a_group_at_a_package_composes_as_hydra_matches_it(
    tmp_path, restore_config_group, defaults, given, lrs
):
    """A keyword choosing a config group's option at a package
    (`**{"opt@_global_": ...}`) overrides the defaults list's entry for the
    group at that package, the one entry Hydra's `opt@_global_=adam`
    matches, and appends the group (`+opt@_global_=adam`) wherever the list
    has none at it: so each cell's task gets the `lr` its option gives.

    Regression: the key was looked up whole among the run's groups, which
    hold `opt`, so it was taken for a field the config lacks and always
    appended: over the list's `opt@_global_: sgd`, Hydra refuses that
    ("Multiple values for opt@_global_"), no job composed, and run()
    refused `lr` as given by nothing, though the raw `opt@_global_=adam`
    ran."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="opt", name="sgd", node={"lr": 0.1})
    store.store(group="opt", name="adam", node={"lr": 0.01})
    workflow = _Lr({"defaults": ["_self_", *defaults]})
    workflow.run(working_dir=(_fresh(tmp_path) / "s").as_posix(), **given)
    assert workflow.to_xarray()["v"].values.ravel().tolist() == lrs


@pytest.mark.config_group("opt")
def test_a_keyword_sweep_at_a_package_names_the_cell_whose_option_lacks_the_parameter(
    tmp_path, restore_config_group
):
    """Over a defaults list that chooses `opt` at `_global_`, a keyword sweep
    of its options at that package, one of which gives no `lr`, is refused
    before launch, naming that cell, as the raw override's sweep is.

    Regression: the keyword was appended (`+opt@_global_=...`), which Hydra
    refuses there, so no cell composed and the refusal could not say which
    option lacks the parameter."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="opt", name="sgd", node={"lr": 0.1})
    store.store(group="opt", name="nolr", node={"momentum": 0.9})
    wd = _fresh(tmp_path) / "s"
    workflow = _Lr({"defaults": ["_self_", {"opt@_global_": "sgd"}]})
    with pytest.raises(ValueError, match=r"not in the cell where opt@_global_=nolr"):
        workflow.run(
            working_dir=wd.as_posix(),
            **{"opt@_global_": multirun(["sgd", "nolr"])},
        )
    assert not wd.exists()


class _OptimLr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        return dict(v=float(model["optim"]["lr"]))


@pytest.mark.config_group("opt")
@pytest.mark.parametrize(
    "cfg, given, lrs",
    [
        (
            {"defaults": ["_self_", {"opt@model.optim": "sgd"}]},
            {"opt@model.optim": "adam"},
            [0.01],
        ),
        (
            {"defaults": ["_self_", {"opt@model.optim": "sgd"}]},
            {"opt@model.optim": multirun(["sgd", "adam"])},
            [0.1, 0.01],
        ),
        ({"defaults": ["_self_", {"opt": "sgd"}]}, {"opt@model.optim": "adam"}, [0.01]),
        ({}, {"opt@model.optim": "adam"}, [0.01]),
        ({}, {"opt@model.optim": multirun(["sgd", "adam"])}, [0.1, 0.01]),
    ],
    ids=[
        "the defaults list chooses it at that package",
        "a sweep over the defaults list's choice at that package",
        "the defaults list chooses it at another package",
        "nothing else chooses it",
        "a sweep where nothing else chooses it",
    ],
)
def test_a_keyword_choosing_a_group_at_a_dotted_package_composes_as_hydra_matches_it(
    tmp_path, restore_config_group, cfg, given, lrs
):
    """A keyword choosing a config group's option at a dotted package
    (`**{"opt@model.optim": ...}`) is a group's override like one at
    `_global_`: it overrides the defaults list's entry at that package and
    is appended elsewhere, and the option it places gives the task its
    `model`.

    Regression: the key was split at its first dot, as a config path's, so
    its group went unseen: it was appended over the list's
    `opt@model.optim: sgd`, which Hydra refuses ("Multiple values for
    opt@model.optim"), so no cell composed and run() refused `model` as
    given by nothing; and where nothing else chose the group, run()
    refused `opt@model` as a typo of `model`."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="opt", name="sgd", node={"lr": 0.1})
    store.store(group="opt", name="adam", node={"lr": 0.01})
    workflow = _OptimLr(cfg)
    workflow.run(working_dir=(_fresh(tmp_path) / "s").as_posix(), **given)
    assert workflow.to_xarray()["v"].values.ravel().tolist() == lrs


class _EncoderDepth(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        return dict(v=float(model["encoder"]["depth"]))


@pytest.mark.config_group("model", "model/encoder")
@pytest.mark.parametrize(
    "cfg, given",
    [
        ({"defaults": ["_self_", {"model": "small"}]}, {}),
        ({"defaults": ["_self_", {"model": "small"}, {"model/encoder": "x"}]}, {}),
        ({"model": None}, {"model": "small"}),
    ],
    ids=[
        "the defaults list chooses the outer group",
        "the defaults list chooses both",
        "a keyword chooses the outer group",
    ],
)
def test_a_nested_config_group_is_swept_by_its_key(
    tmp_path, restore_config_group, cfg, given
):
    """A nested config group swept by its key (`**{"model/encoder":
    multirun([...])}`) chooses each cell's option under the outer group's,
    however the outer one is chosen, and names each cell by it.

    Regression: 0.21.0 refused the first two as missing `model`, which the
    defaults list gives (`_held_once_composed`), and the third as a typo of
    `model`."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="model", name="small", node={"width": 4})
    store.store(group="model/encoder", name="x", node={"depth": 1})
    store.store(group="model/encoder", name="y", node={"depth": 2})
    wd = _fresh(tmp_path) / "s"
    workflow = _EncoderDepth(cfg)
    workflow.run(
        working_dir=wd.as_posix(), **{"model/encoder": multirun(["x", "y"])}, **given
    )
    ds = workflow.to_xarray()
    assert ds["model/encoder"].values.tolist() == ["x", "y"]
    assert ds["v"].values.ravel().tolist() == [1.0, 2.0]


class _ModelAndDepth(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model, depth):
        return dict(v=float(model.width * depth))


_UNDECLARED = "defaults list names the config group `model`, but a dataclass"


@pytest.mark.config_group("model", "experiment")
@pytest.mark.parametrize(
    "cfg, given, missing, advice",
    [
        ({"defaults": ["_self_", {"model": "small"}]}, {}, "'depth'", None),
        ({}, {"overrides": ["+experiment=e1,wide"]}, "'depth'", None),
        (
            {},
            {"experiment": multirun(["e1", "e2"])},
            "'depth', 'model'",
            "gives `model` in some cells, but not in the cell where experiment=e2,",
        ),
        (
            {},
            {"experiment": multirun(["e2", "e1"])},
            "'depth', 'model'",
            "gives `model` in some cells, but not in the cell where experiment=e2,",
        ),
        (
            {},
            {"overrides": ["+experiment=wide,bare"]},
            "'depth', 'model'",
            "gives `model` in some cells, but not in the cell where experiment=bare,",
        ),
        (
            {},
            {"overrides": ["+experiment=bare,wide"]},
            "'depth', 'model'",
            "gives `model` in some cells, but not in the cell where experiment=bare,",
        ),
        (
            {"defaults": ["_self_", {"experiment": "e1"}]},
            {"experiment": multirun(["e2", "bare"])},
            "'depth', 'model'",
            None,
        ),
        (
            {"defaults": ["_self_", {"model": "small"}]},
            {"overrides": ["+seed=range(0,1,0)"]},
            "'depth', 'model'",
            None,
        ),
        (_GroupDeclaresNothing, {}, "'depth', 'model'", _UNDECLARED),
        (_GroupNullUndeclared, {}, "'depth', 'model'", None),
        (_GroupGlobalUndeclared, {}, "'depth', 'model'", None),
    ],
    ids=[
        "beside a dict's defaults list",
        "beside a raw sweep of experiments",
        "a keyword sweep of experiments gives it in some cells",
        "a keyword sweep listing first an experiment without it",
        "a raw sweep of experiments gives it in some cells",
        "a raw sweep listing first an experiment without it",
        "a sweep replaces the defaults list's experiment that gives it",
        "beside an override no sweeper expands",
        "a dataclass's defaults list cannot add an undeclared field",
        "a dataclass's defaults list names the group with no option",
        "a dataclass's defaults list chooses an option stored at _global_",
    ],
)
def test_a_parameter_no_config_groups_option_gives_is_still_refused(
    tmp_path, restore_config_group, cfg, given, missing, advice
):
    """Where neither a field, an override's key nor the options every job's
    config is composed with give a parameter, it is still refused before
    launch, naming only what is missing. Each job is composed with the
    options it takes: a swept group replaces the option the defaults list
    chooses, which no job then has, and an option only some cells take
    gives the parameter in those only, the refusal naming a cell without
    it, which would fail. A structured config's defaults list cannot add a
    field the dataclass does not declare (Hydra fails its compose: "Key
    'model' not in ..."), and the refusal says to declare it where an
    option is chosen. An override no sweeper expands composes nothing, and
    the refusal stands, as before run() composed anything.

    Regression: unreleased (found in review): composing with every swept
    group left out read the defaults list's option, so a sweep whose jobs
    all lacked the parameter ran, failing in every cell; one that gave it
    in some cells only ran too."""
    _store_models_and_experiments()
    _store_more_experiments()
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(
        ValueError, match=rf"^the task requires parameter\(s\) {missing} that"
    ) as refused:
        _ModelAndDepth(cfg).run(working_dir=wd.as_posix(), **given)
    assert not wd.exists()
    told = str(refused.value)
    for hint in (_UNDECLARED, "in some cells, but not in the cell where"):
        assert (hint in told) is (advice is not None and hint in advice), told
    if advice is not None:
        assert advice in told
    if advice == _UNDECLARED:
        assert "`make_config(model=None, ...)`" in told


@pytest.mark.config_group("model")
def test_a_parameter_named_hydra_is_refused_beside_a_defaults_list(
    tmp_path, restore_config_group
):
    """`hydra` is at the top of every config Hydra composes, but Hydra
    takes that node out of the job's config: a task parameter of that name
    is refused, with why, though a compose holds it.

    Regression: unreleased (found in review): the compose run() made for a
    parameter a config group may give counted `hydra`, so the run launched
    and failed in each cell."""
    from hydra.core.config_store import ConfigStore

    class TakesHydra(MultiRunMetricsWorkflow):
        @staticmethod
        def task(hydra):
            return dict(v=1.0)

    ConfigStore.instance().store(group="model", name="small", node={"width": 4})
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match="`hydra` is Hydra's own config node"):
        TakesHydra({"defaults": ["_self_", {"model": "small"}]}).run(
            working_dir=wd.as_posix()
        )
    assert not wd.exists()


class _Lr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr):
        return dict(v=float(lr))


@pytest.mark.config_group("ga", "gb")
def test_each_combination_of_swept_config_groups_is_composed(
    tmp_path, restore_config_group
):
    """Where two swept config groups' options each give a parameter in some
    of their options only, run() composes each combination of them: a
    parameter one option of either gives in every combination but one is
    refused, naming that cell, and one every combination holds runs. Each
    option composed once beside the other axis's first, whose option gives
    the parameter, would hold it in every job composed, and miss the cell
    `ga=a1, gb=b1`, which would fail (a sample run() composed above 64
    combinations before review).

    Regression: 0.21.0 refused the sweep whose every cell holds `lr` as
    missing it."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="ga", name="a0", package="_global_", node={"lr": 0.1})
    store.store(group="ga", name="a1", package="_global_", node={"ka": 1})
    store.store(group="gb", name="b0", package="_global_", node={"lr": 0.2})
    store.store(group="gb", name="b1", package="_global_", node={"kb": 1})
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=r"parameter\(s\) 'lr' that") as refused:
        _Lr({}).run(
            working_dir=wd.as_posix(),
            ga=multirun(["a0", "a1"]),
            gb=multirun(["b0", "b1"]),
        )
    assert "not in the cell where ga=a1, gb=b1, which would fail" in str(refused.value)
    assert not wd.exists()
    workflow = _Lr({})
    workflow.run(
        working_dir=wd.as_posix(), ga=multirun(["a0", "a1"]), gb=multirun(["b0"])
    )
    assert workflow.to_xarray()["v"].values.ravel().tolist() == [0.2, 0.2]


@pytest.mark.config_group("model", "experiment")
def test_a_sweep_of_too_many_group_combinations_to_compose_is_refused(
    tmp_path, restore_config_group, monkeypatch
):
    """Above `_HELD_COMPOSES` combinations of the swept config groups'
    options, run() composes none, and refuses a parameter only their
    options give, saying why and how to run it: a default in the task's
    signature, which each job's config overrides where it holds the
    parameter.

    Regression: unreleased (found in review): above the cap run() composed
    a sample of the jobs and accepted a parameter every sampled job held,
    though a job outside the sample lacked it."""
    import mushin.workflows as w

    _store_models_and_experiments()
    _store_more_experiments()
    monkeypatch.setattr(w, "_HELD_COMPOSES", 1)
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=r"parameter\(s\) 'model' that") as refused:
        _GroupWidth({}).run(
            working_dir=wd.as_posix(), experiment=multirun(["e1", "wide"])
        )
    told = str(refused.value)
    assert "this sweep has 2, more than the 1 it composes" in told, told
    assert "give `model` a default in the task's signature" in told, told
    assert not wd.exists()

    class _WidthOrNone(MultiRunMetricsWorkflow):
        @staticmethod
        def task(model=None):
            return dict(v=float(model.width))

    workflow = _WidthOrNone({})
    workflow.run(working_dir=wd.as_posix(), experiment=multirun(["e1", "wide"]))
    assert workflow.to_xarray()["v"].values.ravel().tolist() == [4.0, 32.0]


#: The options of the group `model`, as YAML files on a search path.
_MODEL_FILES = {"model/small": "width: 4", "model/big": "width: 32"}


@pytest.mark.parametrize("given", ["an override", "the config", "a SearchPathPlugin"])
@pytest.mark.parametrize("where", ["s", "${oc.select:hydra.runtime.choices.model,x}"])
@pytest.mark.parametrize(
    "swept",
    [
        {"model": multirun(_DICTS)},
        {"model": multirun(["big", {"width": 8}])},
        {"overrides": ["model={width:8},{width:16}"]},
    ],
    ids=["dicts", "an option, then a dict", "a raw sweep of dicts"],
)
def test_a_dict_swept_onto_a_group_only_on_a_search_path_is_refused(
    tmp_path, monkeypatch, swept, where, given
):
    """A dict swept onto the key of a config group Hydra finds only on a
    search path (its options YAML files in a config dir that a
    `hydra.searchpath` override adds, the task config's own, or one an
    installed SearchPathPlugin adds), whose
    option `small` the defaults list chooses, is refused before launch, as
    one on a ConfigStore group is, a working_dir reading the group's choice
    included: that refusal says why, where the working_dir's would only say
    the choice is each job's.

    Regression: 0.21.0 (#448): run() asked only the ConfigStore whether the
    key names a group, and ran the sweep, each dict merged into `small`,
    which named every cell: the dicts were one cell, one job's result lost
    (on 0.21.0, each such cell NaN in the dataset). Regression: #464, for
    a path only a SearchPathPlugin adds, which run() did not ask Hydra
    about."""
    searchpath = _on_a_search_path(tmp_path, _MODEL_FILES)
    keywords = {k: v for k, v in swept.items() if k != "overrides"}
    overrides = list(swept.get("overrides", []))
    if given == "an override":
        cfg = _GroupPrimary
        overrides.insert(0, searchpath)
    elif given == "a SearchPathPlugin":
        cfg = _GroupPrimary
        _added_by_a_plugin(monkeypatch, searchpath)
    else:
        cfg = OmegaConf.structured(_GroupPrimary)
        with open_dict(cfg):
            cfg.hydra = {"searchpath": [searchpath.partition("=")[2][1:-1]]}
    wd = _fresh(tmp_path) / where
    with pytest.raises(ValueError, match="`model` is a config group") as refused:
        _WidthByKey(cfg).run(working_dir=wd.as_posix(), overrides=overrides, **keywords)
    assert "the option 'small'" in str(refused.value)
    assert "`model.width=multirun([...])`" in str(refused.value)
    assert not wd.parent.joinpath("s").exists()
    assert not wd.parent.joinpath("x").exists()


@pytest.mark.parametrize(
    "values", [_DICTS, ["big", {"width": 8}]], ids=["dicts", "an option, then a dict"]
)
def test_a_dict_swept_onto_a_group_only_on_a_search_path_runs_where_none_is_chosen(
    tmp_path, values
):
    """A dict swept onto the key of a config group Hydra finds only on a
    search path, where no option of it is chosen, runs as one on a
    ConfigStore group does: each dict's cell is named by its dict, in the
    dataset in process and on reload, and an option's by its name. Each
    job's override appends (`+model=...`): an axis not all dicts is never
    written `++`, which Hydra refuses for an option's name ("force-add of
    config groups is not supported: '++model=big'").

    Regression: unreleased (round 17, Q7): a dict among the values made
    run() write `++model=...`, as onto a field, and the launch failed, where
    main ran it. Since #448 run() knows such a group as one, and this
    sweep still runs: a dict on a group is refused only where an option of
    it is chosen."""
    searchpath = _on_a_search_path(tmp_path, _MODEL_FILES)
    wd = _fresh(tmp_path) / "s"
    workflow = _WidthByKey(_GroupUnchosen)
    workflow.run(model=multirun(values), working_dir=str(wd), overrides=[searchpath])
    widths = [32 if v == "big" else v["width"] for v in values]
    assert [_seen(wd, job)["width"] for job in range(2)] == widths
    for ds in (
        workflow.to_xarray(),
        _WidthByKey().load_from_dir(wd, "mushin_metrics.json").to_xarray(),
    ):
        assert ds["model"].values.tolist() == values
        assert ds["v"].values.tolist() == [float(w) for w in widths]
    for job in range(2):
        (text,) = [
            t for t in _job_overrides(wd, job) if t.lstrip("+").startswith("model=")
        ]
        assert text.startswith("+model="), text


@pytest.mark.config_group("model")
@pytest.mark.parametrize("source", ["the ConfigStore", "a search path"])
@pytest.mark.parametrize(
    "values", [_DICTS, ["big", {"width": 8}]], ids=["dicts", "an option, then a dict"]
)
def test_a_working_dir_reading_a_groups_choice_beside_a_sweep_of_dicts(
    tmp_path, restore_config_group, values, source
):
    """A sweep of dicts alone onto a config group's key, where no option of
    the group is chosen, chooses none in any job, so a working_dir reading
    the group's choice (`${oc.select:hydra.runtime.choices.model,x}`) names
    one dir for the whole sweep, its fallback; beside an option's name the
    choice is each job's, and the working_dir is refused before anything
    is written, naming it. The same for a group in the ConfigStore and one
    only on a search path.

    Regression: unreleased (#448, #449): the sweep of dicts was refused on a
    ConfigStore group (any dict on a group's key was), and a dict's job was
    taken to choose an option, refusing such a working_dir as reading one;
    beside an option's name, on a group only on a search path, the
    working_dir was not refused, and every cell ran under the dir its
    sweep's config named."""
    from hydra.core.config_store import ConfigStore

    overrides = []
    if source == "the ConfigStore":
        ConfigStore.instance().store(group="model", name="big", node=_GroupBig)
    else:
        overrides.append(_on_a_search_path(tmp_path, _MODEL_FILES))
    root = _fresh(tmp_path)
    workflow = _WidthByKey(_GroupUnchosen)
    run = functools.partial(
        workflow.run,
        model=multirun(values),
        working_dir=f"{root.as_posix()}/${{oc.select:hydra.runtime.choices.model,x}}",
        overrides=overrides,
    )
    if values == _DICTS:
        run()
        assert workflow.working_dir == (root / "x").resolve()
        assert workflow.to_xarray()["model"].values.tolist() == _DICTS
    else:
        with pytest.raises(
            ValueError, match="reads `hydra.runtime.choices.model`, which only each"
        ):
            run()
        assert list(root.iterdir()) == []


class _Killed(BaseException):
    """A job's process killed: no handler of mushin's or Hydra's catches it,
    so the sweep stops where it is, as when its driver is killed."""


def _appended_by_attribute(monkeypatch):
    """Make run() decide a top-level override's `+` as it did before it read
    a dataclass config's fields: by the class's attributes, which a field
    with a default_factory or no default does not have."""
    import mushin.workflows as workflows

    real = workflows._cfg_missing_or_none

    def before(cfg, key, groups=None):
        if "." not in key and dataclasses.is_dataclass(cfg):
            return not hasattr(cfg, key) or getattr(cfg, key) is None
        return real(cfg, key, groups)

    monkeypatch.setattr(workflows, "_cfg_missing_or_none", before)


class _Declared:
    """A sweep over `make_config("depth", widths=[64, 64])` (a field with no
    default, and one with a default_factory) in ``tmp_path / "s"``, whose
    task logs each call, fails for `depth=2` while ``fail`` exists, and is
    killed there while ``kill`` exists; its cells' dirs are named by their
    job number, or by ``subdir``."""

    def __init__(self, tmp_path, subdir: str | None = None):
        from hydra_zen import make_config

        self.subdir = subdir
        self.wd = tmp_path / "s"
        self.calls = tmp_path / "calls.txt"
        self.fail = tmp_path / "fail"
        self.kill = tmp_path / "kill"
        calls, fail, kill = self.calls, self.fail, self.kill

        def task(depth, widths):
            with calls.open("a", encoding="utf-8") as f:
                f.write(f"{depth}\n")
            if depth == 2 and fail.exists():
                raise ValueError("depth 2 fails")
            if depth == 2 and kill.exists():
                raise _Killed
            return dict(v=float(depth + sum(widths)))

        self.W = type("W", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})
        self.config = make_config("depth", widths=[64, 64])

    def run(self, resume: bool) -> None:
        self.W(self.config).run(
            depth=multirun([1, 2, 3]),
            widths=hydra_list([3, 4]),
            working_dir=str(self.wd),
            resume=resume,
            overrides=[f"hydra.sweep.subdir={self.subdir}"] if self.subdir else [],
        )

    def overrides(self, cell_dir: int | str) -> set[str]:
        return set(_job_overrides(self.wd, cell_dir))

    def cell_dirs(self) -> list[str]:
        return sorted(p.name for p in self.wd.iterdir() if "depth" in p.name)

    def ran(self) -> list[str]:
        return self.calls.read_text(encoding="utf-8").split()

    def reloaded(self) -> list[float]:
        back = self.W().load_from_dir(self.wd, "mushin_metrics.json")
        return back.to_xarray()["v"].values.tolist()

    def statuses(self) -> list[str]:
        """The statuses of the latest run's cells, as `mushin.show` lists
        them."""
        import mushin

        rows = sorted(mushin.show(self.wd).rows, key=lambda row: row["depth"])
        return [row["status"] for row in rows]


#: The overrides of job 2 (`depth=3`) as a sweep over `_Declared`'s config
#: writes them, with the `+` mushin appended before and without it.
_APPENDED = {"+depth=3", "+widths=[3,4]"}
_OVERRIDDEN = {"depth=3", "widths=[3,4]"}


@pytest.mark.parametrize("subdir", [None, "${hydra.job.override_dirname}"])
def test_a_sweep_written_with_appended_declared_fields_resumes_every_cell(
    tmp_path, monkeypatch, subdir
):
    """A sweep mushin wrote before it overrode a declared field without `+`
    (`+depth=3`, `+widths=[3,4]` for `make_config("depth", widths=[64,
    64])`) resumes reusing every cell, its dirs then holding the overrides
    without `+`, and reads back whole, the views listing every cell
    completed. A resume keys a cell by the combo its record holds and the
    config it ran, which the `+` does not change; a reload keys a dir no
    record stands for by its overrides parsed, which drops the `+`. Cell
    dirs named by their overrides (`override_dirname`) are new dirs for the
    resume, which reuses each cell from its earlier dir."""
    sweep = _Declared(tmp_path, subdir)
    with monkeypatch.context() as patched:
        _appended_by_attribute(patched)
        sweep.run(resume=False)
    earlier = sweep.cell_dirs()
    last = earlier[-1] if subdir else 2
    assert sweep.overrides(last) == _APPENDED
    assert sweep.ran() == ["1", "2", "3"]

    sweep.run(resume=True)
    assert sweep.ran() == ["1", "2", "3"]  # every cell reused
    if subdir:
        assert sweep.cell_dirs() == sorted(
            [*earlier, *(name.replace("+", "") for name in earlier)]
        )
        last = last.replace("+", "")
    assert sweep.overrides(last) == _OVERRIDDEN
    assert sweep.reloaded() == [8.0, 9.0, 10.0]
    assert sweep.statuses() == ["completed"] * 3
    parse = MultiRunMetricsWorkflow._parse_overrides
    assert parse(sorted(_APPENDED)) == parse(sorted(_OVERRIDDEN))


def test_a_resume_cut_short_across_the_change_mixes_dirs_and_resumes(
    tmp_path, monkeypatch
):
    """A resume with this mushin of a sweep the earlier one wrote (with
    `+`), killed in its second job, leaves dirs of both: the first rewritten
    (`depth=1`, reused), the second its own and unfinished, the third as
    the earlier run left it (`+depth=3`, completed). It reads back as the
    latest run left it (the third cell is an earlier run's), and the next
    resume reuses the first and the third, from the earlier run's dir, and
    runs only the second."""
    sweep = _Declared(tmp_path)
    sweep.fail.touch()
    with monkeypatch.context() as patched:
        _appended_by_attribute(patched)
        with pytest.raises(ValueError, match="depth 2 fails"):
            sweep.run(resume=False)
    assert sweep.ran() == ["1", "2", "3"]
    assert sweep.statuses() == ["completed", "failed", "completed"]

    sweep.fail.unlink()
    sweep.kill.touch()
    with pytest.raises(_Killed):
        sweep.run(resume=True)
    assert sweep.ran() == ["1", "2", "3", "2"]  # the first cell reused
    assert sweep.overrides(0) == {"depth=1", "widths=[3,4]"}
    assert sweep.overrides(2) == _APPENDED
    values = sweep.reloaded()
    assert values[0] == 8.0 and all(math.isnan(v) for v in values[1:])

    sweep.kill.unlink()
    sweep.run(resume=True)
    assert sweep.ran() == ["1", "2", "3", "2", "2"]  # only the second ran
    assert sweep.reloaded() == [8.0, 9.0, 10.0]
    assert sweep.statuses() == ["completed"] * 3


@pytest.mark.parametrize(
    ("given", "error", "says"),
    [
        ({"sample": "3"}, TypeError, "`sample` must be a number of cells"),
        ({"sample": multirun([1, 2])}, TypeError, "`sample` must be a number"),
        ({"sample": 0}, ValueError, "`sample` must be a positive number"),
        ({"max_total_seconds": "1h"}, TypeError, "must be a number of seconds"),
        ({"max_total_seconds": -1}, ValueError, "must be a positive number"),
        ({"confirm_above": "5"}, TypeError, "`confirm_above` must be a number"),
        ({"confirm_above": -1}, ValueError, r"must be a number \(0 or more\)"),
        ({"working_dir": 3}, TypeError, "`working_dir` must be a path"),
        (
            {"launcher": "joblib", "launcher_config": [1]},
            TypeError,
            "`launcher_config` must be a mapping",
        ),
    ],
)
def test_a_run_keyword_of_the_wrong_type_or_out_of_range_is_named(
    tmp_path, given, error, says
):
    """run() refuses a keyword value of the wrong type with a TypeError, and
    one out of range with a ValueError, each naming the keyword, before
    anything is written, so before launch (a value that does not compare
    with a number raised the comparison's own TypeError, which named
    nothing)."""
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(error, match=says):
        _Echo().run(**{"x": multirun([0]), "working_dir": str(wd), **given})
    assert not wd.exists()


# --- a task parameter named like one of Hydra's own nodes ---------------------------


def test_mushin_knows_hydras_top_level_keys():
    """The names run() refuses as task parameters are exactly the keys Hydra
    puts at the top of a config it composes: a key a later Hydra adds fails
    here, not in a user's sweep."""
    from mushin.workflows import _HYDRA_TOP_LEVEL as ours

    assert ours == _HYDRA_TOP_LEVEL


@_SHARED_TMP
@given(
    name=st.sampled_from(sorted(_HYDRA_TOP_LEVEL)),
    how=st.sampled_from(["fixed", "swept", "unpassed"]),
    value=st.integers(-2, 2) | st.text(string.ascii_lowercase, min_size=1, max_size=3),
    dry_run=st.booleans(),
)
@example(name="hydra", how="swept", value=1, dry_run=True).via(
    "a dry run of `hydra=multirun([1, 2])` showed no axis, and the run failed "
    "on it as a config-group override"
)
def test_a_task_parameter_named_like_hydras_own_node_is_refused_before_launch(
    tmp_path, name, how, value, dry_run
):
    """For a task parameter named like one of Hydra's top-level nodes
    (``hydra``), given a value fixed or swept or not given at all, run()
    refuses before launch, a dry run included, saying the name is Hydra's
    and the parameter must be renamed: no override reaches it. Not a
    regression: found by stream 5's run of the property above, which drew
    the name ``hydra`` (unreleased): a dry run dropped the axis without a
    word, and the run failed inside Hydra ("Config group override must be a
    string or a list")."""
    W = _keeping(name)
    given = (
        {}
        if how == "unpassed"
        else {name: multirun([value, f"{value}_2"]) if how == "swept" else value}
    )
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=rf"`{name}` is Hydra's own config node"):
        W().run(x=multirun([0]), working_dir=str(wd), dry_run=dry_run, **given)
    assert not wd.exists()


# --- a task parameter named like one of run()'s own --------------------------------

#: run()'s own keywords a task may well take too, and the values each takes,
#: so a value run() takes, or one it refuses, can both be drawn.
_OWN_KEYWORDS = [
    "sample",
    "tags",
    "notes",
    "on_error",
    "max_total_seconds",
    "confirm_above",
    "resume",
    "wait",
]

#: Values a caller may mean for the task: numbers, bools, None, and strings,
#: some of which Hydra's choice(), the sweep of a single value, would hand a
#: job retyped ('1', 'true', 'INF').
_MEANT = (
    st.integers(-3, 3)
    | st.booleans()
    | st.none()
    | st.sampled_from([0.5, float("inf"), float("nan")])
    | st.sampled_from(["s", "a b", "1", "true", "INF", "null", "it's", "nan"])
)


def _keeping(name: str):
    """A workflow whose task takes ``x`` and ``name`` (no default), keeping
    the ``name`` it got in its cell's dir."""

    def task(x, **kwargs):
        Path("got.pkl").write_bytes(pickle.dumps(kwargs[name]))
        return dict(v=0.0)

    task.__signature__ = inspect.Signature(
        [
            inspect.Parameter("x", inspect.Parameter.KEYWORD_ONLY),
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY),
        ]
    )
    return type("Keeping", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})


def _typed(value):
    """``value`` compared by type as well (1 is not True, nor 1.0), NaN
    equal to NaN."""
    if isinstance(value, float) and math.isnan(value):
        return ("float", "nan")
    if isinstance(value, list):
        return ("list", [_typed(v) for v in value])
    return (type(value).__name__, value)


@_SHARED_TMP
@given(
    name=st.sampled_from(_OWN_KEYWORDS),
    values=st.lists(
        _MEANT, min_size=1, max_size=3, unique_by=lambda v: repr(_typed(v))
    ),
    swept=st.booleans(),
)
@example(name="sample", values=[1, 2], swept=True).via(
    "S03: `sample=multirun([1, 2])` failed with an opaque TypeError"
)
@example(name="wait", values=["INF"], swept=True).via(
    "N01: the advice swept 'INF', which reached the task as inf"
)
@example(name="tags", values=["a"], swept=False)
@example(name="resume", values=[False], swept=False).via(
    "D1: run() takes resume=False, its default, as no value, and advised "
    "the template ++resume=..., which handed the task '...'"
)
@example(name="sample", values=[None], swept=False)
@example(name="sample", values=[0, False], swept=True).via(
    "audit 12: advised `++sample=0,false`, which run() then refused, the "
    "two being equal in Python"
)
def test_a_value_meant_for_the_task_is_told_an_override_that_delivers_it(
    tmp_path, name, values, swept
):
    """For any value given to one of run()'s own keywords that the task
    takes too, which run() refuses or which leaves the task's parameter
    unprovided, run() refuses before launch, says the keyword is its own,
    and either advises an override that, pasted into ``overrides=``, hands
    each cell exactly that value (each element of a sweep, in order, of its
    type), or says it cannot be passed as written. That includes a value
    equal to run()'s default (``resume=False``, ``sample=None``), which
    run() cannot tell from no value: the override it gives for the default
    is the one this pastes.

    Regression: S03 (unreleased): only ``wait=`` was told the override to
    use; ``sample=multirun([1, 2])`` failed with
    ``TypeError: '<=' not supported between instances of 'multirun' and
    'int'``. N01: the advice for ``wait=`` swept a string Hydra's sweeper
    retypes. D1 (unreleased): ``resume=False`` was told
    ``overrides=["++resume=..."]``, which, pasted, handed the task the
    string ``'...'``.
    """
    value = multirun(values) if swept else values[0]
    W = _keeping(name)
    base = _fresh(tmp_path)
    with pytest.raises((TypeError, ValueError)) as refused:
        W().run(x=multirun([0]), **{name: value}, working_dir=str(base / "a"))
    message = str(refused.value)
    assert f"`{name}` is run()'s own parameter" in message, message
    advised = re.search(r"`overrides=\[(.*?)\]`", message)
    if advised is None:
        assert "as written" in message, message
        return
    W().run(
        x=multirun([0]),
        overrides=[json.loads(advised.group(1))],
        working_dir=str(base / "b"),
    )
    got = [
        pickle.loads((base / "b" / str(n) / "got.pkl").read_bytes())
        for n in range(len(values) if swept else 1)
    ]
    assert [_typed(v) for v in got] == [
        _typed(v) for v in (values if swept else [value])
    ]


#: run()'s own keywords, each with its default.
_OWN_DEFAULTS = {
    name: param.default
    for name, param in inspect.signature(MultiRunMetricsWorkflow.run).parameters.items()
    if param.kind is inspect.Parameter.KEYWORD_ONLY
}


def _literal(value) -> bool:
    """Whether a caller can write ``value`` in code: None, bool, int, float,
    str, and lists, tuples and dicts of them, each of that exact type."""
    if type(value) in (type(None), bool, int, float, str):
        return True
    if type(value) in (list, tuple):
        return all(map(_literal, value))
    if type(value) is dict:
        return all(_literal(k) and _literal(v) for k, v in value.items())
    return False


def _as_a_job_reads(value):
    """``value`` as a job reads it back: a tuple as a list (Hydra has no
    tuples), a config as its container."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(value):
        value = OmegaConf.to_container(value)
    if isinstance(value, (list, tuple)):
        return [_as_a_job_reads(v) for v in value]
    if isinstance(value, dict):
        return {k: _as_a_job_reads(v) for k, v in value.items()}
    return value


def _check_unpassed_advice(W, name, default, tmp_path) -> None:
    """``W().run()``, its keyword ``name`` (default ``default``) not passed
    and its task taking a ``name`` too, is refused with the override's form,
    which does not paste as an ``overrides=[...]`` list; any ``overrides``
    list the error gives is labelled with ``default``, and is given exactly
    where the default is one a caller writes (`_literal`) and an override
    delivers; pasted, it hands the task that default."""
    from mushin.workflows import _own_keyword_override

    # The refusal comes before anything is written; `working_dir` is one of
    # the names, so it is not passed.
    with pytest.raises(ValueError, match=f"`{name}` is run\\(\\)'s own") as refused:
        W().run(x=multirun([0]))
    message = str(refused.value)
    assert f"`++{name}=<value>` in `overrides`" in message, message
    assert list(tmp_path.iterdir()) == []
    lists = list(re.finditer(r"`overrides=\[(.*?)\]`", message))
    labelled = [m for m in lists if message[: m.start()].endswith(f"for {default!r}, ")]
    assert labelled == lists, message
    assert len(lists) <= 1, message
    # Labelled where run() cannot tell the default from a caller's equal
    # value; a marker (`wait`'s, the version base's) is no caller's value,
    # and no override delivers the `zen` wrapper.
    deliverable = _literal(default) and _own_keyword_override(name, default)[0]
    assert bool(lists) is bool(deliverable), message
    for advised in lists:
        wd = tmp_path / "pasted"
        W().run(
            x=multirun([0]),
            overrides=[json.loads(advised.group(1))],
            working_dir=str(wd),
        )
        got = pickle.loads((wd / "0" / "got.pkl").read_bytes())
        assert _typed(_as_a_job_reads(got)) == _typed(_as_a_job_reads(default))


@pytest.mark.parametrize("name", sorted(_OWN_DEFAULTS))
def test_a_task_parameter_named_like_an_unpassed_keyword_is_told_no_placeholder(
    tmp_path, monkeypatch, name
):
    """A task parameter named like one of run()'s own keywords, the keyword
    not passed, is refused with the override's form (``++name=<value>``),
    which does not paste as an ``overrides=[...]`` list; any ``overrides``
    list the error gives is labelled with run()'s default for the keyword,
    since run() cannot tell an explicit default from no value, and pasted
    hands the task exactly that default. Run for every keyword run() has.

    Regression: D1 (unreleased): the advice was
    ``overrides=["++resume=..."]``, which looks pasteable and, pasted,
    handed the task the string ``'...'``."""
    monkeypatch.chdir(tmp_path)
    _check_unpassed_advice(_keeping(name), name, _OWN_DEFAULTS[name], tmp_path)


@pytest.mark.parametrize(
    "name, default",
    [
        pytest.param("tags", (), id="tags=()"),
        pytest.param("tags", ("a", "b"), id="tags=('a','b')"),
        pytest.param("extras", [None, True, "s", 2.5], id="extras=list"),
        pytest.param("extras", {"k": [1, 2.5], "n": None}, id="extras=dict"),
    ],
)
def test_a_subclass_run_default_of_a_literal_container_is_labelled(
    tmp_path, monkeypatch, name, default
):
    """A subclass's own run() may give a keyword a default of a list, tuple
    or dict (``run(tags=())``, passed on to run()'s ``tags``, or a keyword
    of its own): run() cannot tell a caller's equal value from it either,
    so the not-given advice gives that default's override, labelled, and,
    pasted, it hands the task the default as a job reads it (a tuple as a
    list). Regression: found in review of the D1 fix (unreleased): only a
    default of None, bool, int, float or str was labelled."""
    monkeypatch.chdir(tmp_path)
    keeping = _keeping(name)
    forwards = name in _OWN_DEFAULTS

    def run(self, **kwargs):
        if forwards:
            kwargs.setdefault(name, default)  # the default object itself
        else:
            kwargs.pop(name, None)
        return keeping.run(self, **kwargs)

    run.__signature__ = inspect.Signature(
        [
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default),
            inspect.Parameter("kwargs", inspect.Parameter.VAR_KEYWORD),
        ]
    )
    W = type("OwnDefault", (keeping,), {"run": run})
    _check_unpassed_advice(W, name, default, tmp_path)


@_SHARED_TMP
@given(axis=_axis(_SCALARS, min_size=1, max_size=3), data=st.data())
@example(axis=[0.0], data=None)
@example(axis=["1"], data=None)
def test_values_that_would_share_a_cell_are_refused_however_they_are_passed(
    tmp_path, axis, data
):
    """An axis holding two values of one text (one cell's key) is refused
    before launch, a dry run included, whether passed as `multirun(...)` or
    as a raw comma sweep in `overrides=`, and whichever spelling repeats it
    (the value again, its text, the other quote). Regression: 0.10.0
    (548fcc7, #114) for `multirun([0.0, 0.0])`, 0.10.1 (2aa2ff1, #147) for
    `overrides=["+a=1,1"]`, and 0.18.1 (ec5014e, #318) for `'x',"x"` and
    `multirun(["1", 1])`: each collapsed two cells into one, the last
    result overwriting the first."""
    from mushin.workflows import _to_override_element

    pick = 0 if data is None else data.draw(st.integers(0, len(axis) - 1))
    twin = axis[pick]
    if isinstance(twin, int) and (data is None or data.draw(st.booleans())):
        twin = str(twin)  # a string of the number's text
    repeated = [*axis, twin]
    written = [_to_override_element(v) for v in repeated]
    if isinstance(twin, str) and data is not None and data.draw(st.booleans()):
        # The same string in double quotes, as Hydra's writer quotes it.
        from hydra.core.override_parser.types import Quote, QuotedString

        written[-1] = QuotedString(text=twin, quote=Quote.double).with_quotes()
    for dry_run in (True, False):
        wd = _fresh(tmp_path) / "s"
        with pytest.raises(ValueError, match=r"`a` has duplicate sweep values"):
            _Echo().run(a=multirun(repeated), working_dir=str(wd), dry_run=dry_run)
        with pytest.raises(ValueError, match=r"`a` has duplicate sweep values"):
            _Echo().run(
                overrides=["+a=" + ",".join(written)],
                working_dir=str(wd),
                dry_run=dry_run,
            )
        assert not wd.exists()


#: Values of mixed types, some of one text ('None' and None, '0' and 0),
#: some one value to a typed field ('false' and False, '0' and 0 and False
#: to a `bool` field).
_MIXED = (None, "None", "null", 0, False, "0", "false", 1.0, "1")
#: The fields they are swept into: none (an untyped key), and each type.
_FIELDS = {
    "untyped": None,
    "str": str,
    "optional str": str | None,
    "bool": bool,
    "int": int,
    "float": float,
}


def _typed_workflow(field: str):
    """A workflow whose config types ``a`` as ``_FIELDS[field]``."""
    typ = _FIELDS[field]
    if typ is None:
        return _Echo
    config = dataclasses.make_dataclass(
        "Config", [("a", typ, dataclasses.field(default=MISSING))]
    )

    class Typed(_Echo):
        def __init__(self):
            super().__init__(eval_task_cfg=config)

    return Typed


def _reaches(value, field: str, bare: bool):
    """What a swept ``value`` reaches its task as, by Hydra and OmegaConf
    themselves: its job's override text (a comma list's, quotes kept; or
    `choice()`'s, which Hydra's sweeper writes bare), parsed as the job
    parses it, then taken by the field. None when the field does not take
    it (that job fails), so nothing compares it."""
    from hydra.core.override_parser.overrides_parser import OverridesParser
    from omegaconf.errors import ValidationError

    from mushin.workflows import _to_override_element

    parser = OverridesParser.create()
    text = _to_override_element(value)
    if bare:
        (text,) = parser.parse_overrides([f"a=choice({text})"])[
            0
        ].sweep_string_iterator()
    parsed = parser.parse_overrides([f"a={text}"])[0].value()
    typ = _FIELDS[field]
    base = (
        OmegaConf.create({})
        if typ is None
        else OmegaConf.structured(
            dataclasses.make_dataclass(
                "Config", [("a", typ, dataclasses.field(default=MISSING))]
            )
        )
    )
    try:
        return ("taken", OmegaConf.merge(base, {"a": parsed}).a)
    except ValidationError:
        return None


@_SHARED_TMP
@given(
    pair=st.lists(st.sampled_from(_MIXED), min_size=2, max_size=2, unique_by=repr),
    field=st.sampled_from(sorted(_FIELDS)),
    bare=st.booleans(),
)
# The reported draws: 'null' and 'None' (None and 'None', one cell, x=None),
# and a `bool` field's 'false' and False, both False.
@example(pair=["null", "None"], field="untyped", bare=True)
@example(pair=["false", False], field="bool", bare=False)
# The seventh review's (K2): a `bool` field takes 'true' and 2, and 'true'
# and 'yes', as True, which no number shortcut saw.
@example(pair=["true", 2], field="bool", bare=False)
@example(pair=["true", "yes"], field="bool", bare=True)
@example(pair=["0", 0], field="float", bare=True)
@example(pair=[None, "None"], field="optional str", bare=False)
def test_two_values_are_refused_exactly_when_they_reach_the_task_as_one_cell(
    tmp_path, pair, field, bare
):
    """A raw sweep of two values of mixed types, as a comma list (quotes
    kept) or through `choice()` (Hydra's sweeper writes each job's value
    bare), into an untyped key or a field of any type, is refused before
    anything is written exactly when the two are one cell: their written
    texts key one cell, or both reach the task (as Hydra parses each job's
    override and the field takes it) as values that key one cell, as every
    reader keys it (`combo_key`: None and 'None' are one cell, x=None).

    Regression: unreleased (round 13, K2): the guard composed the config
    only for values Hydra reads as one number, so a `bool` field's 'false'
    and False (both False) ran as two cells of one value."""
    from mushin._sweep_io import combo_key

    assume(not (bare and None in pair))  # choice() takes no null
    written = [combo_key({"a": v}) for v in pair]
    reached = [_reaches(v, field, bare) for v in pair]
    one_cell = len(set(written)) == 1 or (
        None not in reached and len({combo_key({"a": r[1]}) for r in reached}) == 1
    )
    from mushin.workflows import _to_override_element

    texts = ",".join(_to_override_element(v) for v in pair)
    key = "+a" if _FIELDS[field] is None else "a"
    override = f"{key}=choice({texts})" if bare else f"{key}={texts}"
    wd = _fresh(tmp_path) / "s"
    try:
        _typed_workflow(field)().run(
            overrides=[override], working_dir=str(wd), dry_run=True
        )
        refused = None
    except ValueError as error:
        refused = str(error)
    assert (refused is not None and "duplicate sweep values" in refused) == one_cell, (
        refused
    )
    assert not wd.exists()


@_SHARED_TMP
@given(
    sample=st.integers(1, 8),
    sizes=st.lists(st.integers(1, 3), min_size=1, max_size=3),
    dry_run=st.booleans(),
)
def test_resume_and_sample_together_are_refused_before_anything_is_written(
    tmp_path, sample, sizes, dry_run
):
    """`resume=True` with any `sample=` is refused, whatever the grid,
    before anything is written. Regression: 0.10.0 (39bfef2, #140): sampling
    skips cells by job index, so a sampled resume overwrote completed cells
    as skipped, losing their results."""
    axes = {f"p{i}": multirun(list(range(n))) for i, n in enumerate(sizes)}
    wd = _fresh(tmp_path) / "s"
    with pytest.raises(ValueError, match=r"`resume` and `sample` cannot be combined"):
        _Echo().run(
            resume=True, sample=sample, working_dir=str(wd), dry_run=dry_run, **axes
        )
    assert not wd.exists()


@given(
    name=st.text(string.ascii_letters + "_", min_size=1, max_size=6),
    optional=st.booleans(),
    value=st.one_of(st.integers(), st.text(max_size=3), st.floats(allow_nan=False)),
    types=st.lists(st.sampled_from([list, dict, set, bytes]), min_size=1, max_size=3),
)
def test_a_type_refusal_reads_as_a_sentence(name, optional, value, types):
    """A value of none of the types is refused with a message that reads
    "must be [None or ]of type(s)", and a value of one of them (or None, when
    optional) passes. Regression: 0.10.0 (313bed0, #118): the optional form
    ran two words together, "must be None orof type(s)"."""
    from mushin._validate import value_check

    type_ = tuple(types)
    with pytest.raises(TypeError) as refused:
        value_check(name, value, type_=type_, optional=optional)
    lead = f"`{name}` must be {'None or ' if optional else ''}of type(s) `"
    assert str(refused.value).startswith(lead)
    assert "orof" not in str(refused.value)
    assert value_check(name, type_[0](), type_=type_, optional=optional) == type_[0]()
    if optional:
        assert value_check(name, None, type_=type_, optional=True) is None


# --------------------------------------------------------------------------
# What a value is written as, and what reaches the task
# --------------------------------------------------------------------------


# '???', which run() refuses before launch (#560), is its own property
# (tests/test_regressions_overrides_values.py).
@given(value=_STRINGS.filter(lambda s: s != "???"))
@example(value="a,b")
@example(value="a=b")
@example(value="true")
@example(value="1")
@example(value="null")
@example(value="")
def test_a_fixed_string_previews_as_one_string(value):
    """Any string passed fixed previews as that one string: no axis, no
    other type. Regression: 0.10.0 (548fcc7, #114): a fixed value was
    written unquoted, so 'a,b' became a two-cell sweep and 'true' or '1'
    reached the task as a bool or an int."""
    summary = _Echo().run(b=value, dry_run=True)
    assert summary["axes"] == {} and summary["num_cells"] == 1
    assert summary["fixed"] == {"b": value}
    assert type(summary["fixed"]["b"]) is str


@_SHARED_TMP
@given(
    fixed=st.lists(_STRINGS.filter(lambda s: s != "???"), min_size=1, max_size=4),
    swept=_axis(_STRINGS, min_size=1, max_size=2),
)
@example(fixed=["C:\\data", "a\\", "it\\'s", "\\\\server\\share"], swept=["a\\b", "c"])
@example(fixed=["x"], swept=["C:\\dir\\", "e\\'"])
def test_a_string_reaches_the_task_as_written(tmp_path, fixed, swept):
    """A string with any backslashes and quotes reaches the task as the same
    string: fixed, always; swept, unless run() refuses the axis before
    writing anything. ('???', OmegaConf's missing value, is refused before
    launch, swept or fixed: its own property, in
    tests/test_regressions_overrides_values.py.) Regression: 0.18.1 (feb58af, #320): every backslash
    was doubled, and Hydra undoes only those before a quote, so `C:\\data`
    arrived as `C:\\\\data`; and 0.10.0 (548fcc7, #114), the reverse: no
    backslash was escaped, so one ending a string escaped its closing
    quote."""
    fixed_kw = {f"b{i}": s for i, s in enumerate(fixed)}
    wd = _fresh(tmp_path) / "s"
    try:
        _Echo().run(a=multirun(swept), working_dir=str(wd), **fixed_kw)
    except ValueError as refused:
        # Only the swept strings are refused (#319, #435), and first.
        assert re.search(r"would not reach the task|sweeps the string", str(refused))
        assert not wd.exists()
        _Echo().run(working_dir=str(wd), **fixed_kw)
        swept = []
    for job in range(max(len(swept), 1)):
        seen = _seen(wd, job)
        assert {k: seen[k] for k in fixed_kw} == fixed_kw
        if swept:
            assert seen["a"] == swept[job]


@given(
    axis=_axis(
        st.one_of(
            st.integers(-(10**6), 10**6),
            st.floats(allow_nan=False, allow_infinity=False),
            _STRINGS,
        ),
        min_size=1,
        max_size=4,
    )
)
@example(axis=["a,b", "c=d", "e f"])
@example(axis=[0.5])
# 'null' reaches the task as None, which keys as 'None' does: refused as a
# string that would not reach the task as written, before the guard on
# values that reach it as one names the two (round 12).
@example(axis=["null", "None"])
def test_a_multirun_previews_as_exactly_its_values(axis):
    """A multirun of any distinct numbers and strings previews as one axis
    holding exactly its values, a one-value multirun included, unless run()
    refuses a string its job would read changed (#319, #435). Regression:
    0.4.0 (cf10162, #49): the values were joined with commas, so 'a,b' split
    in two, and a one-value multirun became a fixed value, not an axis."""
    try:
        summary = _Echo().run(a=multirun(axis), dry_run=True)
    except ValueError as refused:
        assert re.search(r"would not reach the task|sweeps the string", str(refused))
        assert any(isinstance(v, str) for v in axis)
        return
    assert summary["axes"] == {"a": axis}
    assert summary["num_cells"] == len(axis)
    assert [type(v) for v in summary["axes"]["a"]] == [type(v) for v in axis]


@given(
    values=st.lists(st.integers(-50, 50), min_size=1, max_size=4, unique=True),
    dtype=st.sampled_from([np.int64, np.int32, np.uint8, np.float32, np.float64]),
)
def test_numpy_scalars_sweep_as_the_numbers_they_hold(values, dtype):
    """NumPy scalars swept (`multirun(np.arange(3))`, RobustnessCurve's
    epsilon array) preview as the Python numbers they hold, of the matching
    Python type. Regression: 0.4.0 (cf10162, #49): a NumPy integer is no
    Python int, so it was quoted and swept as the string '1'."""
    assume(dtype is not np.uint8 or min(values) >= 0)
    arr = np.array(values, dtype=dtype)
    summary = _Echo().run(a=multirun(arr), dry_run=True)
    assert summary["axes"]["a"] == [x.item() for x in arr]
    assert [type(v) for v in summary["axes"]["a"]] == [type(x.item()) for x in arr]


def _tupled_to_lists(value):
    if isinstance(value, (list, tuple)):
        return [_tupled_to_lists(v) for v in value]
    if isinstance(value, dict):
        return {k: _tupled_to_lists(v) for k, v in value.items()}
    return value


# Keys Hydra writes as themselves (the keys it does not are the next property's).
_PLAIN_KEYS = st.text(string.ascii_lowercase + "_", min_size=1, max_size=4).filter(
    lambda k: k not in {"true", "false", "null", "nan", "inf"}
)
_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-9, 9),
    st.floats(allow_nan=False, allow_infinity=False, width=32),
    _STRINGS.filter(lambda s: s != "???"),
)
_TREES = st.recursive(
    _LEAVES,
    lambda kids: (
        st.lists(kids, max_size=3)
        | st.tuples(kids, kids)
        | st.dictionaries(_PLAIN_KEYS, kids, max_size=2)
    ),
    max_leaves=6,
)


@_SHARED_TMP
@given(items=st.lists(_TREES, max_size=3), launch=st.booleans())
@example(items=["a\\b"], launch=True)
@example(items=[None, (1, 2), {"k": [None]}], launch=False)
def test_a_hydra_list_reaches_the_task_as_written(tmp_path, items, launch):
    """A `hydra_list` of any nesting of lists, tuples, dicts, None, bools,
    numbers and strings previews, and reaches the task, as the same values,
    a tuple as a list. Regression: 0.19.0 (2569c5c, #340): it was written as
    its Python repr, so a backslash arrived doubled, None as the string
    'None', and a tuple failed to parse."""
    expected = _tupled_to_lists(items)
    summary = _Echo().run(b=hydra_list(items), dry_run=True)
    assert summary["fixed"] == {"b": expected}
    if launch:
        wd = _fresh(tmp_path) / "s"
        _Echo().run(b=hydra_list(items), working_dir=str(wd))
        assert _seen(wd)["b"] == expected


def _key_id(key):
    """A dict key by type and value: equal keys of two types (1, True, 1.0)
    are different keys to the task. A NaN, which equals nothing, by its
    name; -0.0 is 0.0, as it is to a dict."""
    if isinstance(key, float) and math.isnan(key):
        return (type(key).__name__, "nan")
    return (type(key).__name__, key)


@_SHARED_TMP
@given(
    keys=st.lists(
        st.one_of(
            st.text(string.ascii_letters + string.digits + " =:,_-.'", max_size=4),
            st.integers(-3, 3),
            st.booleans(),
            st.none(),
            st.floats(width=16),
        ),
        min_size=1,
        max_size=3,
    )
)
@example(keys=["1"])
@example(keys=[" a"])
@example(keys=[None])
@example(keys=[float("nan"), "a b", True])
def test_a_dict_key_reaches_the_task_as_itself_or_is_refused(tmp_path, keys):
    """A dict in a `hydra_list` reaches the task with every key as itself,
    of its own type, or run() refuses it before writing anything, naming the
    key. Regression: 0.19.0 (2569c5c, #340): keys were written bare, so the
    key '1' arrived as 1 and ' a' as 'a', and a None or '=' key failed in
    the launch."""
    value = {k: i for i, k in enumerate(keys)}  # 1 and True are one key here
    wd = _fresh(tmp_path) / "s"
    try:
        _Echo().run(b=hydra_list([value]), working_dir=str(wd))
    except ValueError as refused:
        assert "cannot be written as a Hydra override" in str(refused)
        assert any(f"the dict key {k!r} " in str(refused) for k in value)
        assert not wd.exists()
        return
    (got,) = _seen(wd)["b"]
    assert Counter(map(_key_id, got)) == Counter(map(_key_id, value))


# Characters a directory name may hold that Hydra's grammar reads as its own.
_DIR_CHARS = string.ascii_letters + string.digits + " =,'\"#~+-_.()[]{}:\\"
# Device names Windows reserves whatever the extension (`nul.txt` too).
_WINDOWS_DEVICES = {"CON", "PRN", "AUX", "NUL"} | {
    f"{d}{i}" for d in ("COM", "LPT") for i in range(1, 10)
}


def _a_windows_name(s: str) -> bool:
    # Windows drops a trailing dot or space from a name, so the dir made would
    # not be the one named, and it reserves the device names.
    return s[-1] not in ". " and s.split(".")[0].upper() not in _WINDOWS_DEVICES


if sys.platform == "win32":
    # Windows forbids these in a file name (a backslash and a colon separate
    # paths and drives there), so such a working_dir cannot hold a sweep.
    _DIR_CHARS = "".join(c for c in _DIR_CHARS if c not in '"<>:|?*\\')
_DIR_TEXT = st.text(st.sampled_from(_DIR_CHARS), min_size=1, max_size=8).filter(
    lambda s: s not in {".", ".."} and (sys.platform != "win32" or _a_windows_name(s))
)


@_SHARED_TMP
@given(name=_DIR_TEXT)
@example(name="lr=0.1")
@example(name="a,b")
def test_a_working_dir_named_with_hydras_delimiters_holds_the_sweep(tmp_path, name):
    """A working_dir whose name holds '=', ',', quotes, brackets or spaces
    holds the sweep: its multirun.yaml and one dir per cell, and the
    workflow reads it back. Regression: 0.10.1 (2aa2ff1, #147): the dir was
    written into `hydra.sweep.dir=` bare, so `lr=0.1` or `a,b` was re-split
    by Hydra's parser."""
    wd = _fresh(tmp_path) / name
    wf = _Echo()
    wf.run(a=multirun([1, 2]), working_dir=str(wd))
    assert (wd / "multirun.yaml").is_file()
    assert sorted(p.name for p in wd.iterdir() if p.name.isdigit()) == ["0", "1"]
    assert wf.working_dir == wd.resolve()
    assert wf.to_xarray().sizes == {"a": 2}


class _Relaunching(MultiRunMetricsWorkflow):
    """Calls HydraDDP's relaunch of a child rank inside its job, with Popen
    faked, and keeps the command it would run: the real call site, with the
    job's own HydraConfig, and no GPU."""

    @staticmethod
    def task(trainer=None, module=None):
        import subprocess
        from unittest import mock

        from mushin.lightning import launchers

        got = {}

        def popen(command, env=None, cwd=None):
            got["command"] = list(command)

        with mock.patch.object(subprocess, "Popen", popen):
            launchers._subprocess_call(
                local_rank=1, global_rank=5, testing=False, predicting=False
            )
        Path("command.pkl").write_bytes(pickle.dumps(got["command"]))
        return dict(v=0.0)


def _read_override(command: list[str], key: str):
    from hydra.core.override_parser.overrides_parser import OverridesParser

    (line,) = [c for c in command if c.startswith(f"{key}=")]
    return OverridesParser.create().parse_overrides([line])[0].value()


# Each example launches a sweep that imports Lightning's launcher module.
@settings(**_TMP, max_examples=5)
@given(
    # A backslash is a separator on Windows, where as_posix() rewrites it.
    dir_name=_DIR_TEXT.filter(lambda s: "\\" not in s),
    # The job's log is `<job_name>.log`, so on Windows the name must be a valid
    # file name too.
    job_name=st.text(
        st.sampled_from(string.ascii_letters + " =,'\"#:()[]{}\\"),
        min_size=1,
        max_size=8,
    ).filter(
        lambda s: (
            sys.platform != "win32"
            or (_a_windows_name(s) and not set(s) & set('"<>:|?*\\'))
        )
    ),
)
# A quote cannot be in a Windows file name; elsewhere it is the reported case.
@example(dir_name="a'b" if sys.platform == "win32" else 'a"b', job_name="lr=0.1")
@example(dir_name="x", job_name="a,b")
def test_a_relaunched_rank_gets_its_jobs_dir_and_name_as_written(
    tmp_path, dir_name, job_name
):
    """HydraDDP relaunches each child rank with overrides that Hydra reads
    back as the job's own output dir and job name, whatever quotes, '=' or
    ',' they hold. Regression: 0.19.0 (2569c5c, #340): the dir was wrapped
    in double quotes unescaped and the name written bare, so a '"' in the
    dir, or '=' or ',' in `job_name=`, broke every child rank."""
    wd = _fresh(tmp_path) / dir_name
    _Relaunching().run(trainer=1, module=2, job_name=job_name, working_dir=str(wd))
    command = pickle.loads((wd / "0" / "command.pkl").read_bytes())
    assert _read_override(command, "hydra.run.dir") == (wd / "0").as_posix()
    assert _read_override(command, "hydra.job.name") == job_name


def _digest(value) -> float:
    """A number for a value, the same in the task as in the test."""
    import zlib

    return float(zlib.crc32(repr(value).encode()) % 9973)


class _Keyed(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(a) if OmegaConf.is_config(a) else a
        return dict(v=_digest(plain))


_STRING_AXES = st.lists(
    _STRINGS.filter(lambda s: s != "???"), min_size=2, max_size=3, unique=True
)
_LIST_AXES = st.lists(
    st.lists(_STRINGS.filter(lambda s: s != "???"), min_size=1, max_size=2),
    min_size=1,
    max_size=3,
    unique_by=str,
)
_DICT_AXES = st.lists(
    st.dictionaries(
        _PLAIN_KEYS, _STRINGS.filter(lambda s: s != "???"), min_size=1, max_size=2
    ),
    min_size=1,
    max_size=3,
    unique_by=str,
)


@_SHARED_TMP
@given(
    case=st.one_of(
        _STRING_AXES.map(lambda v: ("raw", v)),
        _LIST_AXES.map(lambda v: ("multirun", v)),
        _DICT_AXES.map(lambda v: ("multirun", v)),
    )
)
@example(case=("multirun", [["x"], ["yy"]]))
@example(case=("multirun", [{"k": "x"}, {"k": "yy"}]))
@example(case=("raw", ["x", "yy"]))
def test_each_cell_keys_under_its_own_strings(tmp_path, case):
    """A sweep over lists or dicts of strings, or a raw comma sweep of quoted
    strings, puts each cell's result at its own coordinate, in the run and in
    a reload: no cell is NaN. Regression: 0.18.1 (ec5014e, #318): Hydra kept
    those strings quoted in the grid's values, so no cell matched its
    coordinate and the dataset was all NaN."""
    from mushin.workflows import _to_override_element

    how, values = case
    wd = _fresh(tmp_path) / "s"
    wf = _Keyed()
    if how == "raw":
        # A raw comma sweep keeps each string's quotes, as Hydra reads them.
        written = ",".join(map(_to_override_element, values))
        wf.run(overrides=[f"+a={written}"], working_dir=str(wd))
    else:
        wf.run(a=multirun(values), working_dir=str(wd))
    expected = [_digest(v) for v in values]
    loaded = _Keyed().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        assert w.to_xarray()["v"].values.tolist() == expected
