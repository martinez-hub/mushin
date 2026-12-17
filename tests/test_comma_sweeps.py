# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""run() writes a keyword axis as Hydra's ``choice(...)``, as it always has,
but where ``choice()`` would not hand a swept string to its job as written:
``choice()`` drops a string's quotes, so the basic sweeper wrote each job's
value bare, and the job read ``'true'`` back as True, ``'1'`` as 1, and
could not parse ``"it's"`` (#319), which run() refused before launch. Such an
axis of two or more values is now written as a comma sweep, which keeps
those strings' quotes, its every other element as ``choice()`` wrote it; an
axis holding None is a comma sweep too, as ``choice()`` takes no null. Every
sweep that ran before is written as it was, byte for byte.

A one-value axis, and one holding ``${``, can only be ``choice(...)``
(`_writes_choice`), and are refused where a string would not reach its task
(`test_override_grid.py`).
"""

from __future__ import annotations

import math
import string
import tempfile
import warnings
from pathlib import Path
from typing import Any, Optional

import hypothesis.strategies as st
import pytest
import yaml
from hydra.core.override_parser.overrides_parser import OverridesParser
from hypothesis import HealthCheck, assume, example, given, settings

import mushin
from mushin import multirun
from mushin.workflows import (
    MultiRunMetricsWorkflow,
    _job_read,
    _same_element,
    _sweep_text,
    _to_override_element,
    _writes_choice,
)

_PARSER = OverridesParser.create()


def _job_texts(sweep: str) -> list[str]:
    """The text the basic sweeper writes into each job's override for the
    sweep ``x=<sweep>``."""
    return list(_PARSER.parse_overrides([f"x={sweep}"])[0].sweep_string_iterator())


def _choice(written: list[str]) -> str:
    return f"choice({','.join(written)})"


# Strings from Hydra's grammar and around it: its tokens and delimiters,
# quotes, backslashes, whitespace, non-ASCII, and the text of other types.
_CHARS = string.ascii_letters[:6] + string.digits[:3] + " ,=:'\"\\#~()[]{}*?!.-_/\t%$@"
_STRINGS = st.one_of(
    st.sampled_from(
        ["true", "False", "null", "None", "~", "1", "007", "1.5", "1e3", "-inf"]
        + ["nan", "", " ", "a,b", "a=b", "it's", "résumé", "\U0001f600"]
        + ["choice", "range(1,2)", "${a}", "\\${a}", "???"]
    ),
    st.text(_CHARS, max_size=6),
    st.text(max_size=4),
)
_SCALARS = st.one_of(
    _STRINGS,
    st.integers(-(10**20), 10**20),
    st.floats(allow_nan=True, allow_infinity=True),
    st.booleans(),
)
_ELEMENTS = st.one_of(
    _SCALARS,
    st.none(),
    st.lists(st.one_of(_SCALARS, st.none()), max_size=3),
    st.dictionaries(
        st.text(string.ascii_letters, min_size=1, max_size=3), _SCALARS, max_size=2
    ),
)


def _reads_as(read, value) -> bool:
    return _same_element(read, value) or (
        isinstance(read, float)
        and isinstance(value, float)
        and math.isnan(read)
        and math.isnan(value)
    )


def _written(values) -> list[str]:
    try:
        return [_to_override_element(v) for v in values]
    except ValueError:  # a dict key Hydra cannot write, refused before launch
        assume(False)
        raise


@settings(deadline=None, suppress_health_check=list(HealthCheck))
@given(values=st.lists(_ELEMENTS, min_size=1, max_size=4, unique_by=repr))
@example(values=["", "a"])
@example(values=["true", "1", "it's", "é", "", "null"])
@example(values=[None, "null", "None"])
@example(values=["a b", "c:d", "e,f", "g=h", "(i)", " lead", "trail "])
@example(values=["x", "${a}"])
@example(values=[["true", None], {"k": "1"}])
@example(values=[1.0, float("nan"), float("-inf"), -0.0, 10**20])
def test_an_untyped_axis_is_choice_unless_choice_would_not_hand_it_over(values):
    """For any axis on an untyped key: the sweep is ``choice(...)`` where
    every job of it reads its value back as written, or where the axis can
    only be ``choice()`` (one value, or one holding ``${``); else it is a
    comma sweep whose every job reads its value back as written, a string as
    that string, None as None, and whose every element that ``choice()``
    handed over keeps the job text ``choice()`` gave it, byte for byte, but
    the empty string, which no comma sweep holds bare."""
    written = _written(values)
    sweep = _sweep_text(written)
    if _writes_choice(written):
        assert sweep == _choice(written)
        return
    some = [i for i, v in enumerate(values) if v is not None]
    before = dict(
        zip(some, _job_texts(_choice([written[i] for i in some])) if some else [])
    )
    handed = all(
        _reads_as(_job_read(job), values[i]) for i, job in before.items()
    ) and len(before) == len(values)
    if handed:
        assert sweep == _choice(written)
        return
    jobs = _job_texts(sweep)
    assert len(jobs) == len(values)
    for value, job in zip(values, jobs, strict=True):
        assert _reads_as(_job_read(job), value), (value, job)
    for i, old in before.items():
        if _reads_as(_job_read(old), values[i]) and values[i] != "":
            assert jobs[i] == old, (values[i], old, jobs[i])


class _Launched(Exception):
    """What run() handed `launch` is all the tests that raise it read."""


def _launched(monkeypatch_context, workflow, **kwargs) -> list[str]:
    import mushin.workflows as w

    handed: list[str] = []

    def launch(cfg, task, overrides, **_):
        handed.extend(overrides)
        raise _Launched

    monkeypatch_context.setattr(w, "launch", launch)
    with tempfile.TemporaryDirectory() as wd, pytest.raises(_Launched):
        workflow.run(working_dir=wd, **kwargs)
    return handed


class _Seen(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        return dict(a_repr=repr(a))


@settings(deadline=None, suppress_health_check=list(HealthCheck))
@given(values=st.lists(_ELEMENTS, min_size=1, max_size=4, unique_by=repr))
@example(values=["true", "x"])
@example(values=["1", "2", "it's"])
@example(values=[None, "null", 1])
@example(values=["x", "y"])
@example(values=[1, 2.5])
def test_run_writes_an_untyped_axis_as_its_sweep(values):
    """For any axis run() launches on an untyped key, what it hands Hydra is
    `_sweep_text`'s sweep: ``choice(...)`` as it always wrote, a comma sweep
    only where ``choice()`` would not hand a string over, or for None."""
    written = _written(values)
    with pytest.MonkeyPatch.context() as m:
        try:
            handed = _launched(m, _Seen(), a=multirun(values))
        except Exception as error:
            # Refused before launch (a one-value or `${` axis, a repeated
            # value, '???'), or an interpolation that does not parse, which
            # fails Hydra's compose as it always did: an axis holding `${` is
            # `choice()`, written as before.
            if isinstance(error, ValueError) or any("${" in t for t in written):
                assume(False)
            raise
    (axis,) = [o for o in handed if o.startswith("+a=")]
    assert axis == f"+a={_sweep_text(written)}"


def test_another_sweeper_is_handed_what_ran_before(tmp_path):
    """A sweeper of another plugin writes its jobs its own way, so nothing
    is rewritten for it: it is handed ``choice(...)``, as before, but for
    an axis holding None, which ``choice()`` does not take, which it is
    handed as a comma sweep of the values as written. A string such a
    writer could hand over as another value is refused instead
    (`test_override_grid.py`), so what it is handed reads back as written."""
    with pytest.MonkeyPatch.context() as m:
        handed = _launched(
            m,
            _Seen(),
            a=multirun(["x", "y z"]),
            overrides=["hydra/sweeper=local_test"],
        )
    assert "+a=choice('x','y z')" in handed
    values = ["x", "y z", 1, None]
    with pytest.MonkeyPatch.context() as m:
        handed = _launched(
            m, _Seen(), a=multirun(values), overrides=["hydra/sweeper=local_test"]
        )
    (sweep,) = [a for a in handed if a.startswith("+a=")]
    parsed = _PARSER.parse_overrides([sweep])[0]
    got = [v.text if hasattr(v, "text") else v for v in parsed.sweep_iterator()]
    assert got == values
    with pytest.MonkeyPatch.context() as m, pytest.raises(ValueError) as err:
        _launched(
            m,
            _Seen(),
            a=multirun(_ONCE_REFUSED),
            overrides=["hydra/sweeper=local_test"],
        )
    assert "'true' would reach the task as True" in str(err.value)


# Each misread or unparsed under choice(), and None, which it refused.
_ONCE_REFUSED = ["1", "true", "null", "it's", "é", "", None]


def test_the_strings_choice_misread_reach_the_task_under_the_basic_sweeper(tmp_path):
    wf = _Seen()
    wf.run(a=multirun(_ONCE_REFUSED), working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["a_repr"].values] == [
        repr(v) for v in _ONCE_REFUSED
    ]
    # A reload reads each cell back by the value its job received.
    again = _Seen()
    again.load_from_dir(str(tmp_path / "s"), metrics_filename="mushin_metrics.json")
    assert [str(r) for r in again.to_xarray()["a_repr"].values] == [
        repr(v) for v in _ONCE_REFUSED
    ]
    shown = mushin.show(tmp_path / "s")
    assert sorted((repr(r["a"]), r["status"]) for r in shown.rows) == sorted(
        (repr(v), "completed") for v in _ONCE_REFUSED
    )


def test_a_raw_choice_sweep_keeps_hydras_reading(tmp_path):
    """A raw `choice(...)` in `overrides=` is the caller's own Hydra
    syntax, left to Hydra: its quoted '1' and '2' reach the task as 1 and
    2, as they always did."""
    wf = _Seen()
    wf.run(overrides=["+a=choice('1','2')"], working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["a_repr"].values] == ["1", "2"]


_CALLS: list = []


class _Counted(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b):
        _CALLS.append((a, b))
        return dict(v=float(len(str(a)) + len(str(b))))


# `Optional[int]`, not `int | None`: hydra-zen types a field annotated
# `int | None` as Any.
_OPTIONAL_INT = Optional[int]  # noqa: UP045


@pytest.mark.parametrize("subdir", [None, "${hydra:job.override_dirname}"])
def test_a_sweep_beside_a_rewritten_axis_is_written_and_resumes_as_before(
    tmp_path, subdir
):
    """An `Optional[int]` field's 'null' and '1' ran as `choice()` hands
    them, None and 1, and are written so still, beside an axis whose 'true'
    `choice()` would misread, which is now a comma sweep: each job's
    override is what `choice()` wrote but that string's, and a resume
    reuses every cell, its jobs' dirs named by their overrides too.

    Regression: unreleased (the review of the comma sweeps): every axis of
    two or more was a comma sweep, whose quoted 'null' the field rejects, so
    this sweep, which ran on main, failed at launch, and so did its
    resume."""
    from hydra_zen import ZenField, make_config

    cfg = make_config(a=ZenField(_OPTIONAL_INT, None), b=ZenField(Any, "z"))
    values = dict(a=multirun(["null", "1"]), b=multirun(["true", "x"]))
    more = dict(overrides=[f"hydra.sweep.subdir={subdir}"]) if subdir else {}
    wd = str(tmp_path / "s")
    _CALLS.clear()
    _Counted(cfg).run(**values, working_dir=wd, **more)
    assert sorted(map(repr, _CALLS)) == sorted(
        map(repr, [(None, "true"), (None, "x"), (1, "true"), (1, "x")])
    )
    spec = yaml.safe_load(Path(wd, "multirun.yaml").read_text(encoding="utf-8"))
    assert [o for o in spec["hydra"]["overrides"]["task"] if "sweep" not in o] == [
        "+a=choice('null','1')",
        "b='true',x",
    ]
    _CALLS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wf = _Counted(cfg)
        wf.run(**values, working_dir=wd, resume=True, **more)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [[8.0, 5.0], [5.0, 2.0]]
    shown = mushin.show(tmp_path / "s")
    assert sorted((repr(r["a"]), r["b"], r["status"]) for r in shown.rows) == [
        ("1", "true", "completed"),
        ("1", "x", "completed"),
        ("None", "true", "completed"),
        ("None", "x", "completed"),
    ]
