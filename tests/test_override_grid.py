"""Regression tests for the override -> grid pipeline.

These pin fixes for the silent-wrong-results cluster: fixed (non-swept) string
values must not become accidental sweeps or change type; a duplicated sweep
axis value must be rejected rather than silently collapsed; `combo_key` must be
injective across delimiter-containing values; a dotted sweep on a config field
that already exists must not crash; and a batching sweeper's nested job list
must be flattened.
"""

import collections
import copy
import dataclasses
import enum
import functools
import json
import re
import string
from dataclasses import make_dataclass
from pathlib import Path
from typing import Any, Optional

import hypothesis.strategies as st
import numpy as np
import pytest
import yaml
from hypothesis import HealthCheck, example, given, settings
from omegaconf import II, MISSING

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _run(tmp_path, cls, **overrides):
    wf = cls()
    wf.run(working_dir=str(tmp_path / "s"), **overrides)
    return wf


class _Echo(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x=0, tag="", flag=False):
        return dict(
            x_is=float(x), tag_type=type(tag).__name__, flag_type=type(flag).__name__
        )


def test_fixed_string_with_comma_is_not_an_accidental_sweep(tmp_path):
    # A fixed (non-multirun) string containing a comma must stay a single
    # string value, not be re-split by Hydra into a two-cell sweep.
    wf = _run(tmp_path, _Echo, x=multirun([1, 2]), tag="a,b")
    ds = wf.to_xarray()
    assert set(ds.dims) == {"x"}  # only x is a sweep axis, not tag
    assert (ds["tag_type"] == "str").all()


def test_fixed_string_true_stays_a_string(tmp_path):
    # The string "true" must not be coerced to bool True.
    wf = _run(tmp_path, _Echo, x=multirun([1]), tag="true")
    ds = wf.to_xarray()
    assert str(ds["tag_type"].values.item()) == "str"


def test_actual_bool_stays_bool(tmp_path):
    wf = _run(tmp_path, _Echo, x=multirun([1]), flag=True)
    ds = wf.to_xarray()
    assert str(ds["flag_type"].values.item()) == "bool"


def test_duplicate_sweep_axis_value_is_rejected(tmp_path):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(v=float(a))

    with pytest.raises(ValueError, match="duplicate"):
        W().run(working_dir=str(tmp_path / "s"), a=multirun([0.0, 1.0, 0.0]))


@pytest.mark.parametrize(
    "values, shown",
    [
        ([1, 2, 1], "1"),
        ([np.float64(0.5), 0.5], "0.5, np.float64(0.5)"),
        (["a,b", "a,b"], "'a,b'"),
        # One text, two types: the cells would share a key (#308 review).
        (["1", 1], "'1', 1"),
    ],
)
def test_duplicate_sweep_value_is_rejected_before_a_dry_run(values, shown):
    """Two values that would share a cell are refused before the dry-run
    preview returns, whatever their spelling (a numpy scalar and the float it
    holds are one value; a string with a comma stays one value)."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(v=0.0)

    with pytest.raises(
        ValueError, match=rf"`a` has duplicate sweep values {re.escape(shown)};"
    ):
        W().run(a=multirun(values), dry_run=True)


class _WritesA(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a=0, seed=0):
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(a) if OmegaConf.is_config(a) else a
        Path("a.json").write_text(json.dumps(plain))
        return dict(v=0.0)


@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry_run"])
def test_a_swept_none_reaches_its_job(tmp_path, dry_run):
    """Hydra's choice() takes no null element, so an axis holding None failed
    with Hydra's parse error, in a dry run too; then run() refused it. An
    axis of two or more holding None is a comma sweep, which writes it as
    `null`: each job gets its value, and a dry run previews the axis."""
    wd = tmp_path / "s"
    out = _WritesA().run(
        a=multirun([None, 1, "x"]), working_dir=str(wd), dry_run=dry_run
    )
    if dry_run:
        assert out["axes"] == {"a": [None, 1, "x"]}
        assert not wd.exists()
        return
    got = [json.loads(Path(wd, d, "a.json").read_text()) for d in "012"]
    assert got == [None, 1, "x"]
    assert _job_overrides(tmp_path, got) == ["- +a=null\n", "- +a=1\n", "- +a=x\n"]


def test_a_swept_none_alone_is_refused_with_advice_that_runs(tmp_path):
    """A one-value axis is written as Hydra's choice(), which takes no null:
    it is told to pass None as a raw override, since a keyword `a=None` is
    refused by run()'s type check, and the override runs."""
    with pytest.raises(ValueError, match=re.escape("`overrides=['+a=null']`")):
        _WritesA().run(a=multirun([None]), working_dir=str(tmp_path / "s"))
    wd = tmp_path / "t"
    _WritesA().run(overrides=["+a=null"], working_dir=str(wd))
    assert json.loads(Path(wd, "0", "a.json").read_text()) is None


def test_a_swept_none_beside_an_interpolation_is_refused_with_advice_that_runs(
    tmp_path,
):
    """An axis holding `${` stays Hydra's choice() (`_writes_choice`), which
    takes no null: it is refused before launch, naming the raw comma sweep,
    which previews the same axis."""
    with pytest.raises(ValueError) as refused:
        _WritesA().run(a=multirun([None, "${now:%Y}"]), working_dir=str(tmp_path / "s"))
    message = str(refused.value)
    assert "`a` sweeps None, which Hydra's choice()" in message
    assert "for an axis holding `${`" in message
    assert not (tmp_path / "s").exists()
    raw = "+a=null,'${now:%Y}'"
    assert f"`overrides=[{raw!r}]`" in message
    assert _WritesA().run(overrides=[raw], dry_run=True)["axes"] == {
        "a": [None, "${now:%Y}"]
    }


def test_the_raw_sweep_the_refusal_names_runs(tmp_path):
    """What the error advises does what it says: each job gets None and 1."""
    wd = tmp_path / "s"
    wf = _WritesA()
    wf.run(overrides=["+a=null,1"], working_dir=str(wd))
    assert sorted(Path(wd, d, "a.json").read_text() for d in ("0", "1")) == [
        "1",
        "null",
    ]
    assert sorted(wf.to_xarray().coords["a"].values.tolist(), key=str) == [1, None]


@pytest.mark.parametrize("axis", [[[None, 1], [2]], [{"k": None}, {"k": 1}]])
def test_none_inside_a_swept_value_runs(tmp_path, axis):
    """Only a top-level None is refused: Hydra writes one inside a list or
    dict element as `null`, and the job reads it back as None."""
    wd = tmp_path / "s"
    _WritesA().run(a=multirun(axis), working_dir=str(wd))
    got = [json.loads(Path(wd, d, "a.json").read_text()) for d in "01"]
    assert got == axis


@pytest.mark.parametrize(
    "sweep, coords",
    [
        (dict(a=multirun([["x"], ["yy"]])), ["['x']", "['yy']"]),
        (dict(a=multirun([{"k": "x"}, {"k": "yy"}])), ["{'k': 'x'}", "{'k': 'yy'}"]),
        (dict(overrides=["+a='x','yy'"]), ["x", "yy"]),
    ],
)
def test_strings_inside_sweep_values_key_their_cells(tmp_path, sweep, coords):
    """Hydra keeps a quoted string inside a list or dict, or in a raw comma
    sweep, as a ``QuotedString``. The grid must hold the plain string, as each
    cell's config does, or no cell matches and every result is NaN (#308)."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            s = a if isinstance(a, str) else (a["k"] if "k" in a else a[0])
            return dict(v=float(len(s)))

    wd = tmp_path / "s"
    wf = W()
    wf.run(working_dir=str(wd), **sweep)
    loaded = W().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        ds = w.to_xarray()
        assert [str(c) for c in ds["a"].values] == coords
        assert ds["v"].values.tolist() == [1.0, 2.0]


@pytest.mark.parametrize(
    "raw", ["+a='x',\"x\"", "+a=choice(['x'],[\"x\"])", "+a='1',1"]
)
def test_a_raw_sweep_repeating_a_quoted_value_is_rejected(raw):
    """Values that would share a cell are refused before launch (#308): two
    spellings of one string, or a quoted string and a number of one text."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(v=0.0)

    with pytest.raises(ValueError, match=r"`a` has duplicate sweep values"):
        W().run(overrides=[raw], dry_run=True)


@pytest.mark.parametrize(
    "values, v", [([[1], [1.0]], [0.0, 1.0]), ([["1"], [1]], [1.0, 0.0])]
)
def test_values_that_key_apart_still_run(tmp_path, values, v):
    """The duplicate check refuses only values that share a cell key: [1]
    and [1.0], or ['1'] and [1], are two cells, each with its own result.
    (1 and 1.0 key apart too, but are refused as equal in Python: a
    coordinate holds them as one label, `tests/test_swept_value_types.py`.)"""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            x = a if isinstance(a, int | float) else a[0]
            return dict(v=float(isinstance(x, str | float)))

    wd = tmp_path / "s"
    wf = W()
    wf.run(a=multirun(values), working_dir=str(wd))
    loaded = W().load_from_dir(wd, "mushin_metrics.json")
    for w in (wf, loaded):
        assert w.to_xarray()["v"].values.tolist() == v


def test_a_base_workflow_sweep_passes_the_duplicate_check(tmp_path):
    """The check runs in ``BaseWorkflow.run``, which has no
    ``_sanitize_coordinate_for_xarray``: a subclass of it still sweeps, and
    still has its duplicates refused."""
    from mushin.workflows import BaseWorkflow

    class W(BaseWorkflow):
        @staticmethod
        def task(a):
            return dict(v=float(a))

        def jobs_post_process(self):
            return

    W().run(a=multirun([1, 2]), working_dir=str(tmp_path / "s"))
    with pytest.raises(ValueError, match=r"`a` has duplicate sweep values '1', 1;"):
        W().run(a=multirun(["1", 1]), dry_run=True)


class _Seen(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b=""):
        return dict(a_repr=repr(a), b_repr=repr(b))


def test_backslashes_reach_the_task_unchanged(tmp_path):
    """A backslash in a string, swept or fixed, is not doubled on the way to
    the task (#319)."""
    wf = _run(tmp_path, _Seen, a=multirun(["a\\b", "C:\\dir\\"]), b="C:\\data")
    ds = wf.to_xarray()
    assert [str(c) for c in ds["a"].values] == ["a\\b", "C:\\dir\\"]
    assert [str(r) for r in ds["a_repr"].values] == [repr("a\\b"), repr("C:\\dir\\")]
    assert {str(r) for r in ds["b_repr"].values} == {repr("C:\\data")}


@pytest.mark.parametrize(
    "text",
    [
        "out\\${now:%Y}",
        "a\\\\${x}",
        "${oc.env:X,\\\\fs\\share}",
        "${x}\\y",
        "${x}'s",
    ],
)
def test_an_interpolation_string_is_written_as_before(text):
    """A string holding ``${`` is parsed again by OmegaConf, with backslash
    escapes of its own that doubling every backslash undid, so it keeps
    exactly the form it always had; only other strings changed (#319)."""
    from mushin.workflows import _to_override_element

    before = "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"
    assert _to_override_element(text) == before


def test_interpolations_with_backslashes_resolve_as_written(tmp_path, monkeypatch):
    """A Windows working_dir ``runs\\${now:%Y}`` keeps its separator and its
    interpolation (one backslash there would escape it, naming a directory
    ``${now:%Y}``), a UNC default in ``${oc.env:...}`` keeps both leading
    backslashes, and a path value that is not a str is quoted like one."""
    from pathlib import PureWindowsPath

    from mushin.workflows import _to_override_element

    assert _to_override_element(PureWindowsPath("C:/data")) == "'C:\\data'"

    monkeypatch.delenv("MUSHIN_TEST_UNSET", raising=False)
    wf = _Seen()
    wf.run(
        a=multirun(["x", "y"]),
        b="${oc.env:MUSHIN_TEST_UNSET,\\\\fileserver\\datasets}",
        working_dir=str(tmp_path / "runs") + "\\${now:%Y}",
    )
    ds = wf.to_xarray()
    assert [str(r) for r in ds["a_repr"].values] == ["'x'", "'y'"]
    assert {str(r) for r in ds["b_repr"].values} == {repr("\\\\fileserver\\datasets")}
    assert not [p for p in tmp_path.rglob("*") if "${" in p.name]


@pytest.mark.parametrize(
    "values, shown",
    [
        (["true"], "'true' would reach the task as True"),
        (["null"], "'null' would reach the task as None"),
        (["1"], "'1' would reach the task as 1"),
        (["1.5"], "'1.5' would reach the task as 1.5"),
        (["1e3"], "'1e3' would reach the task as 1000.0"),
        (["''"], "\"''\" would reach the task as ''"),
        ([np.str_("1")], f"{np.str_('1')!r} would reach the task as 1"),
        (["it's"], '"it\'s" would not parse in its job'),
        (["r\u00e9sum\u00e9"], "'r\u00e9sum\u00e9' would not parse in its job"),
        # An axis holding an interpolation stays choice(), and is checked in
        # the form it is written.
        (["x", "${now:%Y}'s"], '"${now:%Y}\'s" would not parse in its job'),
        (["1", "${now:%Y}"], "'1' would reach the task as 1"),
    ],
)
def test_a_swept_string_hydra_would_not_keep_is_refused(tmp_path, values, shown):
    """A one-value ``multirun``, and one holding ``${``, sweep through
    Hydra's ``choice()``, which writes each job's value without its quotes:
    a string that reads as another value reached the task as that value
    (its cell NaN, or keyed as the string), and one Hydra cannot write
    unquoted failed inside the launch. Each is refused before launch, a dry
    run included, naming it (#319)."""
    with pytest.raises(ValueError, match=re.escape(f"`a`: {shown}")):
        _run(tmp_path, _Seen, a=multirun(values))
    assert not (tmp_path / "s").exists()
    with pytest.raises(ValueError, match=re.escape(shown)):
        _Seen().run(a=multirun(values), dry_run=True)


@pytest.mark.parametrize(
    "values",
    [
        ["true", "x"],
        ["null", "None"],
        ["1", "2"],
        ["1.5", "1.50"],
        ["x", "1e3"],
        ["", "''"],
        [np.str_("1"), np.str_("2")],
        ["it's", 'say "hi"', "both ' and \""],
        ["r\u00e9sum\u00e9", "\U0001f600", "a#b", "~", "tab\there"],
        ["true", True, None, "null", 2],
        [" lead", "trail ", "a\\b", "\\"],
    ],
)
def test_a_swept_string_reaches_the_task_as_written(tmp_path, values):
    """An axis of two or more holding a string Hydra's choice() would write
    bare, to be read back as another value or not parsed, is a comma sweep,
    which keeps that string's quotes in its job's override: each reaches the
    task as written, in its own cell, and its job reads its override back as
    that value (#319). Before, run() refused them, naming a raw comma
    sweep."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    wf = _run(tmp_path, _Seen, a=multirun(values))
    ds = wf.to_xarray()
    assert [str(r) for r in ds["a_repr"].values] == [repr(_plain(v)) for v in values]
    parser = OverridesParser.create()
    for n, value in enumerate(values):
        (job,) = yaml.safe_load(
            (tmp_path / "s" / str(n) / ".hydra" / "overrides.yaml").read_text(
                encoding="utf-8"
            )
        )
        assert job.startswith("+a=")
        read = parser.parse_overrides([job])[0].value()
        assert type(read) is type(_plain(value)) and read == _plain(value)


def _plain(value):
    """``value`` as its job's config holds it: a NumPy string as its str."""
    return str(value) if isinstance(value, np.str_) else value


def test_a_one_value_sweep_is_told_to_pass_the_value_fixed(tmp_path):
    """A one-value comma "sweep" is a fixed value, which would drop the axis,
    so a one-value axis stays choice() and is offered the fixed value, which
    keeps its quotes, or a second value; a value that does not parse is not
    offered a type (#319)."""
    with pytest.raises(ValueError) as err:
        _run(tmp_path, _Seen, a=multirun(["it's"]))
    message = str(err.value)
    assert (
        "A one-value sweep (`a`) can pass its value fixed, which keeps its "
        "quotes (it is then not swept), or sweep it with a second value." in message
    )
    assert "overrides=" not in message
    assert "passed as that type" not in message


def test_the_refusal_names_every_axis_and_shortens_a_long_list(tmp_path):
    """Every refused axis is named, a long one with its first values, each
    with its way out: a long axis holds `${`, which keeps it choice(), and
    is told to sweep its other strings apart (#319)."""
    values = [str(i) for i in range(8)] + ["${now:%Y}"]
    with pytest.raises(ValueError) as err:
        _run(tmp_path, _Seen, a=multirun(values), b=multirun(["null"]))
    message = str(err.value)
    assert "`a`: '0' would reach the task as 0" in message
    assert "'4' would reach the task as 4, and 3 more." in message
    assert "`b`: 'null' would reach the task as None." in message
    assert "A one-value sweep (`b`)" in message
    assert "An axis holding `${` (`a`)" in message
    assert "passed as that type" in message


@pytest.mark.parametrize(
    "values",
    [
        ["x", "a b", "x,y", "a=b", "None", "007", "1a", "C:\\dir\\"],
        [1, 2.5, False],
        [["true"], {"k": "null"}],
    ],
)
def test_a_sweep_hydra_keeps_runs_as_before(tmp_path, values):
    """What Hydra hands its job as written still runs, each job's override in
    the form it always had: the check refuses, it never rewrites (#319)."""
    wf = _run(tmp_path, _Seen, a=multirun(values))
    ds = wf.to_xarray()
    assert [str(r) for r in ds["a_repr"].values] == [repr(v) for v in values]
    assert _job_overrides(tmp_path, values) == _written_by_choice("+a", values)


def _job_overrides(tmp_path, values):
    return [
        (tmp_path / "s" / str(n) / ".hydra" / "overrides.yaml").read_text(
            encoding="utf-8"
        )
        for n in range(len(values))
    ]


def _written_by_choice(key, values):
    """Each job's overrides.yaml as Hydra's basic sweeper writes a
    `choice(...)` sweep of these values."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    from mushin.workflows import _to_override_element

    sweep = OverridesParser.create().parse_overrides(
        [f"{key}=choice(" + ",".join(_to_override_element(v) for v in values) + ")"]
    )[0]
    return [f"- {key}={job}\n" for job in sweep.sweep_string_iterator()]


# `Optional[str]`, not `str | None`: hydra-zen types a field annotated
# `str | None` as Any, which keeps what Hydra reads.
OPTIONAL_STR = Optional[str]  # noqa: UP045
OPTIONAL_INT = Optional[int]  # noqa: UP045
OPTIONAL_FLOAT = Optional[float]  # noqa: UP045
OPTIONAL_BOOL = Optional[bool]  # noqa: UP045


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


def _typed(type_, default):
    from hydra_zen import ZenField, make_config

    class W(_Seen):
        pass

    return lambda: W(
        make_config(a=ZenField(type_, default), b=ZenField(type_, default))
    )


@pytest.mark.parametrize(
    "type_, default, values, task_got",
    [
        (str, "x", ["1", "True", "inf"], ["'1'", "'True'", "'inf'"]),
        (OPTIONAL_STR, None, ["1", "007"], ["'1'", "'007'"]),
        (int, 0, ["1", "2"], ["1", "2"]),
        # A NaN is the same value swept and fixed, though never equal.
        (float, 0.0, ["nan", "1.5"], ["nan", "1.5"]),
        # What the field does not take as the string, it takes as what
        # `choice()` writes, as on main: `null` as None, 1 as an Enum's value.
        (OPTIONAL_INT, None, ["null", "1"], ["None", "1"]),
        (OPTIONAL_FLOAT, None, ["null", "1.5"], ["None", "1.5"]),
        (OPTIONAL_BOOL, None, ["null", "true"], ["None", "True"]),
        (_Color, _Color.RED, ["1", "2"], [repr(_Color.RED), repr(_Color.BLUE)]),
    ],
)
def test_a_string_the_typed_field_turns_back_runs_as_before(
    tmp_path, type_, default, values, task_got
):
    """The job's config is the second reader: a `str` field turns Hydra's 1
    back into '1', an `int` field takes '1' as 1 whether swept or fixed, and
    a field that does not take the string fixed (an `Optional[int]` field's
    'null', an Enum field's '1') fails there too, so these reach the task as
    on main, each override as it was, a `choice()` sweep (#319).

    Regression: unreleased (the review of the comma sweeps): every axis of
    two or more was a comma sweep, whose quoted 'null' an `Optional[int]`
    field rejects, so sweeps that ran on main failed at launch."""
    # The dry run's preview reads the grid's fixed values after the check.
    summary = _typed(type_, default)().run(a=multirun(values), dry_run=True)
    assert summary["axes"]["a"] == values
    assert summary["fixed"] == {}
    wf = _typed(type_, default)()
    wf.run(a=multirun(values), working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["a_repr"].values] == task_got
    prefix = "+" if default is None else ""
    assert _job_overrides(tmp_path, values) == _written_by_choice(prefix + "a", values)
    spec = yaml.safe_load(
        (tmp_path / "s" / "multirun.yaml").read_text(encoding="utf-8")
    )
    assert spec["hydra"]["overrides"]["task"] == [
        f"{prefix}a=choice(" + ",".join(f"'{v}'" for v in values) + ")"
    ]


@pytest.mark.parametrize(
    "type_, default, values",
    [
        (OPTIONAL_INT, None, ["null", "it's"]),
        (int, 0, ["it's", 1]),
        (bool, False, ["\u00e9", True]),
        (_Color, _Color.RED, ["~", "1"]),
    ],
)
def test_a_string_no_sweep_hands_its_field_is_refused_before_launch(
    tmp_path, type_, default, values
):
    """A string that does not parse bare, which its field does not take as
    the string either, fails in its job however it is swept, as it does
    passed fixed: it is refused before launch, as it was before comma
    sweeps, and nothing is written, though a comma sweep would keep its
    quotes (#319).

    Regression: unreleased (the second review of the comma sweeps): such a
    string was written quoted, and the field's rejection raised out of
    run() inside the launch, after multirun.yaml was written."""
    with pytest.raises(ValueError) as refused:
        _typed(type_, default)().run(
            a=multirun(values), working_dir=str(tmp_path / "s")
        )
    message = str(refused.value)
    odd = next(v for v in values if isinstance(v, str) and v not in ("null", "1"))
    assert (
        f"`a`: {odd!r} would fail in its job, quoted or not: its field does not "
        "take it." in message
    )
    assert "A field that does not take such a string (`a`)" in message
    assert "choice()" not in message
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize(
    "type_, default, values, task_got",
    [
        (str, "x", ["true", "x"], ["'true'", "'x'"]),
        (str, "x", ["x", "1e3"], ["'x'", "'1e3'"]),
        (str, "x", ["null", "x"], ["'null'", "'x'"]),
        (OPTIONAL_STR, None, ["null", "x"], ["'null'", "'x'"]),
        (str, "x", ["it's", "x"], ['"it\'s"', "'x'"]),
    ],
)
def test_a_typed_field_gets_each_swept_string_as_written(
    tmp_path, type_, default, values, task_got
):
    """What a typed field still changed when choice() wrote the string bare
    ('true' as 'True', '1e3' as '1000.0', 'null' as None or a failure, "it's"
    not parsed) run() refused; a comma sweep hands the field the string as
    written, which it keeps (#319)."""
    wf = _typed(type_, default)()
    wf.run(a=multirun(values), working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["a_repr"].values] == task_got


def test_a_value_only_the_sweep_gives_the_field_is_not_refused():
    """An Enum field takes Hydra's 1 as its member, but not '1' passed fixed:
    the sweep is not what fails there, so it is not refused (#319)."""
    import enum

    class Color(enum.Enum):
        RED = 1
        BLUE = 2

    summary = _typed(Color, Color.RED)().run(a=multirun(["1", "2"]), dry_run=True)
    assert summary["axes"]["a"] == ["1", "2"]


def test_a_field_to_dictconfig_untypes_is_checked_as_untyped(tmp_path):
    """`to_dictconfig=True` stores the config without its types, so a `str`
    field keeps what Hydra reads (1 for '1'): a one-value axis, which
    choice() writes bare, is refused, as for an untyped key (#319); a comma
    sweep reaches it as written."""
    with pytest.raises(
        ValueError, match=re.escape("`a`: '1' would reach the task as 1")
    ):
        _typed(str, "x")().run(
            a=multirun(["1"]), to_dictconfig=True, working_dir=str(tmp_path / "s")
        )
    assert not (tmp_path / "s").exists()
    wf = _typed(str, "x")()
    wf.run(a=multirun(["1", "2"]), to_dictconfig=True, working_dir=str(tmp_path / "t"))
    assert [str(r) for r in wf.to_xarray()["a_repr"].values] == ["'1'", "'2'"]


@pytest.mark.config_group("m319")
def test_a_str_field_from_a_defaults_group_turns_back_as_before(
    tmp_path, restore_config_group
):
    """A field typed `str` by a config the defaults list composes in turns
    Hydra's 1 back into '1', as on main: the check asks the composed config,
    not the base one (#319)."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import ZenField, make_config

    ConfigStore.instance().store(
        group="m319", name="base", node=make_config(name=ZenField(str, "x"))
    )

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(m319):
            return dict(r=repr(m319.name))

    cfg = make_config(m319=dict(name="x"), hydra_defaults=["_self_", {"m319": "base"}])
    wf = W(cfg)
    wf.run(**{"m319.name": multirun(["1", "2"])}, working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["r"].values] == ["'1'", "'2'"]


@pytest.mark.config_group("s319")
def test_a_field_under_a_swept_group_is_not_judged(tmp_path, restore_config_group):
    """A swept config group picks each job's schema for what lies under it,
    and the composed config holds only the default's. Each option here types
    `name` as `str`, so its jobs turn Hydra's 1 back into '1', as on main:
    the field is not judged, and the sweep runs (#319)."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import ZenField, make_config

    cs = ConfigStore.instance()
    for option in ("small", "big"):
        cs.store(group="s319", name=option, node=make_config(name=ZenField(str, "x")))

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(s319):
            return dict(r=repr(s319.name))

    wf = W(make_config(s319=dict(name="x")))
    wf.run(
        overrides=["+s319=small,big"],
        **{"s319.name": multirun(["1", "2"])},
        working_dir=str(tmp_path / "s"),
    )
    assert {str(r) for r in wf.to_xarray()["r"].values.ravel()} == {"'1'", "'2'"}


def test_a_sweeper_the_defaults_list_names_writes_its_jobs_its_own_way():
    """A sweeper chosen in the config's defaults list writes the jobs, not
    the basic one: a string it would hand over as another value is refused,
    as under `sweeper=`, and one that reaches the task as written is swept
    (#319)."""
    from hydra_zen import make_config

    cfg = make_config(
        hydra_defaults=["_self_", {"override hydra/sweeper": "local_test"}]
    )

    class W(_Seen):
        pass

    with pytest.raises(ValueError, match="'true' would reach the task as True"):
        W(cfg).run(a=multirun(["true", "x"]), dry_run=True)
    summary = W(cfg).run(a=multirun(["y", "x"]), dry_run=True)
    assert summary["axes"]["a"] == ["y", "x"]


@pytest.mark.config_group("g319")
def test_a_config_group_option_hydra_retypes_would_fail(tmp_path, restore_config_group):
    """A config group's override names an option, which must be a string:
    swept alone, through choice(), which writes it bare, an option named '1'
    would fail in its job, and passing it as a number fails too, so that
    advice is not given (#319). Swept beside another, the comma sweep keeps
    its quotes, and the job loads that option."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    cs = ConfigStore.instance()
    for name in ("1", "small"):
        cs.store(group="g319", name=name, node=make_config(width=len(name)))

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(g319):
            return dict(v=float(g319.width))

    with pytest.raises(ValueError) as err:
        W(make_config(g319=None)).run(
            g319=multirun(["1"]), working_dir=str(tmp_path / "s")
        )
    message = str(err.value)
    assert "`g319`: '1' would fail in its job." in message
    assert "passed as that type" not in message
    assert not (tmp_path / "s").exists()
    wf = W(make_config(g319=None))
    wf.run(g319=multirun(["small", "1"]), working_dir=str(tmp_path / "t"))
    assert wf.to_xarray()["v"].values.tolist() == [5.0, 1.0]


def test_a_str_field_gets_no_advice_to_pass_a_type(tmp_path):
    """A `str` field turns Hydra's True into 'True', not 'true', and passing
    True does the same: a one-value axis is offered only the fixed value or
    a second one (#319)."""
    with pytest.raises(ValueError) as err:
        _typed(str, "x")().run(a=multirun(["true"]), dry_run=True)
    message = str(err.value)
    assert "'true' would reach the task as 'True'" in message
    assert "passed as that type" not in message


@pytest.mark.parametrize(
    "how", [dict(sweeper="local_test"), dict(overrides=["hydra/sweeper=local_test"])]
)
def test_another_sweeper_is_refused_a_string_it_could_misread(how):
    """run() writes each job's override as the basic sweeper takes it;
    another sweeper writes its jobs its own way, which run() cannot vouch
    for, so a string such a writer would hand over as another value is
    refused, on an axis the basic sweeper would get as a comma sweep too,
    and the message names the sweeper and the way out (#319). The basic
    one, chosen by name, takes such an axis."""
    for values in (["true"], ["true", "x"]):
        with pytest.raises(ValueError) as err:
            _Seen().run(a=multirun(values), dry_run=True, **how)
        message = str(err.value)
        assert "`a`: 'true' would reach the task as True." in message
        assert "a sweeper other than Hydra's basic one" in message
        assert "local_basic_sweeper.LocalBasicSweeper" in message
        assert "(`sweeper=None`)" in message
        assert "passed as that type" in message
        # The basic sweeper's ways out are not offered: there a fixed value
        # or a second one keeps the quotes, which another may drop.
        assert "second value" not in message
    summary = _Seen().run(a=multirun(["y", "x"]), dry_run=True, **how)
    assert summary["axes"]["a"] == ["y", "x"]
    with pytest.raises(ValueError, match="would reach the task as True"):
        _Seen().run(a=multirun(["true"]), dry_run=True, sweeper="basic")
    assert _Seen().run(a=multirun(["true", "x"]), dry_run=True, sweeper="basic")


class _Received(MultiRunMetricsWorkflow):
    """Each cell records the value and type its task received."""

    @staticmethod
    def task(a):
        return dict(got=repr(a))


@pytest.mark.parametrize(
    "values",
    [
        ["true", "1", "x"],
        ["it's", "x"],
        ["\u00e9", "x"],
        [None, "null"],
        ["1.5", "1.50"],
    ],
    ids=["read-as-other", "quote", "non-ascii", "comma-sweep", "same-value"],
)
def test_a_string_another_sweeper_would_misread_is_refused_before_launch(
    tmp_path, values
):
    """`bare_text` (tests/plugins) writes each job's value as Hydra's Optuna
    sweeper does, without its quotes, from a comma sweep as from `choice()`.

    Regression: run() rewrote and refused nothing under a sweeper other
    than the basic one, so under such a sweeper 'true' reached the task as
    True and '1' as 1, and "it's" or a non-ASCII string failed inside the
    launch: the swept strings did not reach the task as written. Now each
    is refused before anything is written, naming it and the sweeper."""
    working_dir = tmp_path / "s"
    with pytest.raises(ValueError) as err:
        _Received().run(
            a=multirun(values), working_dir=str(working_dir), sweeper="bare_text"
        )
    message = str(err.value)
    assert message.startswith("these swept strings would not reach the task")
    assert "bare_text_sweeper.BareTextSweeper" in message
    assert not working_dir.exists()


def test_another_sweeper_runs_strings_that_reach_the_task_as_written(tmp_path):
    """Only a string another sweeper could misread is refused: under
    `bare_text`, which writes each value bare, a string that reads back as
    itself reaches the task as written, and one a raw `choice(...)` misreads
    is the caller's own Hydra syntax, read as Hydra reads it."""
    wf = _Received()
    wf.run(
        a=multirun(["x", "y z", "1a"]),
        working_dir=str(tmp_path / "s"),
        sweeper="bare_text",
    )
    assert [str(r) for r in wf.to_xarray()["got"].values] == ["'x'", "'y z'", "'1a'"]
    raw = _Received()
    raw.run(
        overrides=["+a=choice('true','x')"],
        working_dir=str(tmp_path / "t"),
        sweeper="bare_text",
    )
    assert sorted(str(r) for r in raw.to_xarray()["got"].values) == ["'x'", "True"]


@pytest.mark.parametrize(
    "type_, values",
    [(float, ["1", "1.0"]), (float, [1, "1.0"]), (bool, [True, "yes"])],
    ids=["float-strings", "float-mixed", "bool"],
)
def test_two_values_another_sweepers_jobs_take_as_one_are_refused(
    tmp_path, type_, values
):
    """The duplicate guard reads each value as its job takes it, under any
    sweeper: what is not refused as a misread string reaches the job as the
    basic sweeper writes it from `choice()`, bare, as `bare_text` writes it.

    Regression: the guard compared nothing under a sweeper other than the
    basic one, so '1' and '1.0' on a `float` field ran as two jobs, both
    1.0, and the dataset kept one cell, one job's result lost."""
    working_dir = tmp_path / "s"
    with pytest.raises(ValueError, match="duplicate sweep values"):
        _typed(type_, type_())().run(
            a=multirun(values), working_dir=str(working_dir), sweeper="bare_text"
        )
    assert not working_dir.exists()


def test_only_values_written_as_strings_are_read_back(monkeypatch):
    """The check reads back only the values written quoted, one call per
    axis, and an axis it keeps is written with no other read: an axis of
    numbers costs it nothing (#319)."""
    import mushin.workflows as w

    seen, written = [], []

    def read(texts):
        seen.append(texts)
        return [(text[1:-1], text[1:-1]) for text in texts]

    choice_job_texts = w._choice_job_texts

    def jobs(texts):
        written.append(texts)
        return choice_job_texts(texts)

    monkeypatch.setattr(w, "_swept_strings_read", read)
    monkeypatch.setattr(w, "_choice_job_texts", jobs)
    _Seen().run(a=multirun(list(range(1000))), b=multirun([True, 1.5]), dry_run=True)
    assert seen == written == []
    _Seen().run(a=multirun(["x", 1, "y"]), dry_run=True)
    assert seen == [["'x'", "'y'"]]
    assert written == []


def test_the_config_is_composed_once_for_each_check_that_reads_it(monkeypatch):
    """The check of swept strings composes the sweep's config only when a
    value reads back as something else (#319), for those keys; the guard on
    values that reach the task as one composes it once, for every axis of two
    or more values, as each job takes them (round 13, K2): a sweep of one
    value composes nothing.

    Regression: unreleased (round 13, K2): the guard composed only for
    values Hydra reads as one number, so a `bool` field's 'true' and 'yes'
    (both True) ran as two cells of one value."""
    import mushin.workflows as w

    calls = []
    compose = w._composed_for_launch

    def counted(*args, **kwargs):
        calls.append(args[2])
        return compose(*args, **kwargs)

    monkeypatch.setattr(w, "_composed_for_launch", counted)
    _Seen().run(a=multirun(["x"]), b="y", dry_run=True)
    assert calls == []
    _Seen().run(a=multirun(["x", "a b", 1]), b=multirun(["y", "z"]), dry_run=True)
    assert calls == [["a", "b"]]
    calls.clear()
    with pytest.raises(ValueError, match="would reach the task as True"):
        _Seen().run(a=multirun(["x", "y"]), b=multirun(["true"]), dry_run=True)
    assert calls == [["b"]]


def test_an_axis_holding_a_list_or_a_dict_is_compared_only_as_written(
    tmp_path, monkeypatch
):
    """The guard on values that reach the task as one leaves out an axis
    holding a list or a dict, which each job merges into what its key holds:
    a sweep of such axes alone composes no config for it, a dry run of 200
    dicts and a real run alike, and beside one it compares the other axes.
    Two that repeat as written are still refused.

    Regression: unreleased (round 16, P1, P4, P5): the guard read each list
    or dict as its job merges it, which took a copy of the config per value
    (200 dicts on a config of 2000 fields took eight seconds to preview, the
    key's default interpolating) and the config's whole
    context: a default's interpolation was keyed unresolved, and a missing
    key was filled from its type's defaults, which interpolate, so two dicts
    their jobs take as one were let through, where the same pair onto a
    plain default was refused."""
    import mushin.workflows as w

    calls = []
    compose = w._composed_for_launch

    def counted(*args, **kwargs):
        calls.append(args[2])
        return compose(*args, **kwargs)

    monkeypatch.setattr(w, "_composed_for_launch", counted)
    many = [{"k": i} for i in range(200)]
    assert _Seen().run(a=multirun(many), dry_run=True)["num_cells"] == 200
    wd = tmp_path / "s"
    _Seen().run(a=multirun([{"k": 1}, [2]]), working_dir=str(wd))
    assert calls == []
    assert _Seen().load_from_dir(wd, "mushin_metrics.json").to_xarray().sizes == {
        "a": 2
    }
    _Seen().run(a=multirun([[1], {"k": 2}, 3]), b=multirun(["y", "z"]), dry_run=True)
    assert calls == [["b"]]
    with pytest.raises(ValueError, match=r"`a` has duplicate sweep values"):
        _Seen().run(a=multirun([{"k": 1}, {"k": 1}]), dry_run=True)


#: The dicts `_Optim`'s task ran with, in order.
_OPTIM_RAN: list = []


class _Optim(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        from omegaconf import OmegaConf

        _OPTIM_RAN.append(OmegaConf.to_container(a) if OmegaConf.is_config(a) else a)
        return dict(v=1.0)


def test_a_dict_written_in_two_key_orders_is_a_repeated_value(tmp_path):
    """A dict swept twice, its keys written in two orders (at any depth,
    inside a list or another dict too), is a repeated value, refused before
    launch from a keyword or a raw sweep as two equal scalars are. A list
    keeps its order, and a value is compared as written: `[1]` and `[1.0]`,
    `[1, 2]` and `[2, 1]`, `{"a": 1}` and `{"a": 1.0}` are two values. A
    cell keeps its key as written (`combo_key`, in its record and the
    manifest), so the cells of a sweep written before keep theirs, and a
    resume of it reuses them.

    Regression: unreleased (round 17, Q4): the check as written keyed a dict
    by its text, in the order written, so the pair ran as two cells, which
    each job received as one value; round 15's guard, which read each job's
    value, refused it, and round 16's no longer reads a dict."""
    from mushin._sweep_io import MANIFEST_FILE
    from mushin.workflows import _scalar_repr

    nested = {"b": 1, "a": {"y": 2, "x": [3, {"q": 1, "p": 2}]}}
    reordered = {"a": {"x": [3, {"p": 2, "q": 1}], "y": 2}, "b": 1}
    assert _scalar_repr(nested) == _scalar_repr(reordered)
    assert _scalar_repr([1]) != _scalar_repr([1.0])
    assert _scalar_repr([1, 2]) != _scalar_repr([2, 1])
    for values in (
        [{"lr": 0.2, "momentum": 0.5}, {"momentum": 0.5, "lr": 0.2}],
        [[{"x": 1, "y": 2}], [{"y": 2, "x": 1}]],
        [nested, reordered],
    ):
        with pytest.raises(ValueError, match="`a` has duplicate sweep values"):
            _Seen().run(a=multirun(values), dry_run=True)
    with pytest.raises(ValueError, match="`a` has duplicate sweep values"):
        _Seen().run(
            overrides=["+a={lr:0.2,momentum:0.5},{momentum:0.5,lr:0.2}"],
            dry_run=True,
        )
    for values in ([[1], [1.0]], [[1, 2], [2, 1]], [{"a": 1}, {"a": 1.0}]):
        assert _Seen().run(a=multirun(values), dry_run=True)["num_cells"] == 2
    values = [{"b": 1, "a": 2}, {"b": 3, "a": 4}]
    wd = tmp_path / "s"
    _OPTIM_RAN.clear()
    _Optim().run(a=multirun(values), working_dir=str(wd))
    assert _OPTIM_RAN == values
    cells = json.loads((wd / MANIFEST_FILE).read_text(encoding="utf-8"))["cells"]
    assert sorted(cells) == ["a={'b': 1%2C 'a': 2}", "a={'b': 3%2C 'a': 4}"]
    _OPTIM_RAN.clear()
    resumed = _Optim()
    resumed.run(a=multirun(values), working_dir=str(wd), resume=True)
    assert _OPTIM_RAN == []
    assert resumed.to_xarray()["a"].values.tolist() == values


@pytest.mark.parametrize("ceiling", ["confirm_above", "MUSHIN_MAX_CELLS"])
def test_a_sweep_above_the_cell_count_ceiling_is_refused_before_its_values_are_read(
    tmp_path, monkeypatch, ceiling
):
    """A sweep above the cell-count ceiling (`confirm_above=` or
    ``MUSHIN_MAX_CELLS``) is refused before the guard on values that reach
    the task as one composes the config or writes a value, so a blown-up
    grid is refused at the cost of counting it. A dry run, which the
    ceiling lets through, still has its values compared.

    Regression: unreleased (round 14, M7): the guard ran before the
    ceiling, so a 20000-value axis took seconds to be refused."""
    import mushin.workflows as w

    calls = []

    def spy(name):
        real = getattr(w, name)

        def spied(*args, **kwargs):
            calls.append(name)
            return real(*args, **kwargs)

        monkeypatch.setattr(w, name, spied)

    for name in ("_composed_for_launch", "_key_apart", "_job_value"):
        spy(name)
    if ceiling == "MUSHIN_MAX_CELLS":
        monkeypatch.setenv("MUSHIN_MAX_CELLS", "3")
        limit = {}
    else:
        limit = {"confirm_above": 3}
    sweep = dict(a=multirun([1, 2]), b=multirun(["y", "z"]))
    with pytest.raises(ValueError, match="above the"):
        _Seen().run(**sweep, working_dir=str(tmp_path / "s"), **limit)
    assert calls == []
    assert not (tmp_path / "s").exists()
    assert _Seen().run(**sweep, dry_run=True, **limit)["num_cells"] == 4
    assert {"_composed_for_launch", "_key_apart", "_job_value"} <= set(calls)
    with pytest.raises(ValueError, match=r"duplicate .*\(as 1\.5\)"):
        _typed(float, 0.0)().run(a=multirun([1.5, "1.50", 2, 3]), dry_run=True, **limit)


class _Unheld:
    """A type OmegaConf does not take for a field."""


@pytest.mark.parametrize("unheld", [False, True])
def test_a_sweep_whose_config_does_not_compose_fails_in_launch(
    tmp_path, monkeypatch, unheld
):
    """The guard on values that reach the task as one compares values and
    is never the first to fail for another reason: a sweep of several
    values whose config does not compose (an override of a key the config
    lacks, which Hydra refuses; a field of a type OmegaConf does not take)
    previews in a dry run, and a real run fails in `launch`, with Hydra's or
    OmegaConf's own error, as before that guard composed the config.

    Regression: unreleased (round 14): the guard composed the config before
    the dry-run preview and raised Hydra's error from there, on a dry run
    too; on Hydra 1.4, a legacy ``version_base="1.1"`` never reached
    `launch`."""
    from hydra.errors import ConfigCompositionException
    from omegaconf.errors import ValidationError

    import mushin.workflows as w

    launched = []
    launch = w.launch

    def entered(*args, **kwargs):
        launched.append(True)
        return launch(*args, **kwargs)

    monkeypatch.setattr(w, "launch", entered)
    if unheld:
        config = make_dataclass(
            "Config",
            [
                ("a", str, "x"),
                ("o", _Unheld, dataclasses.field(default_factory=_Unheld)),
            ],
        )
        workflow, sweep = (lambda: _Seen(config)), dict(a=multirun(["x", "y"]))
        error, match = ValidationError, "_Unheld"
    else:
        workflow, sweep = _Seen, dict(a=multirun(["x", "y"]), overrides=["absent=1"])
        error, match = ConfigCompositionException, "absent"
    assert workflow().run(**sweep, dry_run=True)["num_cells"] == 2
    assert not launched
    with pytest.raises(error, match=match):
        workflow().run(**sweep, working_dir=str(tmp_path / "s"))
    assert launched


class _Wide(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, model):
        return dict(v=0.0)


def test_each_swept_value_is_written_into_a_copy_of_its_keys_parent(monkeypatch):
    """The guard writes the values of an axis in turn into one copy of the
    swept key's parent node (the config's root holding that key alone, for
    a top-level key), never into a copy of the whole config.

    Regression: unreleased (round 14, M7): each list or dict value was
    written into a copy of the whole composed config, so 200 lists on a
    config of 2000 fields took eight seconds to preview."""
    from hydra_zen import make_config

    import mushin.workflows as w

    written = []
    real = w._job_value

    def spied(cfg, key, value):
        written.append((key, tuple(sorted(cfg.keys())), id(cfg)))
        return real(cfg, key, value)

    monkeypatch.setattr(w, "_job_value", spied)
    config = make_config(
        a=0, model=dict(w=0, depth=2), **{f"f{i}": i for i in range(5)}
    )
    _Wide(config).run(
        a=multirun([1, 2, 3]), **{"model.w": multirun([1, "x"])}, dry_run=True
    )
    assert sorted((key, held) for key, held, _ in written) == sorted(
        [("a", ("a",))] * 3 + [("w", ("depth", "w"))] * 2
    )
    for axis in ("a", "w"):
        assert len({copy for key, _, copy in written if key == axis}) == 1


@dataclasses.dataclass
class _Inner:
    a: int = 1
    b: str = "s"
    li: list[int] = dataclasses.field(default_factory=lambda: [1, 2])


@dataclasses.dataclass
class _Apart:
    """A config whose keys a swept value's write reaches in each way
    `OmegaConf.update` takes a path: typed and untyped fields, a structured
    node, None and missing ones, a list, and interpolations, of a value and
    of a container (a write through `dd` lands in `d`), and inside a
    top-level key's default, absolute (`holds`) or relative (`rel`)."""

    f: float = 0.0
    s: Optional[str] = None  # noqa: UP045 (OmegaConf 2.3 reads `X | None` as Any)
    flag: bool = False
    li: list[int] = dataclasses.field(default_factory=lambda: [1])
    d: dict[str, int] = dataclasses.field(default_factory=lambda: {"k": 1})
    dd: dict[str, int] = II("d")
    inner: _Inner = dataclasses.field(default_factory=_Inner)
    maybe: Optional[_Inner] = None  # noqa: UP045
    an: Any = 0
    opt_d: Optional[dict[str, int]] = None  # noqa: UP045
    plain: Any = dataclasses.field(
        default_factory=lambda: {"p": {"q": 1}, "lst": [{"r": 1}, 2]}
    )
    ref: Any = "${f}"
    refd: Any = "${plain}"
    miss: Any = MISSING
    msub: _Inner = MISSING
    holds: Any = dataclasses.field(default_factory=lambda: {"sub": "${inner}"})
    rel: Any = dataclasses.field(default_factory=lambda: {"sub": "${..inner}"})


_APART_KEYS = [
    *("f", "s", "flag", "li", "li.0", "li.3", "d", "d.k", "d.new", "dd", "dd.k"),
    *("inner", "inner.a", "inner.b", "inner.li", "inner.li.1", "inner.zz"),
    *("maybe", "maybe.a", "an", "an.x", "opt_d", "opt_d.k", "plain", "plain.p"),
    *("plain.p.q", "plain.lst", "plain.lst.0", "plain.lst.0.r", "plain.lst.1.r"),
    *("ref", "ref.x", "refd", "refd.p", "miss", "miss.x", "msub", "msub.a"),
    *("new", "new.x.y", "holds", "holds.sub", "holds.sub.a", "rel", "rel.sub"),
]
_APART_SCALARS = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-2, 2),
    st.sampled_from([1.5, "1", "x", "true", "s"]),
)


@functools.cache
def _apart_config():
    from mushin.workflows import _VERSION_BASE_DEFAULT, _composed_for_launch

    master, _, _ = _composed_for_launch(
        _Apart,
        [],
        [],
        to_dictconfig=False,
        config_name="mushin_workflow",
        job_name="mushin_workflow",
        version_base=_VERSION_BASE_DEFAULT,
    )
    return master


def _read(value):
    """A value `_job_value` read, as the test compares it."""
    from omegaconf import OmegaConf

    from mushin.workflows import _NOT_TAKEN

    if value is _NOT_TAKEN:
        return "not taken"
    if OmegaConf.is_config(value):
        return (OmegaConf.get_type(value), str(value))
    return (type(value), value)


def _in_whole_copies(cfg, key, values):
    """What the guard read before it wrote apart: each of ``values`` swept
    at ``key`` of ``cfg``, written in turn into one copy of the whole
    config."""
    from mushin.workflows import _job_value

    job = copy.deepcopy(cfg)
    return [_job_value(job, key, v) for v in values]


@settings(max_examples=200, deadline=None)
@given(
    key=st.sampled_from(_APART_KEYS),
    values=st.lists(_APART_SCALARS, min_size=1, max_size=4),
)
@example(key="dd.k", values=[5, "x"])
@example(key="refd.p", values=[1])
@example(key="msub.a", values=[2])
@example(key="maybe.a", values=[1, None])
@example(key="holds.sub.a", values=[1, "1"])
@example(key="rel.sub", values=["t", None])
@example(key="inner", values=[None, 1])
@example(key="opt_d.k", values=[1, "x"])
def test_a_value_written_apart_reads_as_in_a_copy_of_the_whole_config(key, values):
    """Each scalar the guard writes, in turn, into a copy of the swept key's
    parent (`_as_jobs_take`) reads as it does written in turn into a copy of
    the whole composed config, which the write never changes, whatever the
    key's path goes through (a typed field, a structured node, None, a
    missing value, a list, an interpolation). A list or a dict, which would
    merge into what the key holds, the guard compares only as written
    (round 16).

    Regression: unreleased (round 14, M7): the copy was of the whole
    config, once per list or dict value."""
    from omegaconf import OmegaConf

    from mushin.workflows import _as_jobs_take

    cfg = _apart_config()
    before = OmegaConf.to_yaml(cfg)
    whole = _in_whole_copies(cfg, key, copy.deepcopy(values))
    apart = _as_jobs_take(cfg, key, copy.deepcopy(values))
    assert list(map(_read, apart)) == list(map(_read, whole))
    assert OmegaConf.to_yaml(cfg) == before


class _Holding(MultiRunMetricsWorkflow):
    @staticmethod
    def task(holder):
        return dict(v=0.0)


@pytest.mark.parametrize(
    "type_, default, sweep",
    [
        # OmegaConf 2.3: AttributeError merging a dict into None, which the
        # check on swept strings does for a string that reads as one.
        (Optional[dict[str, int]], None, {"holder": ["{k: 1}", "x"]}),  # noqa: UP045
        # OmegaConf 2.3: AssertionError writing a key under None.
        (Optional[_Inner], None, {"holder.a": [1, 2]}),  # noqa: UP045
        # OmegaConf 2.4: AttributeError writing a key under a missing value.
        (_Inner, MISSING, {"holder.a": [1, 2]}),
    ],
)
def test_a_sweep_omegaconf_cannot_write_previews_and_fails_in_launch(
    tmp_path, monkeypatch, type_, default, sweep
):
    """A sweep whose values OmegaConf fails to write into its field (a
    swept string that reads as a dict, merged into an ``Optional[dict]``
    field holding None by the check on swept strings; a key written under
    an optional structured field holding None or under a missing one, by
    the guard on values that reach the task as one) previews in a dry run,
    and a real run reaches `launch`, where Hydra writes each job's override
    so (and fails there where OmegaConf raises), as before run() wrote each
    value. OmegaConf raises some of these as errors outside its own (an
    AttributeError, an AssertionError), which run() takes as a value its
    field does not take.

    Regression: unreleased (round 14, M6): run() raised them from the
    guard, on a dry run too."""
    from hydra.errors import HydraException

    import mushin.workflows as w

    launched = []
    launch = w.launch

    def entered(*args, **kwargs):
        launched.append(True)
        return launch(*args, **kwargs)

    monkeypatch.setattr(w, "launch", entered)
    config = make_dataclass("Config", [("holder", type_, default)])
    swept = {k: multirun(v) for k, v in sweep.items()}
    assert _Holding(config).run(**swept, dry_run=True)["num_cells"] == 2
    assert not launched
    try:
        _Holding(config).run(**swept, working_dir=str(tmp_path / "s"))
    except (AttributeError, AssertionError, HydraException):
        pass  # Hydra's write in the job, which differs between releases
    assert launched


@pytest.mark.parametrize("where", ["compose", "write", "compare"])
def test_a_bug_inside_the_guard_is_raised_not_taken_for_a_refusal(
    tmp_path, monkeypatch, where
):
    """An error that is not Hydra's or OmegaConf's, raised inside the guard
    on values that reach the task as one (composing the config, writing a
    value, comparing them), reaches the caller, from a dry run too: taken
    for a config that does not compose or a value its field does not take,
    it would switch the guard off with no error anywhere, since `launch`
    would not fail on it.

    Regression: unreleased (round 14): the guard caught every error of its
    compose and of each write."""
    from omegaconf import OmegaConf

    import mushin.workflows as w

    def bug(*args, **kwargs):
        raise RuntimeError("a bug of mushin's own")

    if where == "compose":
        monkeypatch.setattr(w, "_composed_for_launch", bug)
    elif where == "compare":
        monkeypatch.setattr(w, "_as_jobs_take", bug)
    else:
        update = OmegaConf.update

        def buggy(cfg, key, *args, **kwargs):
            if key == "a":  # the guard's write: Hydra's compose writes no `a`
                bug()
            return update(cfg, key, *args, **kwargs)

        monkeypatch.setattr(OmegaConf, "update", staticmethod(buggy))
    sweep = dict(a=multirun(["x", "y"]))
    with pytest.raises(RuntimeError, match="a bug"):
        _Seen().run(**sweep, dry_run=True)
    with pytest.raises(RuntimeError, match="a bug"):
        _Seen().run(**sweep, working_dir=str(tmp_path / "s"))
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("typed", [False, True])
@settings(
    max_examples=25,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(text=st.text(st.sampled_from(string.printable.replace("$", "")), max_size=6))
@example(text="true")
@example(text="1")
@example(text="it's")
@example(text="a b")
@example(text="???")
def test_a_swept_string_reaches_the_task_as_a_fixed_one_or_is_refused(
    tmp_path, typed, text
):
    """Any string swept alone, into an untyped key or a `str` field, is
    refused before launch, or reaches the task as the same string passed as a
    fixed value does (#319)."""
    import tempfile

    make = _typed(str, "") if typed else _Seen
    base = Path(tempfile.mkdtemp(dir=tmp_path))
    try:
        wf = make()
        wf.run(a=multirun([text]), working_dir=str(base / "swept"))
    except ValueError:
        assert not (base / "swept").exists()
        return
    fixed = make()
    fixed.run(a=multirun(["anchor"]), b=text, working_dir=str(base / "fixed"))
    swept = wf.to_xarray()["a_repr"].values.tolist()
    assert swept == fixed.to_xarray()["b_repr"].values.tolist()


@pytest.mark.parametrize("typed", [False, True])
def test_the_missing_value_marker_is_refused_before_launch(tmp_path, typed):
    """OmegaConf reads '???' as a missing value, so a cell swept to it ran
    with the key unset and the run raised a KeyError after launching every
    cell; it is refused first, a dry run included, beside other strings."""
    make = _typed(str, "") if typed else _Seen
    wd = tmp_path / "s"
    for dry_run in (True, False):
        with pytest.raises(ValueError, match=r"`a` sweeps the string '\?\?\?'"):
            make().run(a=multirun(["x", "???"]), working_dir=str(wd), dry_run=dry_run)
    assert not wd.exists()
    # Other strings of question marks are not the marker.
    wf = make()
    wf.run(a=multirun(["??", "????"]), working_dir=str(wd))
    assert sorted(wf.to_xarray()["a_repr"].values.tolist()) == ["'??'", "'????'"]


class _SeenList(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a="", b=None):
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(b) if OmegaConf.is_config(b) else b
        return dict(b_repr=repr(plain))


def test_a_hydra_list_reaches_the_task_as_written(tmp_path):
    """A `hydra_list` is written as a list of override elements: a backslash
    is not doubled, a quote and a comma stay, and None is null (#321)."""
    from mushin import hydra_list

    values = ["a\\b", "it's", "x,y", None, 1]
    wf = _run(tmp_path, _SeenList, a=multirun(["x"]), b=hydra_list(values))
    ds = wf.to_xarray()
    assert {str(r) for r in ds["b_repr"].values} == {repr(values)}


def test_a_hydra_list_keeps_what_main_read_as_a_list(tmp_path):
    """Main wrote a `hydra_list` through Python's repr, which read back as a
    list for a nested `hydra_list` or an OmegaConf ListConfig: each still
    reaches the task as a list, as does a tuple or a range (#321)."""
    from omegaconf import OmegaConf

    from mushin import hydra_list

    values = [hydra_list([1, 2]), OmegaConf.create(["a"]), (1, "a"), range(2)]
    wf = _run(tmp_path, _SeenList, a=multirun(["x"]), b=hydra_list(values))
    ds = wf.to_xarray()
    expected = [[1, 2], ["a"], [1, "a"], [0, 1]]
    assert {str(r) for r in ds["b_repr"].values} == {repr(expected)}


def test_a_list_config_interpolation_is_written_unresolved():
    """A ListConfig's `${a}` is written as written, for the job to resolve,
    not resolved against the list itself before launch (#321)."""
    from omegaconf import OmegaConf

    from mushin.workflows import _to_override_element

    assert _to_override_element(OmegaConf.create(["${a}"])) == "['${a}']"


def test_an_array_in_a_hydra_list_reaches_the_task_as_lists(tmp_path):
    from mushin import hydra_list

    wf = _run(tmp_path, _SeenList, a=multirun(["x"]), b=hydra_list([np.eye(2)]))
    ds = wf.to_xarray()
    assert {str(r) for r in ds["b_repr"].values} == {repr([[[1.0, 0.0], [0.0, 1.0]]])}


def test_a_user_string_keeps_the_text_main_wrote(tmp_path):
    """Only the sequences main read back as a list are written as one: a
    UserString, a Sequence too, keeps its text instead of recursing (#321)."""
    from collections import UserString

    wf = _run(tmp_path, _Seen, a=multirun([UserString("ab")]))
    ds = wf.to_xarray()
    assert [str(r) for r in ds["a_repr"].values] == [repr("ab")]


class _SeenDict(MultiRunMetricsWorkflow):
    @staticmethod
    def task(d=None):
        from omegaconf import OmegaConf

        plain = OmegaConf.to_container(d) if OmegaConf.is_config(d) else d
        return dict(d_repr=repr(plain))


def test_dict_keys_hydra_can_write_reach_the_task(tmp_path):
    # A float and a bool key read back as themselves, not as their text, and
    # a NumPy integer key as the int it equals, as before.
    value = {"a": 1, 2: "y", "a b": 3, 1.5: "f", True: "t", np.int64(7): "n"}
    wf = _run(tmp_path, _SeenDict, d=multirun([value]))
    ds = wf.to_xarray()
    expected = {"a": 1, 2: "y", "a b": 3, 1.5: "f", True: "t", 7: "n"}
    assert {str(r) for r in ds["d_repr"].values} == {repr(expected)}
    # Reloaded, the cell is named as the run named it: by the config's dict,
    # not the record's, whose JSON keeps a key only as its text (round 13).
    reloaded = _SeenDict().load_from_dir(tmp_path / "s", "mushin_metrics.json")
    again = reloaded.to_xarray()
    assert [repr(c) for c in again["d"].values] == [repr(c) for c in ds["d"].values]
    assert {str(r) for r in again["d_repr"].values} == {repr(expected)}


@pytest.mark.parametrize(
    "key", ["1", "true", "null", "1.5", "a ", "a=b", "a:b", "a:0,b", "a:0},{b"]
)
def test_a_dict_key_hydra_cannot_write_is_refused(tmp_path, key):
    """Hydra's dict grammar has no quoted key: a str key that reads as another
    type would reach the task changed ('1' as 1, 'a ' as 'a'), and one with
    '=' or ':' does not parse. Refused before launch, naming the key (#321)."""
    with pytest.raises(ValueError, match=re.escape(repr(key))):
        _run(tmp_path, _SeenDict, d=multirun([{key: "x"}]))
    assert not (tmp_path / "s").exists()


def test_a_key_omegaconf_does_not_take_is_refused(tmp_path):
    """Hydra reads `{null:0}` back, but OmegaConf's merge takes no None key:
    refused before launch, not inside it (#321)."""
    with pytest.raises(ValueError, match="OmegaConf"):
        _run(tmp_path, _SeenDict, d=multirun([{None: "x"}]))
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("nan", [float("nan"), np.float32("nan")])
def test_a_nan_dict_key_reaches_the_task(tmp_path, nan):
    """NaN never equals itself, but it is the key it was, as on main."""
    wf = _run(tmp_path, _SeenDict, d=multirun([{nan: "x"}]))
    ds = wf.to_xarray()
    assert {str(r) for r in ds["d_repr"].values} == {"{nan: 'x'}"}


def test_a_str_enum_key_is_written_as_its_value(tmp_path):
    """A key mixing in str is written as its value, as such a value is."""
    import enum

    class Mode(str, enum.Enum):  # noqa: UP042 - str() is 'Mode.TRAIN', the case
        TRAIN = "train"

    wf = _run(tmp_path, _SeenDict, d=multirun([{Mode.TRAIN: 1}]))
    ds = wf.to_xarray()
    assert {str(r) for r in ds["d_repr"].values} == {repr({"train": 1})}


def test_a_tuple_dict_key_is_refused(tmp_path):
    with pytest.raises(ValueError, match=re.escape(repr(("a", 1)))):
        _run(tmp_path, _SeenDict, d=multirun([{("a", 1): "x"}]))


def test_a_glob_sweep_is_refused_by_name():
    """A glob sweep picks config-group options; the error says glob is not
    supported and names the param without its `+`."""
    with pytest.raises(ValueError, match=r"for 'a': Glob\..*`glob\(\.\.\.\)`"):
        MultiRunMetricsWorkflow._parse_overrides(["+a=glob(*)"])


def test_combo_key_is_injective_across_delimiters():
    from mushin._sweep_io import combo_key

    # A string value containing the key/value delimiters must not collide with
    # a genuinely different two-parameter combination.
    assert combo_key({"a": "1,b=2"}) != combo_key({"a": 1, "b": 2})
    # round-trippable distinctness for embedded '=' and ','
    assert combo_key({"a": "x=y"}) != combo_key({"a": "x", "y": ""})


def test_dotted_sweep_on_existing_config_field(tmp_path):
    # Sweeping model.width when the config already defines model.width must work
    # (not raise "item already at 'model.width'").
    from hydra_zen import make_config

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(model=None):
            width = model["width"] if isinstance(model, dict) else model.width
            return dict(w=float(width))

    wf = W(make_config(model=make_config(width=4)))
    wf.run(working_dir=str(tmp_path / "s"), **{"model.width": multirun([4, 8])})
    ds = wf.to_xarray()
    assert sorted(ds["model.width"].values.tolist()) == [4, 8]
    assert float(ds["w"].sel({"model.width": 8})) == 8.0


def test_batching_sweeper_jobs_are_flattened(tmp_path):
    # A sweeper that returns jobs in multiple batches must not AssertionError
    # after all jobs have already run.
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(v=float(a))

    wf = W()
    wf.run(
        working_dir=str(tmp_path / "s"),
        overrides=["hydra.sweeper.max_batch_size=1"],
        a=multirun([1.0, 2.0, 3.0]),
    )
    ds = wf.to_xarray()
    assert sorted(ds["v"].values.tolist()) == [1.0, 2.0, 3.0]


@pytest.mark.parametrize(
    ("text", "received"),
    [("out\\${base_lr}", "out\\0.1"), ("\\${base_lr}", "\\0.1")],
    ids=["path", "escaped"],
)
def test_a_backslash_before_an_interpolation_reaches_the_task(tmp_path, text, received):
    """As the workflows guide says (#397): a backslash right before ``${`` in a
    value passed to ``run()`` reaches the task as a backslash (a Windows path),
    so an escaped interpolation cannot be passed this way."""
    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, path, base_lr=None):
            seen.append(path)
            return dict(v=1.0)

    W().run(x=multirun([1]), base_lr=0.1, path=text, working_dir=tmp_path)
    assert seen == [received]


def test_a_cached_read_of_a_job_value_is_a_copy():
    """A list or dict a job's override text reads back as is cached once per
    text, but each caller gets its own copy: a caller that changes it cannot
    change what the next one reads. The cache handed every caller the same
    dict (on main too); no caller changes one today, so this guards the next
    that does."""
    from mushin.workflows import _job_read

    first = _job_read("{a:1,b:[2]}")
    first["a"] = 99
    first["b"].append(3)
    assert _job_read("{a:1,b:[2]}") == {"a": 1, "b": [2]}
    listed = _job_read("[1,{c:2}]")
    listed[1]["c"] = 0
    assert _job_read("[1,{c:2}]") == [1, {"c": 2}]
    assert _job_read("'1'") == "1"


_Pair = collections.namedtuple("_Pair", "x y")


class _First(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        return dict(v=float(a[0]))


def test_a_sweep_of_namedtuples_runs(tmp_path):
    """A namedtuple swept as a value, or one inside a swept list or dict, is
    keyed as written by run()'s duplicate checks (`_in_key_order` rebuilds
    only a plain list or tuple: a namedtuple's constructor takes its fields,
    not one iterable), and runs as on main. Regression: unreleased (found in
    review of 436f3c6): the key rebuilt it from one generator, and run()
    raised TypeError before launch."""
    from mushin.workflows import _scalar_repr

    for value in (_Pair(1, 2), [_Pair(1, 2)], {"p": _Pair(1, 2)}):
        assert _scalar_repr(value) == _scalar_repr(value)
    assert _scalar_repr(_Pair(1, 2)) != _scalar_repr(_Pair(2, 1))
    assert (
        _First().run(a=multirun([_Pair(1, 2), _Pair(3, 4)]), dry_run=True)["num_cells"]
        == 2
    )
    wf = _First()
    wf.run(a=multirun([_Pair(1, 2), _Pair(3, 4)]), working_dir=str(tmp_path / "s"))
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 3.0]
