# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in what ``run()`` takes as a keyword's
value and how the value reaches its job: a value no cell can take is
refused before launch, naming the keyword; a value a cell can take is not
refused; and every value reaches the job, the run's dataset and a reload as
written. A companion of `test_regressions_overrides.py`.

Each sweep runs under a fresh ``tempfile.mkdtemp`` below ``tmp_path``.
"""

from __future__ import annotations

import pickle
import tempfile
from pathlib import Path

import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from omegaconf import OmegaConf

from mushin import hydra_list, multirun
from mushin.workflows import MultiRunMetricsWorkflow

# `tmp_path` is shared by every example of a test, so each example makes its
# own directory under it (`_fresh`): function-scoped, hence the suppression.
_SHARED_TMP = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


class _Kept(MultiRunMetricsWorkflow):
    """Keeps what its task was given for ``a`` and ``b``, as it was given
    (an OmegaConf node as the plain value it holds), in its cell's dir."""

    @staticmethod
    def task(a=None, b=None):
        from omegaconf import OmegaConf

        def plain(v):
            return OmegaConf.to_container(v) if OmegaConf.is_config(v) else v

        Path("given.pkl").write_bytes(pickle.dumps((plain(a), plain(b))))
        return dict(v=0.0)


def _given(working_dir: Path) -> list:
    """What each cell's task was given, ``(a, b)``, in job order."""
    cells = sorted(working_dir.glob("*/given.pkl"), key=lambda p: int(p.parent.name))
    return [pickle.loads(p.read_bytes()) for p in cells]


# --- '???' anywhere in a value ---------------------------------------------------

_LEAVES = st.one_of(
    st.integers(-3, 3), st.sampled_from(["a", "??", "????", "x y"]), st.none()
)


@st.composite
def _holding_the_marker(draw) -> object:
    """A value holding the string '???' at a drawn depth (0: the value is
    it) inside lists and dicts, beside other values."""
    node: object = "???"
    for kind in draw(st.lists(st.sampled_from(["list", "dict"]), max_size=3)):
        others = draw(st.lists(_LEAVES, max_size=2))
        if kind == "list":
            at = draw(st.integers(0, len(others)))
            node = [*others[:at], node, *others[at:]]
        else:
            node = {**{f"k{i}": v for i, v in enumerate(others)}, "m": node}
    return node


@_SHARED_TMP
@given(value=_holding_the_marker(), swept=st.booleans(), dry_run=st.booleans())
@example(value=["<s>", "???"], swept=True, dry_run=True)
@example(value={"pad": "???"}, swept=True, dry_run=False)
@example(value=["<s>", "???"], swept=False, dry_run=False)
@example(value="???", swept=False, dry_run=True)
def test_the_missing_marker_anywhere_in_a_value_is_refused_before_launch(
    tmp_path, value, swept, dry_run
):
    """Wherever the string '???' stands in a value, swept or fixed, however
    deep in a list or a dict, run() and its dry run refuse it with a
    ValueError naming the keyword, and write nothing: OmegaConf reads it as
    a missing value wherever a config holds it, so no cell can take it.

    Regression: unreleased (invariant audit, V5): only a swept '???' at the
    top of an element was refused. One in a swept list or dict, or in a
    `hydra_list`, passed the dry run and failed every cell in the launch
    with OmegaConf's MissingMandatoryValue (``Missing value at index 1``,
    naming neither the keyword nor the value); a fixed '???' failed every
    cell too."""
    wd = _fresh(tmp_path) / "s"
    if swept:
        given_a = multirun([value, "other"])
    elif isinstance(value, str):
        given_a = value
    else:
        given_a = hydra_list([value])
    with pytest.raises(ValueError, match=r"^`a` (sweeps|is given) the string '\?\?\?'"):
        _Kept().run(a=given_a, b=multirun([0, 1]), working_dir=str(wd), dry_run=dry_run)
    assert not wd.exists()


def test_a_question_mark_string_that_is_no_missing_marker_runs(tmp_path):
    """Only the string '???' as a value is OmegaConf's marker: '??', '????'
    and a dict key '???' reach the task as written, swept or fixed."""
    wd = _fresh(tmp_path)
    swept = [["??", "????"], {"???": 1}]
    _Kept().run(a=multirun(swept), b=hydra_list(["????"]), working_dir=str(wd))
    assert _given(wd) == [(swept[0], ["????"]), (swept[1], ["????"])]


# --- an OmegaConf DictConfig is written as a ListConfig is ------------------------

_INTERPOLATED = st.dictionaries(
    st.sampled_from(["a", "b", "scale"]),
    st.one_of(
        st.integers(-3, 3),
        st.sampled_from(["x", "${scale}", "${b}", "${nope}", "pre${a}"]),
    ),
    min_size=1,
    max_size=3,
)


@given(value=_INTERPOLATED)
@example(value={"a": "${scale}"})
@example(value={"a": "${b}", "b": 1})
def test_a_dict_config_is_written_as_the_dict_it_holds(value):
    """An OmegaConf DictConfig is written into its override as the dict it
    holds as written, as a ListConfig is as its list: each interpolation
    left for its job to resolve, against the job's config, as a plain
    dict's is.

    Regression: unreleased (invariant audit, V8): a DictConfig was iterated
    in the driver, which resolved it against itself, so one naming a key of
    the task's config failed run() with OmegaConf's InterpolationKeyError,
    and one naming a sibling was written resolved."""
    from mushin.workflows import _to_override_element

    assert _to_override_element(OmegaConf.create(value)) == _to_override_element(value)
    assert _to_override_element(
        OmegaConf.create([value, "${scale}"])
    ) == _to_override_element([value, "${scale}"])


def test_a_swept_dict_config_reaches_its_job_resolved_there(tmp_path):
    """A swept DictConfig reaches its task resolved against the job's
    config, as the same dict does."""
    wd = _fresh(tmp_path)
    nodes = [OmegaConf.create({"x": "${b}"}), OmegaConf.create({"x": 2})]
    _Kept().run(a=multirun(nodes), b=5, working_dir=str(wd))
    assert _given(wd) == [({"x": 5}, 5), ({"x": 2}, 5)]


# --- a NumPy or torch scalar, fixed ------------------------------------------------


def _scalars() -> list:
    import torch  # a core dependency: imported, never skipped

    return [
        np.int64(3),
        np.int8(-2),
        np.float32(0.5),
        np.bool_(True),
        np.array(7),
        torch.tensor(3),
        torch.tensor(0.25),
        torch.tensor(False),
    ]


@pytest.mark.parametrize("scalar", _scalars(), ids=repr)
def test_a_fixed_array_scalar_reaches_the_task_as_a_swept_one_does(tmp_path, scalar):
    """A NumPy or torch 0-d scalar given as a fixed value reaches the task
    as the Python scalar it holds, as the same value in a sweep does.

    Regression: unreleased (invariant audit, V9): run()'s type check took
    the value as given, so a fixed ``np.int64(3)``, ``np.float32``,
    ``np.bool_`` or 0-d tensor was refused with a TypeError, while a sweep
    of it ran (``np.float64`` passed, as it subclasses ``float``)."""
    expected = scalar.item()
    fixed, swept = _fresh(tmp_path), _fresh(tmp_path)
    _Kept().run(a=scalar, b=multirun([0, 1]), working_dir=str(fixed))
    _Kept().run(a=multirun([scalar]), b=multirun([0, 1]), working_dir=str(swept))
    for wd in (fixed, swept):
        received = [a for a, _ in _given(wd)]
        assert received == [expected, expected]
        assert {type(a) for a in received} == {type(expected)}


# --- a dict key's text -------------------------------------------------------------


def test_a_dict_keys_text_does_not_depend_on_an_equal_key_written_before():
    """A dict key is written as its own text, whatever equal key run()
    wrote before in the process: ``0.0`` as ``0.0`` and ``-0.0`` as
    ``-0.0``, in either order.

    Regression: unreleased (invariant audit, V7): the text was cached by the
    key, and ``0.0 == -0.0``, so whichever the process wrote first gave the
    other its text (``{0.0: 'a'}`` reached the task as ``{-0.0: 'a'}``)."""
    from mushin.workflows import _dict_key_written, _to_override_element

    for key in (-0.0, 0.0, -0.0, 0.0):
        assert _dict_key_written(key) == (None, repr(key))
        assert _to_override_element({key: "a"}) == f"{{{key!r}:'a'}}"


# --- a string the sweep's YAML files would not give back --------------------------

# Strings around what OmegaConf's YAML writer and reader may disagree on: a
# line break YAML 1.1 knows (U+0085, U+2028), text shaped like a float its
# reader takes and its writer does not quote, and text either quotes.
_YAML_TEXT = st.sampled_from(
    ["a\x85b", "a b", "\u2028x", "a\nb", "1.0_e5", "2.5_e3", "1._e5", "1e5", ".inf"]
    + ["x", "10"]
)


@_SHARED_TMP
@given(
    swept=st.lists(_YAML_TEXT, min_size=2, max_size=2, unique=True),
    fixed=_YAML_TEXT,
)
@example(swept=["a\x85b", "a b"], fixed="x")
@example(swept=["1.0_e5", "b"], fixed="2.5_e3")
@example(swept=["x", "y"], fixed="a\x85b")
def test_each_string_reaches_the_dataset_and_a_reload_as_written_or_is_refused(
    tmp_path, swept, fixed
):
    """A swept or fixed string either reaches the task, the run's dataset, a
    reload's dataset and a reload's configs as written, or run() refuses it
    before launch, writing nothing: where the installed OmegaConf writes it
    into the sweep's YAML files as text it reads back as another string.

    Regression: unreleased (invariant audit, H1): OmegaConf 2.3 writes
    U+0085 as a line break, read back as a space, so a sweep of
    ``["a\\x85b", "a b"]`` ran two cells and its dataset, built from
    multirun.yaml, held one, ``'a b'``. Regression: unreleased (H2):
    ``'1.0_e5'`` and ``'2.5_e3'``, which OmegaConf writes unquoted and its
    reader takes for floats, reached the task as strings and a reload's
    configs as 100000.0 and 2500.0."""
    wd = _fresh(tmp_path) / "s"
    workflow = _Kept()
    try:
        workflow.run(a=multirun(swept), b=fixed, working_dir=str(wd))
    except ValueError as error:
        assert "reads back as" in str(error)
        assert not wd.exists()
        return
    assert _given(wd) == [(a, fixed) for a in swept]
    assert list(workflow.to_xarray()["a"].values) == swept
    reload = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert list(reload.to_xarray()["a"].values) == swept
    assert sorted((c.a, c.b) for c in reload.cfgs) == sorted((a, fixed) for a in swept)


def test_a_raw_override_the_yaml_round_trip_changes_is_refused(tmp_path):
    """A raw override holding text the sweep's multirun.yaml would not give
    back is refused before launch, as a keyword's value is, on an OmegaConf
    that loses it; where it keeps it, the run's dataset holds the value.

    A comma sweep, which keeps each element's quotes in its job's override:
    ``choice()`` hands its job the element's bare text, which Hydra 1.4
    does not parse back when it holds U+0085 (as plain Hydra does not)."""
    wd = _fresh(tmp_path) / "s"
    workflow = _Kept()
    try:
        workflow.run(overrides=["+a='a\x85b','c'"], working_dir=str(wd))
    except ValueError as error:
        assert "The override \"+a='a\\x85b','c'\" holds text" in str(error)
        assert not wd.exists()
        return
    assert list(workflow.to_xarray()["a"].values) == ["a\x85b", "c"]


# --- a value that resolves to '???' ------------------------------------------------


def test_a_value_resolving_to_the_missing_marker_reaches_the_task_as_hydra_reads_it(
    tmp_path, monkeypatch
):
    """A value that interpolates to the text '???' (an environment variable
    holding it) reaches the task as a plain Hydra task's lazy read gives it:
    the string, on OmegaConf 2.3; on 2.4.1, which reads any value that
    resolves to '???' as missing, every cell fails as such a read does.

    Regression: unreleased (invariant audit, H4): run()'s default task
    wrapper resolves the config in place first, and wrote the resolved
    '???' back as OmegaConf's marker of a missing value, so on OmegaConf
    2.3 every cell failed with MissingMandatoryValue where a plain Hydra
    task got the string."""
    monkeypatch.setenv("MUSHIN_TEST_NOTE", "???")
    note = "${oc.env:MUSHIN_TEST_NOTE}"
    try:
        lazy = OmegaConf.create({"b": note}).b
    except Exception as error:  # noqa: BLE001 - the error is the outcome
        lazy = type(error)
    wd = _fresh(tmp_path)
    workflow = _Kept()

    def run():
        workflow.run(a=multirun([1, 2]), b=note, working_dir=str(wd), on_error="nan")

    if isinstance(lazy, type):
        with pytest.warns(UserWarning, match=r"2 run\(s\) failed"):
            run()
        assert len(workflow.failures) == 2
        assert all(lazy.__name__ in f["exception"] for f in workflow.failures)
    else:
        run()
        assert not workflow.failures
        assert _given(wd) == [(1, lazy), (2, lazy)]
