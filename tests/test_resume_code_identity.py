# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What a resume's code fingerprint covers, and what it says it cannot.

The task's fingerprint (`code_fingerprint`) and Study's methods fingerprint
share one implementation (`code_identity`): through decorators and
``functools.partial`` in any order, a partial's bound arguments included, so
a resume after changing them re-runs, and a value it cannot represent is
warned about instead of being left out in silence. The same holds for the
other parts of the project-code record that can fail: a project module, a
config's ``_target_`` and the driver's script entries each warn, through
`warn_best_effort`, when they cannot be recorded."""

from __future__ import annotations

import enum
import functools
import importlib
import inspect
import linecache
import logging
import sys
import tempfile
import textwrap
import uuid
import warnings
from pathlib import Path, PurePosixPath

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import _resume, multirun
from mushin._resume import code_fingerprint, code_identity
from mushin.workflows import MultiRunMetricsWorkflow

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _workflow(task) -> MultiRunMetricsWorkflow:
    """A workflow running ``task`` (any callable), as a static method."""
    return type("W", (MultiRunMetricsWorkflow,), {"task": staticmethod(task)})()


def _caught(fn, *args, **kwargs):
    """``fn(*args, **kwargs)`` and the texts of the warnings it gave."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught]


def _f(x, a=None, b=None):
    return x


def _g(x, a=None, b=None):
    return -x


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


# --------------------------------------------------------------------------
# A partial's bound arguments, through any wrapping.

_scalars = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-5, 5),
    st.floats(allow_nan=False, width=32),
    st.text(max_size=3),
    st.binary(max_size=3),
    st.sampled_from(list(_Color)),
    st.text(max_size=3).map(lambda t: PurePosixPath("runs", t or "a")),
)
# Arrays up to past numpy's repr threshold (1000 items), where two arrays
# that differ in the middle print alike.
_arrays = st.one_of(
    st.integers(0, 3).map(lambda n: np.arange(n, dtype=np.int64)),
    st.integers(0, 1500).map(
        lambda i: np.where(np.arange(1500) == i, 1.0, 0.0).astype(np.float64)
    ),
    st.integers(0, 3).map(lambda n: np.zeros(n, dtype=np.float32)),
)
_values = st.recursive(
    _scalars | _arrays,
    lambda c: (
        st.lists(c, max_size=3)
        | st.lists(c, max_size=3).map(tuple)
        | st.dictionaries(st.text(max_size=2), c, max_size=3)
        | st.frozensets(st.integers(-3, 3), max_size=3)
    ),
    max_leaves=6,
)


def _same(a, b) -> bool:
    """Whether two bound values are the same value of the same types, at
    every depth: what a faithful fingerprint tells apart (1, 1.0 and True
    differ; a dict's order does not)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, float) and a == 0.0 == b:
        return str(a) == str(b)  # 0.0 and -0.0 are other floats
    return a == b


def _wrapped(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        return fn(*args, **kwargs)

    return wrapper


_wrappings = st.sampled_from(
    [
        lambda p: p,
        _wrapped,  # a decorator around the partial (#S05)
        lambda p: _wrapped(_wrapped(p)),
        lambda p: functools.partial(_wrapped(p), 1),  # a partial of the wrapper
    ]
)


@_SETTINGS
@given(one=_values, other=_values, wrap=_wrappings, keyword=st.booleans())
@example(  # repr prints both as array([0., 0., ..., 0.])
    one=np.where(np.arange(1500) == 3, 1.0, 0.0),
    other=np.zeros(1500),
    wrap=lambda p: p,
    keyword=True,
)
@example(one=1, other=True, wrap=_wrapped, keyword=False)
def test_a_partials_fingerprint_tells_its_bound_arguments_apart(
    one, other, wrap, keyword
):
    """Two partials of one function, wrapped alike (a decorator around the
    partial, a partial of a decorated partial), have one fingerprint exactly
    when their bound values are the same, and none of them warns: every
    value here has a faithful text.

    Regression: unreleased (S05): a task's partial was fingerprinted by its
    function alone, so a resume after changing a bound argument reused the
    old cells; and a decorator around a partial unwrapped to the partial,
    which has no source, so Study gave every such method one identity."""

    def bind(value):
        return wrap(
            functools.partial(_f, a=value) if keyword else functools.partial(_f, value)
        )

    (first, said), (second, said_too) = (
        _caught(code_fingerprint, bind(one)),
        _caught(code_fingerprint, bind(other)),
    )
    assert said == said_too == []
    assert first is not None and second is not None
    assert (first == second) == _same(one, other)
    assert first == code_fingerprint(bind(one))  # the same in every call


@_SETTINGS
@given(value=_values, wrap=_wrappings)
def test_a_partial_of_other_code_has_another_fingerprint(value, wrap):
    """Whatever it binds, a partial's fingerprint follows its function."""
    one = code_fingerprint(wrap(functools.partial(_f, a=value)))
    other = code_fingerprint(wrap(functools.partial(_g, a=value)))
    assert one != other


def test_a_plain_functions_fingerprint_is_its_sources_hash():
    """The fingerprint every sweep recorded before partials were covered."""
    import hashlib

    want = hashlib.sha256(inspect.getsource(_f).encode()).hexdigest()[:16]
    assert code_fingerprint(_f) == want
    assert code_fingerprint(_wrapped(_f)) == want


@pytest.mark.parametrize(
    "value",
    [object(), np.array([object()], dtype=object), [1, {"k": object()}]],
    ids=["object", "object-array", "nested"],
)
def test_a_bound_value_with_no_faithful_text_is_warned_about(value):
    """A bound value the fingerprint cannot represent is named in a warning,
    and the fingerprint still covers the function: an edit to its body
    still re-runs."""
    fp, said = _caught(code_fingerprint, functools.partial(_f, a=value))
    assert fp is not None
    assert fp != _caught(code_fingerprint, functools.partial(_g, a=value))[0]
    assert len(said) == 1 and "functools.partial binds" in said[0], said


def test_the_warning_is_logged_under_an_error_filter(caplog):
    """`-W error` must not fail the run over its own notice: it is logged."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level(logging.WARNING, logger="mushin"):
            assert code_fingerprint(functools.partial(_f, a=object())) is not None
    assert "functools.partial binds" in caplog.text


# --------------------------------------------------------------------------
# A resume over a partial task.

_CALLS: list = []


def _scaled(x, scale):
    _CALLS.append(x)
    return dict(v=float(x) * scale)


@_SETTINGS
@given(first=st.integers(1, 3), second=st.integers(1, 3))
def test_a_resume_reruns_a_partial_task_whose_bound_arguments_changed(
    tmp_path, first, second
):
    """A resume of a sweep whose task is a partial reuses its cells exactly
    when the partial binds the same arguments, and its dataset is always
    what the bound arguments give.

    Regression: unreleased (S05): the bound arguments were not compared, so
    a resume after changing them returned the old results."""
    wd = str(_fresh(tmp_path))

    def run(scale, **kwargs):
        wf = _workflow(functools.partial(_scaled, scale=scale))
        _CALLS.clear()
        _caught(wf.run, x=multirun([1, 2]), working_dir=wd, **kwargs)
        return wf

    run(first)
    wf = run(second, resume=True)
    assert _CALLS == ([] if first == second else [1, 2])
    assert wf.to_xarray()["v"].values.tolist() == [1.0 * second, 2.0 * second]


# --------------------------------------------------------------------------
# A source file changed after import (S01).


def _module_then_edited(where: Path, edited: str):
    """A module defining `task`, imported, then its file rewritten so that
    the lines Python finds for `task` no longer tokenize."""
    name = f"_identity_task_{uuid.uuid4().hex}"
    path = where / f"{name}.py"
    path.write_text(
        textwrap.dedent("""
            def task(x):
                return dict(v=float(x))
            """)
    )
    sys.path.insert(0, str(where))
    try:
        module = importlib.import_module(name)
    finally:
        sys.path.remove(str(where))
    path.write_text(edited)
    linecache.checkcache(str(path))
    return module


_BROKEN = [
    '\ndef task(x):\n    return """dict(v=x\n',  # EOF in a multi-line string
    "\ndef task(x):\n    return (dict(v=x\n",  # EOF in a statement
]


@pytest.mark.parametrize("edited", _BROKEN, ids=["string", "statement"])
def test_a_task_whose_file_changed_since_import_runs_and_says_so(tmp_path, edited):
    """A task whose file was rewritten after it was imported, so that its
    lines no longer tokenize, has no fingerprint, with a warning naming the
    cause; its sweep runs.

    Regression: unreleased (S01): inspect.getsource raised
    tokenize.TokenError, which nothing caught, and run() raised before
    launching."""
    module = _module_then_edited(tmp_path, edited)
    fp, said = _caught(code_fingerprint, module.task)
    assert fp is None
    assert len(said) == 1 and "TokenError" in said[0] and "changed" in said[0]
    identity, uncovered = code_identity(module.task)
    assert identity is None and len(uncovered) == 1

    wf = _workflow(module.task)
    _, said = _caught(wf.run, x=multirun([1, 2]), working_dir=str(tmp_path / "s"))
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]
    assert any("TokenError" in s for s in said), said


# --------------------------------------------------------------------------
# Study's methods fingerprint: the same identity.


def test_studys_identity_of_a_plain_partial_is_the_one_it_always_recorded():
    """A Study sweep recorded before the shared implementation resumes
    without re-training: a partial over plain values, and a callable object
    with plain state, keep the identity Study wrote for them."""
    fp = code_fingerprint(_f)
    p = functools.partial(_f, 1, b="x")
    kw = sorted(p.keywords.items())
    assert code_identity(p) == (f"partial:{fp}:{p.args!r}:{kw!r}", [])

    class Trainer:
        def __init__(self):
            self.tag = "a"

        def __call__(self, seed):
            return seed

    obj = Trainer()
    cls_fp = code_fingerprint(Trainer)
    state = repr(sorted(vars(obj).items()))
    assert code_identity(obj) == (f"obj:{cls_fp}:{state}", [])


def test_study_tells_decorated_partials_apart(tmp_path):
    """Two methods that are decorators around partials of one function over
    other arguments get other identities, and Study warns of none."""
    from mushin.study._sweep import run_training_sweep

    ckpts = tmp_path / "src"
    ckpts.mkdir()

    def train(seed, tag):
        path = ckpts / f"{tag}-{seed}.ckpt"
        path.write_text(tag)
        return str(path)

    one = _wrapped(functools.partial(train, tag="a"))
    other = _wrapped(functools.partial(train, tag="b"))
    assert code_identity(one)[0] != code_identity(other)[0]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_training_sweep(
            {"m": one},
            seeds=[0],
            ckpt_dir=tmp_path / "ck",
            working_dir=str(tmp_path / "wd"),
        )
    assert not [w for w in caught if "cannot detect" in str(w.message)]


# --------------------------------------------------------------------------
# The parts of the project-code record that can fail (E-core-05, 06, 11).


def _boom(*args, **kwargs):
    raise RuntimeError("a bug in the record")


def test_a_project_module_that_cannot_be_recorded_is_warned_about_once(
    monkeypatch, caplog
):
    """A project module whose entry raises past the expected errors costs
    its own entry, with a warning naming it, once per name.

    Regression: unreleased (E-core-11): it dropped out of the record in
    silence, and an edit to it stopped invalidating a resume."""
    monkeypatch.setattr(_resume, "_MODULES_UNRECORDED_WARNED", [])
    monkeypatch.setattr(_resume, "_file_entry", _boom)
    (out, cut), said = _caught(_resume._file_entries, ["pkg_a.mod", "pkg_b"])
    assert out == {} and not cut
    assert len(said) == 1, said
    assert "pkg_a.mod" in said[0] and "pkg_b" in said[0] and "RuntimeError" in said[0]
    _, said = _caught(_resume._file_entries, ["pkg_b"])
    assert said == []  # once per name
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level(logging.WARNING, logger="mushin"):
            _resume._file_entries(["pkg_c"])
    assert "pkg_c" in caplog.text


def test_a_target_that_cannot_be_recorded_is_warned_about_once(monkeypatch):
    """A config `_target_` whose record raises keeps the roots' entries, and
    is named in a warning once per target.

    Regression: unreleased (E-core-06): its entries were empty, cached for
    every cell, and nothing said so."""
    monkeypatch.setattr(_resume, "_TARGET_UNRECORDED_WARNED", [])
    real = _resume._record

    def record(roots, targets=(), scripts_given=None):
        if targets:
            raise RuntimeError("a bug in the record")
        return real(roots, targets, scripts_given)

    monkeypatch.setattr(_resume, "_record", record)
    token = uuid.uuid4().hex
    cfg = {"model": {"_target_": "some_project.models.Net"}}
    base, said = _caught(_resume.cell_project_record, token, (_f,), (), cfg)
    assert base is not None
    assert len(said) == 1, said
    assert "some_project.models.Net" in said[0] and "RuntimeError" in said[0]
    _, said = _caught(_resume.cell_project_record, uuid.uuid4().hex, (_f,), (), cfg)
    assert said == []  # once per target in a process


def test_the_drivers_script_record_that_cannot_be_taken_is_warned_about(
    monkeypatch,
):
    """The driver's script entries, which every cell records as the code it
    ran, that cannot be taken are warned about.

    Regression: unreleased (E-core-05): the driver returned no entries in
    silence, and each worker then recorded the script as it was on disk when
    it started."""
    monkeypatch.setattr(_resume, "_root_entries", _boom)
    entries, said = _caught(_resume.driver_script_entries, (_f,))
    assert entries == {}
    assert len(said) == 1 and "RuntimeError" in said[0], said


# Study decides which methods it cannot fingerprint from what the shared
# implementation reports, never from the text of an identity: a bound
# string may hold any character, '?' included.
_texts_with_marks = st.text(max_size=6).map(lambda t: f"http://x/?q={t}?")


@_SETTINGS
@given(value=_values | _texts_with_marks, wrap=_wrappings)
@example(value="http://x/?q=1", wrap=lambda p: p)
@example(value=["?", {"?": "?"}], wrap=_wrapped)
def test_study_calls_no_method_with_faithful_bound_arguments_blind(value, wrap):
    """A Study method that is a partial (through any wrapping) over values
    the fingerprint represents faithfully, strings holding '?' included, is
    fingerprinted, by the identity the task's guard takes, and is not
    called blind or partly covered.

    Regression: unreleased (S05 review): Study took any identity holding a
    '?' for an unreadable one, so `partial(train, url="http://x/?q=1")`
    was warned about as a method whose changes a resume cannot detect."""
    from mushin.study._sweep import _method_identities

    method = wrap(functools.partial(_f, a=value))
    identities, blind, uncovered = _method_identities({"m": method})
    assert blind == [] and uncovered == {}
    assert identities == {"m": code_identity(method)[0]}


def test_study_names_what_it_cannot_fingerprint():
    """A method with no source, and one binding a value with no faithful
    text, are reported as such: the first blind, the second partly
    covered."""
    from mushin.study._sweep import _method_identities

    methods = {"builtin": len, "object": functools.partial(_f, a=object())}
    identities, blind, uncovered = _method_identities(methods)
    assert blind == ["builtin"] and identities["builtin"] == "?"
    assert list(uncovered) == ["object"]
    assert "functools.partial binds" in uncovered["object"][0]
