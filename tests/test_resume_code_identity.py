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
    """A bound value the fingerprint cannot represent is named in a warning
    on a resume, and the fingerprint still covers the function: an edit to
    its body still re-runs."""
    fp, said = _caught(code_fingerprint, functools.partial(_f, a=value), resume=True)
    assert fp is not None
    assert fp != code_fingerprint(functools.partial(_g, a=value))
    assert len(said) == 1 and "functools.partial binds" in said[0], said


def test_the_warning_is_logged_under_an_error_filter(caplog):
    """`-W error` must not fail the run over its own notice: it is logged."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level(logging.WARNING, logger="mushin"):
            task = functools.partial(_f, a=object())
            assert code_fingerprint(task, resume=True) is not None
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
    fp, said = _caught(code_fingerprint, module.task, resume=True)
    assert fp is None
    assert len(said) == 1 and "TokenError" in said[0] and "changed" in said[0]
    identity, uncovered = code_identity(module.task)
    assert identity is None and len(uncovered) == 1

    # Said on a resume, where it matters; a plain run says nothing.
    wf = _workflow(module.task)
    wd = str(tmp_path / "s")
    _, said = _caught(wf.run, x=multirun([1, 2]), working_dir=wd)
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]
    assert not any("TokenError" in s for s in said), said
    _, said = _caught(wf.run, x=multirun([1, 2]), working_dir=wd, resume=True)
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


# --------------------------------------------------------------------------
# The values a task closes over: a task a factory makes.

_RAN: list = []


def _make_task(scale):
    def task(x):
        _RAN.append(x)
        return dict(v=float(x) * scale)

    return task


def _make_nested(scale):
    """A task closing over a helper that closes over ``scale``."""

    def helper(x):
        return float(x) * scale

    def task(x):
        _RAN.append(x)
        return dict(v=helper(x))

    return task


_hashable = st.recursive(
    _scalars,
    lambda c: st.lists(c, max_size=3).map(tuple) | st.frozensets(st.integers(-3, 3)),
    max_leaves=4,
)


@_SETTINGS
@given(one=_hashable, other=_hashable, nested=st.booleans())
@example(one=1, other=1000, nested=False)  # the reported case
@example(one=1, other=True, nested=True)
def test_a_closures_fingerprint_tells_its_values_apart(one, other, nested):
    """Two tasks a factory makes have one fingerprint exactly when the
    values they close over (directly, or through a function they close
    over) are the same, and none of them warns: each such value has a
    faithful text.

    Regression: a task's fingerprint was its source's alone, the same for
    every value a factory closed it over, so `make_task(1000)` was taken for
    `make_task(1)`, by a resume and through a shared ``cache_dir``."""
    make = _make_nested if nested else _make_task
    (first, said), (second, said_too) = (
        _caught(code_fingerprint, make(one)),
        _caught(code_fingerprint, make(other)),
    )
    assert said == said_too == []
    assert first is not None and second is not None
    assert (first == second) == _same(one, other)
    assert first == code_fingerprint(make(one))  # the same in every call
    assert _resume.partial_task_cacheable(make(one))


def test_a_closure_over_a_module_a_class_or_itself_is_covered():
    """A module, a class and a function that calls itself, closed over, are
    covered by name and source, with no warning: the walk ends at the
    function whose closure it is writing."""
    import json as module

    class Model:
        pass

    def outer():
        def fact(n):
            return 1 if n <= 1 else n * fact(n - 1)

        def task(x):
            return dict(v=float(fact(x)), m=module.dumps(Model.__name__))

        return task

    fp, said = _caught(code_fingerprint, outer())
    assert fp is not None and said == []
    assert fp == code_fingerprint(outer())
    assert _resume.partial_task_cacheable(outer())

    def through_a_partial(scale):
        # A partial of the function the partial's function closes over.
        again = None

        def task(x):
            return dict(v=float(again(x - 1)["v"] * scale if x else 1))

        again = functools.partial(task)
        return again

    fp, said = _caught(code_fingerprint, through_a_partial(2))
    assert fp is not None and said == []
    assert fp == code_fingerprint(through_a_partial(2))
    assert fp != code_fingerprint(through_a_partial(3))


@pytest.mark.parametrize(
    "one, other",
    [([64, 128], [64, 256]), ({"lr": 0.1}, {"lr": 0.2}), ({1, 2}, {1, 3})],
    ids=["list", "dict", "set"],
)
def test_a_closure_over_a_container_is_told_apart_by_its_items(one, other):
    """A list, dict or set a task closes over is compared by its items, as
    a partial's bound one is, as they are when the run starts."""
    first, said = _caught(code_fingerprint, _make_task(one))
    assert said == [] and first == code_fingerprint(_make_task(type(one)(one)))
    assert first != code_fingerprint(_make_task(other))


def test_a_closure_over_a_value_it_cannot_compare_is_warned_about():
    """A value a task closes over that has no faithful text (an object of a
    class of yours) keeps the task out of ``cache_dir``, as a partial over
    one is: another task closing over other such data would share its
    entries. A run that resumes or uses ``cache_dir`` names it, saying what
    each does about it; a plain run records the fingerprint in silence."""
    task = _make_task(object())
    fp, said = _caught(code_fingerprint, task)
    assert fp is not None and said == []
    assert not _resume.partial_task_cacheable(task)
    _, said = _caught(code_fingerprint, task, resume=True)
    assert len(said) == 1 and "'scale'" in said[0], said
    assert "A resume does not compare it: it reuses each cell" in said[0]
    assert "kept out of cache_dir" not in said[0]
    _, said = _caught(code_fingerprint, task, caching=True)
    assert len(said) == 1 and "'scale'" in said[0], said
    assert "kept out of cache_dir" in said[0] and "A resume" not in said[0]


def _step(scale):
    def step(x):
        return float(x) * scale

    return step


def _pipeline(steps):
    """A task closing over a list of functions a factory made."""

    def task(x):
        _RAN.append(x)
        for step in steps:
            x = step(x)
        return dict(v=float(x))

    return task


def _apply(x, steps):
    _RAN.append(x)
    for step in steps.values() if isinstance(steps, dict) else steps:
        x = step(x)
    return dict(v=float(x))


_HOLDERS = {
    "closure over a list": lambda scale: _pipeline([_step(scale)]),
    "partial over a list": lambda scale: functools.partial(
        _apply, steps=[_step(scale)]
    ),
    "partial over a dict": lambda scale: functools.partial(
        _apply, steps={"s": _step(scale)}
    ),
}


@pytest.mark.parametrize("holder", list(_HOLDERS))
def test_a_function_found_in_a_value_is_known_by_its_closure_too(holder):
    """A function held in a list a task closes over, or bound by a partial,
    is written by its full identity, the values it closes over included, as
    one closed over directly is: two such tasks over functions a factory
    made over other values differ, with no warning.

    Regression: such a function was written by its name and source alone,
    so `_pipeline([_step(1)])` and `_pipeline([_step(1000)])` were one
    task to a resume and to ``cache_dir``."""
    make = _HOLDERS[holder]
    one = code_fingerprint(make(1))
    assert one is not None and one == code_fingerprint(make(1))
    assert one != code_fingerprint(make(1000))
    _, said = _caught(code_fingerprint, make(1), resume=True, caching=True)
    assert said == []


def test_a_value_that_refers_back_to_the_task_ends_the_walk():
    """A list closed over that holds the task itself, and a partial bound
    to a list holding it, are written with each reference back cut: a
    fingerprint, no warning, and still one per value around the loop."""

    def registry(scale):
        tasks = []

        def task(x):
            return dict(v=float(x) * scale if x else tasks[0](1)["v"])

        tasks.append(task)
        return task

    def looped(scale):
        held: list = []
        partial = functools.partial(_apply, steps=held)
        held.extend([_step(scale), partial])
        return partial

    for make in (registry, looped):
        one = code_fingerprint(make(1))
        assert one is not None and one == code_fingerprint(make(1))
        assert one != code_fingerprint(make(2))
    for make in (registry, looped):
        _, said = _caught(code_fingerprint, make(1), resume=True)
        assert said == [], said


class _Small(MultiRunMetricsWorkflow):
    task = staticmethod(_make_task(1))


class _Big(MultiRunMetricsWorkflow):
    task = staticmethod(_make_task(1000))


def test_a_task_a_factory_makes_is_not_taken_for_another(tmp_path):
    """Two workflows whose tasks one factory made over other values share
    no ``cache_dir`` entry, and a resume of one's sweep under the other runs
    its cells, with a warning; under the same one it reuses them."""
    cache = str(tmp_path / "cache")
    _RAN.clear()
    _caught(_Small().run, x=multirun([1, 2]), working_dir=str(tmp_path / "s"))
    _caught(
        _Small().run,
        x=multirun([1, 2]),
        working_dir=str(tmp_path / "c"),
        cache_dir=cache,
    )
    big = _Big()
    _caught(
        big.run, x=multirun([1, 2]), working_dir=str(tmp_path / "b"), cache_dir=cache
    )
    assert _RAN == [1, 2, 1, 2, 1, 2]
    assert big.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]

    _RAN.clear()
    resumed = _Big()
    _, said = _caught(
        resumed.run,
        x=multirun([1, 2]),
        working_dir=str(tmp_path / "s"),
        resume=True,
    )
    assert _RAN == [1, 2]
    assert any("different task code" in m for m in said), said
    assert resumed.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
    _RAN.clear()
    _, said = _caught(
        _Big().run,
        x=multirun([1, 2]),
        working_dir=str(tmp_path / "s"),
        resume=True,
    )
    assert _RAN == [] and said == []


@pytest.mark.parametrize("holder", ["closure over a list", "partial over a list"])
def test_a_task_over_a_list_of_other_functions_is_not_reused_or_cached(
    tmp_path, holder
):
    """A task closing over (or a partial binding) a list that holds a
    function a factory made: when that function's own value changes
    between two runs, a resume runs the cells again and ``cache_dir`` does
    not hand back the other's results.

    Regression: the function in the list was known by its source alone, so
    the second run took the first one's results."""
    make = _HOLDERS[holder]
    cache = str(tmp_path / "cache")
    wd = str(tmp_path / "s")
    _RAN.clear()
    _caught(_workflow(make(1)).run, x=multirun([1, 2]), working_dir=wd, cache_dir=cache)
    assert _RAN == [1, 2]

    _RAN.clear()
    wf = _workflow(make(1000))
    _, said = _caught(
        wf.run, x=multirun([1, 2]), working_dir=wd, resume=True, cache_dir=cache
    )
    assert _RAN == [1, 2]
    assert wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
    assert any("different task code" in m for m in said), said

    _RAN.clear()
    wf = _workflow(make(1000))
    _caught(
        wf.run, x=multirun([1, 2]), working_dir=str(tmp_path / "t"), cache_dir=cache
    )
    assert wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
    # A closure task's cells come back from the cache under their own task;
    # a partial never uses it.
    assert _RAN == ([] if holder.startswith("closure") else [1, 2])


# --------------------------------------------------------------------------
# The defaults of a function's parameters: in its identity where its source
# does not fix them.


def _make_defaulted(scale):
    """A task a factory makes whose scale is a parameter's default: one
    source for every scale, and no closure."""

    def task(x, factor=scale):
        _RAN.append(x)
        return dict(v=float(x) * factor)

    return task


def _literal_defaults(x, lr=0.1, name="x", shape=(1, 2), sign=-1, none=None, *, k=1):
    return x


#: Lambdas a comprehension makes: one source, each with its own default.
_SCALERS = [lambda x, s=s: x * s for s in range(3)]

#: Two lambdas on one line, which their defaults alone tell apart.
_ONE, _OTHER = (lambda x, k=1: x * k), (lambda x, k=2: x * k)


def test_a_default_a_factory_gives_is_part_of_a_tasks_fingerprint(tmp_path):
    """Two tasks a factory makes with other defaults have other
    fingerprints: a resume of one's sweep under the other runs its cells,
    and ``cache_dir`` hands neither's results to the other; the same task
    is reused and found there.

    Regression: a function's defaults were not part of its identity, and
    ``def task(x, factor=scale)`` has one source and no closure, so a
    resume under ``factor=1000`` returned ``factor=1``'s results."""
    one, other = _make_defaulted(1), _make_defaulted(1000)
    assert code_fingerprint(one) != code_fingerprint(other)
    assert code_fingerprint(one) == code_fingerprint(_make_defaulted(1))
    assert code_identity(one) == (
        f"{_resume._short_hash(inspect.getsource(one).encode())}:defaults[factor=1]",
        [],
    )
    cache, wd = str(tmp_path / "cache"), str(tmp_path / "s")
    _RAN.clear()
    _caught(_workflow(one).run, x=multirun([1, 2]), working_dir=wd, cache_dir=cache)
    assert _RAN == [1, 2]

    _RAN.clear()
    wf = _workflow(other)
    _, said = _caught(
        wf.run, x=multirun([1, 2]), working_dir=wd, resume=True, cache_dir=cache
    )
    assert _RAN == [1, 2]
    assert wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
    assert any("different task code" in m for m in said), said

    _RAN.clear()
    wf = _workflow(_make_defaulted(1000))
    _caught(
        wf.run, x=multirun([1, 2]), working_dir=str(tmp_path / "t"), cache_dir=cache
    )
    assert _RAN == [] and wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]


@pytest.fixture
def transform():
    """``${mushin_test_transform:<scale>}`` resolves to a config holding
    the function `_make_defaulted` makes over that scale (in a config that
    allows objects, as a task's resolution keeps it); cleared after the
    test."""
    from omegaconf import OmegaConf

    def build(scale):
        held = {"fn": _make_defaulted(scale)}
        return OmegaConf.create(held, flags={"allow_objects": True})

    OmegaConf.register_new_resolver("mushin_test_transform", build)
    yield "${mushin_test_transform:%s}"
    OmegaConf.clear_resolver("mushin_test_transform")


def _applies(x, transform):
    return transform["fn"](x)


def test_a_default_is_part_of_a_config_functions_fingerprint(tmp_path, transform):
    """A function a resolver puts in the config counts by its defaults too:
    a resume under the function a factory made over another default runs
    the cells again, its config having another fingerprint.

    Regression: a config's function was written by its name and source
    alone, so the two configs had one fingerprint, and the resume returned
    the results of ``factor=1`` for ``factor=1000``."""
    from mushin._resume import resolved_config_hash

    assert resolved_config_hash({"fn": _make_defaulted(1)}) != resolved_config_hash(
        {"fn": _make_defaulted(1000)}
    )
    wd = str(tmp_path / "s")
    _RAN.clear()
    wf = _workflow(_applies)
    _caught(wf.run, x=multirun([1, 2]), transform=transform % 1, working_dir=wd)
    assert _RAN == [1, 2] and wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]
    _RAN.clear()
    wf = _workflow(_applies)
    _, said = _caught(
        wf.run,
        x=multirun([1, 2]),
        transform=transform % 1000,
        working_dir=wd,
        resume=True,
    )
    assert _RAN == [1, 2], said
    assert wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
    assert any("different config" in m for m in said), said


def test_a_literal_default_is_covered_by_the_source_alone():
    """A default written as a literal (a number, a string, a tuple, a
    negative number, None, keyword-only too) is fixed by the source: the
    function's identity is its source's hash alone, as mushin always took
    it, so the sweeps it recorded resume as before."""
    source = _resume._short_hash(inspect.getsource(_literal_defaults).encode())
    assert code_identity(_literal_defaults) == (source, [])
    assert code_fingerprint(_literal_defaults) == source


def test_a_literal_default_changed_since_counts():
    """A default no longer the literal its source writes (``__defaults__``
    reassigned, a list one the function appended to) is not fixed by the
    source, and counts by its value.

    Regression: defaults were not part of a function's identity."""
    source = _resume._short_hash(inspect.getsource(_literal_defaults).encode())
    defaults = _literal_defaults.__defaults__
    try:
        _literal_defaults.__defaults__ = (0.2, *defaults[1:])
        assert code_identity(_literal_defaults) == (f"{source}:defaults[lr=0.2]", [])
    finally:
        _literal_defaults.__defaults__ = defaults
    assert code_identity(_literal_defaults) == (source, [])


def test_lambdas_a_comprehension_makes_are_told_apart_by_their_defaults():
    """Lambdas a comprehension makes (``lambda x, s=s: ...``) share their
    source, and two on one line can only be told apart by their defaults:
    each counts by its own.

    Regression: each had its source's hash alone, so they had one
    fingerprint."""
    assert len({code_fingerprint(f) for f in _SCALERS}) == len(_SCALERS)
    assert code_fingerprint(_ONE) != code_fingerprint(_OTHER)
    # The same values give the same fingerprint, in any call.
    assert code_fingerprint(_SCALERS[1]) == code_fingerprint(_SCALERS[1])


# Lambdas that share a line and a parameter list (a resolver choosing one,
# say), and so the line's source: each counts by its own text there too.
_plus_one, _plus_thousand = lambda x: x + 1, lambda x: x + 1000
_twice, _twice_too = lambda x: x * 2, lambda x: x * 2
_by_one, _by_two = lambda x, k=1: x * k, lambda x, k=2: x * k
(_outer,) = (lambda x: lambda x: x * 3,)
(_alone,) = (lambda x: x - 1,)


def test_lambdas_on_one_line_are_told_apart():
    """Two lambdas on one line of one parameter list have that line as
    their source alike: each is known by its own text there too, which the
    columns of its code pick out, so a config or a task holding one has
    another fingerprint than one holding the other, and two of one text
    have one.

    Regression (Codex review of #563): both had the line's hash alone, so a
    resume or a shared ``cache_dir`` returned the results of ``x + 1`` for
    ``x + 1000``."""
    from mushin._resume import resolved_config_hash

    one, other = code_identity(_plus_one), code_identity(_plus_thousand)
    assert one[1] == [] and other[1] == []
    assert one[0] != other[0]
    assert code_fingerprint(_plus_one) != code_fingerprint(_plus_thousand)
    assert resolved_config_hash({"fn": _plus_one}) != resolved_config_hash(
        {"fn": _plus_thousand}
    )
    assert code_identity(_twice) == code_identity(_twice_too)
    assert code_identity(_twice)[0] != one[0]
    # Literal defaults of lambdas on one line are told apart the same way,
    # so the source covers them.
    assert code_identity(_by_one)[1] == [] and code_identity(_by_two)[1] == []
    assert code_identity(_by_one)[0] != code_identity(_by_two)[0]
    assert ":defaults[" not in code_identity(_by_one)[0]


def test_a_lambda_is_not_taken_for_the_one_around_it():
    """A lambda inside another on one line, of the same parameter names,
    is known by its own text, and the one around it by its whole text."""
    inner = _outer(1)
    assert _resume._lambda_text(inner) == (True, "lambda x: x * 3")
    assert _resume._lambda_text(_outer) == (True, "lambda x: lambda x: x * 3")
    assert code_identity(inner)[0] != code_identity(_outer)[0]


def test_a_lambda_alone_on_its_line_keeps_its_identity():
    """A lambda alone on its line is told apart by its source alone: its
    identity is that source's hash, as mushin always took it, so the sweeps
    it recorded resume as before."""
    source = _resume._short_hash(inspect.getsource(_alone).encode())
    assert _resume._lambda_text(_alone) == (True, None)
    assert code_identity(_alone) == (source, [])


def test_lambdas_their_code_does_not_tell_apart_are_named(monkeypatch):
    """Without the columns of its code (Python under ``-X
    no_debug_ranges``), a lambda that shares its line is not told from the
    other: it has no identity, and what the fingerprint leaves out names it,
    so a resume runs its cells and ``cache_dir`` is not used."""
    import types

    found, _ = _resume._definitions(_plus_one)
    assert len(found) == 2
    no_columns = types.SimpleNamespace(
        __code__=types.SimpleNamespace(
            co_positions=lambda: iter(
                (line, end, None, None)
                for line, end, _, _ in _plus_one.__code__.co_positions()
            )
        )
    )
    assert _resume._the_definition(no_columns, found) is None
    monkeypatch.setattr(_resume, "_the_definition", lambda fn, found: None)
    identity, uncovered = code_identity(_plus_one)
    assert identity is None
    assert "one of several lambdas on line" in uncovered[0], uncovered


def test_a_default_it_cannot_compare_is_named():
    """A default with no faithful text (an object of a class of the
    test's) is named in what the fingerprint leaves out, as a value closed
    over is, and keeps the task out of ``cache_dir``."""
    task = _defaulting(_Opaque())
    _, uncovered = code_identity(task)
    assert uncovered == [
        f"the default of 'thing' in {task.__qualname__} (a value of type _Opaque)"
    ]
    assert not _resume.partial_task_cacheable(task)


# --------------------------------------------------------------------------
# A task with no source (a script piped to python, python -c, exec).


def _sourceless(body: str):
    """A task defined by ``exec``, as a script piped to ``python -`` defines
    one: no file holds its source."""
    namespace = {"__name__": __name__, "_RAN": _RAN}
    # The point: code no file holds.
    exec(
        f"def task(x):\n    _RAN.append(x)\n    return dict(v=float({body}))\n",
        namespace,
    )
    return namespace["task"]


def _with_file_task(x):
    _RAN.append(x)
    return dict(v=float(x * 10))


def test_a_task_with_no_source_is_warned_about():
    """A task with no source has no fingerprint: a run that resumes or uses
    ``cache_dir`` says so, and what each does about it; a plain run says
    nothing.

    Regression: nothing said so, and a resume after editing it reused its
    cells in silence."""
    task = _sourceless("x * 10")
    fp, said = _caught(code_fingerprint, task)
    assert fp is None and said == []
    _, said = _caught(code_fingerprint, task, resume=True)
    assert len(said) == 1 and "no source of the task" in said[0], said
    assert "A resume does not see an edit to it" in said[0]
    assert "kept out of cache_dir" not in said[0]
    _, said = _caught(code_fingerprint, task, caching=True)
    assert len(said) == 1 and "no source of the task" in said[0], said
    assert "kept out of cache_dir" in said[0] and "A resume" not in said[0]


class _Opaque:
    """A value with no faithful text: an object of a class of the test's."""

    scale = 3.0


def _over(thing):
    def task(x):
        _RAN.append(x)
        return dict(v=float(x) * thing.scale)

    return task


def _scaled_by(x, thing):
    _RAN.append(x)
    return dict(v=float(x) * thing.scale)


def _defaulting(thing):
    def task(x, thing=thing):
        _RAN.append(x)
        return dict(v=float(x) * thing.scale)

    return task


_UNFINGERPRINTED = {
    "closure": lambda: _over(_Opaque()),
    "default": lambda: _defaulting(_Opaque()),
    "partial": lambda: functools.partial(_scaled_by, thing=_Opaque()),
    "no source": lambda: _sourceless("x * 3"),
}


@pytest.mark.parametrize("kind", list(_UNFINGERPRINTED))
def test_what_a_fingerprint_leaves_out_is_said_only_where_it_matters(tmp_path, kind):
    """A task whose fingerprint leaves something out (a value closed over or
    bound with no faithful text) or that has none (no source): a plain run
    of it gives no warning at all; a resume says that it reuses the cells
    and does so; a run with ``cache_dir`` says the task is kept out of the
    cache, and neither looks up nor stores its cells there.

    Regression: every run warned, a plain one too, though only a resume and
    ``cache_dir`` read the fingerprint."""
    make = _UNFINGERPRINTED[kind]
    wd = str(tmp_path / "s")
    _RAN.clear()
    wf = _workflow(make())
    _, said = _caught(wf.run, x=multirun([1, 2]), working_dir=wd)
    assert said == [] and _RAN == [1, 2]
    assert wf.to_xarray()["v"].values.tolist() == [3.0, 6.0]

    _RAN.clear()
    _, said = _caught(
        _workflow(make()).run, x=multirun([1, 2]), working_dir=wd, resume=True
    )
    assert _RAN == []  # reused, as the warning says
    [warned] = [m for m in said if m.startswith("resume/cache_dir:")]
    resumed = (
        "it reuses each cell recorded with no fingerprint of the task's code"
        if kind == "no source"
        else "it reuses each cell completed before"
    )
    assert resumed in warned and "kept out of cache_dir" not in warned, said

    cache = tmp_path / "cache"
    for where in ("c1", "c2"):
        _RAN.clear()
        _, said = _caught(
            _workflow(make()).run,
            x=multirun([1, 2]),
            working_dir=str(tmp_path / where),
            cache_dir=str(cache),
        )
        assert _RAN == [1, 2]  # not looked up there
        [warned] = [m for m in said if m.startswith("resume/cache_dir:")]
        assert "kept out of cache_dir" in warned and "A resume" not in warned
    assert not cache.exists() or not any(cache.iterdir())  # nor stored


@pytest.mark.parametrize("first", ["file", "no source"])
def test_a_resume_of_a_task_with_no_source(tmp_path, first):
    """A resume whose task has no source cannot check a cell recorded under
    a fingerprint of the task's code: it runs the cell, with a warning. A
    cell recorded with none either is reused, as the run's warning says it
    will be (an edit to such a task cannot be seen).

    Regression: either was reused in silence, after the task was edited
    (x * 10 to x * 1000), its old result returned as the new task's."""
    wd = str(tmp_path / "s")
    task = _with_file_task if first == "file" else _sourceless("x * 10")
    _RAN.clear()
    _caught(_workflow(task).run, x=multirun([1, 2]), working_dir=wd)
    _RAN.clear()
    wf = _workflow(_sourceless("x * 1000"))
    _, said = _caught(wf.run, x=multirun([1, 2]), working_dir=wd, resume=True)
    assert any("no source of the task" in m for m in said), said
    if first == "file":
        assert _RAN == [1, 2]
        assert wf.to_xarray()["v"].values.tolist() == [1000.0, 2000.0]
        assert sum("runs instead of being reused" in m for m in said) == 2, said
    else:
        assert _RAN == []
        assert wf.to_xarray()["v"].values.tolist() == [10.0, 20.0]
