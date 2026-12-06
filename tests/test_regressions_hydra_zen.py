# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in mushin's own `zen` (`mushin._zen`), the
wrapper every task and pre_task runs through by default.

mushin's `zen` stands in for hydra-zen's, so its contract is hydra-zen's:
on any signature and any config, the two call the task with the same values
or fail with the same error, `validate()` says the same, and a pre_call is
refused at construction exactly when hydra-zen refuses it. These are
differential properties, run while hydra-zen is installed; tests/test_zen.py
compares the two on hand-picked cases. The one exception is a value that
resolves to text holding `${`, which hydra-zen's `zen`, resolving with
``OmegaConf.resolve``, writes back as a live interpolation and then reads
again, where mushin's hands the task the text: an escaped interpolation
(`\\${x}`), which hydra-zen's hands over as the value of `x`, or a string
interpolation of a dict that holds one (`x${c}y`). Their own properties
compare mushin's with OmegaConf's reading instead.

Last, run() takes hydra-zen's markers as mushin's own, the advice it gives
when it refuses ``wait=`` included.
"""

from __future__ import annotations

import inspect
import json
import re
import string
import tempfile
import warnings
from pathlib import Path
from typing import Any

import hydra_zen
import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, example, given, settings
from omegaconf import OmegaConf

from mushin import MultiRunMetricsWorkflow, _hydra, multirun
from mushin._zen import zen

P = inspect.Parameter

# --- signatures -----------------------------------------------------------------


class _Task:
    """A callable with any signature: it binds its arguments as a function
    with that signature would (so a call the signature refuses raises the
    same TypeError for both wrappers), and returns what it was given."""

    def __init__(self, signature: inspect.Signature) -> None:
        self.__signature__ = signature

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        bound = self.__signature__.bind(*args, **kwargs)
        return {
            name: (
                OmegaConf.to_container(value) if OmegaConf.is_config(value) else value
            )
            for name, value in bound.arguments.items()
        }

    def __repr__(self) -> str:
        # Both wrappers put the task in some messages: one repr for both.
        return f"task{self.__signature__}"


_NAMES = ("a", "b", "c", "d")


@st.composite
def _signatures(draw) -> inspect.Signature:
    """Any signature over a few names: positional-only, positional or
    keyword, ``*args``, keyword-only and ``**kwargs`` parameters, each with
    or without a default, and ``zen_cfg``, which receives the whole config."""
    names = draw(st.permutations(_NAMES))
    kinds = draw(
        st.lists(
            st.sampled_from(
                [P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY]
            ),
            min_size=len(names),
            max_size=len(names),
        )
    )
    taken = draw(st.integers(0, len(names)))
    # In the order Python requires: by kind (an IntEnum), stable within one.
    params = sorted(zip(kinds[:taken], names[:taken]), key=lambda kn: kn[0])
    out: list[P] = []
    seen_default = False
    for kind, name in params:
        positional = kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)
        # A positional parameter with no default cannot follow one with a
        # default; keyword-only ones can.
        defaulted = draw(st.booleans()) or (positional and seen_default)
        seen_default |= positional and defaulted
        default = 10 + _NAMES.index(name) if defaulted else P.empty
        out.append(P(name, kind, default=default))
    if draw(st.booleans()):
        at = sum(p.kind is not P.KEYWORD_ONLY for p in out)
        out.insert(at, P("args", P.VAR_POSITIONAL))
    if draw(st.booleans()):
        # zen_cfg, which receives the whole config, as a keyword-only
        # parameter, which may stand anywhere among those.
        out.append(P("zen_cfg", P.KEYWORD_ONLY))
    if draw(st.booleans()):
        out.append(P("kwargs", P.VAR_KEYWORD))
    return inspect.Signature(out)


# --- configs --------------------------------------------------------------------

# Values a field can hold, including each kind both wrappers treat specially:
# a missing value, an interpolation that resolves and one that cannot, a
# node with a target (instantiated), one without (converted), and a list.
# Sampled with equal weight, so each special kind turns up in a fast run.
_values = st.sampled_from(
    [
        1,
        "s",
        "???",
        "${a}",
        "${b}",
        "${nope}",
        "x${c}y",
        {"_target_": "builtins.dict", "k": 1},
        {"k": "${a}"},
        [1, {"k": 2}],
        {"_target_": "builtins.list"},
    ]
)


@st.composite
def _configs(draw) -> dict:
    """A dict config holding a field for some of the names, other fields,
    and sometimes ``_args_`` (a list, or a value that is not a sequence)."""
    cfg = draw(
        st.dictionaries(
            st.sampled_from([*_NAMES, "args", "kwargs", "e"]), _values, max_size=5
        )
    )
    args = draw(
        st.one_of(
            st.none(),
            st.lists(st.integers(0, 3), max_size=3),
            st.just(7),
            st.just([{"_target_": "builtins.dict", "k": 3}]),
        )
    )
    if args is not None:
        cfg["_args_"] = args
    return cfg


#: The reason of the error a call raises for a required parameter its config
#: holds no field for: mushin's names the function and the parameter, and how
#: to give it, where hydra-zen's raises OmegaConf's own for the same key.
_MISSING_FIELD = re.compile(
    r"^(?:.*\(\) requires `(?P<ours>[^`]+)`, which its config does not hold"
    r"|Missing key (?P<theirs>\S+)$)"
)


def _outcome(call) -> tuple:
    """What a call did: its return, or its error's kind and message. The two
    libraries' validation errors are each their own class (mushin's is also
    hydra-zen's once hydra-zen's errors are imported), so they count as one.
    Of an error's message, the first line, its reason, is compared: the rest
    differs by design. mushin's in-place resolve reads each node as a task
    would, and OmegaConf then adds the node's context on the lines after
    the reason (``full_key: a``, ``object_type=dict``): a hint hydra-zen's
    ``zen`` does not give, since ``OmegaConf.resolve``, which it calls,
    leaves it out on OmegaConf 2.3 (2.4.1 adds it there too).
    `test_zen_names_the_node_an_interpolation_fails_in` pins mushin's whole
    message.

    A required parameter with no field in the config raises the same
    ``ConfigAttributeError`` from both, for the same key, with a reason
    that differs by design (`_MISSING_FIELD`): hydra-zen's is OmegaConf's
    (``Missing key b``, or ``Key 'b' not in '_EmptyConfig'`` on run()'s
    default config), and mushin's says which parameter needs it and how to
    give it, which tests/test_zen.py pins. Those count as one."""
    try:
        return ("returns", call())
    except Exception as error:  # noqa: BLE001 - the error is the outcome
        kind = type(error).__name__
        if kind in ("ConfigValidationError", "HydraZenValidationError"):
            kind = "validation"
        reason = str(error).split("\n", 1)[0]
        missing = (
            _MISSING_FIELD.match(reason) if kind == "ConfigAttributeError" else None
        )
        if missing:
            reason = f"no field for {missing['ours'] or missing['theirs']}"
        return ("raises", kind, reason)


def _resolve_writes_back_text(cfg: dict) -> bool:
    """Whether ``OmegaConf.resolve``, which hydra-zen's ``zen`` resolves a
    config with, writes back a string holding ``${`` that ``cfg`` does not
    hold there (one it writes before it fails counts): hydra-zen's ``zen``
    then reads it again, as an interpolation (the module's exception)."""
    from omegaconf.errors import OmegaConfBaseException

    def new_text(given: Any, written: Any) -> bool:
        if isinstance(written, str):
            return "${" in written and written != given
        if isinstance(written, dict):
            given = given if isinstance(given, dict) else {}
            return any(new_text(given.get(k), v) for k, v in written.items())
        if isinstance(written, list):
            given = given if isinstance(given, list) else []
            return any(
                new_text(given[i] if i < len(given) else None, v)
                for i, v in enumerate(written)
            )
        return False

    resolved = OmegaConf.create(cfg)
    try:
        OmegaConf.resolve(resolved)
    except OmegaConfBaseException:
        pass  # what it wrote before it failed is read back too
    return new_text(cfg, OmegaConf.to_container(resolved, resolve=False))


# --- the call and validate() ---------------------------------------------------


@settings(deadline=None)
@given(
    signature=_signatures(),
    cfg=_configs(),
    resolve=st.booleans(),
)
@example(
    signature=inspect.Signature(
        [P("a", P.POSITIONAL_OR_KEYWORD), P("b", P.POSITIONAL_OR_KEYWORD, default=2)]
    ),
    cfg={"a": 1, "b": "???"},
    resolve=True,
).via("#445 review: validate() passed a defaulted parameter's `???` field")
@example(
    signature=inspect.Signature(
        [P("a", P.POSITIONAL_OR_KEYWORD), P("b", P.POSITIONAL_OR_KEYWORD, default=2)]
    ),
    cfg={"a": 1, "b": "${nope}"},
    resolve=False,
).via("#445 review: and one whose interpolation cannot resolve")
@example(
    signature=inspect.Signature(), cfg={"a": "???", "b": "${a}"}, resolve=True
).via(
    "found on OmegaConf 2.4.1rc3, whose resolve raises for an interpolation to a "
    "missing value, where 2.3's leaves it missing"
)
@example(
    signature=inspect.Signature([P("a", P.POSITIONAL_OR_KEYWORD)]),
    cfg={"c": {"k": "${a}"}, "a": "x${c}y"},
    resolve=True,
).via(
    "#452: hydra-zen's resolve writes `${a}` back into `a`, live, and its zen "
    "raises reading it, where mushin's hands over the text"
)
@example(
    signature=inspect.Signature(
        [P("a", P.POSITIONAL_ONLY), P("b", P.POSITIONAL_OR_KEYWORD)]
    ),
    cfg={},
    resolve=False,
).via(
    "found locally after 882bfca on #501, which words the missing-field error "
    "anew: hydra-zen's says `Missing key b`"
)
def test_zen_calls_and_validates_as_hydra_zens_does(signature, cfg, resolve):
    """For any signature and any config, mushin's `zen` returns what
    hydra-zen's returns, or raises the same error with the same message,
    both when called and from `validate()`. Called, but for a config
    hydra-zen's resolve writes text holding ``${`` back into (the module's
    exception): hydra-zen's ``zen`` reads that text again, as an
    interpolation, so there
    `test_a_string_interpolation_writes_a_resolved_dict_out_as_its_text`
    and `test_zen_hands_a_task_the_text_resolve_writes_a_dict_out_as`
    compare mushin's with what OmegaConf reads instead.

    Regression: unreleased (856d5c9, #445): `validate()` checked a
    parameter's default before reading its field, so a `???` or an
    interpolation that cannot resolve, in a field a defaulted parameter
    reads, passed validation and failed in every job. Regression:
    unreleased (found on the Hydra pre-release run): on OmegaConf 2.4.1,
    whose ``resolve`` raises for a value that interpolates to a missing
    one, mushin's resolve left it missing as 2.3's does, so a task that
    does not read it ran where hydra-zen's ``zen`` raised.
    """
    task = _Task(signature)

    def call(wrapper):
        # A fresh config per call: a call resolves it in place.
        return _outcome(
            lambda: wrapper(task, resolve_pre_call=resolve)(OmegaConf.create(cfg))
        )

    def validate(wrapper):
        return _outcome(
            lambda: wrapper(task, resolve_pre_call=resolve).validate(
                OmegaConf.create(cfg)
            )
        )

    if not (resolve and _resolve_writes_back_text(cfg)):
        assert call(zen) == call(hydra_zen.zen)
    assert validate(zen) == validate(hydra_zen.zen)


# --- pre_call ---------------------------------------------------------------------


@st.composite
def _pre_call_signatures(draw) -> inspect.Signature:
    """Any signature a pre_call might have: none to three parameters of any
    kind, each with or without a default."""
    count = draw(st.integers(0, 3))
    kinds = sorted(
        draw(
            st.lists(
                st.sampled_from(
                    [P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY]
                ),
                min_size=count,
                max_size=count,
            )
        )
    )
    out, seen_default = [], False
    for i, kind in enumerate(kinds):
        positional = kind is not P.KEYWORD_ONLY
        defaulted = draw(st.booleans()) or (positional and seen_default)
        seen_default |= positional and defaulted
        out.append(P(f"p{i}", kind, default=0 if defaulted else P.empty))
    if draw(st.booleans()):
        at = sum(p.kind is not P.KEYWORD_ONLY for p in out)
        out.insert(at, P("rest", P.VAR_POSITIONAL))
    return inspect.Signature(out)


class _PreCall:
    def __init__(self, signature: inspect.Signature) -> None:
        self.__signature__ = signature

    def __call__(self, *args: Any, **kwargs: Any) -> None:
        self.__signature__.bind(*args, **kwargs)

    def __repr__(self) -> str:
        return f"pre_call{self.__signature__}"


@settings(deadline=None)
@given(
    signatures=st.lists(_pre_call_signatures(), min_size=1, max_size=3),
    with_none=st.booleans(),
)
@example(signatures=[inspect.Signature([])], with_none=False).via(
    "#445 review: a pre_call taking no argument was accepted at construction"
)
@example(
    signatures=[
        inspect.Signature(
            [P("a", P.POSITIONAL_OR_KEYWORD), P("b", P.POSITIONAL_OR_KEYWORD)]
        )
    ],
    with_none=False,
).via("#445 review: and one needing two")
def test_a_pre_call_is_refused_at_construction_as_hydra_zen_refuses_it(
    signatures, with_none
):
    """For any pre_calls (one, or several with a None among them), wrapping a
    task with them succeeds or fails exactly as hydra-zen's `zen` does, with
    the same message, before any config is seen: a pre_call that cannot take
    the config alone fails in the driver, not in each job.

    Regression: unreleased (856d5c9, #445): mushin's `zen` checked no
    pre_call when built, so one that could not take the config was refused
    only when each job called it.
    """
    pre_calls: list[Any] = [_PreCall(s) for s in signatures]
    if with_none:
        pre_calls.insert(1, None)
    given_pre_call = pre_calls[0] if len(pre_calls) == 1 else pre_calls

    def build(wrapper):
        return _outcome(
            lambda: (
                wrapper(_Task(inspect.Signature([])), pre_call=given_pre_call) and None
            )
        )

    assert build(zen) == build(hydra_zen.zen)


@settings(deadline=None)
@given(
    task_signature=_signatures(),
    pre_signature=_signatures(),
    cfg=_configs(),
)
@example(
    task_signature=inspect.Signature([P("x", P.POSITIONAL_OR_KEYWORD)]),
    pre_signature=inspect.Signature([P("s", P.POSITIONAL_OR_KEYWORD)]),
    cfg={"x": 1},
).via("#445 review: hydra-zen's zen as a pre_call went unvalidated")
def test_validate_recurses_into_a_zen_pre_call_of_either_library(
    task_signature, pre_signature, cfg
):
    """For any task, any pre_call that is itself a `zen` wrapper (mushin's
    or hydra-zen's), and any config, mushin's `validate()` says what
    hydra-zen's says with hydra-zen's wrapper as the pre_call: the pre_call's
    fields are validated too.

    Regression: unreleased (856d5c9, #445): `validate()` recursed only into
    mushin's own `Zen`, so a pre_call made with hydra-zen's `zen`, which
    run() still takes, was not validated.
    """
    task, pre = _Task(task_signature), _Task(pre_signature)
    theirs = _outcome(
        lambda: hydra_zen.zen(task, pre_call=hydra_zen.zen(pre)).validate(
            OmegaConf.create(cfg)
        )
    )
    for pre_wrapper in (zen, hydra_zen.zen):
        ours = _outcome(
            lambda wrap=pre_wrapper: zen(task, pre_call=wrap(pre)).validate(
                OmegaConf.create(cfg)
            )
        )
        assert ours == theirs, pre_wrapper


@pytest.mark.parametrize(
    ("value", "error", "reason"),
    [
        ("${b}", "InterpolationResolutionError", "Recursive interpolation detected"),
        ("${nope}", "InterpolationKeyError", "Interpolation key 'nope' not found"),
    ],
)
def test_zen_names_the_node_an_interpolation_fails_in(value, error, reason):
    """An interpolation that cannot resolve fails the call with OmegaConf's
    error, which names the node it failed in (``full_key``) after its
    reason: the lines the comparison with hydra-zen's ``zen`` leaves out."""
    from omegaconf.errors import OmegaConfBaseException

    cfg = OmegaConf.create({"b": value, "a": 1})
    with pytest.raises(OmegaConfBaseException) as raised:
        zen(lambda a, b: (a, b))(cfg)
    assert type(raised.value).__name__ == error
    assert str(raised.value) == f"{reason}\n    full_key: b\n    object_type=dict"


# --- escaped interpolations -------------------------------------------------------

# Config text over the characters OmegaConf's grammar gives meaning to:
# `${`, its escape `\\${`, backslashes, and interpolations of other fields.
_ESCAPY = st.lists(
    st.sampled_from(["\\${a}", "${a}", "\\", "\\\\${a}", "${", "x", "}", "$"]),
    max_size=4,
).map("".join)


@settings(max_examples=50, deadline=None)
@given(
    b=_ESCAPY,
    c=st.sampled_from(["${b}", "pre-${b}", "\\${b}"]),
    a=st.sampled_from([1, "${", "\\${b}"]),
)
@example(b="\\${a}", c="${b}", a=1).via(
    "S06: zen handed the task 1 for `\\${a}`, and `${b}` read it resolved again"
)
def test_zen_hands_the_task_what_a_read_of_the_config_gives(b, c, a):
    """For any config whose values hold interpolations, escaped ones
    (``\\${a}``) and backslashes among them, a task wrapped in `zen` is
    called with what reading the config gives (OmegaConf's
    ``to_container(resolve=True)``, as a plain Hydra task reads it): an
    escaped interpolation is its text, wherever it is read from. The job's
    config, resolved in place, reads the same afterwards.

    Not a regression: found while writing these properties (unreleased,
    856d5c9, #445): zen resolved the config with ``OmegaConf.resolve``,
    which writes ``\\${a}`` back as ``${a}``, a live interpolation, so the
    task got ``a``'s value; hydra-zen's zen does the same.
    """
    from omegaconf.errors import OmegaConfBaseException

    cfg = {"a": a, "b": b, "c": c}
    try:
        expected = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    except OmegaConfBaseException:
        return  # text OmegaConf's grammar refuses: no reading to match
    job_cfg = OmegaConf.create(cfg)
    got = zen(lambda a, b, c: {"a": a, "b": b, "c": c})(job_cfg)
    assert got == expected
    assert OmegaConf.to_container(job_cfg, resolve=True) == expected


# --- a dict written out in a string ---------------------------------------------

#: A resolver that resolves to text holding `${`, which OmegaConf reads as text.
_DOLLAR = "mushin_test_dollar_text"


@pytest.fixture
def dollar_resolver():
    _hydra._register_resolver(_DOLLAR, lambda: "${x}")
    yield
    OmegaConf.clear_resolver(_DOLLAR)


# What a dict a string writes out may hold: text that reads as text holding
# `${` (an escaped interpolation, the resolver's text), an interpolation of
# another node, backslashes and quotes, which its written-out text escapes.
_HELD = st.one_of(
    st.just(1),
    st.lists(
        st.sampled_from(
            [
                "\\${x}",
                "${x}",
                "\\",
                "\\\\${x}",
                f"${{{_DOLLAR}:}}",
                "${",
                "}",
                "'",
                '"',
            ]
        ),
        min_size=1,
        max_size=4,
    ).map("".join),
)


@settings(
    max_examples=50,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(k=_HELD, j=_HELD, after=st.booleans())
@example(k=f"${{{_DOLLAR}:}}", j=1, after=True).via(
    "#452: a resolver's text holding `${` came out with its escape's backslash"
)
@example(k="\\${x}", j="${x}", after=True).via(
    "#452: and an escaped interpolation, beside a value the dict resolved"
)
def test_a_string_interpolation_writes_a_resolved_dict_out_as_its_text(
    dollar_resolver, k, j, after
):
    """For any dict ``c`` whose values read as text holding ``${``, as
    another node's value, or as plain text, a string that writes ``c`` out
    (``<${c}>``, ``<${b}>`` for a copy ``b`` of it, and ``${c}-${c.k}``,
    which reads one of its nodes too) reaches the task as
    ``OmegaConf.resolve`` writes it out: after ``c`` resolves, as the
    ``repr`` of the dict OmegaConf reads ``c`` as, each node as the text or
    value it reads as; before, as the config holds ``c``, which is what a
    read of the config gives. The job's config reads the same afterwards.

    Regression: unreleased (dbcb7cf, #453; #452): `zen` wrote a node that
    resolved to text holding ``${`` back escaped before it resolved the
    next, so a later string writing out the dict that held it wrote the
    escape out, a backslash no reading of the config holds.
    """
    from omegaconf.errors import OmegaConfBaseException

    held = {"c": {"k": k, "j": j, "l": [k]}, "b": "${c}"}
    writers = {"s": "<${c}>", "t": "<${b}>", "m": "${c}-${c.k}"}
    cfg = {"x": 1, **held, **writers} if after else {"x": 1, **writers, **held}
    try:
        read = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    except OmegaConfBaseException:
        return  # text OmegaConf's grammar refuses: no reading to match
    if after:
        c = read["c"]
        read |= {"s": f"<{c!r}>", "t": f"<{c!r}>", "m": f"{c!r}-{c['k']}"}
    job_cfg = OmegaConf.create(cfg)
    got = zen(lambda s, t, m: {"s": s, "t": t, "m": m})(job_cfg)
    assert got == {name: read[name] for name in writers}
    assert OmegaConf.to_container(job_cfg, resolve=True) == read


def test_zen_hands_a_task_the_text_resolve_writes_a_dict_out_as():
    """#452's config, where ``a`` writes out the dict ``c``, whose ``k``
    reads ``a``. It is not recursive: OmegaConf reads each node, and
    ``OmegaConf.resolve`` resolves them, without error. ``c.k`` resolves
    first, to ``a``'s text, which writes out ``c`` as the config holds it;
    then ``a`` writes out ``c`` holding that text. `zen` hands the task
    that text, as ``OmegaConf.resolve`` writes it (hydra-zen's ``zen``
    raises "Recursive interpolation detected" there, reading back the text
    its resolve wrote, which holds ``${a}``). In the other order ``a``
    writes out ``c`` before ``c.k`` resolves, as a read of the config does;
    there ``OmegaConf.resolve`` itself raises so, reading ``a``'s text back
    for ``c.k``.

    Regression: unreleased (dbcb7cf, #453; #452): `zen` handed the task
    ``x{'k': "x{'k': '\\\\${a}'}y"}y``, with a backslash no reading of the
    config holds: ``c.k``'s text, written back escaped, written out so.
    """
    cfg = {"c": {"k": "${a}"}, "a": "x${c}y"}
    written = OmegaConf.create(cfg)
    OmegaConf.resolve(written)
    expected = OmegaConf.to_container(written, resolve=False)
    assert expected == {
        "c": {"k": "x{'k': '${a}'}y"},
        "a": "x{'k': \"x{'k': '${a}'}y\"}y",
    }
    job_cfg = OmegaConf.create(cfg)
    assert zen(lambda a: a)(job_cfg) == expected["a"]
    assert OmegaConf.to_container(job_cfg, resolve=True) == expected

    cfg = {"a": "x${c}y", "c": {"k": "${a}"}}
    read = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
    assert read == {"a": "x{'k': '${a}'}y", "c": {"k": "x{'k': '${a}'}y"}}
    job_cfg = OmegaConf.create(cfg)
    assert zen(lambda a: a)(job_cfg) == read["a"]
    assert OmegaConf.to_container(job_cfg, resolve=True) == read


#: The name of the resolver behind `zen`'s marks, which none of the tests
#: below may find registered once their calls end.
_MARK = "mushin.text"


@pytest.fixture
def digest_resolver():
    """A resolver that digests the text of the node it is handed, as one
    deriving an experiment's id or a path from a config would, recording the
    text it saw."""
    import hashlib

    seen: list[str] = []

    def digest(node):
        seen.append(str(node))
        return hashlib.sha256(str(node).encode()).hexdigest()[:12]

    _hydra._register_resolver("mushin_test_digest", digest)
    yield seen
    OmegaConf.clear_resolver("mushin_test_digest")


def test_a_resolver_handed_a_dict_holding_text_sees_the_same_text_each_call(
    digest_resolver,
):
    """A resolver handed a dict whose node `zen` has resolved to text
    holding ``${`` (``${digest:${c}}``) sees that node behind its mark, and
    the mark is the same on every call: the same config gives the same
    digest each time `zen` resolves it, in this process or the next.

    Regression: unreleased (Codex on #470): the mark named a resolver unique
    to each call (``mushin.text<id>``), so a resolver that digested a dict
    holding one gave a different digest for the same config on each call.
    """
    cfg = {"c": {"k": "\\${x}"}, "d": "${mushin_test_digest:${c}}"}
    digests = [zen(lambda d: d)(OmegaConf.create(cfg)) for _ in range(3)]
    assert len(set(digests)) == 1
    assert len(set(digest_resolver)) == 1
    assert "mushin.text:" in digest_resolver[0]
    assert not OmegaConf.has_resolver(_MARK)


@pytest.fixture
def nested_zen_resolver():
    """A resolver that calls `zen` itself, on a config of its own whose node
    resolves to text holding ``${``, as a resolver building an object from a
    config may."""

    def nested():
        return zen(lambda k: k)(OmegaConf.create({"k": "\\${y}"}))

    _hydra._register_resolver("mushin_test_nested_zen", nested)
    yield
    OmegaConf.clear_resolver("mushin_test_nested_zen")


def test_a_zen_call_inside_a_resolver_leaves_its_callers_marks_readable(
    nested_zen_resolver,
):
    """A `zen` call made by a resolver while an outer call holds marks ends
    without unregistering the mark's resolver: the outer call reads its
    marked node afterwards (``${c.k}``), and hands the task what a read of
    the config gives. Neither leaves the resolver registered.
    """
    cfg = {"c": {"k": "\\${x}"}, "n": "${mushin_test_nested_zen:}", "r": "${c.k}"}
    got = zen(lambda n, r: (n, r))(OmegaConf.create(cfg))
    assert got == ("${y}", "${x}")
    assert not OmegaConf.has_resolver(_MARK)


@pytest.fixture
def held_resolver():
    """A resolver that returns once the event it is given is set, so that a
    `zen` call resolving it holds its marks meanwhile."""
    import threading

    other_done = threading.Event()

    def wait():
        assert other_done.wait(timeout=60), "the other thread's call never ended"
        return "w"

    _hydra._register_resolver("mushin_test_held", wait)
    yield other_done
    OmegaConf.clear_resolver("mushin_test_held")


def test_a_zen_call_in_another_thread_leaves_this_calls_marks_readable(
    held_resolver,
):
    """Two `zen` calls in two threads, as Hydra's joblib launcher may run
    jobs: the second marks a node and ends while the first holds a mark,
    and the first still reads its marked node after (``${c.k}``). Neither
    leaves the mark's resolver registered.
    """
    import threading

    first_marked = threading.Event()
    results: dict[str, Any] = {}

    def mark_first():
        first_marked.set()
        return "m"

    _hydra._register_resolver("mushin_test_first_marked", mark_first)
    try:
        first_cfg = {
            "c": {"k": "\\${x}"},
            "m": "${mushin_test_first_marked:}",
            "h": "${mushin_test_held:}",
            "r": "${c.k}",
        }

        def first():
            try:
                results["first"] = zen(lambda r: r)(OmegaConf.create(first_cfg))
            except Exception as e:  # noqa: BLE001 - reported by the assert below
                results["first"] = e

        thread = threading.Thread(target=first)
        thread.start()
        try:
            assert first_marked.wait(timeout=60)
            second = zen(lambda k: k)(OmegaConf.create({"k": "\\${y}"}))
        finally:
            held_resolver.set()
            thread.join(timeout=60)
    finally:
        OmegaConf.clear_resolver("mushin_test_first_marked")
    assert not thread.is_alive()
    assert second == "${y}"
    assert results["first"] == "${x}"
    assert not OmegaConf.has_resolver(_MARK)


# --- hydra-zen's markers in run(): the wait= refusal ----------------------------------

#: The `wait` values `_Waits` saw.
_WAITS: list = []


class _Waits(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, wait):
        _WAITS.append(wait)
        return dict(v=float(x))


def _advised_wait_override(
    values, marker: str, tmp_path: Path
) -> tuple[str | None, list, str]:
    """The override run() advises when ``wait=`` sweeps ``values`` (in
    mushin's or hydra-zen's marker) for a task that takes its own ``wait``
    (None where it says no override passes them as written), the warnings
    the refusal gave, and its message."""
    given_values = (
        hydra_zen.multirun(values) if marker == "hydra_zen" else multirun(values)
    )
    with (
        warnings.catch_warnings(record=True) as seen,
        pytest.raises(ValueError, match="run\\(\\)'s own parameter") as e,
    ):
        warnings.simplefilter("always")
        _Waits().run(x=multirun([0]), wait=given_values, working_dir=str(tmp_path))
    advised = re.search(r"`overrides=\[(.*)\]`", str(e.value))
    return (
        (None if advised is None else json.loads(advised.group(1))),
        seen,
        str(e.value),
    )


def _waits_given(override: str, tmp_path: Path) -> list:
    _WAITS.clear()
    _Waits().run(
        x=multirun([0]),
        overrides=[override],
        working_dir=str(Path(tempfile.mkdtemp(dir=tmp_path))),
    )
    return list(_WAITS)


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    values=st.lists(
        # Text that a sweep hands its task as written: a one-value sweep,
        # written through Hydra's choice(), re-types some strings ("INF",
        # "true"), which run() refuses for its own keywords; see the test
        # below.
        st.integers(-5, 5)
        | st.text(string.ascii_letters, max_size=4).map(lambda t: f"w{t}"),
        min_size=1,
        max_size=3,
        unique_by=repr,
    ),
    marker=st.sampled_from(["mushin", "hydra_zen"]),
)
@example(values=[1, 2], marker="hydra_zen").via(
    "#445 review: the advice for hydra-zen's multirun was a list, not a sweep"
)
def test_the_wait_refusal_advises_an_override_that_sweeps_the_task_as_asked(
    tmp_path, values, marker
):
    """For any sweep given as ``wait=`` to a task that takes its own
    ``wait``, in mushin's marker or hydra-zen's, run() refuses it and
    advises an override which, passed back, sweeps the task's ``wait`` over
    exactly those values; hydra-zen's marker also gives the deprecation
    every other keyword gives.

    Regression: unreleased (856d5c9, #445): the advice wrote hydra-zen's
    `multirun` as a list, so the task would get one list in place of a
    sweep.
    """
    base = Path(tempfile.mkdtemp(dir=tmp_path))
    override, seen, _ = _advised_wait_override(values, marker, base)
    assert override is not None
    assert sorted(map(repr, _waits_given(override, base))) == sorted(map(repr, values))
    deprecations = [
        w
        for w in seen
        if issubclass(w.category, DeprecationWarning)
        and "hydra-zen's `multirun`" in str(w.message)
    ]
    assert len(deprecations) == (marker == "hydra_zen")


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(value=st.sampled_from(["INF", "inf", "nan", "1e3", "true", "null"]))
def test_the_wait_advice_keeps_a_string_a_sweep_would_retype(tmp_path, value):
    """For any string Hydra's sweeper would hand the task re-typed, the
    refusal of ``wait=`` advises no override that would sweep it re-typed:
    it says the value cannot be swept as written, as run() refuses such a
    sweep for any other task parameter (or an override it advises delivers
    the string as passed).

    Regression: unreleased (856d5c9, #445): ``run(x=multirun([0]),
    wait=multirun(["INF"]))`` advised ``overrides=["++wait=choice('INF')"]``,
    and that override gave the task the float ``inf``.
    """
    base = Path(tempfile.mkdtemp(dir=tmp_path))
    override, _, message = _advised_wait_override([value], "mushin", base)
    if override is None:
        assert "cannot be swept to it as written" in message
        assert f"so {value!r} would reach the task as" in message
    else:
        assert _waits_given(override, base) == [value]
