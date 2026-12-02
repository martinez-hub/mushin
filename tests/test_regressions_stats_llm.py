# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of the LLM evaluation layer.

``mushin.llm`` (``parse_score``, ``compare_llms``) and the Inspect AI adapter in
``examples/inspect_ai_compare.py``, which feeds ``compare_scores``. Each test
quantifies over the inputs its bug lived in and pins the reported input with
``@example``.
"""

from __future__ import annotations

import random
import re
import string
import types
from fractions import Fraction

import inspect_ai_compare as adapter
import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from mushin.llm import compare_llms
from mushin.llm._judge import parse_score

# --- parse_score --------------------------------------------------------------

# Prose after the number: it starts with a letter other than `e` (so it
# cannot extend the number into a decimal, a fraction or an exponent) and
# never states a `score:` itself.
_PROSE = st.builds(
    str.__add__,
    st.text(
        string.ascii_letters.replace("e", "").replace("E", ""), min_size=1, max_size=1
    ),
    st.text(string.printable, max_size=30),
).filter(lambda t: "score" not in t.lower())
_SEPARATOR = st.sampled_from(["", " ", "  ", ", ", ": ", " - ", "\n", "\t"])


@settings(deadline=None)
@given(
    k=st.integers(0, 10**6),
    sep=_SEPARATOR,
    prose=_PROSE,
    tail=st.sampled_from(["", ".", "!", " ", " .", "!!"]),
    pad=st.sampled_from(["", " ", "\n"]),
)
@example(k=0, sep=" ", prose="issues found, excellent", tail="", pad="")
@example(k=3, sep=" ", prose="reasons it is wrong", tail="", pad="")
def test_a_leading_bare_integer_is_a_score_only_when_nothing_follows_it(
    k, sep, prose, tail, pad
):
    """A judge reply that opens with a bare integer followed by prose is
    refused as ambiguous (it is far more likely a count than a score); the
    integer on its own, trailing punctuation aside, is read as the score.

    Regression: 0.9.0 (78e8386, #109): `parse_score` read "0 issues found,
    excellent" as a score of 0.0."""
    with pytest.raises(ValueError, match="ambiguous"):
        parse_score(f"{pad}{k}{sep}{prose}")
    alone = f"{pad}{k}{tail}{pad}"
    if k <= 1:
        assert parse_score(alone) == float(k)
    else:
        with pytest.raises(ValueError, match=r"outside \[0, 1\]"):
            parse_score(alone)


_POINTS = st.integers(0, 6)


def _decimal(n: int, k: int, draw) -> str:
    """``n / 10**k`` written as a decimal, in one of the ways a judge may."""
    digits = str(n).rjust(k + 1, "0")
    whole, part = digits[: len(digits) - k], digits[len(digits) - k :]
    part += "0" * draw(st.integers(0, 2))  # trailing zeros: 0.250
    if not part:
        return whole + draw(st.sampled_from(["", ".", ".0"]))
    if whole == "0" and draw(st.booleans()):
        return "." + part  # .25
    return f"{whole}.{part}"


@st.composite
def _written(draw):
    """``(value, text, bare)``: a value in [0, 1], as a Fraction, written in
    one of the notations a judge reply may use, and whether that text is a
    bare integer (which a leading position refuses before prose)."""
    notation = draw(st.sampled_from(["decimal", "exponent", "scale", "percent"]))
    k = draw(_POINTS)
    if notation == "scale":
        q = draw(st.integers(1, 20))
        p = draw(st.integers(0, q))
        c = draw(st.integers(1, 5))  # 8/10 as written, not reduced
        blank = draw(st.sampled_from(["", " "]))
        return Fraction(p, q), f"{p * c}{blank}/{blank}{q * c}", False
    if notation == "percent":
        n = draw(st.integers(0, 100 * 10**k))
        blank = draw(st.sampled_from(["", " "]))
        return Fraction(n, 100 * 10**k), _decimal(n, k, draw) + blank + "%", False
    n = draw(st.integers(0, 10**k))
    value = Fraction(n, 10**k)
    if notation == "exponent":
        t = draw(st.integers(0, 3))  # the mantissa n / 10**t, times 10**(t - k)
        exp = t - k
        sign = "+" if exp >= 0 and draw(st.booleans()) else ""
        e = draw(st.sampled_from(["e", "E"]))
        return value, f"{_decimal(n, t, draw)}{e}{sign}{exp}", False
    text = _decimal(n, k, draw)
    if draw(st.booleans()):
        text = ("-" if n == 0 and draw(st.booleans()) else "+") + text  # -0 is 0
    return value, text, "." not in text.rstrip(".")


# Reply shapes around one written score `{x}`: the score stated with a label,
# or the reply opening with it.
_LABELLED = [
    "score: {x}",
    "Score = {x}",
    "SCORE:{x}",
    "score : {x}.",
    "no, but score: {x}",
    "The answer is mostly right.\nScore: {x}",
    "score: {x}, well reasoned",
    "score: {x} (out of the rubric)",
    # Markdown emphasis around the label or the number, and a label whose
    # `score` follows an underscore.
    "**Score:** {x}",
    "score: **{x}**",
    "__score__ = `{x}`",
    "*Score*: *{x}*.",
    "final_score: {x}",
    "**Final_Score**: {x}",
]
_LEADING = ["{x}", " {x} ", "{x}.", "{x}!", "**{x}**", "`{x}`."]
_LEADING_PROSE = ["{x} because it is right", "{x}, well reasoned"]


@settings(deadline=None)
@given(
    written=_written(),
    shape=st.sampled_from(_LABELLED + _LEADING + _LEADING_PROSE),
    again=st.one_of(st.none(), _written()),
)
# The reported inputs: a comma did not stop the number ("0,8" read 0) and an
# exponent did ("1e-3" read 1).
@example(written=(Fraction(1, 1000), "1e-3", False), shape="score: {x}", again=None)
@example(written=(Fraction(1, 2), ".5", False), shape="{x}", again=None)
@example(written=(Fraction(1), "1.", True), shape="score: {x}", again=None)
@example(written=(Fraction(4, 5), "80%", False), shape="{x}", again=None)
@example(written=(Fraction(0), "-0", True), shape="score: {x}", again=None)
def test_a_score_in_any_notation_and_reply_shape_parses_back_exactly(
    written, shape, again
):
    """Every value in [0, 1], written in each notation a judge may use (a
    decimal, an exponent, an N-point scale, a percent) and placed in each
    reply shape, parses back exactly: the float of the Fraction written. A
    second `score:` stating the same value, in any notation, agrees with it.

    Regression: round 2 (D2). The number pattern stopped at `e`, so
    "score: 1e-3" read 1.0, and percent scores were refused or read as the
    percent. Round 4 (G8): a label or number in Markdown emphasis
    ("**score:** 0.8"), or a `final_score:` label, was not read."""
    value, text, bare = written
    assume(not (bare and shape in _LEADING_PROSE))  # a count, refused (below)
    reply = shape.format(x=text)
    if again is not None and shape in _LABELLED:
        other = again[1] if again[0] == value else text
        reply += f" Final score: {other}"
    got = parse_score(reply)
    assert type(got) is float and got == float(value)


# Pieces of a numeric run, joined at random: digits, the characters that may
# join two numbers into one longer run, signs, and a percent sign.
_RUN = st.lists(
    st.sampled_from(
        ["0", "1", "5", "8", "10", ".5", "0.8", ".", ",", "/", "_", "e"]
        + ["e-", "e+", "-", "+", "%", "-0.2"]
    ),
    min_size=1,
    max_size=5,
).map("".join)
_BEFORE = ["", "score: ", "score=", "the score: ", "verdict: score: ", " "]
_BEFORE += ["**score:** ", "final_score: ", "**"]
_AFTER = ["", " ", ".", "!", " because", ", fine", "\n", " and score: 0.5", "**"]

# A maximal numeric run, found independently of the parser: numbers (digits
# with an optional point, or a point and digits) joined by any of `. , / _`,
# a dash, or an exponent's `e`, with an optional leading sign.
_ATOM = r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)"
_MAXIMAL_RUN = re.compile(rf"[+-]?{_ATOM}(?:(?:[.,/_-]|e[+-]?){_ATOM})*")
_ONE_NUMBER = re.compile(
    r"(?P<num>[+-]?(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?)"
    r"(?:/(?P<den>(?:[0-9]+\.?[0-9]*|\.[0-9]+)(?:e[+-]?[0-9]+)?))?"
)


def _exact(number: str) -> Fraction:
    mantissa, _, exp = number.partition("e")
    return Fraction(mantissa) * Fraction(10) ** int(exp or 0)


def _run_values(text: str) -> set[float]:
    """The value in [0, 1] of each whole maximal numeric run in ``text``
    that is one number (a percent sign after it divides it by 100)."""
    values = set()
    for run in _MAXIMAL_RUN.finditer(text):
        # A point that ends it may end the sentence instead ("score: 1e-3.").
        m = _ONE_NUMBER.fullmatch(run.group(0)) or _ONE_NUMBER.fullmatch(
            run.group(0).removesuffix(".")
        )
        if m is None:
            continue
        v = _exact(m["num"])
        if m["den"] is not None:
            if _exact(m["den"]) == 0:
                continue
            v /= _exact(m["den"])
        if re.match(r"\s*%", text[run.end() :]):
            values.add(v / 100)
        values.add(v)
    return {float(v) for v in values if 0 <= v <= 1}  # what a score can be


@settings(deadline=None)
@given(
    before=st.sampled_from(_BEFORE),
    run=_RUN,
    after=st.sampled_from(_AFTER),
)
@example(before="score: ", run="0,8", after="")
@example(before="score: ", run="1e-3", after="")
@example(before="", run="8/10/2", after="")
@example(before="", run="0.5.3", after="")
@example(before="score: ", run="0.8-0.9", after="")
@example(before="", run="1_000", after="")
@example(before="score: ", run="10,5", after="")
# A second number that starts with its point, or follows an `e`.
@example(before="score: ", run="0,.5", after="")
@example(before="", run=".5..5", after="")
@example(before="score: ", run="0e.5", after="")
def test_a_returned_score_is_a_whole_maximal_numeric_run_never_a_prefix(
    before, run, after
):
    """Whatever a reply holds, a score `parse_score` returns is the value of
    a whole maximal numeric run in it, never of a prefix of one: a number
    that runs on into more of one (`0,8`, `1e-3`, `8/10/2`, `0.5.3`,
    `0.8-0.9`, `1_000`) is read whole or refused.

    Regression: round 2 (D2). "score: 0,8" returned 0.0, the value of its
    prefix "0"; "score: 1e-3" returned 1.0."""
    reply = before + run + after
    try:
        got = parse_score(reply)
    except ValueError:
        return
    assert got in _run_values(reply.strip().lower())


@pytest.mark.parametrize(
    "reply, expected",
    [
        ("score: 1e-3", 0.001),
        ("score: 1E-3", 0.001),
        ("score: .5", 0.5),
        ("1.", 1.0),
        ("score: 80%", 0.8),
        ("score: 8 / 10", 0.8),
        ("score: -0", 0.0),
        ("score: 0.8 and again score: 8/10", 0.8),
        ("yes, score: 0.2", 0.2),
        ("score: 0.9\n- 2 small issues", 0.9),  # a list item, not a range
        ("yes; underscore: 7", 1.0),  # `underscore:` is not a `score:` label
        ("yes; subscore: 7", 1.0),  # nor `subscore:`
        ("final_score: 0.8", 0.8),  # `_` joins words, as a space does
        ("**Score:** 0.8", 0.8),  # Markdown emphasis around the label
        ("score: **0.8**", 0.8),  # and around the number
        ("__score__: `0.8`", 0.8),
        ("**1**", 1.0),
        ("score: 1e-999999999", 0.0),  # exact, and 10**-999999999 not computed
    ],
)
def test_parse_score_reads_each_notation(reply, expected):
    assert parse_score(reply) == expected


@pytest.mark.parametrize(
    "reply, match",
    [
        ("score: 0,8", "not one number"),  # the reported input: it read 0.0
        ("score: 0.5.3", "not one number"),
        ("score: 8/10/2", "not one number"),
        ("score: 0.8-0.9", "not one number"),
        ("score: 0.8 – 0.9", "not one number"),
        ("score: 1_000", "not one number"),
        ("score: 1%-2%", "not one number"),  # a range of percents, not 1
        ("yes, score: 0,8", "not one number"),  # not the verdict instead
        ("0,8", "could not parse"),
        ("score: -0.2", r"outside \[0, 1\]"),
        ("score: 1e999999999", r"outside \[0, 1\]"),
        ("score: 0.8, final score: 0.9", "different scores"),
        ("score: 0.8, final score: 0.8000001", "different scores"),
        ("1. The answer is wrong", "ambiguous"),  # a numbered list, not 1.0
        # Labelled scores that differ, `x_score:` ones too.
        ("relevance_score: 0.3, fluency_score: 0.9", "different scores"),
        ("score: 0.3, final_score: 0.9", "different scores"),
        # A reply it cannot read says how to read it.
        ("hmm, maybe?", r"`parse=`"),
        ("subscore: 0.5", r"`parse=`"),
    ],
)
def test_parse_score_refuses_a_number_it_cannot_read_whole(reply, match):
    with pytest.raises(ValueError, match=match):
        parse_score(reply)


# --- compare_llms: a failing metric -------------------------------------------


class _TwoArgError(Exception):
    def __init__(self, code, detail):
        super().__init__(code, detail)


def _undecodable():
    return UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")


# Exceptions a metric may raise, several with constructors that do not take a
# single message (UnicodeDecodeError takes five arguments).
_FAILURES = st.sampled_from(
    [
        lambda: ValueError("bad output"),
        lambda: KeyError("missing"),
        lambda: ZeroDivisionError("empty"),
        lambda: OSError(2, "No such file"),
        _undecodable,
        lambda: _TwoArgError(3, "detail"),
    ]
)
# (number of items, index of the item the metric fails on)
_ITEMS_AND_FAILURE = st.integers(1, 5).flatmap(
    lambda n: st.tuples(st.just(n), st.integers(0, n - 1))
)


@settings(deadline=None)
@given(
    make=_FAILURES,
    items=_ITEMS_AND_FAILURE,
    name=st.sampled_from([None, "judge", "exact"]),
)
@example(make=_undecodable, items=(2, 1), name=None)
def test_a_failing_metric_is_reported_with_its_name_and_example(make, items, name):
    """Whatever a metric raises, ``compare_llms`` re-raises an error naming the
    metric and the example it failed on, chained from the original exception,
    rather than failing to rebuild the exception.

    Regression: 0.10.1 (2aa2ff1, #147): the re-raise called the exception's
    type with one message, so an exception with a multi-argument constructor
    (UnicodeDecodeError) surfaced as an unrelated TypeError."""
    n_items, fail_at = items
    raised = []

    def metric(out, ref):
        if out == f"q{fail_at}":
            raised.append(make())
            raise raised[-1]
        return 1.0

    with pytest.raises(Exception) as err:
        compare_llms(
            {"a": lambda inputs, seed: list(inputs)},
            [f"q{i}" for i in range(n_items)],
            metric if name is None else {name: metric},
            seeds=[0, 1],
            item_bootstrap=0,
        )
    original = raised[0]
    assert err.value.__cause__ is original
    assert isinstance(err.value, (type(original), RuntimeError))
    assert f"metric {name or 'score'!r} failed on example {fail_at}" in str(err.value)


# --- The Inspect AI adapter ---------------------------------------------------


def _log(model, rows):
    """``rows``: ``(sample_id, epoch, scores)`` -> a duck-typed Inspect EvalLog."""
    samples = [
        types.SimpleNamespace(id=sid, epoch=ep, scores=scores)
        for sid, ep, scores in rows
    ]
    return types.SimpleNamespace(
        eval=types.SimpleNamespace(model=model), samples=samples
    )


def _scored(value):
    return {"accuracy": types.SimpleNamespace(value=value)}


def _value(model: int, sid: int, epoch: int) -> float:
    return float(1000 * model + 10 * sid + epoch)


@settings(deadline=None)
@given(
    ids=st.sets(st.integers(0, 500), min_size=1, max_size=25),
    n_models=st.integers(2, 3),
    epochs=st.integers(1, 2),
    rnd=st.randoms(),
)
@example(ids=set(range(1, 13)), n_models=2, epochs=1, rnd=random.Random(0))
def test_inspect_sample_ids_come_back_in_their_own_order_and_aligned(
    ids, n_models, epochs, rnd
):
    """Integer Inspect sample ids come back in ascending numeric order, however
    each log lists its samples, and every model's score for an id sits in that
    id's column.

    Regression: 0.14.1 (3e1b63a, #195): ids were sorted as strings, giving
    1, 10, 11, ... 2, 20, a trap for anyone lining `clusters=` up against
    their own ascending order."""
    logs = []
    for m in range(n_models):
        rows = [
            (sid, ep, _scored(_value(m, sid, ep)))
            for sid in ids
            for ep in range(1, epochs + 1)
        ]
        rnd.shuffle(rows)  # each log lists its samples in its own order
        logs.append(_log(f"model/{m}", rows))
    scores, question_ids = adapter.scores_from_logs(logs)
    assert question_ids == sorted(ids)
    for m in range(n_models):
        assert scores[f"model/{m}"].tolist() == [
            [_value(m, sid, ep) for sid in question_ids] for ep in range(1, epochs + 1)
        ]


# (number of scored samples, index the unscored one is inserted at)
_SAMPLES_AND_ERRORED = st.integers(1, 6).flatmap(
    lambda n: st.tuples(st.just(n), st.integers(0, n))
)


@settings(deadline=None)
@given(
    samples=_SAMPLES_AND_ERRORED,
    empty=st.sampled_from([None, {}]),
    scorer=st.sampled_from([None, "accuracy"]),
)
@example(samples=(1, 1), empty={}, scorer=None)
def test_an_errored_inspect_sample_is_reported_as_unscored(samples, empty, scorer):
    """A sample with no scores, wherever it sits in the log and whether its
    scores read back as ``None`` or as ``{}`` (what Inspect writes for a sample
    that errored), is refused as unscored, not as a scorer problem.

    Regression: 0.14.1 (3e1b63a, #195): only `None` was caught, so a real
    errored sample (`scores={}`) produced "pass scorer=<name>" instead."""
    n_items, bad = samples
    rows = [(i, 1, _scored(1.0)) for i in range(n_items)]
    rows.insert(bad, (n_items, 1, empty))
    with pytest.raises(ValueError, match="no scores"):
        adapter.scores_from_logs([_log("model/a", rows)], scorer=scorer)
