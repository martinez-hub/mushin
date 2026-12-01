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
import string
import types

import inspect_ai_compare as adapter
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

# mushin.llm is the optional `eval` extra; skip, as tests/test_llm/ does,
# without it. The probe is scipy: pytorch-lightning, a core dependency, brings
# torchmetrics. (The adapter itself needs only numpy.)
pytest.importorskip("scipy", reason="needs the eval extra: pip install mushin-py[eval]")

from mushin.llm import compare_llms
from mushin.llm._judge import parse_score

# --- parse_score --------------------------------------------------------------

# Prose after the number: it starts with a letter (so it cannot extend the
# number into a decimal or a fraction) and never states a `score:` itself.
_PROSE = st.builds(
    str.__add__,
    st.text(string.ascii_letters, min_size=1, max_size=1),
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
