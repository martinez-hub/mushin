# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of the ``compare`` facades.

The bugs here lived in what ``mushin.benchmark.compare`` (and
``mushin.llm.compare_llms``) do around the statistics: the warning they surface,
the arguments they check before evaluating anything, the probability routing of
a custom battery, and moving batches to a device. The statistics themselves are
in ``test_regressions_stats.py``.
"""

from __future__ import annotations

import functools
import tempfile
import warnings
from collections import namedtuple
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

# The evaluation layer is the optional `eval` extra; skip, as
# tests/test_benchmark/ does, without it. The probe is scipy: pytorch-lightning,
# a core dependency, brings torchmetrics.
pytest.importorskip("scipy", reason="needs the eval extra: pip install mushin-py[eval]")

import torch
import torchmetrics
from torch.utils.data import DataLoader, TensorDataset

from mushin.benchmark import Task, compare
from mushin.benchmark._inference import _to_device
from mushin.benchmark._stats import available_corrections, available_tests
from mushin.llm import compare_llms

TESTS = available_tests()
CORRECTIONS = available_corrections()
RANK_TESTS = ("wilcoxon", "mannwhitney")


def _quietly(fn, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _with_warnings(fn, *args, **kwargs):
    """``(result, [warning message, ...])`` of one call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught]


def _best_case(n_methods: int, n_seeds: int) -> np.ndarray:
    """Scores as separated as a rank test can see: every pair's paired
    differences are distinct and of one sign, and the ranges do not overlap."""
    i = np.arange(n_methods, dtype=float)[:, None]
    s = np.arange(n_seeds, dtype=float)[None, :]
    return i * 1000.0 + (s + 1.0) * (i + 1.0)


# `compare` evaluates torch models on data. A model whose every prediction is
# one number, scored by a metric that averages predictions, makes the facade
# see exactly the (method, seed) scores a test chooses.


class _Valued(torch.nn.Module):
    def __init__(self, value: float):
        super().__init__()
        # float64: the integer scores the tests choose survive exactly.
        self.register_buffer("value", torch.tensor(float(value), dtype=torch.float64))
        self.calls = 0

    def forward(self, x):
        self.calls += 1
        return self.value.expand(x.shape[0])


class _MeanPrediction(torchmetrics.Metric):
    def __init__(self):
        super().__init__()
        self.add_state("total", torch.tensor(0.0, dtype=torch.float64), "sum")
        self.add_state("count", torch.tensor(0), "sum")

    def update(self, preds, target):
        self.total += preds.sum()
        self.count += preds.numel()

    def compute(self):
        return self.total / self.count


def _passthrough(model, x):
    out = model(x)
    return out, out


_VALUED = Task(
    battery=lambda *a, **k: {"score": _MeanPrediction()},
    predict_fn=_passthrough,
    requires_num_classes=False,
)
_LOADER = DataLoader(TensorDataset(torch.zeros(4, 1), torch.zeros(4)), batch_size=2)


def _valued_models(scores: np.ndarray, methods) -> dict[str, list[_Valued]]:
    return {m: [_Valued(v) for v in row] for m, row in zip(methods, scores)}


@settings(deadline=None)
@given(
    test=st.sampled_from(TESTS),
    n_seeds=st.integers(2, 12),
    alpha=st.floats(1e-3, 0.5),
)
@example(test="wilcoxon", n_seeds=5, alpha=0.05)
@example(test="wilcoxon", n_seeds=3, alpha=0.05)
def test_compare_warns_exactly_when_the_test_cannot_reach_alpha(test, n_seeds, alpha):
    """Comparing two methods through ``compare``, a rank test warns that it
    cannot reach ``alpha`` exactly when even perfectly separated methods are not
    significant at that seed count; a parametric test, whose p-value has no
    floor, never warns.

    Regression: 0.2.0 (6495941, #25): only `Study` judged the seed count, so
    `compare` silently reported Wilcoxon at <= 5 seeds as never significant."""
    result, messages = _with_warnings(
        compare,
        _valued_models(_best_case(2, n_seeds), ["low", "high"]),
        _LOADER,
        _VALUED,
        test=test,
        alpha=alpha,
    )
    warned = any("cannot reach alpha" in m for m in messages)
    if test in RANK_TESTS:
        assert warned == (not result.comparisons["significant"].any())
    else:
        assert not warned


@st.composite
def _bad_test_or_correction(draw):
    """A ``(test, correction)`` pair with at least one unknown name."""
    unknown = st.text(max_size=12)
    test = draw(st.sampled_from(TESTS) | unknown.filter(lambda t: t not in TESTS))
    correction = draw(
        st.sampled_from(CORRECTIONS) | unknown.filter(lambda c: c not in CORRECTIONS)
    )
    assume(test not in TESTS or correction not in CORRECTIONS)
    return test, correction


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(names=_bad_test_or_correction())
@example(names=("wilcoxon", "holmes"))
@example(names=("wilcoxn", "holm"))
def test_an_unknown_test_or_correction_is_refused_before_any_evaluation(
    tmp_path, names
):
    """``compare`` and ``compare_llms`` refuse an unknown test or correction
    with a ``ValueError`` before running a single model or system call (or
    writing the output cache).

    Regression: 0.10.0 (313bed0, #118): `compare` evaluated every model, and
    `compare_llms` called every system, before a typo'd correction (or test,
    for `compare`) was rejected."""
    test, correction = names
    models = _valued_models(_best_case(2, 3), ["a", "b"])
    with pytest.raises(ValueError, match="unknown (test|correction)"):
        compare(models, _LOADER, _VALUED, test=test, correction=correction)
    assert all(m.calls == 0 for ms in models.values() for m in ms)

    calls = []

    def system(inputs, seed):
        calls.append(seed)
        return list(inputs)

    # A fresh directory per example: the cache must not exist afterwards.
    cache = Path(tempfile.mkdtemp(dir=tmp_path)) / "cache"
    with pytest.raises(ValueError, match="unknown (test|correction)"):
        compare_llms(
            {"s": system, "t": system},
            ["q1", "q2"],
            lambda out, ref: 1.0,
            seeds=[0, 1, 2],
            test=test,
            correction=correction,
            cache=cache,
        )
    assert calls == []
    assert not cache.exists()


class _RoutingSpy(torchmetrics.Metric):
    """Records whether each update received probabilities or hard predictions."""

    def __init__(self):
        super().__init__()
        self.add_state("n", torch.tensor(0), "sum")
        self.fed: list[str] = []

    def update(self, preds, target):
        self.fed.append("probs" if preds.is_floating_point() else "preds")
        self.n += 1

    def compute(self):
        return torch.tensor(0.5)


# The classification task's probability metrics (auroc, ece) and others.
ROUTING_POOL = ("auroc", "ece", "acc", "brier", "f1")


@settings(deadline=None)
@given(
    battery=st.sets(st.sampled_from(ROUTING_POOL), min_size=1),
    prob_metrics=st.none() | st.sets(st.sampled_from(ROUTING_POOL)),
)
@example(battery={"auroc"}, prob_metrics=None)
@example(battery={"acc"}, prob_metrics={"brier"})
def test_a_custom_battery_routes_probabilities_only_where_prob_metrics_says(
    battery, prob_metrics
):
    """With a custom ``metrics=`` battery, exactly the entries named in
    ``prob_metrics`` (none when it is ``None``) receive probabilities, whatever
    the task routes for its own battery; a ``prob_metrics`` name outside the
    battery is refused before any evaluation.

    Regression: 0.9.0 (78e8386, #109): a custom battery inherited the task's
    `prob_metrics`, feeding a custom metric named like the task's (`auroc`) the
    wrong input with no error, and an unknown name was silently ignored."""
    # The inputs' values do not matter, only what each metric is fed.
    g = torch.Generator().manual_seed(0)
    x, y = torch.randn(8, 4, generator=g), torch.randint(0, 3, (8,), generator=g)
    data = DataLoader(TensorDataset(x, y), batch_size=4)
    spies = {name: _RoutingSpy() for name in sorted(battery)}
    run = functools.partial(
        _quietly,
        compare,
        {"m": [torch.nn.Linear(4, 3)]},
        data,
        "classification",
        num_classes=3,
        metrics=spies,
        prob_metrics=prob_metrics,
    )
    if prob_metrics is not None and not prob_metrics <= battery:
        with pytest.raises(ValueError, match="prob_metrics"):
            run()
        assert all(spy.fed == [] for spy in spies.values())
        return
    run()
    for name, spy in spies.items():
        expected = "probs" if name in (prob_metrics or ()) else "preds"
        assert spy.fed and set(spy.fed) == {expected}, name


_Pair = namedtuple("_Pair", ["x", "y"])

_LEAF = (
    st.lists(st.floats(-1e3, 1e3), max_size=3).map(torch.tensor)
    | st.integers()
    | st.text(max_size=3)
    | st.none()
)
_BATCH = st.recursive(
    _LEAF,
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.lists(inner, max_size=3).map(tuple)
        | st.dictionaries(st.text(max_size=3), inner, max_size=3)
        | st.builds(_Pair, inner, inner)
    ),
    max_leaves=10,
)


def _assert_same_batch(out, ref) -> None:
    assert type(out) is type(ref)
    if isinstance(ref, torch.Tensor):
        assert out.device.type == "cpu" and torch.equal(out, ref)
    elif isinstance(ref, dict):
        assert list(out) == list(ref)
        for key in ref:
            _assert_same_batch(out[key], ref[key])
    elif isinstance(ref, (list, tuple)):
        assert len(out) == len(ref)
        for o, r in zip(out, ref):
            _assert_same_batch(o, r)
    else:
        assert out == ref


@settings(deadline=None)
@given(batch=_BATCH)
@example(batch=_Pair(torch.tensor([1.0]), [torch.tensor([2.0]), "label"]))
def test_moving_a_batch_to_a_device_keeps_its_structure(batch):
    """Moving a batch to a device keeps every container's type (namedtuples
    included), keys and order, and every tensor's values.

    Regression: 0.4.0 (cf10162, #49): `_to_device` rebuilt a namedtuple from a
    generator, raising TypeError for any namedtuple batch element."""
    _assert_same_batch(_to_device(batch, torch.device("cpu")), batch)
