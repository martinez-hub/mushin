# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What a battery's metrics are fed, said where it changes their value.

Two cases computed a value other than the one asked for, with no word:

* torchmetrics 1.8.1 and later count a retrieval candidate scored 0 or below
  as not retrieved, so a model that ranks by a negative distance or a cosine
  similarity got a MAP and MRR other than its ranking's (0, where every
  score is negative). ``compare`` now warns, once per battery.
* A custom ``metrics=`` battery routes no metric to probabilities unless
  ``prob_metrics=`` names it. A probability metric left out raised an error
  that named neither (multiclass AUROC: a shape error), or, for
  ``BinaryAUROC``, computed from the 0/1 labels. The error now says why,
  and ``BinaryAUROC`` warns.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchmetrics.classification import BinaryAUROC, MulticlassAUROC
from torchmetrics.retrieval import (
    RetrievalMAP,
    RetrievalMRR,
    RetrievalNormalizedDCG,
    RetrievalPrecision,
    RetrievalRecall,
)

from mushin.benchmark import _metrics as metrics_module
from mushin.benchmark import compare, retrieval_battery
from mushin.benchmark._metrics import _drops_non_positive, retrieval_update

_DROPPED = ["retrieval_map", "mrr", "precision", "recall"]
#: The map the warning recommends, as it quotes it: the tests run this text.
_ABOVE_0 = "torch.where(s >= 0, 1 + s, 1 / (1 - s))"


class _Queries(Dataset):
    """Two queries of three candidates, every score above 0. Query 0's
    relevant candidate is ranked first, query 1's second."""

    def __len__(self):
        return 1

    def __getitem__(self, _i):
        scores = torch.tensor([0.9, 0.5, 0.1, 0.8, 0.6, 0.2])
        relevance = torch.tensor([1, 0, 0, 0, 1, 0])
        indexes = torch.tensor([0, 0, 0, 1, 1, 1])
        return scores, (relevance, indexes)


def _loader():
    return DataLoader(_Queries(), batch_size=1, collate_fn=lambda b: b[0])


class _Shift(torch.nn.Module):
    """The same ranking, every score moved by ``by``."""

    def __init__(self, by: float):
        super().__init__()
        self.by = by

    def forward(self, scores):
        return scores + self.by


def _retrieval_warnings(record) -> list[str]:
    return [str(w.message) for w in record if str(w.message).startswith("retrieval:")]


def _value(result, metric, method):
    return float(result.data[metric].sel({"method": method}).isel(seed=0))


def test_the_probe_agrees_with_the_metrics_compare_runs():
    """`_drops_non_positive` asks torchmetrics' functions; each class must
    compute as its function does, or the warning would name the wrong
    metrics."""
    scores = torch.tensor([1.0, 0.0])
    relevant = torch.tensor([False, True])
    indexes = torch.tensor([0, 0])
    dropping = _drops_non_positive()
    for cls in (RetrievalMAP, RetrievalMRR, RetrievalPrecision, RetrievalRecall):
        metric = cls()
        metric.update(scores, relevant, indexes=indexes)
        assert (float(metric.compute()) == 0) == (cls in dropping), cls
    assert RetrievalNormalizedDCG not in dropping


def test_scores_at_or_below_0_warn_once_per_compare_naming_what_changes():
    """Every score of the shifted model is negative. Its ranking is the
    identity's, so on a torchmetrics that ranks every candidate its MAP is
    the identity's; on one that drops them, it is 0, and compare says so."""
    methods = {
        "identity": [torch.nn.Identity() for _ in range(3)],
        "shifted": [_Shift(-1.0) for _ in range(3)],
    }
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compare(methods, data=_loader(), task="retrieval")
    said = _retrieval_warnings(record)
    if not _drops_non_positive():
        assert said == []
        for metric in _DROPPED + ["ndcg"]:
            assert _value(result, metric, "shifted") == _value(
                result, metric, "identity"
            )
        return
    (message,) = said  # once, not once per seed or batch
    assert message.startswith("retrieval: a model scored 6 of 6 candidates")
    assert ", ".join(map(repr, _DROPPED)) in message
    assert "ndcg" not in message
    assert f"`{_ABOVE_0}`" in message
    for metric in _DROPPED:
        assert _value(result, metric, "shifted") == 0
    assert _value(result, "ndcg", "shifted") == _value(result, "ndcg", "identity")

    # A second compare has a battery of its own: it warns again.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        compare({"shifted": [_Shift(-1.0)]}, data=_loader(), task="retrieval")
    assert len(_retrieval_warnings(record)) == 1


def test_scores_above_0_rank_alike_under_every_torchmetrics():
    """`exp` keeps the order and scores every candidate above 0: no warning,
    and the values of the ranking."""
    methods = {
        "identity": [torch.nn.Identity()],
        "exp": [torch.nn.Sequential(_Shift(-1.0), _Exp())],
    }
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compare(methods, data=_loader(), task="retrieval")
    assert _retrieval_warnings(record) == []
    for metric in _DROPPED + ["ndcg"]:
        assert _value(result, metric, "exp") == _value(result, metric, "identity")
    assert _value(result, "retrieval_map", "identity") == pytest.approx(0.75)
    assert _value(result, "precision", "identity") == pytest.approx(1 / 3)
    assert _value(result, "recall", "identity") == 1


class _Exp(torch.nn.Module):
    def forward(self, scores):
        return scores.exp()


class _AboveZero(torch.nn.Module):
    """The map the warning recommends, run from the text it quotes."""

    def forward(self, scores):
        return eval(_ABOVE_0, {"torch": torch}, {"s": scores})


@pytest.mark.parametrize("by", [-1000.0, 100.0])
def test_the_recommended_map_keeps_a_ranking_exp_loses(by):
    """`exp` keeps a ranking only while every score is between about -87 and
    88 in float32: a negative distance of 1000 underflows to 0 and a logit of
    100 overflows to inf, so the candidates tie. The map the warning
    recommends keeps the ranking at either scale, with every score above 0.

    Regression: the warning recommended `scores.exp()`, which turned such a
    ranking into ties."""
    shifted = torch.tensor([0.9, 0.5, 0.1]) + by
    assert len(set(shifted.exp().tolist())) == 1  # exp ties all three
    mapped = _AboveZero()(shifted)
    assert bool((mapped > 0).all())
    assert torch.equal(mapped.argsort(), shifted.argsort())

    methods = {
        "identity": [torch.nn.Identity()],
        "mapped": [torch.nn.Sequential(_Shift(by), _AboveZero())],
    }
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = compare(methods, data=_loader(), task="retrieval")
    assert _retrieval_warnings(record) == []
    for metric in _DROPPED + ["ndcg"]:
        assert _value(result, metric, "mapped") == _value(result, metric, "identity")


def test_the_warning_mechanics_where_torchmetrics_drops_them(monkeypatch):
    """Run on every torchmetrics, the floor's included, by standing in for
    the probe: one warning per battery, naming only its metrics that drop
    such a score, and none for a battery with none of them."""
    monkeypatch.setattr(
        metrics_module, "_drops_non_positive", lambda: (RetrievalMAP, RetrievalMRR)
    )
    negative = torch.tensor([-0.5, 0.2, 0.1])
    target = (torch.tensor([1, 0, 0]), torch.tensor([0, 0, 0]))
    battery = retrieval_battery()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        retrieval_update(battery, torch.tensor([0.5, 0.2, 0.1]), None, target)
        assert _retrieval_warnings(record) == []  # nothing at or below 0 yet
        retrieval_update(battery, negative, None, target)
        retrieval_update(battery, negative, None, target)
    (message,) = _retrieval_warnings(record)
    assert message.startswith("retrieval: a model scored 1 of 3 candidates")
    assert "in 'retrieval_map', 'mrr' a relevant candidate" in message

    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        retrieval_update({"ndcg": RetrievalNormalizedDCG()}, negative, None, target)
        retrieval_update(retrieval_battery(), torch.zeros(3), None, target)
    assert len(_retrieval_warnings(record)) == 1  # 0 counts; ndcg alone does not


# Probability metrics given hard predictions ----------------------------------


class _Logits(torch.nn.Module):
    """Three-class logits that put the label first, for every input."""

    def forward(self, x):
        return torch.nn.functional.one_hot(x[:, 0].long(), 3).float() * 4.0


def _classes():
    x = torch.tensor([[0.0], [1.0], [2.0], [1.0], [0.0], [2.0]])
    y = x[:, 0].long()
    return DataLoader(TensorDataset(x, y), batch_size=3)


def test_a_probability_metric_given_hard_predictions_says_why_it_raised():
    """Regression: the error was torchmetrics' alone, "Expected `preds` to
    have one more dimension than `target`", naming neither cause nor fix."""
    with pytest.raises(ValueError, match="one more dimension") as raised:
        compare(
            {"m": [_Logits()]},
            data=_classes(),
            task="classification",
            metrics={"auroc": MulticlassAUROC(num_classes=3)},
        )
    (note,) = raised.value.__notes__
    assert "gave 'auroc' hard predictions (class indices)" in note
    assert "name it there" in note

    result = compare(
        {"m": [_Logits()]},
        data=_classes(),
        task="classification",
        metrics={"auroc": MulticlassAUROC(num_classes=3)},
        prob_metrics=frozenset({"auroc"}),
    )
    assert float(result.data["auroc"].isel(seed=0).squeeze()) == 1.0


def test_an_error_of_a_metric_given_probabilities_gets_no_note():
    class _Refuses(MulticlassAUROC):
        def update(self, preds, target):
            raise RuntimeError("its own error")

    with pytest.raises(RuntimeError, match="its own error") as raised:
        compare(
            {"m": [_Logits()]},
            data=_classes(),
            task="classification",
            metrics={"auroc": _Refuses(num_classes=3)},
            prob_metrics=frozenset({"auroc"}),
        )
    assert not getattr(raised.value, "__notes__", [])


def _binary():
    x = torch.tensor([[0.0], [1.0], [1.0], [0.0], [1.0], [0.0]])
    return DataLoader(TensorDataset(x, x[:, 0].long()), batch_size=3)


class _Binary(torch.nn.Module):
    """Two-class logits with the right class ahead, by varying margins."""

    def forward(self, x):
        margin = torch.arange(1, len(x) + 1, dtype=torch.float32)
        sign = x[:, 0] * 2 - 1
        return torch.stack([-sign * margin, sign * margin], dim=1)


def _positive_class(model, x):
    logits = model(x)
    return logits.argmax(dim=1), logits.softmax(dim=1)[:, 1]


def test_binary_auroc_given_hard_predictions_warns_once_per_compare():
    """Regression: torchmetrics' BinaryAUROC takes the class indices and
    computes from the 0/1 labels, so the value was not the model's, with no
    word."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        compare(
            {"m": [_Binary() for _ in range(3)]},
            data=_binary(),
            task="classification",
            predict_fn=_positive_class,
            metrics={"auroc": BinaryAUROC()},
        )
    said = [str(w.message) for w in record if "ranks or calibrates" in str(w.message)]
    assert said == [
        "'auroc' (BinaryAUROC) ranks or calibrates scores, but mushin gave it "
        "hard predictions (class indices), as it is not in `prob_metrics=`: its "
        "value is that of the labels, not of the model's scores. Name it in "
        "`prob_metrics=` (a custom `metrics=` battery has none unless it names "
        "them), with a `predict_fn` whose probabilities have the shape it takes."
    ]


@pytest.mark.parametrize(
    "case",
    ["named in prob_metrics", "the task's own battery", "a passthrough task"],
)
def test_metrics_fed_as_they_take_do_not_warn(case):
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        if case == "named in prob_metrics":
            compare(
                {"m": [_Binary()]},
                data=_binary(),
                task="classification",
                predict_fn=_positive_class,
                metrics={"auroc": BinaryAUROC()},
                prob_metrics=frozenset({"auroc"}),
            )
        elif case == "the task's own battery":
            compare(
                {"m": [_Logits()]},
                data=_classes(),
                task="classification",
                num_classes=3,
            )
        else:
            # The passthrough predict function gives no probabilities: the
            # model's output is the score, fed as `preds`.
            scores = torch.tensor([0.1, 0.9, 0.8, 0.3])
            labels = torch.tensor([0, 1, 1, 0])
            compare(
                {"m": [torch.nn.Identity()]},
                data=DataLoader(TensorDataset(scores, labels), batch_size=4),
                task="regression",
                metrics={"auroc": BinaryAUROC()},
            )
    assert [w for w in record if "ranks or calibrates" in str(w.message)] == []
