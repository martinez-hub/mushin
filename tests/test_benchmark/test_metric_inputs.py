# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What a battery's metrics are fed, said where it changes their value.

A custom ``metrics=`` battery routes no metric to probabilities unless
``prob_metrics=`` names it. A probability metric left out raised an error
that named neither (multiclass AUROC: a shape error), or, for
``BinaryAUROC``, computed from the 0/1 labels, with no word. The error now
says why, and ``BinaryAUROC`` warns.
"""

from __future__ import annotations

import warnings

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset
from torchmetrics.classification import BinaryAUROC, MulticlassAUROC

from mushin.benchmark import compare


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
