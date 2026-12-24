# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Metric batteries (classification, segmentation, regression), delegated to
torchmetrics. Metrics of any other domain go in a `Task` of the user's own."""

from __future__ import annotations

import warnings

import torch
from torchmetrics import Metric
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassCalibrationError,
    MulticlassF1Score,
    MulticlassJaccardIndex,
    MulticlassPrecision,
    MulticlassRecall,
)
from torchmetrics.regression import (
    MeanAbsoluteError,
    MeanSquaredError,
    PearsonCorrCoef,
    R2Score,
    SpearmanCorrCoef,
)

#: What torchmetrics warns, computing a class's ROC curve, when the targets
#: hold no sample of the class or no other: `_DefinedClassAUROC` leaves such
#: a class out of its average, so the zero these say it scores is not used.
_UNDEFINED_ROC = ("No positive samples in targets", "No negative samples in targets")


class _DefinedClassAUROC(MulticlassAUROC):
    """Multiclass one-vs-rest AUROC, macro-averaged over the classes whose
    AUROC is defined: those the targets hold at least one sample of, and at
    least one sample of another class (``ignore_index``'s samples left out).
    NaN when no class is (the targets hold a single class).

    torchmetrics' ``MulticlassAUROC`` scores a class with no positive sample
    0 and averages it in, so a perfect classifier on an eval set missing one
    of three classes scored 0.67, scaled by the share of classes present,
    while the battery's macro f1, precision and recall leave such a class
    out and scored 1.0 (scikit-learn refuses the case). The other classes'
    AUROC is torchmetrics' own."""

    def __init__(self, num_classes: int, ignore_index: int | None = None, **kwargs):
        super().__init__(
            num_classes=num_classes, average=None, ignore_index=ignore_index, **kwargs
        )
        # Each class's samples among the targets, summed across processes.
        self.add_state(
            "class_counts",
            default=torch.zeros(num_classes, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        super().update(preds, target)  # validates the target's class ids
        kept = target.reshape(-1)
        if self.ignore_index is not None:
            kept = kept[kept != self.ignore_index]
        self.class_counts += torch.bincount(kept.long(), minlength=self.num_classes)

    def compute(self) -> torch.Tensor:
        with warnings.catch_warnings():
            for message in _UNDEFINED_ROC:
                warnings.filterwarnings("ignore", message=message)
            per_class = super().compute()
        counts = self.class_counts
        defined = (counts > 0) & (counts < counts.sum())
        if not bool(defined.any()):
            return torch.tensor(float("nan"), device=per_class.device)
        return per_class[defined].mean()


def classification_battery(
    num_classes: int, ignore_index: int | None = None
) -> dict[str, Metric]:
    """The standard multiclass classification battery. Every metric leaves
    out the samples whose target is ``ignore_index`` (a void or unlabeled
    class), as it would score the rest alone. ``auroc`` is the one-vs-rest
    AUROC averaged over the classes the targets hold alongside another (a
    class absent from the eval targets has none to rank), as macro ``f1``,
    ``precision`` and ``recall`` leave out a class nothing is of; NaN when
    the targets hold a single class."""
    # Each of the six takes `ignore_index` (AUROC and ECE too, since
    # torchmetrics 0.11, below the >= 1.0 floor). It was once accepted and
    # not applied, with a warning that said AUROC and ECE could not take it.
    kw = {"num_classes": num_classes, "ignore_index": ignore_index}
    return {
        "accuracy": MulticlassAccuracy(average="micro", **kw),
        "f1": MulticlassF1Score(average="macro", **kw),
        "precision": MulticlassPrecision(average="macro", **kw),
        "recall": MulticlassRecall(average="macro", **kw),
        "auroc": _DefinedClassAUROC(**kw),
        "ece": MulticlassCalibrationError(**kw),
    }


def segmentation_battery(
    num_classes: int, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Semantic-segmentation battery over per-pixel class labels. ``dice`` is the
    macro F1 (the Dice coefficient); all metrics are confusion-matrix based, so
    streaming evaluation uses O(C^2) memory."""
    return {
        "miou": MulticlassJaccardIndex(num_classes, ignore_index=ignore_index),
        "dice": MulticlassF1Score(
            num_classes, average="macro", ignore_index=ignore_index
        ),
        "pixel_acc": MulticlassAccuracy(
            num_classes, average="micro", ignore_index=ignore_index
        ),
        "precision": MulticlassPrecision(
            num_classes, average="macro", ignore_index=ignore_index
        ),
        "recall": MulticlassRecall(
            num_classes, average="macro", ignore_index=ignore_index
        ),
    }


def regression_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Scalar-regression battery. ``num_classes``/``ignore_index`` are accepted for
    the uniform task interface but unused. This is a SINGLE-TARGET battery:
    predictions and targets are continuous tensors of shape ``(N,)`` or ``(N, 1)``.
    Multi-output targets ``(N, D>1)`` are not supported here; ``pearson``/
    ``spearman`` are built with ``num_outputs=1`` and raise on ``D>1``; use a custom
    Task with ``num_outputs=D`` for multi-output regression."""
    return {
        "mse": MeanSquaredError(),
        "mae": MeanAbsoluteError(),
        "rmse": MeanSquaredError(squared=False),
        "r2": R2Score(),
        "pearson": PearsonCorrCoef(),
        "spearman": SpearmanCorrCoef(),
    }
