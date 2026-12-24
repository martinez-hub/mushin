# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Registry mapping a task name to its battery, predict_fn, and prob-metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from torchmetrics import Metric

from ._inference import PredictFn, UpdateFn
from ._metrics import (
    classification_battery,
    regression_battery,
    segmentation_battery,
)
from ._predict import (
    default_classification_predict_fn,
    default_passthrough_predict_fn,
    default_segmentation_predict_fn,
)


@dataclass(frozen=True)
class Task:
    """A reusable evaluation task, registered under a name that ``compare(task=...)``
    accepts.

    Attributes
    ----------
    battery : Callable[..., dict[str, Metric]]
        Builds the task's metric collection (one of the battery factories).
    predict_fn : PredictFn
        Extracts ``(predictions, probabilities)`` from a model and a batch.
    prob_metrics : frozenset[str]
        The metric names that consume probabilities rather than predictions.
    requires_num_classes : bool
        Whether the battery needs ``num_classes`` (classification and
        segmentation do; regression does not).
    description : str
        Shown by ``list_tasks``.
    update_fn : UpdateFn | None
        Replaces the default metric update, ``metric.update(preds, target)``,
        when the battery takes other arguments (torchmetrics' retrieval
        metrics take each query's ``indexes``). Forwarded even when
        ``metrics=`` overrides the battery.
    """

    battery: Callable[..., dict[str, Metric]]
    predict_fn: PredictFn
    prob_metrics: frozenset[str] = frozenset()
    requires_num_classes: bool = True
    description: str = ""
    update_fn: UpdateFn | None = None


_TASKS: dict[str, Task] = {
    "classification": Task(
        classification_battery,
        default_classification_predict_fn,
        frozenset({"auroc", "ece"}),
        description="Multiclass classification (accuracy, f1, precision, "
        "recall, auroc, ece).",
    ),
    "segmentation": Task(
        segmentation_battery,
        default_segmentation_predict_fn,
        frozenset(),
        description="Semantic segmentation (miou, dice, pixel_acc, precision, recall).",
    ),
    "regression": Task(
        regression_battery,
        default_passthrough_predict_fn,
        frozenset(),
        requires_num_classes=False,
        description="Scalar regression (mse, mae, rmse, r2, pearson, spearman).",
    ),
}


def register_task(name: str, task: Task, *, overwrite: bool = False) -> None:
    """Register ``task`` under ``name`` so ``compare(task=name)`` can look it
    up (and the deprecated ``Study(task=name)``). Set ``overwrite=True`` to
    replace an existing entry."""
    if not isinstance(name, str) or not name:
        raise ValueError("`name` must be a non-empty string")
    if not isinstance(task, Task):
        raise TypeError(f"`task` must be a Task, got {type(task).__name__}")
    if name in _TASKS and not overwrite:
        raise ValueError(
            f"task {name!r} is already registered; pass overwrite=True to replace it"
        )
    _TASKS[name] = task


def get_task(task: str) -> Task:
    """Look up a registered task by name."""
    if task not in _TASKS:
        raise ValueError(
            f"task={task!r} is not a registered task; choose from "
            f"{sorted(_TASKS)} or register it with register_task(...)"
        )
    return _TASKS[task]


def list_tasks() -> dict[str, str]:
    """Return ``{name: description}`` for every registered task, name-sorted."""
    return {name: _TASKS[name].description for name in sorted(_TASKS)}
