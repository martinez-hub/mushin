# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The ``compare`` facade: evaluate methods on a task battery and report significance."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Sequence, Sized

import torch

from ._aggregate import check_method_names, check_metric_names, to_dataset
from ._inference import PredictFn, evaluate
from ._result import BenchmarkResult
from ._stats import _check_alpha, _check_correction, _check_test, compare_methods
from ._tasks import Task, get_task


def _prepare(
    data: Iterable,
    task: str | Task,
    *,
    num_classes: int | None,
    predict_fn: PredictFn | None,
    metrics: dict | None,
    prob_metrics: frozenset[str] | None,
    test: str,
    correction: str,
    ignore_index: int | None,
    alpha: float = 0.05,
) -> tuple[Task, dict, PredictFn, frozenset[str]]:
    """Check ``compare``'s arguments other than the models, and return the task,
    the battery, the predict function and the probability metrics they give.
    ``Study.run`` calls it before training, so a typo'd test, correction or
    task, an ``alpha`` outside (0, 1), a missing ``num_classes`` or a one-shot
    ``data`` fails before any method trains, as ``compare`` fails before any
    model is evaluated."""
    _check_test(test)
    _check_correction(correction)
    _check_alpha(alpha)

    spec = task if isinstance(task, Task) else get_task(task)

    if isinstance(data, Iterator):
        raise TypeError(
            "`data` must be re-iterable (e.g. a DataLoader), not a one-shot "
            "iterator/generator, as it is iterated once per model."
        )

    if metrics is not None:
        battery = metrics
    elif spec.requires_num_classes and num_classes is None:
        # Only a battery sized by class count needs it (classification and
        # segmentation), so the message names the task rather than implying
        # every task does.
        which = f"task={task!r}" if isinstance(task, str) else "this task"
        raise ValueError(
            f"`num_classes` is required for {which} when `metrics` is not provided"
        )
    else:
        battery = spec.battery(num_classes, ignore_index=ignore_index)

    fn = predict_fn or spec.predict_fn
    if prob_metrics is None:
        # The task's prob routing applies only to the task's own battery. A
        # custom `metrics=` battery gets NO implicit routing: silently feeding
        # argmax hard predictions to a custom probability metric (or probs to a
        # custom hard metric that shares a task metric's name) computes a wrong
        # value with no error. Pass prob_metrics= explicitly for custom batteries.
        pm = spec.prob_metrics if metrics is None else frozenset()
    else:
        pm = frozenset(prob_metrics)
    check_metric_names(battery)
    missing = pm - battery.keys()
    if missing:
        raise ValueError(
            f"prob_metrics {sorted(missing)} are not in the metric battery "
            f"{sorted(battery)}; prob_metrics must name entries of the battery "
            "being used."
        )

    return spec, battery, fn, pm


def compare(
    methods: dict[str, Sequence[torch.nn.Module]],
    data: Iterable,
    task: str | Task = "classification",
    *,
    num_classes: int | None = None,
    predict_fn: PredictFn | None = None,
    metrics: dict | None = None,
    prob_metrics: frozenset[str] | None = None,
    test: str = "wilcoxon",
    alpha: float = 0.05,
    correction: str = "holm",
    ignore_index: int | None = None,
    device: torch.device | None = None,
) -> BenchmarkResult:
    """Compare methods on a standard battery and report significance.

    Parameters
    ----------
    methods : dict[str, Sequence[torch.nn.Module]]
        ``{method_name: [model_per_seed, ...]}``; every model is evaluated on
        ``data``, giving one score per (method, seed), so every method needs
        the same number of models (checked before any model is evaluated).
        The names must stay
        distinct as the dataset's ``method`` labels: numpy drops a trailing NUL
        character and turns names of mixed types into strings, so ``"a"`` and
        ``"a\\x00"``, or ``1`` and ``"1"``, raise ``ValueError`` before any
        model is evaluated.
    data : Iterable
        A re-iterable batch source (e.g. a ``DataLoader``); it is streamed once
        per model.
    task : str or Task
        A registered task name (``"classification"``, ``"segmentation"``,
        ``"detection"``, ``"regression"``, ``"retrieval"``, ``"image_quality"``,
        ``"audio"``, or a custom one, listed by ``list_tasks()``) or a ``Task``
        object.
    num_classes : int or None
        Required (when ``metrics`` is not provided) only for tasks whose battery
        needs it (``"classification"`` and ``"segmentation"``), and ignored for the
        others.
    predict_fn : callable or None
        ``(model, x) -> (preds, probs)``; defaults to the task's.
    metrics : dict[str, torchmetrics.Metric] or None
        Replaces the task's battery entirely. A custom battery gets no implicit
        probability routing, so name the probability-consuming entries in
        ``prob_metrics``.
    prob_metrics : frozenset[str] or None
        Battery entries fed probabilities instead of hard predictions. ``None``
        means the task's own set when the task's battery is used, and the empty
        set when a custom ``metrics=`` battery is given. Every name must be a
        key of the battery in use. A probability metric left out is given
        class indices: the error it raises then says so, and one that takes
        them (torchmetrics' ``BinaryAUROC``) warns that its value is the
        labels'.
    test : str
        Statistical test for pairwise method comparison: ``"wilcoxon"``
        (paired Wilcoxon, the default), ``"ttest_rel"``, ``"welch"``,
        ``"ttest_ind"`` or ``"mannwhitney"``.
    alpha : float
        Significance level for the (multiple-comparison-corrected) comparisons,
        strictly between 0 and 1 (checked before any model is evaluated).
    correction : str
        Multiple-comparison correction applied per metric across method pairs:
        ``"holm"`` (default), ``"bonferroni"``, ``"fdr_bh"``
        (Benjamini-Hochberg FDR), or ``"none"`` for raw p-values.
    ignore_index : int or None
        Target label whose samples the classification and segmentation
        batteries leave out (e.g. a void/boundary class).
    device : torch.device or None
        Evaluation device; defaults to the device of each model's parameters.
    """
    # Validate up front so a typo'd test/correction fails before any (possibly
    # slow) model evaluation runs.
    check_method_names(methods)
    spec, battery, fn, pm = _prepare(
        data,
        task,
        num_classes=num_classes,
        predict_fn=predict_fn,
        metrics=metrics,
        prob_metrics=prob_metrics,
        test=test,
        correction=correction,
        ignore_index=ignore_index,
        alpha=alpha,
    )

    # to_dataset refuses an empty or ragged set of models too, but only after
    # every model has been evaluated. A method given as a one-shot iterable
    # (no len()) is counted as it is evaluated, so it is checked there.
    sizes = {n: len(m) for n, m in methods.items() if isinstance(m, Sized)}
    if sizes:
        first, n_first = next(iter(sizes.items()))
        for name, n_models in sizes.items():
            if n_models == 0:
                raise ValueError(f"method {name!r} has no models (empty sequence)")
            if n_models != n_first:
                raise ValueError(
                    f"ragged `methods`: method {name!r} has {n_models} model(s), "
                    f"but method {first!r} has {n_first}; give every method one "
                    "model per seed"
                )

    results: dict[str, list[dict[str, float]]] = {}
    for name, models in methods.items():
        # spec.update_fn is forwarded even when metrics= overrides the battery, so
        # a task's update_fn must stay compatible with the substituted battery.
        results[name] = [
            evaluate(model, data, battery, fn, pm, device, update_fn=spec.update_fn)
            for model in models
        ]

    ds = to_dataset(results)
    comparisons = compare_methods(ds, test=test, alpha=alpha, correction=correction)
    return BenchmarkResult(data=ds, comparisons=comparisons, alpha=alpha)
