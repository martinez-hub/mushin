# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The ``compare`` facade: evaluate methods on a task battery and report significance."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Iterator, Mapping, Sequence, Sized

import numpy as np
import torch

from ._aggregate import check_method_names, check_metric_names, to_dataset
from ._inference import PredictFn, evaluate
from ._result import BenchmarkResult
from ._stats import _check_alpha, _check_correction, _check_test, compare_methods
from ._tasks import Task, get_task

# The parts of a compressed sparse tensor, by its layout: its compressed
# and its plain indices (its values are fed after them).
_COMPRESSED_INDICES = {
    torch.sparse_csr: ("crow_indices", "col_indices"),
    torch.sparse_bsr: ("crow_indices", "col_indices"),
    torch.sparse_csc: ("ccol_indices", "row_indices"),
    torch.sparse_bsc: ("ccol_indices", "row_indices"),
}


def _put(digest, tag: str, data=b"") -> None:
    """Write ``data`` (bytes, or a byte array) to ``digest`` behind a
    one-character ``tag`` and its length in bytes. Every write `_feed` makes
    goes through here, so the stream reads back one way only and two values
    written apart never read as one: ``[1, 23]`` and ``[12, 3]`` give two
    streams, where their bare ``repr``s gave one (``123``)."""
    view = memoryview(data)
    digest.update(f"{tag}{view.nbytes}:".encode())
    digest.update(view)


def _feed(digest, obj) -> None:
    """Add ``obj``, a batch or a part of one, to ``digest``: a tensor or
    array by its dtype, shape and bytes, a sparse tensor by its indices and
    values, a nested tensor by its parts, a quantized one by its integers and
    their scheme, a structured array by its fields, a mapping or sequence by
    its parts,
    a plain value by its ``repr``, and anything else by its type alone (its
    ``repr`` may name its address, which differs on every pass)."""
    if isinstance(obj, torch.Tensor):
        t = obj.detach()
        if t.is_nested:
            # A nested tensor (sequences of other lengths) has no one shape
            # or byte view to read; its parts each have theirs.
            _put(digest, "N", str(t.layout).encode())
            _feed(digest, t.unbind())
            return
        if t.layout == torch.sparse_coo or t.layout in _COMPRESSED_INDICES:
            # By its indices and values, never its dense form, which can be
            # far larger than the batch (a bag of words over a vocabulary of
            # a million columns): the model takes the sparse batch as it is.
            # A sparse_coo tensor is coalesced first, so one tensor gives one
            # fingerprint whatever order its entries were given in.
            if t.layout == torch.sparse_coo:
                t = t.coalesce()
                parts = (t.indices(), t.values())
            else:
                compressed, plain = _COMPRESSED_INDICES[t.layout]
                parts = (getattr(t, compressed)(), getattr(t, plain)(), t.values())
            _put(digest, "S", f"{t.layout}{t.dtype}{tuple(t.shape)}".encode())
            _feed(digest, parts)
            return
        if t.is_quantized:
            # By its integers and the scheme that maps them to values: it
            # has no byte view or `tolist`, and its `repr` rounds them.
            if t.qscheme() in (torch.per_tensor_affine, torch.per_tensor_symmetric):
                scheme = (t.q_scale(), t.q_zero_point())
            else:
                scheme = (
                    t.q_per_channel_scales(),
                    t.q_per_channel_zero_points(),
                    t.q_per_channel_axis(),
                )
            _put(digest, "Q", f"{t.dtype}{t.qscheme()}".encode())
            _feed(digest, (t.int_repr(), scheme))
            return
        if t.layout != torch.strided:  # another layout (mkldnn): dense anyway
            t = t.to_dense()
        # A conjugate or negative view (``.conj()``, its ``.imag``) holds its
        # values unconjugated or unnegated, under a bit torch applies when it
        # reads them; resolved here, so its bytes are its values (and torch
        # gives no byte view of one with the bit set).
        t = t.resolve_conj().resolve_neg().cpu().contiguous()
        _put(digest, "T", f"{t.dtype}{tuple(t.shape)}".encode())
        flat = t.reshape(-1)
        if flat.stride(0) != 1:
            # torch counts one element (or none) as contiguous over any
            # stride, a slice's (``x[::2][:1]``), and views as bytes only a
            # stride of 1: a copy of the element has one.
            flat = flat.clone(memory_format=torch.contiguous_format)
        _put(digest, "B", flat.view(torch.uint8).numpy())
    elif isinstance(obj, np.generic):
        # A NumPy scalar (an np.int64 a dataset's __getitem__ gave) by its
        # dtype and bytes, as the 0-d array it is: only np.float64 and
        # np.complex128 are plain values below, and the rest would stand
        # for their type alone, whatever their value.
        _feed(digest, np.asarray(obj))
    elif isinstance(obj, np.ndarray):
        _put(digest, "A", f"{obj.dtype}{obj.shape}".encode())
        if obj.dtype.names is not None:
            # A structured array by its fields: an aligned one's bytes hold
            # padding between them, which no value sets.
            _feed(digest, [obj[name] for name in obj.dtype.names])
        elif obj.dtype.hasobject:
            _feed(digest, obj.tolist())
        else:
            _put(digest, "B", np.ascontiguousarray(obj).reshape(-1).view(np.uint8))
    elif isinstance(obj, Mapping):
        _put(digest, "{")
        for key, value in obj.items():
            _feed(digest, key)
            _feed(digest, value)
        _put(digest, "}")
    elif isinstance(obj, (list, tuple)):
        _put(digest, "[")
        for value in obj:
            _feed(digest, value)
        _put(digest, "]")
    elif obj is None or isinstance(obj, (str, bytes, bool, int, float, complex)):
        _put(digest, "V", repr(obj).encode())
    else:
        _put(digest, "O", type(obj).__qualname__.encode())


class _SamePasses:
    """``data``, which `compare` streams once per model, checked to give
    every pass the batches its first pass gave, in the same order: the
    paired statistics compare the models as scored on one set of items.

    A DataLoader with ``shuffle=True`` (or another sampler that shuffles)
    gives each pass its items in another order, with ``drop_last=True``
    leaves out other items each pass, and a random transform at evaluation
    gives each pass other inputs; each model was then scored on items of
    its own, and the comparison said nothing of the test set. Each batch is
    fingerprinted (`_feed`), and a pass that differs from the first raises
    at its first differing batch."""

    def __init__(self, data: Iterable) -> None:
        self.data = data
        self.first: list[bytes] | None = None
        self.first_of: str = ""

    def of(self, model: str) -> Iterator:
        """One pass over ``data`` for ``model`` (a name for the message)."""
        seen: list[bytes] = []
        for batch in self.data:
            digest = hashlib.blake2b(digest_size=16)
            _feed(digest, batch)
            seen.append(digest.digest())
            n = len(seen)
            if self.first is not None and (
                n > len(self.first) or seen[-1] != self.first[n - 1]
            ):
                self._refuse(model, f"its batch {n - 1} differs")
            yield batch
        if self.first is None:
            self.first, self.first_of = seen, model
        elif len(seen) != len(self.first):
            self._refuse(
                model, f"it gave {len(seen)} batches, the first {len(self.first)}"
            )

    def _refuse(self, model: str, how: str) -> None:
        raise ValueError(
            f"`data` gave {model} other batches than it gave {self.first_of} "
            f"({how}): every model is scored on the same items, so `data` must "
            "give the same batches, in the same order, on every pass. A "
            "DataLoader with shuffle=True (or a sampler that shuffles) "
            "reorders them, drop_last=True with shuffling leaves out other "
            "items each pass, and a random transform at evaluation changes "
            "them: use shuffle=False and deterministic evaluation transforms."
        )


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
        per model, and must give the same batches, in the same order, on
        every pass, so that every model is scored on the same items: a pass
        that differs from the first (a loader with ``shuffle=True``, or a
        random transform at evaluation) raises ``ValueError``.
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
    passes = _SamePasses(data)
    for name, models in methods.items():
        # spec.update_fn is forwarded even when metrics= overrides the battery, so
        # a task's update_fn must stay compatible with the substituted battery.
        results[name] = [
            evaluate(
                model,
                passes.of(f"model {i} of method {name!r}"),
                battery,
                fn,
                pm,
                device,
                update_fn=spec.update_fn,
            )
            for i, model in enumerate(models)
        ]

    ds = to_dataset(results)
    comparisons = compare_methods(ds, test=test, alpha=alpha, correction=correction)
    return BenchmarkResult(data=ds, comparisons=comparisons, alpha=alpha)
