# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Run a model over a dataloader and collect predictions and targets."""

from __future__ import annotations

import functools
import math
import numbers
import warnings
import weakref
from collections.abc import Callable, Collection, Iterable

import numpy as np
import torch
from torchmetrics import Metric

from .._sweep_io import type_defines
from ._aggregate import check_metric_names

PredictFn = Callable[[torch.nn.Module, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]

# Owns all metric.update() calls for one batch: (battery, preds, probs, target).
UpdateFn = Callable[
    [dict[str, Metric], torch.Tensor, torch.Tensor | None, object], None
]


def _to_device(obj, device: torch.device):
    """Recursively move tensors to ``device`` through tensors, lists/tuples, and
    dicts; anything else passes through. Lets one streaming loop serve batches of
    tensors and of ``list[dict]`` (an object detector's) alike."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: _to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # namedtuple
        return type(obj)(*(_to_device(v, device) for v in obj))
    if isinstance(obj, (list, tuple)):
        return type(obj)(_to_device(v, device) for v in obj)
    return obj


def _as_float(v) -> float:
    """Coerce one metric value to a float.

    A number passes through. So does any container holding exactly one value,
    whatever its shape: a tensor or numpy array of size 1 (``(1,)``, ``(1, 1)``,
    0-d), a numpy scalar, or a one-element list or tuple, nested in one
    another to any depth.
    Its value is read with ``.item()``: ``float()`` of a 1-d numpy array is
    deprecated (NumPy 1.25) and an error from NumPy 2.5, so a metric returning
    ``np.array([0.5])`` would otherwise warn or fail by NumPy release. A value
    holding any other number of elements, or one that is not a number, raises
    ``TypeError`` saying so.

    A number is a real one: a bool, an int, a float, a numpy or torch number,
    or any value whose type converts to float through ``__float__`` or
    ``__index__`` (a ``Fraction``, a ``Decimal``). Text is not, even text
    ``float()`` would read (``"0.5"``, ``b"0.5"``, ``np.str_("0.5")``): a
    metric that returns text has not produced a number (a judge's reply
    nobody parsed, a label), so it is refused rather than scored as whatever
    the text spells. A complex value is refused, whatever its imaginary part
    (``np.clongdouble`` too), and so is a numpy datetime or timedelta
    (``np.timedelta64(5, "ns")``), which is a time, not a score, though
    ``.item()`` gives its count of units as an int, and so is a structured
    value (a record of named fields). A masked value (``np.ma.masked``, a
    masked element of a ``MaskedArray``) has none, and reads as NaN.

    A ``np.longdouble`` is read as the nearest float64, as ``float()`` reads
    it. A finite value beyond float64's range raises ``OverflowError``, as
    ``float()`` of an int does (``float(10**400)``: "int too large to
    convert to float"), rather than being read as an infinity: a
    ``np.longdouble("1e400")`` or a ``Decimal("1e400")``, which ``float()``
    reads as ``inf``.

    (A ``-1.0`` stays one, though COCO's mean average precision gives it for
    'not applicable': other metrics, such as the generalized IoU, have ``-1``
    in their range. A metric whose ``-1`` means nothing was scored returns
    ``NaN`` for it in its own ``compute``.)
    """
    x, outer = v, ()  # outer: the dims of the one-element containers unwrapped
    # The containers unwrapped so far, by id: one that holds itself, directly
    # or through others (a list appended to itself, two object arrays holding
    # each other), would otherwise be unwrapped forever. Each is kept, so
    # that no id is freed and reused by a value .item() makes later.
    seen: dict[int, object] = {}
    while True:
        # A numpy datetime64 or timedelta64 (scalar or array) is refused before
        # .item() below reads it: in units finer than a microsecond, or with no
        # unit, .item() gives a plain int, the count of units, which would
        # then pass for a number.
        if getattr(getattr(x, "dtype", None), "kind", None) in ("m", "M"):
            raise TypeError(_not_a_number(v, x))
        # A structured value (a record of named fields) is not a number,
        # whatever its fields: .item() gives a tuple, whose one element the
        # unwrapping below would read, a time field's count of units among
        # them.
        if getattr(getattr(x, "dtype", None), "names", None):
            raise TypeError(_not_a_number(v, x))
        if id(x) in seen:  # a container that holds itself
            raise TypeError(_not_a_number(v, x))
        # A torch tensor's size is numel(); a numpy array's or scalar's is an
        # int `.size`.
        if isinstance(x, (list, tuple)):
            if len(x) == 1:
                seen[id(x)] = x
                x, outer = x[0], (*outer, 1)
                continue
            try:  # a regular nesting's full shape, for the message
                shape = np.shape(x)
            except (TypeError, ValueError):  # ragged, or elements numpy cannot read
                shape = (len(x),)
            size = len(x)
        elif isinstance(x, torch.Tensor):
            shape, size = tuple(x.shape), x.numel()
        elif type_defines(x, "item") and isinstance(getattr(x, "size", None), int):
            # By its type (`type_defines`): a mapping that answers attribute
            # access with its keys (a DictConfig holding `size` and `item`)
            # is no numpy value, and is refused below as one.
            shape, size = tuple(getattr(x, "shape", ())), x.size
        else:
            break
        if size != 1:
            raise TypeError(
                f"metric produced a non-scalar value of shape {(*outer, *shape)}; "
                "battery metrics must return scalar values per key"
            )
        # A masked element has no value: NaN, as float() of it gives (with a
        # warning). Its .item() is the data under the mask, 0.0 for
        # np.ma.masked, the mean of an array with no valid element.
        if isinstance(x, np.ma.MaskedArray) and np.ma.getmaskarray(x).any():
            return float("nan")
        # Read again what it held: an object array's .item() gives the value
        # as it was put in, a list or a numpy scalar among them, and float()
        # of a numpy complex scalar drops its imaginary part (with only a
        # ComplexWarning), as float() of a str_, bytes_ or void one parses
        # its text.
        item = x.item()
        seen[id(x)] = x
        # A scalar is read as it is when its .item() is itself, or a new value
        # of its own type: numpy's longdouble and clongdouble have no Python
        # counterpart, so their .item() is a new scalar of their own type,
        # never x itself, and reading it again would never end. An array's
        # .item() is read on, even another array (an object array may hold
        # one); one that holds itself is refused above.
        if not isinstance(x, np.ndarray) and (item is x or type(item) is type(x)):
            break
        x, outer = item, (*outer, *shape)
    # float() also parses text and the bytes of a buffer, so it is reached
    # only through the numeric protocols, which str, bytes and bytearray do
    # not define. The isinstance check refuses a subclass of them that does
    # (numpy's str_ and bytes_ do, though .item() above has already made
    # those plain str and bytes), and a numpy complex scalar: clongdouble,
    # which .item() leaves as it is, defines __float__, which drops the
    # imaginary part with only a ComplexWarning.
    if isinstance(x, (str, bytes, bytearray, np.complexfloating)) or not (
        hasattr(type(x), "__float__") or hasattr(type(x), "__index__")
    ):
        raise TypeError(_not_a_number(v, x))
    try:
        value = float(x)
    except (TypeError, ValueError) as e:
        raise TypeError(_not_a_number(v, x)) from e
    _check_in_range(x, value)
    return value


def _check_in_range(x, value: float) -> None:
    """Refuse a finite ``x`` whose float, ``value``, is infinite.

    ``float()`` of an int beyond float64's range raises OverflowError ("int
    too large to convert to float"), and of a Fraction too, but of a
    ``np.longdouble`` or a ``Decimal`` it gives an infinity, which would be
    scored as one. Such a value is refused alike. A value that compares
    equal to the infinity is one, and is kept."""
    if math.isinf(value) and isinstance(x, numbers.Number) and x != value:
        raise OverflowError(f"{type(x).__name__} too large to convert to float")


def _as_float64(arr: np.ndarray, where=None) -> np.ndarray:
    """A real numeric array (bool, int or float) as float64, its values
    rounded to the nearest float64; a finite value beyond float64's range
    (a ``np.longdouble`` one) raises OverflowError, as `_as_float` refuses
    it, rather than becoming an infinity. ``where(at, value, why)``, if
    given, words the error for the first such value, at index ``at``."""
    with np.errstate(over="ignore"):  # the overflow is refused below instead
        out = arr.astype(np.float64)
    if arr.dtype.kind == "f" and arr.dtype.itemsize > 8:
        beyond = np.isinf(out) & np.isfinite(arr)
        if beyond.any():
            # By flat index: np.argwhere of a 0-d array has no columns, so
            # it found no such value in one.
            at = np.unravel_index(int(np.argmax(beyond)), beyond.shape)
            at = tuple(int(i) for i in at)
            why = f"{arr.dtype.type.__name__} too large to convert to float"
            raise OverflowError(why if where is None else where(at, arr[at], why))
    return out


def _not_a_number(v, x) -> str:
    hint = (
        " (text is not read as a number: convert it with float(), or parse a "
        "judge's reply, as llm_judge's `parse` does)"
        if isinstance(x, (str, bytes, bytearray))
        else ""
    )
    return (
        f"metric produced {v!r}, which is not a number{hint}; battery metrics "
        "must return scalar values per key"
    )


def expand_metric_value(name: str, value) -> dict[str, float]:
    """Flatten one metric's ``compute()`` output into ``{data_var: float}``. A dict
    expands to one entry per key (using the metric's own key names); a scalar is
    kept under ``name``."""
    if isinstance(value, dict):
        check_metric_names(value)  # 1 and "1" would be one row in the table
        return {k: _as_float(v) for k, v in value.items()}
    return {name: _as_float(value)}


def accumulate_metric(out: dict[str, float], name: str, value) -> None:
    """Expand ``value`` into ``out``, raising on a data-variable name collision (two
    metrics producing the same key; e.g. a scalar ``score`` metric alongside one
    returning ``{"score": ...}``) rather than silently overwriting the earlier one."""
    scored = expand_metric_value(name, value)
    # By str(): the comparison table names metrics so, so 1 and "1" clash too.
    clash = {str(k) for k in out} & {str(k) for k in scored}
    if clash:
        raise ValueError(
            f"metric battery produced colliding data-variable name(s) "
            f"{sorted(clash)}; a dict-valued metric expands to its own keys. "
            "Rename the battery entry to avoid the clash."
        )
    out.update(scored)


#: Added to the error a metric raises when it was given hard predictions
#: while the predict function gave probabilities too: a probability metric
#: left out of ``prob_metrics=`` raises a shape or dtype error that names
#: neither, and a custom ``metrics=`` battery routes none by default.
_HARD_NOTE = (
    "mushin gave {name!r} hard predictions (class indices), not probabilities: "
    "it is not in `prob_metrics=`, which a custom `metrics=` battery leaves "
    "empty unless it names it. If {name!r} takes probabilities, name it there."
)


@functools.cache
def _score_metrics() -> tuple[type[Metric], ...]:
    """The torchmetrics classes that rank or calibrate scores: AUROC, average
    precision, the ROC and precision-recall curves, the metrics at a fixed
    precision or recall (all built on the precision-recall curve), and the
    calibration error."""
    from torchmetrics.classification import (
        BinaryCalibrationError,
        BinaryPrecisionRecallCurve,
        MulticlassCalibrationError,
        MulticlassPrecisionRecallCurve,
        MultilabelPrecisionRecallCurve,
    )

    return (
        BinaryPrecisionRecallCurve,
        MulticlassPrecisionRecallCurve,
        MultilabelPrecisionRecallCurve,
        BinaryCalibrationError,
        MulticlassCalibrationError,
    )


#: The metrics that have warned of being given hard predictions, by `id`: a
#: torchmetrics `Metric` hashes its state, which each update changes.
_WARNED_HARD: weakref.WeakValueDictionary[int, Metric] = weakref.WeakValueDictionary()


def _warn_hard_scores(name: str, metric: Metric, preds) -> None:
    """Warn, once per metric, that a score metric took class indices.

    torchmetrics' ``BinaryAUROC`` accepts integer predictions (1.0 to 1.9
    at least) and computes from the 0/1 labels, so a custom battery that
    leaves it out of ``prob_metrics=`` reports a value of the labels, not of
    the model's scores, with no error. The others refuse them, and their
    error gets `_HARD_NOTE`; the check covers them all, as any of them that
    accepts integers would compute the same way."""
    if (
        not isinstance(metric, _score_metrics())
        or not isinstance(preds, torch.Tensor)
        or torch.is_floating_point(preds)
        or id(metric) in _WARNED_HARD
    ):
        return
    _WARNED_HARD[id(metric)] = metric
    warnings.warn(
        f"{name!r} ({type(metric).__name__}) ranks or calibrates scores, but "
        "mushin gave it hard predictions (class indices), as it is not in "
        "`prob_metrics=`: its value is that of the labels, not of the model's "
        "scores. Name it in `prob_metrics=` (a custom `metrics=` battery has "
        "none unless it names them), with a `predict_fn` whose probabilities "
        "have the shape it takes.",
        UserWarning,
        stacklevel=3,
    )


def evaluate(
    model: torch.nn.Module,
    data: Iterable,
    battery: dict[str, Metric],
    predict_fn: PredictFn,
    prob_metrics: Collection[str],
    device: torch.device | None = None,
    update_fn: UpdateFn | None = None,
) -> dict[str, float]:
    """Stream ``data`` through ``model``, updating each metric in ``battery`` per
    batch, and return ``{name: value}``. Metrics named in ``prob_metrics`` are fed
    probabilities; the rest hard predictions. O(C^2) memory for confusion-matrix
    metrics. If ``update_fn`` is given it owns every ``metric.update(...)`` call
    for a batch (receiving ``(battery, preds, probs, target)``); when ``None`` the
    default ``(probs|preds, target)`` dispatch is used."""
    if device is None:
        params = list(model.parameters())
        device = params[0].device if params else torch.device("cpu")

    model = model.to(device)
    model.eval()
    for metric in battery.values():
        metric.reset()
        metric.to(device)

    if update_fn is None:

        def update_fn(battery, preds, probs, target):
            for name, metric in battery.items():
                hard = probs is not None and name not in prob_metrics
                try:
                    metric.update(probs if name in prob_metrics else preds, target)
                except Exception as error:
                    if hard:
                        error.add_note(_HARD_NOTE.format(name=name))
                    raise
                if hard:
                    _warn_hard_scores(name, metric, preds)

    with torch.no_grad():
        for x, y in data:
            x = _to_device(x, device)
            y = _to_device(y, device)
            preds, probs = predict_fn(model, x)
            update_fn(battery, preds, probs, y)

    out: dict[str, float] = {}
    for name, metric in battery.items():
        accumulate_metric(out, name, metric.compute())
    return out
