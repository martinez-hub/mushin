"""compare_scores: compare systems from their per-item scores."""

from __future__ import annotations

import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch

from mushin.benchmark._aggregate import to_dataset
from mushin.benchmark._inference import _as_float, _as_float64
from mushin.benchmark._result import BenchmarkResult
from mushin.benchmark._stats import (
    _CORRECTIONS,
    _ONE_SEED_WARNING,
    _check_alpha,
    _check_correction,
    _check_test,
    check_cluster_labels_present,
    check_resamples,
    compare_methods,
    paired_item_bootstraps,
)


class _Whole:
    """A bytearray or memoryview held as one element: numpy reads either,
    nested in a list too, as an array of its byte codes, so
    ``[bytearray(b"5")]`` would score 53, the code of the character."""

    __slots__ = ("value",)

    def __init__(self, value):
        self.value = value

    def __repr__(self) -> str:
        return repr(self.value)


def _prepared(v):
    """``v`` ready for ``np.asarray(..., dtype=object)``, through lists and
    tuples: each real tensor a float64 numpy array, each bytearray or
    memoryview a `_Whole`, each numpy datetime, timedelta or void array a
    list of its numpy scalars. numpy reads a tensor through ``.numpy()``,
    which has no bfloat16, so a bf16 tensor anywhere in ``v`` made it raise;
    float64 holds every real dtype's values exactly. A datetime64 or
    timedelta64 array made an object array of plain ints (its count of
    nanoseconds, say), which would pass for numbers, and a void array one
    of bytes, which `compare_scores` would read as text; their scalars keep
    their type, so `_as_float` refuses them (a structured one too). A masked
    element has no value: a real masked array becomes its values with NaN
    under the mask, as `_as_float` reads a masked element, where astype and
    a masked mean dropped it (so one system's mean left an item out) or the
    data under the mask was read."""
    if isinstance(v, torch.Tensor) and not v.is_complex():
        return v.detach().to("cpu", torch.float64).numpy()
    if isinstance(v, np.ma.MaskedArray) and (v.dtype.kind in "mM" or v.dtype.names):
        # A time or a record is no number, masked or not: its data's
        # scalars, which `_as_float` refuses, as it refuses the masked value.
        return _prepared(v.data)
    if isinstance(v, np.ma.MaskedArray):
        if v.dtype.kind in "biuf":  # bool, int, float: NaN under the mask
            return v.astype(np.promote_types(v.dtype, np.float16)).filled(np.nan)
        if v.ndim == 0:
            return np.nan if np.ma.getmaskarray(v) else _prepared(v.data[()])
        return [_prepared(v[i]) for i in range(len(v))]  # np.ma.masked: NaN
    if isinstance(v, np.ndarray) and v.dtype.kind in "mMV":
        return [_prepared(x) for x in v] if v.ndim else v[()]
    if isinstance(v, (list, tuple)):
        return [_prepared(x) for x in v]
    if isinstance(v, (bytearray, memoryview)):
        return _Whole(v)
    return v


def _check_item_bootstrap(item_bootstrap, alpha: float) -> None:
    if isinstance(item_bootstrap, bool) or not isinstance(item_bootstrap, int):
        raise TypeError(
            f"`item_bootstrap` must be an int (0 disables), got "
            f"{type(item_bootstrap).__name__}"
        )
    if item_bootstrap < 0:
        raise ValueError(f"`item_bootstrap` must be >= 0, got {item_bootstrap}")
    if item_bootstrap:
        # Before any work: too few resamples cannot give a p-value below
        # alpha, so no item interval could exclude 0.
        check_resamples(item_bootstrap, alpha, name="item_bootstrap")


def _attach_item_bootstrap(
    comparisons: pd.DataFrame,
    arrays: Mapping[str, np.ndarray],
    *,
    n: int,
    alpha: float,
    clusters: Sequence[Any] | None,
    correction: str,
) -> pd.DataFrame:
    """Add paired item-level bootstrap columns to the comparison table.

    The seed-based test in ``comparisons`` measures decoding/judge noise only; it
    cannot answer whether a difference would survive a different sample of eval
    items, which is usually the larger uncertainty. This adds that answer beside
    it, deliberately in the SAME table, so a seed-significant result whose item
    interval straddles 0 is impossible to miss.

    ``item_p`` is the per-comparison bootstrap p-value; ``item_p_corrected``
    applies the same multiplicity correction, over the same comparisons, that
    ``p_value`` -> ``p_corrected`` gets on the seed axis. Comparing three systems
    multiplies the chances of a spurious item-level "win" exactly as it does on
    the seed axis, so reporting a raw ``item_p`` beside a corrected
    ``p_corrected`` understates one of the two risks. ``item_ci_low`` and
    ``item_ci_high`` remain per-comparison intervals and are NOT simultaneous.

    ``arrays`` holds each system's (run, item) scores, by the name the table
    gives the system.
    """
    # Every pair shares one eval set, so they all resample the same indices,
    # drawn once (paired_item_bootstraps).
    table = np.array(
        paired_item_bootstraps(
            # The score each item gets on average over the runs.
            {name: arr.mean(axis=0) for name, arr in arrays.items()},
            list(
                zip(
                    comparisons["method_a"].tolist(),
                    comparisons["method_b"].tolist(),
                    strict=True,
                )
            ),
            clusters=clusters,
            n_resamples=n,
            alpha=alpha,
            seed=0,
        ),
        dtype=float,
    ).reshape(-1, 4)  # one system makes no pair: no rows, the same columns
    out = comparisons.copy()
    for j, column in enumerate(("item_diff", "item_ci_low", "item_ci_high", "item_p")):
        out[column] = table[:, j]
    item_p = table[:, 3]
    # A single comparison is left untouched (nothing to correct for).
    out["item_p_corrected"] = (
        _CORRECTIONS[correction](item_p) if len(item_p) > 1 else item_p
    )
    return out


def _score_array(name: str, raw) -> np.ndarray:
    """The scores ``compare_scores`` was given for system ``name``, as a 1-D or
    2-D float64 array of the shape they were given in; any other shape raises
    ValueError.

    Each score must be a number by `_as_float`'s rule, or numeric text (a
    ``str`` or ``bytes``, as a CSV's columns hold) read with ``float()``.
    Anything else raises TypeError naming the system and the item:
    ``np.asarray(raw, dtype=float)`` read a bytearray as its byte codes, a
    complex number as its real part, a timedelta64 as its count of units
    and None as NaN. Text ``float()`` cannot read raises ValueError, as it
    did, and a finite number beyond float64's range (an int, a longdouble, a
    Decimal, or text such as "1e400", which ``float()`` reads as inf)
    OverflowError naming the system and the item, as ``float()`` of such an
    int raises one. Text that spells an infinity ("inf") is read as one, and
    refused with NaN by the caller."""
    held = _prepared(raw)
    # A numeric array (bool, int, float) is read as it is.
    fast = isinstance(held, np.ndarray) and held.dtype.kind in "biuf"
    cells = held if fast else np.asarray(held, dtype=object)
    if cells.ndim == 0:
        raise ValueError(
            f"scores for {name!r} is a scalar; pass a sequence of per-item "
            "scores (1-D) or an (n_runs, n_items) array"
        )
    if cells.ndim > 2:
        raise ValueError(
            f"scores for {name!r} must be 1-D (one run) or 2-D "
            f"(n_runs x n_items), got shape {cells.shape}"
        )

    def item(at) -> str:
        return f"item {at[0]}" if len(at) == 1 else f"run {at[0]}, item {at[1]}"

    def too_large(x, where: str) -> str:
        return (
            f"scores for {name!r} hold {x!r} at {where}, which is too large to "
            "convert to float"
        )

    if fast:
        # As _as_float reads one: a longdouble beyond float64's range raises
        # OverflowError, not the NaN-or-infinite ValueError below, which
        # would call a finite score infinite.
        return _as_float64(held, where=lambda at, x, why: too_large(x, item(at)))
    out = np.empty(cells.shape, dtype=np.float64)
    for at, x in np.ndenumerate(cells):
        where = item(at)
        if isinstance(x, np.ndarray) and x.ndim == 0:
            # A 0-d array (a 0-d tensor, as _prepared gives it) stays one
            # object in an object array: it is the score it holds.
            x = x[()]
        if isinstance(x, (list, tuple, np.ndarray)):
            # numpy nests regular sequences into dimensions; one left as an
            # element means the runs differ in length, or a score is itself
            # a sequence.
            raise ValueError(
                f"scores for {name!r} hold {x!r} at {where}: the runs are not of "
                "one length, or a score is a sequence; pass one number per item"
            )
        if isinstance(x, (str, bytes)):
            try:
                out[at] = float(x)
            except ValueError as e:
                raise ValueError(
                    f"scores for {name!r} hold {x!r} at {where}, text float() "
                    "does not read as a number"
                ) from e
            # float() reads "1e400" as inf, as it reads a longdouble or a
            # Decimal past float64's range: refused alike. Text that spells
            # an infinity is one, refused as NaN or infinite by the caller.
            if np.isinf(out[at]) and not _spells_infinity(x):
                raise OverflowError(too_large(x, where))
            continue
        try:
            out[at] = _as_float(x.value if isinstance(x, _Whole) else x)
        except TypeError as e:
            raise TypeError(
                f"scores for {name!r} hold {x!r} at {where}, which is not a "
                "number; a score is a number, or text float() reads as one "
                "(as a CSV's columns hold)"
            ) from e
        except OverflowError as e:
            raise OverflowError(too_large(x, where)) from e
    return out


def _spells_infinity(text: str | bytes) -> bool:
    """Whether ``text``, which float() reads as an infinity, spells one
    (``"inf"``, ``"-Infinity"``), rather than a finite number past float64's
    range (``"1e400"``)."""
    if isinstance(text, bytes):
        text = text.decode("ascii", "replace")
    return text.strip().lstrip("+-").lower() in ("inf", "infinity")


def _item_labels(raw) -> pd.Index | None:
    """The labels of the items pandas scores carry: a Series' index, or a
    DataFrame's columns (one row per run, as an array's); None for scores of
    any other kind, which carry no labels."""
    if isinstance(raw, pd.Series):
        return raw.index
    if isinstance(raw, pd.DataFrame):
        return raw.columns
    return None


def _check_item_labels(scores: Mapping[Any, Any]) -> None:
    """Raise ValueError if two systems' pandas scores label their items
    differently: items are paired by position, so scores keyed by item id in
    another order were paired with the wrong items, and the item interval,
    ``item_p`` and the clusters silently described the mispairing (a real
    difference read as ``item_p`` 0.54 where the aligned items gave 0.0002).
    Scores of other kinds carry no labels to check."""
    labelled = [
        (name, labels)
        for name, raw in scores.items()
        if (labels := _item_labels(raw)) is not None
    ]
    for name, labels in labelled[1:]:
        first, ref = labelled[0]
        if labels.equals(ref):
            continue
        if len(labels) == len(ref) and set(labels) == set(ref):
            why = f"list the same items as those for {first!r}, in another order"
            fix = (
                f"put them in one order first, e.g. "
                f"`scores[{name!r}].reindex(scores[{first!r}].index)` for a Series "
                "(`.reindex(columns=...)` for a DataFrame)"
            )
        else:
            why = f"label other items than those for {first!r}"
            fix = "keep the items every system scored, in one order, in each"
        raise ValueError(
            f"scores for {name!r} {why} (by their pandas index): compare_scores "
            f"pairs item i of one system with item i of another, so {fix}."
        )


def compare_scores(
    scores: dict[str, Any],
    *,
    metric_name: str = "score",
    clusters: Sequence[Any] | None = None,
    test: str = "welch",
    alpha: float = 0.05,
    correction: str = "holm",
    item_bootstrap: int = 10_000,
) -> BenchmarkResult:
    """Compare systems from **already-computed per-item scores**.

    Run each system yourself, once per seed, and score every item (in your own
    loop, or in a harness such as inspect-ai or lm-eval-harness): this is the
    analysis, a ``BenchmarkResult`` with the seed-based test, its correction and
    the item-level bootstrap. The result numbers the runs 0, 1, ... on its
    ``seed`` axis; label them with your seeds by
    ``result.data = result.data.assign_coords(seed=list(seeds))``.

    ``scores`` maps a system name to either

    * a 1-D sequence of per-item scores: a single run. There is no seed
      dimension, so the seed-based columns are masked (a single run says nothing
      about decoding noise) while the item-level columns are fully populated; or
    * a 2-D ``(n_seeds, n_items)`` array, repeated runs, giving both the
      seed-based test and the item-level bootstrap.

    Every system must cover the *same* items in the *same order*: item ``i`` of
    one system is paired with item ``i`` of another. Scores given as pandas
    objects (a ``Series`` indexed by item id, or a ``DataFrame`` with one
    column per item) must carry the same labels in the same order, or this
    raises ``ValueError``. Call once per metric. A system may be named by
    any value (``{0: ..., 1: ...}``); the table names it by ``str()``.

    Each score is a number (a bool counts as 0 or 1), or numeric text as a CSV
    holds it (``"0.8"``, ``b"0.8"``), which is read with ``float()``. Anything
    else (``None``, a complex number, a datetime or timedelta, a bytearray)
    raises ``TypeError`` naming the system and the item; text ``float()``
    cannot read, and a NaN or infinite score, raise ``ValueError``. A
    ``np.longdouble`` score is read as the nearest float64; a finite number
    beyond float64's range (``10**400``, ``np.longdouble("1e400")``,
    ``Decimal("1e400")``, or the text ``"1e400"``) raises ``OverflowError``
    naming the system and the item, as ``float()`` of such an int raises
    one, rather than being read as infinite. A masked element (of a numpy
    ``MaskedArray``) has no value: it reads as NaN, and is refused, rather
    than left out of its system's mean, which would break the pairing of
    items across systems.

    ``clusters`` names each item's group; the item-level bootstrap then draws
    whole groups, so items of one group are resampled together. Supply it when
    items are grouped (several questions per passage), or the interval will be
    too narrow.

    ``alpha`` must be strictly between 0 and 1, and ``item_bootstrap`` (0
    skips the item-level bootstrap) large enough for ``item_p`` to fall below
    it (40 at 0.05), or this raises ``ValueError``. The item interval
    excludes 0 exactly when ``item_p`` is below ``alpha`` (per-item
    differences that are all rounding read as none: ``item_p`` 1).
    """
    if not scores:
        raise ValueError("`scores` is empty")
    _check_test(test)
    _check_correction(correction)
    _check_alpha(alpha)

    # Validate everything before building the dataset: a silently misread array
    # is worse than an error.
    _check_item_bootstrap(item_bootstrap, alpha)
    metric_name = str(metric_name)  # comparisons stringifies; keep the keys aligned

    arrays: dict[str, np.ndarray] = {}
    for name, raw in scores.items():
        arr = _score_array(name, raw)
        if arr.ndim == 1:
            arr = arr[np.newaxis, :]
        if arr.size == 0:
            raise ValueError(f"scores for {name!r} is empty")
        if arr.shape[1] < 2 and arr.shape[0] > 1:
            # (n, 1) is n runs of ONE item. That is legal — the seed-based
            # analysis still applies — but it is nearly always a column vector
            # the caller meant as a single run of n items, so say so loudly
            # rather than silently analysing the transpose of their data.
            warnings.warn(
                f"scores for {name!r} have shape {arr.shape}: that is "
                f"{arr.shape[0]} runs of 1 item, so no item-level statistics are "
                f"possible. If you meant one run of {arr.shape[0]} items, pass a "
                "1-D sequence or transpose it.",
                UserWarning,
                stacklevel=2,
            )
        if not np.isfinite(arr).all():
            raise ValueError(
                f"scores for {name!r} contain NaN or infinite values; the "
                "comparison would silently collapse to NaN. Drop or impute those "
                "items (in every system, to keep the pairing) first."
            )
        arrays[name] = arr
    widths = {a.shape[1] for a in arrays.values()}
    if len(widths) != 1:
        raise ValueError(
            f"every system must score the SAME items, got item counts {sorted(widths)}"
        )
    depths = {a.shape[0] for a in arrays.values()}
    if len(depths) != 1:
        raise ValueError(
            f"every system must have the same number of runs, got {sorted(depths)}"
        )
    _check_item_labels(scores)
    if clusters is not None and len(clusters) != next(iter(widths)):
        raise ValueError(
            f"`clusters` must have one label per item, got {len(clusters)} "
            f"labels for {next(iter(widths))} items"
        )
    if clusters is not None:
        check_cluster_labels_present(clusters)

    results = {
        name: [{metric_name: float(row.mean())} for row in arr]
        for name, arr in arrays.items()
    }
    ds = to_dataset(results)
    ds = ds.assign_coords(seed=list(range(next(iter(depths)))))
    with warnings.catch_warnings():
        if next(iter(depths)) == 1:
            # A single run: its seed columns are masked as documented, and the
            # item-level ones are the comparison, so compare_methods' warning
            # that one seed masks every pair would come with every call.
            warnings.filterwarnings(
                "ignore", message=re.escape(_ONE_SEED_WARNING), category=UserWarning
            )
        comparisons = compare_methods(ds, test=test, alpha=alpha, correction=correction)
    if item_bootstrap:
        comparisons = _attach_item_bootstrap(
            comparisons,
            # By `str()` of each `method` label, as compare_methods names them:
            # a system may be named by an int.
            {
                str(label): arr
                for label, arr in zip(ds["method"].values, arrays.values(), strict=True)
            },
            n=item_bootstrap,
            alpha=alpha,
            clusters=clusters,
            correction=correction,
        )
    return BenchmarkResult(data=ds, comparisons=comparisons, alpha=alpha)
