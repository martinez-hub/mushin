"""compare_llms: run systems across seeds, score, and compare with significance.

`compare_llms` is deprecated in 0.22 and removed in 0.23; `compare_scores`
stays."""

from __future__ import annotations

import json
import os
import re
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from torchmetrics import Metric as TorchMetric

from mushin.benchmark._aggregate import (
    check_method_names,
    check_metric_names,
    to_dataset,
)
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

from .._zen import _warn_from_caller
from ._cache import OutputCache, input_keys
from ._system import as_system
from ._types import Metric

#: Why `compare_llms` warns: it is deprecated in 0.22 and goes in 0.23, with
#: its output cache and the `System`, `Metric` and `Example` aliases that type
#: its arguments. It runs the systems as well as comparing them, which a mushin
#: sweep (with its resume and cache) or a harness built for LLMs does; what
#: only mushin adds, the comparison, is `compare_scores`, which stays.
DEPRECATION = (
    "mushin.llm.compare_llms is deprecated and will be removed in mushin 0.23: "
    "run each system yourself, once per seed (in a loop, a mushin sweep, or "
    "another harness such as inspect-ai), score every item, and compare the "
    "per-item scores with mushin.llm.compare_scores, which runs the same tests, "
    "corrections and item-level bootstrap."
)


def _normalize_examples(data: Sequence[Any]) -> tuple[list[Any], list[Any]]:
    inputs, refs = [], []
    for ex in data:
        # Any mapping, not just a dict: examples written in a Hydra config are
        # OmegaConf `DictConfig`s, which a dict check took for bare inputs, so
        # the system got the whole mapping and every reference was None.
        if isinstance(ex, Mapping) and "input" in ex:
            inputs.append(ex["input"])
            refs.append(ex.get("reference"))
        else:
            # Anything else is a bare input (reference=None). We deliberately do
            # NOT treat a 2-tuple as (input, reference): a tuple-valued input such
            # as (system_prompt, user_prompt) would otherwise be silently split and
            # only its first element sent to the system. To attach a reference, use
            # the explicit {"input": ..., "reference": ...} mapping.
            inputs.append(ex)
            refs.append(None)
    return inputs, refs


def _snake(name: str) -> str:
    """A class name in snake case, an acronym kept whole: ``BLEUScore`` gives
    ``bleu_score`` (not ``b_l_e_u_score``), ``SacreBLEUScore``
    ``sacre_bleu_score`` and ``CharErrorRate`` ``char_error_rate``. A word
    starts at a capital after a lowercase letter or digit, or at the last
    capital of a run that a lowercase letter follows."""
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).lower()


def _accepts_seed(m) -> bool:
    """True if the callable metric takes a `seed` argument (e.g. an llm_judge
    metric), so the per-trial seed can be threaded through to it."""
    from ..workflows import _task_signature

    try:
        # Without evaluating annotations that cannot be (3.14+, #330).
        return "seed" in _task_signature(m)[0].parameters
    except (TypeError, ValueError):
        return False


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


def _to_scalar(v, name: str) -> float:
    """Reduce the value a torchmetrics metric computed for data variable
    ``name`` to one float. A scalar passes through; a per-example
    sequence/tensor (e.g. `BERTScore` returns per-prediction precision/recall/f1)
    is averaged over examples (the same reduction applied to plain-callable
    scores) instead of raising on `float()` of a multi-element tensor.

    Each element must be a number by `_as_float`'s rule, as a plain
    callable's score must, or this raises TypeError naming it:
    ``np.asarray(v, dtype=float)`` scored text as the number it spells,
    ``None`` as NaN and a bytearray as its byte codes. A finite number past
    float64's range raises OverflowError naming it, as `_as_float` refuses
    it."""

    def too_large(x, why: str) -> str:
        return f"metric {name!r} computed {v!r}, which holds {x!r}: {why}"

    held = _prepared(v)
    if isinstance(held, np.ndarray) and held.dtype.kind in "biuf":  # bool, int, float
        # As _as_float reads one: a longdouble beyond float64's range raises
        # OverflowError rather than averaging as an infinity.
        arr = _as_float64(held, where=lambda at, x, why: too_large(x, why))
    else:  # anything else element by element
        values = []
        for x in np.asarray(held, dtype=object).reshape(-1):
            try:
                values.append(_as_float(x.value if isinstance(x, _Whole) else x))
            except TypeError as e:
                raise TypeError(
                    f"metric {name!r} computed {v!r}, which holds {x!r}, not a "
                    "number; a torchmetrics metric must compute a number, or a "
                    "sequence of numbers to average"
                ) from e
            except OverflowError as e:
                raise OverflowError(too_large(x, str(e))) from e
        arr = np.asarray(values, dtype=np.float64)
    return float(arr.mean()) if arr.size else float("nan")


def _score_one(
    name: str | None, m: Metric, outputs, refs, seed: int
) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Score a batch -> ``({data_var: mean}, {data_var: per_item})``.

    The second dict carries per-item scores where they exist, for the item-level
    bootstrap. Plain callables are scored per example, so they always have them;
    torchmetrics metrics are ``update(batch)`` -> ``compute()`` and expose only an
    aggregate, so they return ``{}``; scoring those per example would change what
    the metric means (corpus BLEU is not the mean of sentence BLEU)."""
    if isinstance(m, TorchMetric):
        m.reset()
        m.update(outputs, refs)  # user shapes data per the metric's update signature
        value = m.compute()
        base = name if name is not None else _snake(type(m).__name__)
        if isinstance(value, dict):
            # Keys are written as text below: two that read alike would
            # overwrite one another.
            check_metric_names(value)
            names = {k: f"{base}_{k}" if name is not None else str(k) for k in value}
            return {names[k]: _to_scalar(v, names[k]) for k, v in value.items()}, {}
        return {base: _to_scalar(value, base)}, {}
    # plain callable: mean of per-example scores. Pass the trial seed if the metric
    # accepts one (e.g. llm_judge), so a stochastic judge is tied to the run.
    base = name if name is not None else "score"
    pass_seed = _accepts_seed(m)
    scores = []
    for i, (o, r) in enumerate(zip(outputs, refs, strict=True)):
        try:
            # _as_float, as for a battery metric: a score returned as a
            # one-element array or list is that one number.
            scores.append(_as_float(m(o, r, seed=seed) if pass_seed else m(o, r)))
        except Exception as e:
            msg = f"metric {base!r} failed on example {i}: {e}"
            try:
                wrapped = type(e)(msg)
            except Exception:  # noqa: BLE001 - multi-arg ctor (UnicodeDecodeError…)
                wrapped = RuntimeError(msg)
            raise wrapped from e
    return {base: sum(scores) / len(scores)}, {base: scores}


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


def _score(
    metrics, outputs, refs, seed: int
) -> tuple[dict[str, float], dict[str, list[float]]]:
    row: dict[str, float] = {}
    items: dict[str, list[float]] = {}
    # A single metric is scored as a one-entry battery named None.
    battery = metrics.items() if isinstance(metrics, dict) else [(None, metrics)]
    for name, m in battery:
        scored, per_item = _score_one(name, m, outputs, refs, seed)
        # A dict-returning metric expands to `<name>_<subkey>`, which can collide
        # with another battery entry (e.g. {"squad": SQuAD(), "squad_f1": ...}).
        # Silently overwriting would report the wrong metric, so reject it. By
        # str(): the comparison table names metrics so, so 1 and "1" clash too.
        clash = {str(k) for k in row} & {str(k) for k in scored}
        if clash:
            raise ValueError(
                f"metric battery produced colliding output name(s) "
                f"{sorted(clash)}; a dict-returning metric expands to "
                "`<name>_<subkey>`. Rename the battery key(s) to avoid the clash."
            )
        row.update(scored)
        items.update(per_item)
    return row, items


def _normalize_output(out: Any) -> Any:
    """Round-trip an output through JSON (tuple -> list, int keys -> str keys) so a
    score does not depend on whether `cache=` was supplied. Cached replays are
    always JSON (the cache stores JSON), so we apply the same normalization to
    fresh outputs on *both* the cached and uncached paths. Best-effort: an output
    that is not JSON-serializable (and so could not be cached anyway) passes
    through unchanged, keeping the no-cache path usable for non-JSON outputs."""
    try:
        return json.loads(json.dumps(out))
    except (TypeError, ValueError):
        return out


def _run(system, inputs, seed, cache, name, keys=None) -> list[Any]:
    if cache is None:
        return [_normalize_output(out) for out in system(inputs, seed)]
    cached, missing = cache.partition(name, seed, inputs, keys)
    if missing:
        # Call the system on ONLY the missing inputs. This assumes output[i]
        # depends only on input[i] and the seed (not on batch composition) — the
        # usual one-prompt-one-completion case. Documented in the guide.
        fresh = list(system([inp for _, inp in missing], seed))
        if len(fresh) != len(missing):
            raise ValueError(
                f"system {name!r} seed {seed} returned {len(fresh)} outputs for "
                f"{len(missing)} inputs"
            )
        cache.put_many(
            name,
            seed,
            [(inp, out) for (_, inp), out in zip(missing, fresh, strict=True)],
            None if keys is None else [keys[i] for i, _ in missing],
        )
        # Normalize fresh outputs the same way (see _normalize_output) so a fresh
        # run scores exactly what a later cached replay — and a no-cache run —
        # would score.
        for (i, _), out in zip(missing, fresh, strict=True):
            cached[i] = _normalize_output(out)
    return [cached[i] for i in range(len(inputs))]


def compare_llms(
    systems: dict[str, Any],
    data: Sequence[Any],
    metric: Metric | dict[str, Metric],
    seeds: Sequence[int] = (0, 1, 2, 3, 4),
    *,
    test: str = "welch",
    alpha: float = 0.05,
    correction: str = "holm",
    cache: str | os.PathLike[str] | None = None,
    item_bootstrap: int = 10_000,
    clusters: Sequence[Any] | None = None,
) -> BenchmarkResult:
    """Run LLM systems on ``data`` over several seeds, score them, and compare.

    Each system is called once per seed on every input, and its outputs are
    scored by ``metric``. Every pair of systems is then compared, per metric,
    on two axes in one table: across seeds (would a re-run agree?), by
    ``compare_methods``; and across items (would another set of questions
    agree?), by a paired item-level bootstrap. The seed axis measures only
    decoding and judge noise, so a difference significant there can still
    have an item interval that includes 0. The LLM evaluation guide walks
    through reading both.

    Deprecated since 0.22 and removed in 0.23. Run each system yourself, once
    per seed (in a loop, a mushin sweep, or another harness such as
    inspect-ai), score every item, and pass the scores to `compare_scores`,
    which runs the same seed-axis test, correction and item-level bootstrap.
    It numbers the seed axis 0, 1, ...; label it with your seeds by
    ``result.data = result.data.assign_coords(seed=list(seeds))``. For a
    metric with no per-item scores (a torchmetrics corpus metric), sweep
    ``method`` (the system names) and ``seed`` with a task that returns the
    metric, and compare with ``mushin.benchmark.compare_methods(ds)``. The LLM
    evaluation guide shows both.

    Parameters
    ----------
    systems : dict[str, System]
        Each system by name: a callable ``system(inputs, seed) -> outputs``
        that returns one output per input, in order, or a config (as
        hydra-zen's ``builds`` makes) that instantiates to one. A config is
        instantiated once and reused for every seed.
    data : Sequence[Example]
        The examples: ``{"input": ..., "reference": ...}`` mappings, or bare
        inputs when the metric needs no reference.
    metric : Metric or dict[str, Metric]
        A per-example scorer ``(output, reference) -> float``, called with
        ``seed=`` too when it takes one (as ``llm_judge``'s does); a
        ``torchmetrics.Metric``, updated once with all the outputs and
        references; or a dict of them, each named by its key. A single
        scorer is named ``score``, and a single torchmetrics metric by its
        class name in snake case. A torchmetrics metric that computes a dict
        gives one metric per entry: ``<name>_<key>`` in a dict, the key
        alone for a single metric.
    seeds : Sequence[int]
        One trial per seed: at least one, none repeated.
    test : str
        The seed-axis test: ``"welch"`` (default), ``"ttest_ind"``,
        ``"ttest_rel"``, ``"wilcoxon"`` or ``"mannwhitney"``.
    alpha : float
        The significance level; the intervals on both axes cover
        ``1 - alpha``.
    correction : str
        The multiple-comparison correction, applied within each metric over
        its system pairs, on both axes: ``"holm"`` (default),
        ``"bonferroni"``, ``"fdr_bh"`` (Benjamini-Hochberg) or ``"none"``.
    cache : str or os.PathLike or None
        A directory that keeps each output by system name, seed and input. A
        later call replays a kept output instead of calling the system, and
        calls it only on the inputs not kept. The cache cannot see a change
        inside a system: give a changed system a new name, or use a new
        directory. Outputs must be JSON-serializable.
    item_bootstrap : int
        The item-level bootstrap's resamples; 0 skips it. Only per-example
        scorers give per-item scores: a torchmetrics metric's item columns
        are NaN. Its interval excludes 0 exactly when ``item_p`` is below
        ``alpha`` (per-item differences that are all rounding read as none:
        ``item_p`` 1).
    clusters : Sequence or None
        One group label per example. The bootstrap then resamples whole
        groups, as it must when examples are not independent (several
        questions about one passage); without it, the item interval of such
        data is too narrow.

    Returns
    -------
    BenchmarkResult
        ``data`` holds each system's score per metric and seed.
        ``comparisons`` holds one row per system pair and metric: the
        seed-axis test, and beside it the item-level ``item_diff``,
        ``item_ci_low``, ``item_ci_high``, ``item_p`` and
        ``item_p_corrected``.

    Raises
    ------
    ValueError
        Before any system is called: no systems, no examples, no seeds or a
        repeated one, an empty metric dict, an unknown ``test`` or
        ``correction``, an ``alpha`` not strictly between 0 and 1, a negative
        ``item_bootstrap`` or one too small for any p-value to fall below
        ``alpha`` (under 40 at 0.05), ``clusters`` of another length than
        ``data``, or names that read alike. Later: a
        system that returns another number of outputs than it was given
        inputs.
    TypeError
        Before any system is called: a system that is neither callable nor a
        config of one, or an ``item_bootstrap`` that is not an int.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    _warn_from_caller(DEPRECATION, DeprecationWarning)
    if not systems:
        raise ValueError("`systems` is empty")
    # Validate up front so a typo'd test name (or any bad value below) fails
    # before any (possibly token-spending) system calls or cache writes.
    _check_test(test)
    _check_correction(correction)
    _check_alpha(alpha)
    check_method_names(systems)
    if isinstance(metric, dict) and not metric:
        raise ValueError("`metric` battery is empty; provide at least one metric")
    if isinstance(metric, dict):
        check_metric_names(metric)
    _check_item_bootstrap(item_bootstrap, alpha)
    inputs, refs = _normalize_examples(data)
    if not inputs:
        raise ValueError("`data` is empty")
    # Validate `clusters` here, with the other up-front checks: len(inputs) is
    # already known, and deferring to paired_item_bootstrap meant a wrong-length
    # label array surfaced only after every system call had been paid for — or,
    # with item_bootstrap=0 or a torchmetrics-only battery, was never checked.
    if clusters is not None and len(clusters) != len(inputs):
        raise ValueError(
            f"`clusters` must have one label per item, got {len(clusters)} "
            f"labels for {len(inputs)} items"
        )
    if clusters is not None:
        check_cluster_labels_present(clusters)
    # Normalize references through the same JSON round-trip applied to outputs (see
    # _normalize_output), so output and reference are scored on equal footing — e.g.
    # a structured label like ("a", 1) matches an identical output, which would
    # otherwise become ["a", 1] and compare unequal.
    refs = [_normalize_output(r) for r in refs]
    # Validate seeds up front — before instantiating systems, which for hydra-zen
    # configs can load large models or trigger provider setup. Duplicate seeds are
    # the same (system, seed) trial: counting them as independent samples would
    # understate variance and inflate significance, so reject them.
    seeds = list(seeds)
    if not seeds:
        raise ValueError("`seeds` is empty; provide at least one seed")
    if len(set(seeds)) != len(seeds):
        raise ValueError(
            f"`seeds` contains duplicates ({seeds}); each seed is one trial and "
            "must be unique, as repeats are not independent samples."
        )

    # Each input's cache key, found once here rather than for every (system,
    # seed), and before any system is built: an input the cache cannot key
    # raises now, naming it, not after the first system's calls.
    keys = input_keys(inputs) if cache is not None else None

    sysmap = {name: as_system(v) for name, v in systems.items()}
    store = OutputCache(cache) if cache is not None else None

    results: dict[str, list[dict[str, float]]] = {}
    # per_items[method][metric] -> list of per-item score arrays, one per seed
    per_items: dict[str, dict[str, list[list[float]]]] = {}
    for name, system in sysmap.items():
        per_seed = []
        per_items[name] = {}
        for seed in seeds:
            outputs = _run(system, inputs, seed, store, name, keys)
            if len(outputs) != len(inputs):
                raise ValueError(
                    f"system {name!r} seed {seed} returned {len(outputs)} outputs "
                    f"for {len(inputs)} inputs"
                )
            row, items = _score(metric, outputs, refs, seed)
            per_seed.append(row)
            for metric_name, scores in items.items():
                # str(): compare_methods stringifies metric names, and the item
                # columns are matched back by that name — keying here by the raw
                # object would silently NaN a non-string battery key.
                per_items[name].setdefault(str(metric_name), []).append(scores)
        results[name] = per_seed

    ds = to_dataset(results)
    ds = ds.assign_coords(seed=list(seeds))  # use the actual seed values, not 0..n-1
    # compare_methods masks the pair of two systems constant across seeds
    # (neither has a sampling distribution), corrects over the other pairs, and
    # warns for systems constant in every metric, so the LLM and torch paths
    # handle deterministic systems identically.
    comparisons = compare_methods(ds, test=test, alpha=alpha, correction=correction)
    if item_bootstrap:
        comparisons = _attach_item_bootstrap(
            comparisons,
            per_items,
            list(sysmap),
            _row_names(ds),
            n=item_bootstrap,
            alpha=alpha,
            clusters=clusters,
            correction=correction,
        )
    return BenchmarkResult(data=ds, comparisons=comparisons, alpha=alpha)


def _row_names(ds) -> list[str]:
    """The names the comparison table gives the methods of ``ds``, in order:
    ``str()`` of each ``method`` label, as `compare_methods` writes them."""
    return [str(m) for m in ds["method"].values]


def _attach_item_bootstrap(
    comparisons,
    per_items,
    methods,
    names,
    *,
    n: int,
    alpha: float,
    clusters=None,
    correction: str = "holm",
):
    """Add paired item-level bootstrap columns to the comparison table.

    The seed-based test in ``comparisons`` measures decoding/judge noise only; it
    cannot answer whether a difference would survive a different sample of eval
    items, which is usually the larger uncertainty. This adds that answer beside
    it, deliberately in the SAME table, so a seed-significant result whose item
    interval straddles 0 is impossible to miss.

    ``item_p`` is the per-comparison bootstrap p-value; ``item_p_corrected``
    applies the same multiplicity correction, over the same family (the
    comparisons within one metric), that ``p_value`` -> ``p_corrected`` gets on
    the seed axis. Comparing three systems multiplies the chances of a spurious
    item-level "win" exactly as it does on the seed axis, so reporting a raw
    ``item_p`` beside a corrected ``p_corrected`` understates one of the two
    risks. ``item_ci_low``/``item_ci_high`` remain per-comparison intervals and
    are NOT simultaneous.

    Columns are NaN for metrics with no per-item scores (torchmetrics aggregates).

    ``names`` are ``methods`` as the table names them (`_row_names`), which
    its rows look the per-item scores up by: keyed by the systems' own names,
    any but a str (``{0: ..., 1: ...}``) raised KeyError ``'0'``, and in
    ``compare_llms`` only after every system had been called.
    """
    # A metric is eligible only if every method produced per-item scores for it.
    eligible = [
        m
        for m in {k for meth in per_items.values() for k in meth}
        if all(per_items[meth].get(m) for meth in methods)
    ]
    # Reduce over seeds: the per-item score a system gets on average.
    reduced: dict[str, dict[str, np.ndarray]] = {}
    for m in eligible:
        lengths = {len(s) for meth in methods for s in per_items[meth][m]}
        if len(lengths) != 1:  # ragged: cannot pair items across systems
            continue
        reduced[m] = {
            name: np.asarray(per_items[meth][m], dtype=float).mean(axis=0)
            for meth, name in zip(methods, names, strict=True)
        }
    # One bootstrap pass per metric: its pairs share one eval set, so they
    # resample the same indices, drawn once (paired_item_bootstraps).
    rows = list(comparisons.itertuples(index=False))
    by_metric: dict[str, list[int]] = {}
    for i, row in enumerate(rows):
        by_metric.setdefault(str(row.metric), []).append(i)
    # One row per comparison: item_diff, item_ci_low, item_ci_high, item_p.
    table = np.full((len(rows), 4), np.nan)
    for metric, where in by_metric.items():
        vals = reduced.get(metric)
        if vals is None:
            continue
        batch = paired_item_bootstraps(
            vals,
            [(rows[i].method_a, rows[i].method_b) for i in where],
            clusters=clusters,
            n_resamples=n,
            alpha=alpha,
            seed=0,
        )
        for i, stats_row in zip(where, batch, strict=True):
            table[i] = stats_row
    out = comparisons.copy()
    for j, c in enumerate(("item_diff", "item_ci_low", "item_ci_high", "item_p")):
        out[c] = table[:, j]
    # Correct within metric, matching the family compare_methods uses for the
    # seed axis. A single comparison is left untouched (nothing to correct for).
    correct = _CORRECTIONS[correction]
    item_p = table[:, 3]
    corrected = np.full(item_p.shape, np.nan)
    for where in by_metric.values():
        family = item_p[where]
        corrected[where] = correct(family) if family.size > 1 else family
    out["item_p_corrected"] = corrected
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
    the item-level bootstrap. It replaces ``compare_llms``, deprecated in 0.22
    and removed in 0.23, which ran the systems as well. For the same scores it
    gives what ``compare_llms`` gave, up to floating-point rounding in the
    means, except that it numbers the seed axis 0, 1, ... where
    ``compare_llms`` labelled it with the seeds.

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

    # Validate everything BEFORE building the dataset, and mirror the checks
    # compare_llms performs — a caller reaching compare_scores has already spent
    # the tokens elsewhere, but a silently misread array is worse than an error.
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
    per_items = {
        name: {metric_name: [list(row) for row in arr]} for name, arr in arrays.items()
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
            per_items,
            list(arrays),
            _row_names(ds),
            n=item_bootstrap,
            alpha=alpha,
            clusters=clusters,
            correction=correction,
        )
    return BenchmarkResult(data=ds, comparisons=comparisons, alpha=alpha)
