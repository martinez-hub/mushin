# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Statistics for benchmark comparison, delegated to scipy.stats."""

from __future__ import annotations

import itertools
import json
import warnings
from collections.abc import Hashable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from ._aggregate import check_dataset_labels

# name -> (callable returning (statistic, pvalue), is_paired)
_TESTS = {
    "wilcoxon": (lambda a, b: stats.wilcoxon(a, b), True),
    "ttest_rel": (lambda a, b: stats.ttest_rel(a, b), True),
    "welch": (lambda a, b: stats.ttest_ind(a, b, equal_var=False), False),
    "ttest_ind": (lambda a, b: stats.ttest_ind(a, b, equal_var=True), False),
    "mannwhitney": (lambda a, b: stats.mannwhitneyu(a, b), False),
}


def available_tests() -> list[str]:
    return list(_TESTS)


def confidence_interval(values, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using scipy's Student-t interval."""
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, mean, mean
    sem = float(stats.sem(values))
    if sem == 0.0:
        # Identical values every seed: the honest interval is the degenerate
        # point. scipy's t.interval would return (nan, nan) here (inf * 0), which
        # would show up as NaN bounds in `.summary()` for a deterministic method.
        return mean, mean, mean
    low, high = stats.t.interval(1 - alpha, n - 1, loc=mean, scale=sem)
    return mean, float(low), float(high)


def cohens_d(a, b) -> float:
    """Pooled-variance Cohen's d for two samples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        # A single observation has no variance; ddof=1 would emit "Degrees of
        # freedom <= 0". Single-run inputs are ordinary via compare_scores.
        return float("nan")
    pooled_var = ((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2)
    pooled_sd = float(np.sqrt(pooled_var))
    diff = float(a.mean() - b.mean())
    if pooled_sd == 0.0:
        # zero within-group variance: the effect is 0 only if the means also
        # match (up to floating-point roundoff); otherwise the groups are
        # perfectly separated (d is undefined / infinite) and reporting 0.0
        # would hide a real difference.
        if np.isclose(a.mean(), b.mean()):
            return 0.0
        return float("inf") if diff > 0 else float("-inf")
    return diff / pooled_sd


def cohens_dz(a, b) -> float:
    """Paired-samples Cohen's ``d_z``: ``mean(a - b) / std(a - b)``.

    The effect size matching the paired tests (``wilcoxon``, ``ttest_rel``);
    the pooled-variance ``cohens_d`` ignores the pairing and understates
    the effect when the per-seed differences are consistent.
    """
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    if d.size < 2:
        return float("nan")
    sd = float(d.std(ddof=1))
    mean = float(d.mean())
    if sd == 0.0:
        # identical differences every seed: zero effect only if that constant
        # difference is itself ~0; otherwise the shift is perfectly consistent
        # (d_z is undefined/infinite) and 0.0 would hide a real difference.
        if np.isclose(mean, 0.0):
            return 0.0
        return float("inf") if mean > 0 else float("-inf")
    return mean / sd


def _normalize_failures(val) -> list[str]:
    """``attrs['mushin_failures']`` as a list of combo strings, any vintage.

    Current writers store a JSON string. Legacy in-memory datasets used a raw
    list, a legacy 1-element list round-trips netCDF4 as a bare string, and a
    multi-element one comes back as an ndarray.
    """
    if val is None:
        return []
    if isinstance(val, str):
        try:
            parsed = json.loads(val)
        except ValueError:
            return [val]  # legacy scalar: a single combo string
        if isinstance(parsed, list):
            return [str(c) for c in parsed]
        return [str(parsed)]
    if isinstance(val, np.ndarray):
        return [str(c) for c in val.tolist()]
    if isinstance(val, (list, tuple)):
        return [str(c) for c in val]
    return [str(val)]


def _family_size(pvalues) -> int:
    """The pairs a correction adjusts together: NaN p-values (masked pairs) are
    outside the family. The one definition the corrections and the underpowered
    warning share."""
    return int(np.count_nonzero(~np.isnan(np.asarray(pvalues, dtype=float))))


def holm_correction(pvalues) -> list[float]:
    """Holm-Bonferroni step-down correction, returned in original order.

    NaN p-values (e.g. a scipy test on a single seed) stay NaN and are excluded
    from the family so they cannot corrupt the correction of the valid ones."""
    pvalues = np.asarray(pvalues, dtype=float)
    m = len(pvalues)
    order = np.argsort(pvalues)  # NaNs sort to the end
    n_valid = _family_size(pvalues)
    corrected = np.empty(m)
    running = 0.0
    for rank, idx in enumerate(order):
        p = pvalues[idx]
        if np.isnan(p):
            corrected[idx] = np.nan
            continue
        running = max(running, (n_valid - rank) * p)
        corrected[idx] = min(running, 1.0)
    return [float(c) for c in corrected]


def bonferroni_correction(pvalues) -> list[float]:
    """Bonferroni correction (``p * n_valid``, capped at 1), original order.
    NaNs stay NaN and are excluded from the family size."""
    pvalues = np.asarray(pvalues, dtype=float)
    n_valid = _family_size(pvalues)
    return [
        float("nan") if np.isnan(p) else float(min(p * n_valid, 1.0)) for p in pvalues
    ]


def bh_correction(pvalues) -> list[float]:
    """Benjamini-Hochberg (FDR) adjusted p-values, returned in original order.

    Delegates to ``scipy.stats.false_discovery_control`` (scipy >= 1.11;
    our floor is 1.13) rather than reimplementing the step-up. scipy has no NaN
    handling, so NaN p-values are held out of the family and restored as NaN,
    matching ``holm_correction``."""
    pvalues = np.asarray(pvalues, dtype=float)
    corrected = np.full(pvalues.shape, np.nan)
    valid = ~np.isnan(pvalues)
    if valid.any():
        corrected[valid] = stats.false_discovery_control(pvalues[valid], method="bh")
    return [float(c) for c in corrected]


def _no_correction(pvalues) -> list[float]:
    return [float(p) for p in pvalues]


_CORRECTIONS = {
    "holm": holm_correction,
    "bonferroni": bonferroni_correction,
    "fdr_bh": bh_correction,
    "none": _no_correction,
}


def available_corrections() -> list[str]:
    return list(_CORRECTIONS)


# Only a str can name a test or correction: anything else (a list, or a 0-d
# numpy array that compares equal to a name, passed by mistake) is reported as
# unknown here, before any paid work, rather than failing at the dict lookup.
def _check_test(test: str) -> None:
    if not isinstance(test, str) or test not in _TESTS:
        raise ValueError(f"unknown test {test!r}; choose from {available_tests()}")


def _check_correction(correction: str) -> None:
    if not isinstance(correction, str) or correction not in _CORRECTIONS:
        raise ValueError(
            f"unknown correction {correction!r}; choose from {available_corrections()}"
        )


#: The rank tests: their p-values are discrete, so at a given seed count they
#: have a floor no separation gets under (a paired Wilcoxon over 3 seeds never
#: goes below p=0.25). A parametric test's p-value falls without bound as the
#: separation grows relative to the spread, so once it can run its floor is 0.
_RANK_TESTS = frozenset({"wilcoxon", "mannwhitney"})


def _best_case_p(test: str, n_seeds: int) -> float | None:
    """The smallest p-value ``test`` can produce at ``n_seeds`` seeds: the probe
    on maximally separated samples for a rank test, 0 for a parametric test
    that runs; None when the test cannot run at that size."""
    if test not in _TESTS:
        return None
    func, _ = _TESTS[test]
    # Distinct, same-sign paired differences (i + 1000): identical differences
    # are ties, which send scipy's Wilcoxon down its asymptotic path at larger
    # n, where the p-value sits above the exact floor real data reaches.
    a = 2.0 * np.arange(n_seeds) + 1000.0
    b = np.arange(n_seeds, dtype=float)
    try:
        with warnings.catch_warnings():
            # This is a synthetic best-case probe, not a real comparison. Any
            # numeric warning it provokes is an artefact of the probe and varies
            # by scipy version (the floor warns where current scipy does not), so
            # it must never surface to the caller.
            warnings.simplefilter("ignore")
            _, p = func(a, b)
    except ValueError:
        return None  # test could not even run at this n; nothing useful to say
    p = float(p)
    # A parametric test at one seed gives NaN: no sampling distribution, which
    # compare_methods reports as not significant; a floor is nothing to say.
    if np.isnan(p):
        return None
    return p if test in _RANK_TESTS else 0.0


def _underpowered(
    test: str, n_seeds: int, alpha: float, n_comparisons: int, correction: str
) -> tuple[str, str] | None:
    """Why ``test`` cannot reach ``alpha``, as the two halves of a warning (a
    scope such as " for metric 'loss'" goes between them), or None when it can.

    Significance is ``p_corrected < alpha``, so a best case that lands exactly
    on ``alpha`` cannot reach it. The best-case corrected p-value is the
    correction run on a family of ``n_comparisons`` copies of the best-case p:
    under Holm or Bonferroni that is ``n_comparisons`` times it, so the bar a
    pair must clear is ``alpha / n_comparisons``; Benjamini-Hochberg's step-up
    leaves equally extreme p-values unchanged and ``"none"`` adjusts nothing, so
    for those the bar stays ``alpha``. Running the real correction keeps this
    right for any correction added to ``_CORRECTIONS`` later."""
    # Validated before the probe, so a typo is caught whatever the test says.
    _check_correction(correction)
    if n_comparisons < 1:
        raise ValueError(f"n_comparisons must be at least 1, got {n_comparisons!r}")
    p = _best_case_p(test, n_seeds)
    if p is None:
        return None
    family = int(n_comparisons)
    correct = _CORRECTIONS[correction]
    best = min(correct([p] * family)) if family > 1 else p
    if best < alpha:
        return None
    if p < alpha:
        # The test alone could reach alpha; the correction over the family is
        # what puts it out of reach, so say so, and offer the remedies that act
        # on the family too.
        return (
            f"test={test!r} cannot reach alpha={alpha} with {n_seeds} seeds over "
            f"{family} method pairs under correction={correction!r}",
            f" (best-case p={p:.4g}, corrected {best:.4g}); use more seeds, "
            f"compare fewer methods, or a parametric test such as test='welch'.",
        )
    return (
        f"test={test!r} cannot reach alpha={alpha} with {n_seeds} seeds",
        f" (best-case p={p:.4g}); use more seeds or a parametric test "
        f"such as test='welch'.",
    )


def warn_if_underpowered(
    test: str,
    n_seeds: int,
    alpha: float,
    n_comparisons: int = 1,
    correction: str = "holm",
) -> None:
    """Warn if ``test`` cannot reach ``alpha`` at ``n_seeds`` seeds.

    A probe on maximally-separated samples of size ``n_seeds`` decides whether
    the test can run at all (NaN or an error means there is nothing to say).
    For a rank test the probe's p-value is the floor no separation gets under;
    a parametric test that runs has a floor of 0. The floor, corrected over a
    family of ``n_comparisons`` p-values with ``correction``, must be below
    ``alpha`` (the comparison that decides significance). Under Holm or
    Bonferroni the family raises it: Wilcoxon needs 6 seeds for one pair but 7
    for the three pairs of three methods. ``"fdr_bh"`` and ``"none"`` leave it
    at the single pair's.
    """
    reason = _underpowered(test, n_seeds, alpha, n_comparisons, correction)
    if reason is not None:
        warnings.warn("".join(reason), UserWarning, stacklevel=2)


#: Below this many resampling UNITS (items, or clusters when grouped) the
#: percentile bootstrap is too miscalibrated to trust (measured ~49%
#: false-positive rate at 2 units, ~16% at 5).
_MIN_BOOTSTRAP_UNITS = 20

#: Cap on index cells materialized per resampling block, bounding peak memory
#: independently of the eval-set size.
_BOOTSTRAP_CELL_BUDGET = 2_000_000


#: The start of the warning for a dataset with one seed. `compare_scores`
#: leaves it out for a single run (1-D scores), whose masked seed columns its
#: docs describe and whose item-level columns are the comparison.
_ONE_SEED_WARNING = "one seed per method: "


class IncompleteSweepError(RuntimeError):
    """Raised when statistics are requested on a sweep that has failed/missing runs."""


def _is_constant(values) -> bool:
    """True if values have no meaningful within-group variance (``np.allclose`` to
    the first), so they form no sampling distribution. Mirrors the between-group
    ``np.allclose`` short-circuit below; sub-epsilon float jitter counts as
    constant rather than leaking into a catastrophic-cancellation p-value."""
    arr = np.asarray(values, dtype=float)
    return bool(np.allclose(arr, arr[0]))


def compare_methods(
    ds: xr.Dataset,
    test: str = "wilcoxon",
    alpha: float = 0.05,
    correction: str = "holm",
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Pairwise comparison of methods for every metric in ``ds``.

    ``correction`` (one of ``available_corrections``: ``"holm"`` default,
    ``"bonferroni"``, ``"fdr_bh"`` for Benjamini-Hochberg FDR, ``"none"`` for
    raw p-values) is applied **per metric** across the method pairs; the
    family is one metric's pairs, not the whole battery, so scanning for
    "significant on any metric" across a large battery still inflates
    family-wise error. A method whose
    scores are constant across all seeds (for a metric) has no sampling
    distribution, so comparisons involving it are masked; ``p_value``,
    ``p_corrected`` and ``effect_size`` become ``NaN`` and ``significant`` is
    ``False``, rather than reporting a duplicated-point p-value of ~0 and a
    meaningless ±huge effect size; Holm is then applied over the surviving pairs.
    Emits a warning when ``test`` cannot reach ``alpha`` at the dataset's seed
    count for the family of pairs that ``correction`` adjusts (under Holm, the
    three pairs of three methods need a seventh Wilcoxon seed), and when a
    method is constant across seeds in *every* metric (over the seeds it
    completed, under ``allow_incomplete``, where one that completed fewer
    than two in a metric is warned of as such). A method masked in only some
    metrics is not warned of: its NaN p-values there say so. A dataset with
    one seed masks every pair, and gets one warning saying so, not one per
    method.

    ``allow_incomplete`` (default ``False``): when ``True``, an incomplete sweep
    is compared anyway (with a warning) instead of raising, computing stats over
    only the completed cells. Use it for exploratory analysis of a ``sample=`` or
    budget-limited sweep; the result may be under-powered or biased.

    Raises
    ------
    IncompleteSweepError
        If ``ds.attrs["mushin_failures"]`` or ``ds.attrs["mushin_skipped"]`` is a
        non-empty list: the sweep that produced ``ds`` had failed runs (recorded
        under ``on_error="nan"``) or cells that were never run (skipped by a
        ``sample=`` subset or an exhausted ``max_total_seconds`` budget), unless
        ``allow_incomplete=True``. A dataset without those attrs (a plain user
        dataset or a clean, fully-completed sweep) is unaffected. This is keyed
        purely on the completeness signals, never on raw NaN values in the data,
        so a metric that is legitimately NaN for other reasons does not trigger
        it.
    ValueError
        If two ``method`` labels, or two data variable names, read the same as
        text: the rows name both by ``str()``, so they could not be told apart.
        Labels of any type are compared otherwise (an integer method id from a
        sweep names its rows ``"0"``, ``"1"``, ...).
    """
    # Refuse an incomplete sweep — failed cells (on_error="nan") AND cells that
    # were never run (skipped by a `sample=` subset or an exhausted
    # `max_total_seconds` budget). Both leave NaN in the grid, so computing stats
    # over them silently would under-power or bias the result. Keyed on the
    # completeness *signals* (attrs), never on raw NaN values, so a metric that is
    # legitimately NaN for other reasons does not trigger it.
    failures = _normalize_failures(ds.attrs.get("mushin_failures"))
    skipped = _normalize_failures(ds.attrs.get("mushin_skipped"))
    if failures or skipped:
        if not allow_incomplete:
            reasons = []
            if failures:
                reasons.append(
                    f"{len(failures)} run(s) failed ({', '.join(map(str, failures))})"
                )
            if skipped:
                reasons.append(
                    f"{len(skipped)} cell(s) not run/skipped "
                    f"({', '.join(map(str, skipped))})"
                )
            raise IncompleteSweepError(
                "; ".join(reasons) + ". Complete the sweep (fix failures and "
                "resume, or resume without `sample`/with more time) before "
                "comparing, or pass allow_incomplete=True to compute stats on the "
                "partial grid."
            )
        warnings.warn(
            f"comparing an incomplete sweep ({len(failures) + len(skipped)} "
            "cell(s) failed/skipped, NaN in the grid); statistics use only the "
            "completed cells and may be under-powered or biased.",
            UserWarning,
            stacklevel=2,
        )
    _check_test(test)
    _check_correction(correction)
    check_dataset_labels(ds)
    correct = _CORRECTIONS[correction]
    n_seeds = int(ds.sizes["seed"])
    func, is_paired = _TESTS[test]
    # Rows name methods by str(); values are selected by position, so a label
    # of any type (an integer method id from a sweep) selects its own row.
    methods = [str(m) for m in ds["method"].values]

    rows = []
    constant_metric_count: dict[str, int] = {}  # method -> #metrics it is constant in
    # method -> how many seeds it completed in each metric it is constant in,
    # for the warning's diagnosis: identical scores over two or more, or too
    # few seeds (fewer than two completed, under allow_incomplete).
    constant_seed_counts: dict[str, list[int]] = {}
    # The family each metric's correction adjusted: masked pairs (NaN p) are
    # outside it, so a constant method shrinks it. The underpowered warning is
    # judged on these after the loop, since with k methods the smallest p-value
    # must clear alpha / m for the m pairs, not alpha.
    families: dict[Hashable, int] = {}  # keyed by the data variable itself
    for metric in ds.data_vars:
        vals = {m: ds[metric].isel({"method": i}).values for i, m in enumerate(methods)}
        # A method with no within-group variance has no sampling distribution.
        # Constancy is judged over the COMPLETED (non-NaN) seeds, so the mask
        # holds on the allow_incomplete path too — NaN would defeat allclose
        # and let a deterministic method leak into a reported significance.
        completed = {
            m: (lambda f: f[~np.isnan(f)])(np.asarray(vals[m], dtype=float))
            for m in methods
        }
        constant = {
            m
            for m in methods
            # Fewer than 2 completed seeds is the same situation as zero
            # variance: no sampling distribution. Running the test anyway makes
            # scipy divide by zero (ttest_rel/ttest_ind leak a RuntimeWarning,
            # version-dependently) for a result that is NaN regardless. Single-run
            # inputs are ordinary via compare_scores.
            if completed[m].size < 2 or _is_constant(completed[m])
        }
        for m in constant:
            constant_metric_count[m] = constant_metric_count.get(m, 0) + 1
            constant_seed_counts.setdefault(m, []).append(int(completed[m].size))
        recs, pvals = [], []
        for a, b in itertools.combinations(methods, 2):
            va, vb = vals[a], vals[b]
            if allow_incomplete:
                # Compute over the seeds completed for BOTH methods: drop pairs
                # where either cell is missing (NaN). ±Inf is a real completed
                # value (e.g. diverged loss) and stays. No-op for a complete
                # grid (nothing is NaN), so the normal path is unchanged.
                _fa = np.asarray(va, dtype=float)
                _fb = np.asarray(vb, dtype=float)
                _ok = ~np.isnan(_fa) & ~np.isnan(_fb)
                va, vb = _fa[_ok], _fb[_ok]
                if va.size < 2:
                    # too few completed pairs to form a test
                    recs.append(
                        {
                            "metric": str(metric),
                            "method_a": a,
                            "method_b": b,
                            "mean_diff": float("nan"),
                            "effect_size": float("nan"),
                            "p_value": float("nan"),
                        }
                    )
                    pvals.append(float("nan"))
                    continue
            # Match the effect size to the test: paired tests get d_z over the
            # per-seed differences; unpaired tests get the pooled-variance d.
            eff = cohens_dz(va, vb) if is_paired else cohens_d(va, vb)
            if a in constant or b in constant:
                # A method with zero within-group variance has no valid sampling
                # distribution, so any comparison involving it is masked (regardless
                # of whether the means happen to match). NaN p excludes this pair
                # from the Holm family (see holm_correction), so survivors are
                # corrected over the reduced set; the meaningless ±huge effect size
                # is NaN'd too.
                p = float("nan")
                eff = float("nan")
            elif np.allclose(va, vb):
                # Indistinguishable methods that DO have within-group variance:
                # no difference -> p=1.0.
                p = 1.0
            else:
                _, p = func(va, vb)
                p = float(p)
            recs.append(
                {
                    "metric": str(metric),
                    "method_a": a,
                    "method_b": b,
                    "mean_diff": float(np.mean(va) - np.mean(vb)),
                    "effect_size": eff,
                    "p_value": p,
                }
            )
            pvals.append(p)
        corrected = correct(pvals) if len(pvals) > 1 else pvals
        # The same count the corrections use for their family size; a family of
        # 0 (every pair masked) is judged as the single pair, which is what the
        # seed count alone can say.
        families[metric] = max(_family_size(pvals), 1)
        for rec, pc in zip(recs, corrected, strict=True):
            rec["p_corrected"] = float(pc)
            rec["significant"] = False if np.isnan(pc) else bool(pc < alpha)
            rows.append(rec)

    # Judged per metric: a metric that masks a method has a smaller family,
    # which may still reach alpha while another metric's cannot. One warning per
    # distinct reason, naming its metrics unless it holds for all of them (or
    # there is no metric, when the single pair's floor is all there is to say).
    reasons: dict[tuple[str, str], list[str]] = {}
    for family in sorted(set(families.values()) or {1}):  # one probe per family
        reason = _underpowered(test, n_seeds, alpha, family, correction)
        if reason is not None:
            named = [m for m, f in families.items() if f == family]
            reasons.setdefault(reason, []).extend(named)
    for (head, tail), named in reasons.items():
        scope = ""
        if families and len(named) < len(families):
            noun = "metric" if len(named) == 1 else "metrics"
            scope = f" for {noun} " + ", ".join(repr(str(m)) for m in named)
        warnings.warn(head + scope + tail, UserWarning, stacklevel=2)

    # With one seed in the grid every method is "constant", which says nothing
    # about any of them: one warning for the grid, when it has a pair to mask.
    if n_seeds < 2:
        if families and len(methods) > 1:
            warnings.warn(
                _ONE_SEED_WARNING + "a seed-based test needs two or more, so "
                "every comparison is masked (NaN p-value, not significant), not "
                "tested. Run more seeds to compare the methods.",
                UserWarning,
                stacklevel=2,
            )
    # Warn for methods constant across seeds in *every* metric (they ignore the
    # seed): the seeds are duplicated points, not independent samples.
    # Under allow_incomplete a method's completed seeds are counted, not the
    # grid's: one that completed fewer than two in a metric is not shown to
    # ignore the seed, it has too few seeds to say anything.
    for m in sorted(methods) if n_seeds >= 2 else ():
        if families and constant_metric_count.get(m, 0) == len(families):
            counts = constant_seed_counts[m]
            if min(counts) < 2:
                warnings.warn(
                    f"method {m!r} completed fewer than two seeds in "
                    + ("every metric" if max(counts) < 2 else "some metrics")
                    + (
                        ""
                        if max(counts) < 2
                        else ", and scored the same on every seed it completed "
                        "in the others"
                    )
                    + ": a comparison involving it has no sampling distribution "
                    "and is masked (NaN), not tested.",
                    UserWarning,
                    stacklevel=2,
                )
                continue
            seeds = (
                f"all {n_seeds}"
                if set(counts) == {n_seeds}
                else f"all {min(counts)}"
                + ("" if min(counts) == max(counts) else f"-{max(counts)}")
                + " completed"
            )
            warnings.warn(
                f"method {m!r} produced identical scores across {seeds} "
                "seeds: it is deterministic or ignores the seed, so seed-based "
                "significance involving it is not meaningful (the seeds are "
                "duplicated points, not independent samples).",
                UserWarning,
                stacklevel=2,
            )

    return pd.DataFrame(
        rows,
        columns=[
            "metric",
            "method_a",
            "method_b",
            "mean_diff",
            "effect_size",
            "p_value",
            "p_corrected",
            "significant",
        ],
    )


def paired_item_bootstrap(
    a_items,
    b_items,
    *,
    clusters=None,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float, float]:
    """Paired bootstrap over EVAL ITEMS -> ``(mean_diff, ci_low, ci_high, p_value)``.

    ``a_items``/``b_items`` are per-item scores for two systems on the *same* eval
    set (already reduced over seeds), so ``d_i = a_i - b_i`` is a paired
    per-item difference. Resampling items with replacement answers the question
    seed-based testing cannot: *would this difference survive a different sample
    of eval items?* This is the standard paired bootstrap of Koehn (2004).

    This is complementary to, not a replacement for, the seed-based test:
    seeds capture decoding/judge noise, items capture eval-set uncertainty. The
    latter is usually far larger, so a seed-significant difference whose item
    interval straddles 0 is not a result you should report.

    ``p_value`` is the two-sided proportion of resamples whose mean difference
    falls on the opposite side of 0 from the observed one (doubled, capped at 1),
    with the standard +1 smoothing so it is never exactly 0.

    ``clusters``: an optional per-item group label. Eval items are often **not
    independent**: several questions about one passage, or several prompts from
    one document, share whatever makes that source easy or hard. Resampling such
    items individually treats correlated observations as independent and yields
    an interval that is too narrow. Passing ``clusters`` switches the resampling
    unit from the item to the **cluster** (the standard cluster bootstrap):
    whole groups are drawn with replacement, so within-group correlation is
    preserved and unequal group sizes are handled automatically.
    """
    return paired_item_bootstraps(
        {"a": a_items, "b": b_items},
        [("a", "b")],
        clusters=clusters,
        n_resamples=n_resamples,
        alpha=alpha,
        seed=seed,
        _stacklevel=4,
    )[0]


def paired_item_bootstraps(
    systems: Mapping[Any, Any],
    pairs: Sequence[tuple[Any, Any]],
    *,
    clusters=None,
    n_resamples: int = 10_000,
    alpha: float = 0.05,
    seed: int = 0,
    _stacklevel: int = 3,
) -> list[tuple[float, float, float, float]]:
    """``paired_item_bootstrap`` for every ``(a, b)`` in ``pairs``, over the
    per-item scores in ``systems``, in one pass over the resamples.

    Every system must score the same eval set (one score per item, in the same
    order), which is what makes the pass shared: each pair then resamples the
    same number of units, so the per-pair calls drew the very same indices, and
    drawing them once for all pairs (``rng.integers`` was about 70% of the time)
    changes nothing but the speed. Each result is bit-identical to the per-pair
    call with the same ``seed``, and the validation, early returns and warnings
    of the per-pair call happen for each pair, in order, as before. Pairs of
    different lengths raise ``ValueError``.

    ``_stacklevel`` points the warnings at the caller; the per-pair wrapper adds
    its own frame.
    """
    results: list[tuple[float, float, float, float] | None] = []
    to_resample: list[
        tuple[int, float, np.ndarray]
    ] = []  # (pair index, observed, d or sums)
    # The cluster labels are shared, so they are validated and factorized once,
    # at the point the first per-pair call would have: after that pair's own
    # checks, so a sweep of tiny or non-finite inputs returns NaN before the
    # labels are read.
    codes = sizes = None
    n_items = None
    for a_items, b_items in ((systems[a], systems[b]) for a, b in pairs):
        a = np.asarray(a_items, dtype=float)
        b = np.asarray(b_items, dtype=float)
        if a.shape != b.shape:
            raise ValueError(
                f"paired bootstrap needs equal-length per-item scores, got "
                f"{a.shape} and {b.shape}"
            )
        d = a - b
        if n_items is None:
            n_items = d.size
        elif d.size != n_items:
            raise ValueError(
                "every system must score the same items: one pair has "
                f"{d.size} per-item scores and another {n_items}"
            )
        observed = float(d.mean())
        if d.size < 2 or not np.isfinite(d).all():
            results.append((observed, float("nan"), float("nan"), float("nan")))
            continue
        if clusters is not None and codes is None:
            codes, sizes = _cluster_units(clusters, d.shape)
        done, values = _bootstrap_prelude(d, observed, codes, sizes, _stacklevel)
        if done is not None:
            results.append(done)
            continue
        results.append(None)
        to_resample.append((len(results) - 1, observed, values))

    if to_resample:
        means = _bootstrap_means(
            [values for _, _, values in to_resample], sizes, n_resamples, seed
        )
        for (i, observed, _), m in zip(to_resample, means, strict=True):
            results[i] = _bootstrap_summary(observed, m, alpha, n_resamples)
    return results  # type: ignore[return-value]


def check_cluster_labels_present(clusters) -> None:
    """Raise ValueError if any of ``clusters`` is missing (NaN or None).

    `compare_llms` and `compare_scores` call this with their other checks,
    before any system runs: in `_cluster_units` alone, a missing label was
    found only by the item bootstrap, after every system call, and never with
    ``item_bootstrap=0`` or a metric that scores no item."""
    # The labels both as given and as `np.asarray` makes them (which
    # `_cluster_units` groups). The array alone misses a list of strings with
    # a NaN among them (what a pandas text column's `tolist()` gives): it
    # holds strings, the NaN as "nan", one more group. The labels as given
    # alone miss a list of datetime64 scalars with a NaT, which the array
    # holds as None.
    given = clusters.tolist() if isinstance(clusters, np.ndarray) else list(clusters)
    grouped = np.asarray(clusters).tolist()
    # Checked dtype-agnostically: `v != v` is True for float, complex and
    # OBJECT-dtype NaN alike (a float-only `dtype.kind == "f"` test misses
    # `df.to_numpy()[:, 0]`, which upcasts to object). NaT is excluded
    # deliberately — datetime64 groups correctly.
    if any(
        v is None or (v != v and not isinstance(v, np.datetime64))
        for v in (*given, *grouped)
    ):
        raise ValueError(
            "`clusters` contains missing label(s) (NaN/None); every item must "
            "carry a real group id, or it would be excluded from or split out "
            "of the resampling. Drop or impute those items first."
        )


def _cluster_units(clusters, shape: tuple) -> tuple[np.ndarray, np.ndarray]:
    """``(codes, sizes)`` of the cluster labels: each item's group index and
    each group's item count. ``shape`` is the per-item scores', which the
    labels must match."""
    labels = np.asarray(clusters)
    if labels.shape != shape:
        raise ValueError(
            f"`clusters` must have one label per item, got {labels.shape} for {shape} items"
        )
    check_cluster_labels_present(clusters)
    flat = labels.tolist()
    if labels.dtype.kind == "O":
        # np.unique sorts, and object arrays sort unreliably (mixed types
        # raise; NaN is unorderable), which silently splits equal labels into
        # separate codes. A dict factorization groups by equality directly.
        mapping: dict = {}
        codes = np.array(
            [mapping.setdefault(v, len(mapping)) for v in flat], dtype=np.intp
        )
    else:
        # return_inverse gives every item a code, so groups always partition
        # the data (and it avoids an O(n_groups * n) rescan).
        codes = np.unique(labels, return_inverse=True)[1].ravel()
    return codes, np.bincount(codes).astype(float)


def _bootstrap_prelude(d, observed: float, codes, sizes, stacklevel: int):
    """The checks before resampling one pair. Returns ``(result, None)`` when
    the pair needs no resampling, else ``(None, values)``: the per-item
    differences, or with clusters the per-cluster sums of them."""
    # Resolve the resampling unit first: with clusters the effective sample size
    # is the number of GROUPS, not items, and both the degeneracy and small-n
    # checks below must be judged on that unit.
    sums = None if codes is None else np.bincount(codes, weights=d)
    n_units = d.size if codes is None else sizes.size
    unit = "items" if codes is None else "clusters"
    if n_units < 2:
        # One resampling unit has no sampling distribution at all.
        return (observed, float("nan"), float("nan"), float("nan")), None

    # Degeneracy is a property of the RESAMPLED distribution. Un-clustered that
    # means every item difference identical; clustered it means every cluster
    # MEAN identical, which the item-level ptp() would miss.
    # np.allclose, not exact equality: _is_constant already treats sub-epsilon
    # jitter as constant on the seed axis, and exact `ptp == 0` would let
    # rounding-degenerate values through into a zero-width interval.
    unit_values = d if codes is None else sums / sizes
    if _is_constant(unit_values):
        # Point-mass resample: naively a zero-width interval and the floor
        # p-value at any n. Mirror how compare_methods treats the seed axis —
        # indistinguishable -> p=1, constant-but-nonzero -> masked.
        if np.isclose(observed, 0.0):
            return (observed, observed, observed, 1.0), None
        warnings.warn(
            f"every {unit[:-1]} shows an identical difference of {observed:g}, so "
            "the bootstrap has no sampling distribution and cannot bound the "
            "eval-set uncertainty (reporting NaN rather than a zero-width "
            "interval). For an all-or-nothing binary metric, use an exact sign "
            "test on the discordant items instead.",
            UserWarning,
            stacklevel=stacklevel,
        )
        return (observed, float("nan"), float("nan"), float("nan")), None

    if n_units < _MIN_BOOTSTRAP_UNITS:
        # Measured under a true null: ~49% false-positive rate at 2 units, ~16%
        # at 5. Judged on CLUSTERS when clustered — a 500-item/4-cluster eval is
        # a 4-sample problem, not a 500-sample one. Warn rather than mask,
        # matching warn_if_underpowered on the seed axis.
        warnings.warn(
            f"bootstrap over only {n_units} {unit}: the percentile interval is "
            f"unreliable below ~{_MIN_BOOTSTRAP_UNITS} {unit} and the p-value is "
            "anti-conservative. Treat the interval as indicative only.",
            UserWarning,
            stacklevel=stacklevel,
        )
    return None, (d if codes is None else sums)


def _bootstrap_means(values: list, sizes, n_resamples: int, seed: int):
    """The resampled mean difference of every pair, ``(len(values), n_resamples)``.
    ``values`` holds each pair's per-item differences, or with clusters (``sizes``
    not None) its per-cluster sums; every entry has one value per unit."""
    n_units = values[0].size
    rng = np.random.default_rng(seed)
    means = np.empty((len(values), n_resamples))
    # Chunked so peak memory does not scale with n_resamples * n_units (a 20k-item
    # eval set would otherwise allocate gigabytes at the default 10_000
    # resamples). Drawing in blocks consumes the SAME rng stream, so results stay
    # bit-identical to an unchunked draw.
    block = max(1, _BOOTSTRAP_CELL_BUDGET // n_units)
    for begin in range(0, n_resamples, block):
        k = min(block, n_resamples - begin)
        draw = rng.integers(0, n_units, size=(k, n_units))
        drawn_sizes = None if sizes is None else sizes[draw].sum(axis=1)
        for p, v in enumerate(values):
            if sizes is None:
                means[p, begin : begin + k] = v[draw].mean(axis=1)
            else:
                # Ratio of sums over the drawn groups: the usual cluster-bootstrap
                # estimator, which weights each drawn group by its own size.
                means[p, begin : begin + k] = v[draw].sum(axis=1) / drawn_sizes
    return means


def _bootstrap_summary(observed: float, means, alpha: float, n_resamples: int):
    low, high = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    # Two-sided: how often does a resample land on the other side of 0?
    opposite = (means <= 0).sum() if observed > 0 else (means >= 0).sum()
    p = min(1.0, 2.0 * (opposite + 1) / (n_resamples + 1))
    return observed, float(low), float(high), float(p)
