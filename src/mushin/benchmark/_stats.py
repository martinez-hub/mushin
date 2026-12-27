# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Statistics for benchmark comparison, delegated to scipy.stats."""

from __future__ import annotations

import itertools
import json
import math
import numbers
import warnings
from collections.abc import Hashable, Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import xarray as xr
from scipy import stats

from ._aggregate import check_dataset_labels

#: Mann-Whitney's exact p-value counts the ways to split the pooled seeds
#: between the two methods. Past this many, int64 cannot count them and
#: scipy's normal approximation takes over: at over 32 seeds a method, where
#: its p-values sit far below any alpha.
_EXACT_SPLITS = 2**62

#: Wilcoxon's exact p-value counts the 2**n sign patterns of n differences.
#: scipy computes it exactly up to this many seeds when nothing ties.
_WILCOXON_EXACT_SEEDS = 50


def _exact_two_sided(counts: np.ndarray, observed: int) -> float:
    """The two-sided p-value of the statistic ``observed`` under a null
    distribution given as ``counts`` (the equally likely arrangements giving
    each value): twice its smaller tail, at most 1, as scipy's exact tests
    give. Divided in integers, so a p-value on a test's floor is the floor
    `_best_case_p` reports, to the last bit."""
    total = int(counts.sum())
    low = int(counts[: observed + 1].sum())
    high = int(counts[observed:].sum())
    return min(1.0, float(Fraction(2 * min(low, high), total)))


def _mannwhitney_p(a, b) -> float:
    """Mann-Whitney U's two-sided p-value, exact wherever the splits of the
    seeds can be counted (`_EXACT_SPLITS`).

    scipy's is exact only for untied scores with at most 8 seeds in a group.
    With a tie it takes the normal approximation, which at a few seeds is far
    below the exact value: 0.22 for [0, 0] against [1, 2], where the scores
    are one of six equally likely splits and p is 1/3. A method constant
    across seeds ties with itself on every seed, and a metric such as
    accuracy on a small set ties often. Past 8 seeds scipy approximates
    untied scores too, and a tie's correction to the approximation took a
    pair below the floor the underpowered warning reports. Here the rank
    sum's null distribution is counted over every split of the pooled seeds,
    a tie scored at its mid-rank: the permutation test scipy's documentation
    recommends for small tied samples, counted rather than enumerated."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    pooled = np.concatenate([a, b])
    m = min(a.size, b.size)
    if np.isnan(pooled).any() or m == 0 or math.comb(pooled.size, m) >= _EXACT_SPLITS:
        return float(stats.mannwhitneyu(a, b).pvalue)
    # Mid-ranks are multiples of 1/2, so doubled they count in integers.
    ranks = np.rint(2 * stats.rankdata(pooled)).astype(np.int64)
    smaller = ranks[: a.size] if a.size == m else ranks[a.size :]
    top = int(np.sort(ranks)[-m:].sum())  # the largest sum m seeds' ranks have
    # ways[j, s]: the ways to choose j of the seeds so far with rank sum s.
    # At most C(N, m) (m <= N / 2), which _EXACT_SPLITS keeps within int64.
    ways = np.zeros((m + 1, top + 1), dtype=np.int64)
    ways[0, 0] = 1
    for r in ranks:
        ways[1:, r:] = ways[1:, r:] + ways[:-1, : top + 1 - r]
    return _exact_two_sided(ways[m], int(smaller.sum()))


def _wilcoxon_p(a, b) -> float:
    """The Wilcoxon signed-rank test's two-sided p-value, exact up to
    `_WILCOXON_EXACT_SEEDS` seeds whether or not the differences tie.

    scipy's is exact there only when no differences tie and none is zero, and
    what it does otherwise depends on its version: 1.13 compares tied ranks
    with the untied distribution (0.3125 for differences 4, 3, 2, 1, -1, -2,
    whose exact p-value is 0.34375) and takes the normal approximation on a
    zero difference at any size (0.50 for 1, -1, 2, -2, 3, 0, exactly
    0.6875), while later releases count the sign patterns at up to 13
    seeds and approximate past that. A zero difference is dropped, scipy's
    default (``zero_method="wilcox"``), and the signed-rank sum's null
    distribution is counted over the sign patterns of the rest, a tie scored
    at its mid-rank."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    nonzero = d[d != 0]
    if np.isnan(d).any() or d.size > _WILCOXON_EXACT_SEEDS or nonzero.size == 0:
        return float(stats.wilcoxon(a, b).pvalue)
    ranks = np.rint(2 * stats.rankdata(np.abs(nonzero))).astype(np.int64)
    total = int(ranks.sum())
    # ways[s]: the sign patterns of the differences so far whose positive
    # ranks sum to s; at most 2**50.
    ways = np.zeros(total + 1, dtype=np.int64)
    ways[0] = 1
    for r in ranks:
        ways[r:] = ways[r:] + ways[: total + 1 - r]
    return _exact_two_sided(ways, int(ranks[nonzero > 0].sum()))


def _unit_scaled(*groups) -> tuple[list[np.ndarray], int]:
    """``groups`` times the one power of two, ``2**-e``, that brings their
    largest magnitude into [0.5, 1), and ``e``. A group holding inf or NaN,
    or nothing but zeros, has no such power: all come back as they are, with 0.

    A variance is taken of these, never of the scores: the square of a number
    under about 1e-154 is 0 in float64, and of one over about 1e154 inf, so
    the units a metric is in decided its statistics (scores near 1e-186 had
    no spread, hence an infinite effect size and p = 0). A power of two
    multiplies exactly, so the results at any other size are the same to the
    last bit."""
    arrays = [np.asarray(g, dtype=float) for g in groups]
    largest = max((float(np.max(np.abs(g))) for g in arrays if g.size), default=0.0)
    if largest == 0.0 or not math.isfinite(largest):
        return arrays, 0
    exponent = math.frexp(largest)[1]
    return [np.ldexp(g, -exponent) for g in arrays], exponent


def _ttest_rel_p(a, b) -> float:
    """The paired t-test's two-sided p-value. It reads the per-seed
    differences alone, so it is given those, at a scale their squares keep
    (`_unit_scaled`): scores near 1 can differ by 1e-186 where both have a
    seed near 0."""
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float(stats.ttest_rel(a, b).pvalue)
    (d,), _ = _unit_scaled(np.asarray(a, dtype=float) - np.asarray(b, dtype=float))
    return float(stats.ttest_rel(d, np.zeros_like(d)).pvalue)


def _ttest_ind_p(a, b, *, equal_var: bool) -> float:
    """The unpaired t-test's two-sided p-value (Welch's unless
    ``equal_var``), at a scale the scores' squares keep (`_unit_scaled`). One
    scale does for both groups, as each varies by more than float32 rounding
    (`_test_pair` takes a constant one elsewhere): the larger's variance is
    kept, and a smaller one's that is lost beside it counted for nothing."""
    (a, b), _ = _unit_scaled(a, b)
    return float(stats.ttest_ind(a, b, equal_var=equal_var).pvalue)


# name -> (callable returning the two-sided p-value, is_paired)
_TESTS = {
    "wilcoxon": (_wilcoxon_p, True),
    "ttest_rel": (_ttest_rel_p, True),
    "welch": (lambda a, b: _ttest_ind_p(a, b, equal_var=False), False),
    "ttest_ind": (lambda a, b: _ttest_ind_p(a, b, equal_var=True), False),
    "mannwhitney": (_mannwhitney_p, False),
}


def available_tests() -> list[str]:
    return list(_TESTS)


def confidence_interval(values, alpha: float = 0.05) -> tuple[float, float, float]:
    """Return ``(mean, ci_low, ci_high)`` using scipy's Student-t interval."""
    _check_alpha(alpha)
    values = np.asarray(values, dtype=float)
    n = len(values)
    mean = float(values.mean())
    if n < 2:
        return mean, mean, mean
    (scaled,), exponent = _unit_scaled(values)
    sem = float(np.ldexp(stats.sem(scaled), exponent))
    if sem == 0.0:
        # Identical values every seed: the honest interval is the degenerate
        # point. scipy's t.interval would return (nan, nan) here (inf * 0), which
        # would show up as NaN bounds in `.summary()` for a deterministic method.
        return mean, mean, mean
    low, high = stats.t.interval(1 - alpha, n - 1, loc=mean, scale=sem)
    return mean, float(low), float(high)


def _variance(values) -> tuple[float, int]:
    """``(v, e)``: the variance of ``values`` is ``v * 4**e``, with ``v``
    taken at their own scale (`_unit_scaled`), so it is 0 only where they do
    not vary."""
    (scaled,), exponent = _unit_scaled(values)
    return float(scaled.var(ddof=1)), exponent


def cohens_d(a, b) -> float:
    """Pooled-variance Cohen's d for two samples."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    na, nb = len(a), len(b)
    if na < 2 or nb < 2:
        # A single observation has no variance; ddof=1 would emit "Degrees of
        # freedom <= 0". Single-run inputs are ordinary via compare_scores.
        return float("nan")
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        # inf (a diverged loss) has no variance: NaN, without numpy's
        # "invalid value" warning from inf - inf.
        return float("nan")
    (var_a, exp_a), (var_b, exp_b) = _variance(a), _variance(b)
    # Pooled at the scale of the larger group that varies. A constant one has
    # no spread to keep, and at its scale the other's could be lost: scores
    # near 1 against a constant 2**700.
    exponent = max((e for v, e in ((var_a, exp_a), (var_b, exp_b)) if v), default=0)
    var_a = np.ldexp(var_a, 2 * (exp_a - exponent))
    var_b = np.ldexp(var_b, 2 * (exp_b - exponent))
    pooled_var = ((na - 1) * var_a + (nb - 1) * var_b) / (na + nb - 2)
    pooled_sd = float(np.ldexp(np.sqrt(pooled_var), exponent))
    diff = float(a.mean() - b.mean())
    if pooled_sd == 0.0:
        # zero within-group variance: the effect is 0 only if the means also
        # match (to float32 rounding, `_agree`, as compare_methods judges
        # scores); otherwise the groups are perfectly separated (d is
        # undefined / infinite) and reporting 0.0 would hide a real difference.
        if _agree(a.mean(), b.mean()):
            return 0.0
        return math.copysign(math.inf, diff)
    return diff / pooled_sd


def cohens_dz(a, b) -> float:
    """Paired-samples Cohen's ``d_z``: ``mean(a - b) / std(a - b)``.

    The effect size matching the paired tests (``wilcoxon``, ``ttest_rel``);
    the pooled-variance ``cohens_d`` ignores the pairing and understates
    the effect when the per-seed differences are consistent.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if a.size < 2 or not (np.isfinite(a).all() and np.isfinite(b).all()):
        # One seed has no spread, and inf (a diverged loss) none to measure:
        # NaN, without numpy's "invalid value" warning from inf - inf.
        return float("nan")
    d = a - b
    (scaled,), exponent = _unit_scaled(d)
    sd = float(np.ldexp(scaled.std(ddof=1), exponent))
    # The mean of the per-seed differences, which compare_methods also
    # reports as a paired test's `mean_diff`, so the two share a sign in every
    # row (mean(a) - mean(b) differs in its last bits, and at rounding level
    # took the opposite sign); unlike mean(a) - mean(b), it is also unmoved by
    # an offset both methods share on a seed.
    mean = float(d.mean())
    if sd == 0.0:
        # identical differences every seed: zero effect only if the two agree
        # at every seed (to float32 rounding, `_agree`, as compare_methods
        # judges scores); otherwise the shift is perfectly consistent (d_z is
        # undefined/infinite) and 0.0 would hide a real difference. A mean
        # of 0 is no shift: the differences vary by less than the smallest
        # float a standard deviation can be.
        if mean == 0.0 or _agree(a, b):
            return 0.0
        return math.copysign(math.inf, mean)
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


def _check_alpha(alpha: float) -> None:
    """Raise ValueError unless ``alpha`` is a significance level: a number
    strictly between 0 and 1. Unchecked, a percent (5) marked every pair
    significant, and an alpha above 1 turned the item interval inside out,
    with no error. (A confidence level passed as alpha, 0.95, lies in the
    range: `compare_methods` warns of it, `_warn_if_level`.)"""
    if not (isinstance(alpha, numbers.Real) and 0 < alpha < 1):
        raise ValueError(
            "alpha must be a significance level strictly between 0 and 1, "
            f"such as 0.05 (for 95% intervals), got {alpha!r}"
        )


def _warn_if_level(alpha: float) -> None:
    """Warn when ``alpha`` is above 0.5: a significance level that high is
    almost always a confidence level passed by mistake (0.95), which marks
    significant every pair whose p-value is below it (0.75, say)."""
    if alpha > 0.5:
        warnings.warn(
            f"alpha={alpha!r} is the significance level: a pair is significant "
            f"when its p-value is below it, so p-values up to {alpha!r} count "
            f"as significant here. For {alpha:.0%} confidence, pass "
            f"alpha={1 - alpha:.4g}.",
            UserWarning,
            stacklevel=3,
        )


#: The dims of the dataset `compare_methods` compares: one score per method
#: and seed in each data variable.
_GRID_DIMS = ("method", "seed")


def _check_grid(ds: xr.Dataset) -> None:
    """Raise ValueError unless every data variable of ``ds`` has exactly the
    dims ``method`` and ``seed``.

    The tests read ``ds[metric].isel(method=i)`` as one score per seed. A
    third dim (a sweep's ``lr``, or a dataset axis) made that 2-D: the rank
    tests flattened it and counted every (seed, lr) cell as another pair, so
    Wilcoxon over 3 seeds and 2 learning rates reported p = 0.03, where each
    learning rate alone gives 0.25, and the t-tests raised an unrelated
    TypeError. A variable without both dims has nothing to compare."""
    lacking = [d for d in _GRID_DIMS if d not in ds.sizes]
    if lacking:
        raise ValueError(
            "compare_methods compares one score per method and seed: the "
            f"dataset needs the dims {_GRID_DIMS}, and has {tuple(ds.sizes)} "
            f"(no {' or '.join(map(repr, lacking))}). Name the dimension that "
            "holds the methods `method`, e.g. `ds.rename(hp='method')`."
        )
    wrong = {
        name: var.dims
        for name, var in ds.data_vars.items()
        if set(var.dims) != set(_GRID_DIMS)
    }
    if not wrong:
        return
    extra = sorted(
        {str(d) for dims in wrong.values() for d in dims if d not in _GRID_DIMS}
    )
    detail = ", ".join(f"{str(name)!r} {tuple(dims)}" for name, dims in wrong.items())
    hint = ""
    if extra:
        first = extra[0]
        hint = (
            f" The extra dims ({', '.join(map(repr, extra))}) would count each of "
            "their values as another seed. Compare at one value of each, "
            f"`ds.sel({{{first!r}: value}})` (a loop over the values for each "
            f"in turn), or average over one first, `ds.mean({first!r})`."
        )
    raise ValueError(
        f"compare_methods needs every data variable to have exactly the dims "
        f"{_GRID_DIMS}, one score per method and seed; got {detail}.{hint}"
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
    # Distinct, same-sign paired differences (i + 1000) and groups that do not
    # overlap: with no tie the rank tests' p-value here is their floor, which
    # a tie cannot get below (`_wilcoxon_p`, `_mannwhitney_p`).
    a = 2.0 * np.arange(n_seeds) + 1000.0
    b = np.arange(n_seeds, dtype=float)
    try:
        with warnings.catch_warnings():
            # This is a synthetic best-case probe, not a real comparison. Any
            # numeric warning it provokes is an artefact of the probe and varies
            # by scipy version (the floor warns where current scipy does not), so
            # it must never surface to the caller.
            warnings.simplefilter("ignore")
            p = func(a, b)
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
    _check_alpha(alpha)
    if n_comparisons < 1:
        raise ValueError(f"n_comparisons must be at least 1, got {n_comparisons!r}")
    return _family_underpowered(
        test, [int(n_seeds)] * int(n_comparisons), alpha, correction, int(n_seeds)
    )


def _family_underpowered(
    test: str,
    pair_seeds: Sequence[int],
    alpha: float,
    correction: str,
    grid_seeds: int,
) -> tuple[str, str] | None:
    """`_underpowered` for a family whose pairs are tested on the seed counts
    ``pair_seeds``, which differ from the grid's ``grid_seeds`` where a pair
    leaves out a seed one of its methods has no score on (NaN).

    The best-case corrected p-value is the correction run on each pair's own
    floor: the corrections only rise as a p-value does, so no pair does better
    than its floor, and perfectly separated methods reach every floor at
    once. Probed at the grid's seed count instead, a 6-seed grid with 3 seeds
    left per pair (under ``allow_incomplete``) was not warned of, though no
    Wilcoxon pair can go below 0.25 there."""
    floors_by_n = {n: _best_case_p(test, n) for n in set(pair_seeds)}
    floors = [floors_by_n[n] for n in pair_seeds]
    if any(f is None for f in floors):
        return None
    family = len(floors)
    correct = _CORRECTIONS[correction]
    best = min(correct(floors)) if family > 1 else floors[0]
    if best < alpha:
        return None
    p = min(floors)  # the best single pair: the one with the most seeds
    low, high = min(pair_seeds), max(pair_seeds)
    if low == high == grid_seeds:
        seeds = f"{low} seeds"
    else:
        # Say which seeds: the grid has more than the pairs are tested on.
        seeds = (
            f"{low}" if low == high else f"{low}-{high}"
        ) + " seeds a pair (those both its methods have a score on)"
    if p < alpha:
        # The test alone could reach alpha; the correction over the family is
        # what puts it out of reach, so say so, and offer the remedies that act
        # on the family too.
        return (
            f"test={test!r} cannot reach alpha={alpha} with {seeds} over "
            f"{family} method pairs under correction={correction!r}",
            f" (best-case p={p:.4g}, corrected {best:.4g}); use more seeds, "
            f"compare fewer methods, or a parametric test such as test='welch'.",
        )
    return (
        f"test={test!r} cannot reach alpha={alpha} with {seeds}",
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


#: Scores that differ by at most this many float32 epsilons of their size are
#: the same score: metrics are mostly computed in float32 (torchmetrics), and a
#: GPU reduction can round a deterministic method's score differently from run
#: to run in its last bits. ``np.allclose``'s 1e-5 relative tolerance, used
#: before, called a real seed spread "identical" (a metric near 1e6 varying by
#: 3), and its 1e-8 absolute floor did the same to any spread under 1e-8 (a
#: metric near 1e-9).
_FLOAT32_ULPS = 4 * float(np.finfo(np.float32).eps)


def _is_constant(values, scale: float | None = None) -> bool:
    """Whether ``values`` agree to float32 rounding: all equal (all-equal
    infinities included), or a peak-to-peak spread of at most
    ``_FLOAT32_ULPS`` times ``scale``, by default their largest magnitude.
    Purely relative, so a metric's units do not decide it. A caller judging
    differences passes the size of the scores subtracted as ``scale``, since a
    difference's own size says nothing of the rounding in it."""
    arr = np.asarray(values, dtype=float)
    if np.all(arr == arr[0]):
        return True
    if not np.isfinite(arr).all():
        return False
    if scale is None:
        scale = float(np.max(np.abs(arr)))
    return bool(np.ptp(arr) <= _FLOAT32_ULPS * scale)


def _agree(a, b) -> bool:
    """Whether two methods' per-seed scores agree to float32 rounding at
    every seed (`_is_constant`'s tolerance, relative to the larger score)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    with np.errstate(invalid="ignore"):  # inf - inf, judged equal or not below
        gap = np.abs(a - b)
    tol = _FLOAT32_ULPS * np.maximum(np.abs(a), np.abs(b))
    return bool(np.all((a == b) | (np.isfinite(gap) & (gap <= tol))))


def _units_constant(values, scales) -> bool:
    """Whether the per-unit differences ``values`` agree to float32 rounding,
    each judged at its own ``scales`` entry (the size of the scores it
    subtracts): whether one difference lies within ``_FLOAT32_ULPS`` times
    each unit's scale of that unit's value, i.e. the intervals
    ``value +/- tolerance`` share a point. One unit scored near 1e6 so cannot
    hide real differences on the others, as one scale for all did: its wide
    interval holds them, but theirs must share a point too.

    The units' order plays no part. Comparing every unit with the first of
    the smallest scale did not hold for every order: rounding is not
    transitive, so differences of 0, +3 and -3 float32 ulps (each within 4
    of 0, the last two 6 apart) were constant with the 0 first and not with
    a +3 first."""
    values = np.asarray(values, dtype=float)
    scales = np.asarray(scales, dtype=float)
    if np.all(values == values[0]):
        return True
    tolerance = _FLOAT32_ULPS * scales
    return bool(np.max(values - tolerance) <= np.min(values + tolerance))


def _test_pair(test: str, va, vb, a_constant: bool, b_constant: bool) -> float:
    """``test``'s p-value for one pair whose methods are not both constant.
    Against a constant method the paired tests and Mann-Whitney run as usual
    (the differences, or the other group, still vary). The unpaired t-tests
    take the constant group as its mean with no spread, since scipy's own
    warn of a precision loss on a group that agrees only to rounding.
    Welch's statistic is then the one-sample t-test's against that mean;
    ``ttest_ind`` pools the zero spread with the other group's, as scipy
    does on exactly equal scores (its equal-variance assumption, which a
    constant group breaks)."""
    if test in ("welch", "ttest_ind") and (a_constant or b_constant):
        if not (np.isfinite(va).all() and np.isfinite(vb).all()):
            # A group holding inf (a diverged loss) has no mean or variance to
            # test: scipy's t-tests give NaN on such raw scores, where the
            # from-stats form below would give p = 0.
            return float("nan")

        # At the scale of the group that varies, which a far larger constant's
        # would lose: Welch's degrees of freedom take the fourth power of its
        # spread, 0 beside a constant 1e81 times it.
        _, exponent = _unit_scaled(vb if a_constant else va)

        def moments(values, constant):
            with np.errstate(over="ignore"):  # a constant 2**1024 times it: p = 0
                values = np.ldexp(values, -exponent)
            sd = 0.0 if constant else float(np.std(values, ddof=1))
            return float(np.mean(values)), sd, values.size

        ma, sa, na = moments(va, a_constant)
        mb, sb, nb = moments(vb, b_constant)
        return float(
            stats.ttest_ind_from_stats(
                ma, sa, na, mb, sb, nb, equal_var=test == "ttest_ind"
            ).pvalue
        )
    return _TESTS[test][0](va, vb)


def compare_methods(
    ds: xr.Dataset,
    test: str = "wilcoxon",
    alpha: float = 0.05,
    correction: str = "holm",
    allow_incomplete: bool = False,
) -> pd.DataFrame:
    """Pairwise comparison of methods for every metric in ``ds``.

    Every data variable of ``ds`` must have exactly the dims ``method`` and
    ``seed``: one score per method and seed. A sweep over another parameter
    too (``lr``) gives a dataset with that dim as well; compare at one value
    of it (``ds.sel(lr=0.01)``) or average over it (``ds.mean("lr")``) first.

    Each row compares ``method_a`` with ``method_b``: ``mean_diff`` is
    ``method_a`` minus ``method_b`` (for a paired test, the mean of their
    per-seed differences), and ``effect_size`` is Cohen's ``d_z`` of those
    differences for a paired test, the pooled-variance Cohen's ``d``
    otherwise. The two share a sign.

    ``correction`` (one of ``available_corrections``: ``"holm"`` default,
    ``"bonferroni"``, ``"fdr_bh"`` for Benjamini-Hochberg FDR, ``"none"`` for
    raw p-values) is applied **per metric** across the method pairs; the
    family is one metric's pairs, not the whole battery, so scanning for
    "significant on any metric" across a large battery still inflates
    family-wise error. A method is constant on a metric when its completed
    scores agree to float32 rounding (peak-to-peak at most 4 float32 epsilons
    of their largest magnitude), or when fewer than two seeds completed. A
    pair of two constant methods is masked: ``p_value``, ``p_corrected`` and
    ``effect_size`` are NaN, ``significant`` is False, and the pair is left
    out of the correction family. A constant method is tested against a
    varying one as usual. A pair is judged on the seeds both its methods have
    a score (not NaN) on, its test, ``mean_diff`` and ``effect_size`` alike:
    a NaN is a cell that failed or was skipped (compared under
    ``allow_incomplete=True``), or a metric a seed's predictions leave
    undefined (a correlation over constant predictions), which is warned of,
    naming the metric and method, as it can bias the pairs it shortens. A pair
    left with fewer than two such seeds is masked. Two methods that are not
    both constant but agree to that rounding at every seed get ``p_value``
    1.0. Emits a warning when ``test`` cannot reach ``alpha`` at the seeds
    its pairs are tested on, for the family of pairs that ``correction``
    adjusts (under Holm, the three pairs of three methods need a seventh
    Wilcoxon seed), when ``alpha`` is above 0.5 (a confidence level passed
    as ``alpha``?), and when a
    method is constant in *every* metric (over the seeds it has a score on: a
    NaN score, from a cell that failed or was skipped under
    ``allow_incomplete`` or a metric its predictions leave undefined, is left
    out, and one with a score on fewer than two seeds in a metric is warned
    of as such). A dataset with one seed masks every pair, and gets
    one warning saying so, not one per method.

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
        sweep names its rows ``"0"``, ``"1"``, ...). Also if a data variable
        has dims other than exactly ``method`` and ``seed``, if ``alpha`` is
        not strictly between 0 and 1, or if ``test`` or ``correction`` is
        unknown.
    """
    # The arguments first, so a dataset of the wrong shape or a typo is
    # refused before the completeness guard below raises or warns about it.
    _check_test(test)
    _check_correction(correction)
    _check_alpha(alpha)
    _check_grid(ds)
    check_dataset_labels(ds)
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
    _warn_if_level(alpha)
    correct = _CORRECTIONS[correction]
    n_seeds = int(ds.sizes["seed"])
    _, is_paired = _TESTS[test]
    # Rows name methods by str(); values are selected by position, so a label
    # of any type (an integer method id from a sweep) selects its own row.
    methods = [str(m) for m in ds["method"].values]

    rows = []
    constant_metric_count: dict[str, int] = {}  # method -> #metrics it is constant in
    pooled_constant: list[int] = []  # seed counts of ttest_ind pairs with one constant
    # method -> how many seeds it has a score (not NaN) on in each metric it
    # is constant in, for the warning's diagnosis: the same score over two or
    # more, or too few scores (fewer than two).
    constant_seed_counts: dict[str, list[int]] = {}
    # The family each metric's correction adjusted, as the seeds each of its
    # pairs was tested on: masked pairs (NaN p) are outside it, so a constant
    # method shrinks it. The underpowered warning is judged on these after the
    # loop, since with k methods the smallest p-value must clear alpha / m for
    # the m pairs, not alpha, and a pair tested on fewer seeds than the grid
    # has (a NaN score left out) has a higher floor.
    families: dict[Hashable, tuple[int, ...]] = {}  # keyed by the data variable
    # metric -> method -> its NaN scores, in a grid that recorded no failed or
    # skipped cell (whose own warning above covers the NaN it leaves).
    undefined: dict[str, dict[str, int]] = {}
    for metric in ds.data_vars:
        vals = {m: ds[metric].isel({"method": i}).values for i, m in enumerate(methods)}
        # Constancy is judged over the seeds with a score (non-NaN), as NaN
        # would defeat the comparison; this set counts the metrics a method
        # is constant in, for the warning below.
        completed = {
            m: (lambda f: f[~np.isnan(f)])(np.asarray(vals[m], dtype=float))
            for m in methods
        }
        constant = {
            m
            for m in methods
            # Fewer than 2 seeds with a score is the same situation as zero
            # variance: no sampling distribution. Running the test anyway makes
            # scipy divide by zero (ttest_rel/ttest_ind leak a RuntimeWarning,
            # version-dependently) for a result that is NaN regardless. Single-run
            # inputs are ordinary via compare_scores.
            if completed[m].size < 2 or _is_constant(completed[m])
        }
        for m in constant:
            constant_metric_count[m] = constant_metric_count.get(m, 0) + 1
            constant_seed_counts.setdefault(m, []).append(int(completed[m].size))
        if not (failures or skipped) and len(methods) > 1:
            # A method left with fewer than two scores is constant, and the
            # constancy warning below names it; these are still tested.
            short = {
                m: n_seeds - int(completed[m].size)
                for m in methods
                if 2 <= completed[m].size < n_seeds
            }
            if short:
                undefined[str(metric)] = short
        recs, pvals, tested = [], [], []
        for a, b in itertools.combinations(methods, 2):
            # Over the seeds BOTH methods have a score on: the test, its
            # effect size and mean_diff alike, as constancy is judged above.
            # Testing every seed instead gave a pair with one NaN score a NaN
            # p-value, which left it out of the correction and read as not
            # significant, however clearly its other seeds separated the
            # methods. ±Inf is a real value (a diverged loss) and stays. No-op
            # for a grid with no NaN.
            fa = np.asarray(vals[a], dtype=float)
            fb = np.asarray(vals[b], dtype=float)
            ok = ~np.isnan(fa) & ~np.isnan(fb)
            va, vb = fa[ok], fb[ok]
            if not ok.all() and va.size < 2:
                # Too few shared seeds to form a test, or a mean difference.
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
                tested.append(int(va.size))
                continue
            # Match the effect size to the test: paired tests get d_z over the
            # per-seed differences; unpaired tests get the pooled-variance d.
            eff = cohens_dz(va, vb) if is_paired else cohens_d(va, vb)
            # Judged on the seeds this pair compares: those both methods have
            # a score on.
            a_constant = np.size(va) < 2 or _is_constant(va)
            b_constant = np.size(vb) < 2 or _is_constant(vb)
            if a_constant and b_constant:
                # Two methods with no seed variance have no sampling
                # distribution to test, whether or not their scores match. NaN
                # p leaves this pair out of the correction family (see
                # holm_correction), so the rest are corrected over the reduced
                # set; the meaningless ±huge effect size is NaN'd too. One
                # constant method against a varying one is a valid test (the
                # differences, or the other group, vary), so it is not masked:
                # a method scoring AUROC 1.0 on every seed can be found better.
                p = float("nan")
                eff = float("nan")
            elif _agree(va, vb):
                # Indistinguishable methods that DO vary: no difference.
                p = 1.0
            else:
                p = _test_pair(test, va, vb, a_constant, b_constant)
                if test == "ttest_ind" and a_constant != b_constant and p == p:
                    # Pooled as if equal, the constant group's zero variance
                    # halves the other's: warned of below.
                    pooled_constant.append(int(np.size(va)))
            recs.append(
                {
                    "metric": str(metric),
                    "method_a": a,
                    "method_b": b,
                    # A paired test's mean per-seed difference, the mean d_z
                    # divides, so the two share a sign; the difference of the
                    # means, which cohens_d takes, for an unpaired one. Equal
                    # but for the last bits, where a rounding-level difference
                    # read with opposite signs in one row.
                    "mean_diff": float(np.mean(va - vb))
                    if is_paired
                    else float(np.mean(va) - np.mean(vb)),
                    "effect_size": eff,
                    "p_value": p,
                }
            )
            pvals.append(p)
            tested.append(int(va.size))
        corrected = correct(pvals) if len(pvals) > 1 else pvals
        # The pairs the corrections count in their family (`_family_size`),
        # each by the seeds it was tested on; a family of none (every pair
        # masked) is judged as a single pair over the grid's seeds, which is
        # what the seed count alone can say.
        families[metric] = tuple(
            sorted(n for n, p in zip(tested, pvals, strict=True) if not np.isnan(p))
        ) or (n_seeds,)
        for rec, pc in zip(recs, corrected, strict=True):
            rec["p_corrected"] = float(pc)
            rec["significant"] = False if np.isnan(pc) else bool(pc < alpha)
            rows.append(rec)

    # Judged per metric: a metric that masks a method has a smaller family,
    # which may still reach alpha while another metric's cannot. One warning per
    # distinct reason, naming its metrics unless it holds for all of them (or
    # there is no metric, when the single pair's floor is all there is to say).
    reasons: dict[tuple[str, str], list[str]] = {}
    # One probe per distinct family.
    for family in sorted(set(families.values()) or {(n_seeds,)}):
        reason = _family_underpowered(test, family, alpha, correction, n_seeds)
        if reason is not None:
            named = [m for m, f in families.items() if f == family]
            reasons.setdefault(reason, []).extend(named)
    for (head, tail), named in reasons.items():
        scope = ""
        if families and len(named) < len(families):
            noun = "metric" if len(named) == 1 else "metrics"
            scope = f" for {noun} " + ", ".join(repr(str(m)) for m in named)
        warnings.warn(head + scope + tail, UserWarning, stacklevel=2)

    if undefined:
        # Left out above, as a failed cell's NaN is under allow_incomplete,
        # but with no completeness record to have said so. Warned of, as the
        # seed left out may be the one the method did worst on (a model that
        # collapsed to constant predictions scores NaN, not low).
        where = "; ".join(
            f"metric {metric!r}: "
            + ", ".join(
                f"method {m!r} on {k} of {n_seeds} seeds" for m, k in by.items()
            )
            for metric, by in undefined.items()
        )
        warnings.warn(
            f"NaN scores where the sweep recorded no failed or skipped cell (a "
            f"metric a seed's predictions leave undefined, such as a "
            f"correlation over constant predictions), {where}. Each pair is "
            "compared on the seeds both its methods have a score on, so these "
            "comparisons use fewer seeds (a pair left with fewer than two is "
            "masked), and may be biased if the NaN marks a seed that went badly.",
            UserWarning,
            stacklevel=2,
        )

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
    # seed): against another constant method nothing is tested, and against a
    # varying one only that method's spread is.
    # A method's seeds with a score (not NaN) are counted, not the grid's: one
    # with a score on fewer than two in a metric is not shown to ignore the
    # seed, it has too few scores to say anything. A NaN score is a cell that
    # failed or was skipped (under allow_incomplete), or a metric its
    # predictions leave undefined (a correlation over constant predictions,
    # whose seeds all ran), so the warning names both, not "completed".
    for m in sorted(methods) if n_seeds >= 2 else ():
        if families and constant_metric_count.get(m, 0) == len(families):
            counts = constant_seed_counts[m]
            if min(counts) < 2:
                # A pair is judged on the seeds both its methods have a score
                # on, so fewer than two masks every comparison in that metric;
                # where it has more, it is a constant method like any other.
                few = (
                    "a comparison involving it has no sampling distribution "
                    "and is masked (NaN), not tested"
                )
                nan = (
                    "(NaN on the others: a cell that failed or was skipped, or "
                    "a metric its predictions leave undefined, such as a "
                    "correlation over constant predictions)"
                )
                warnings.warn(
                    f"method {m!r} has a score on fewer than two seeds in "
                    + (
                        f"every metric {nan}: {few}."
                        if max(counts) < 2
                        else f"some metrics {nan}, and scored the same on every "
                        "seed it has a score on in the others (to float32 "
                        f"rounding): where it has fewer than two, {few}; in the "
                        "others, its comparisons are masked where the other "
                        "method is constant too, and the rest measure only the "
                        "other method's seed variance."
                    ),
                    UserWarning,
                    stacklevel=2,
                )
                continue
            seeds = (
                f"all {n_seeds} seeds"
                if set(counts) == {n_seeds}
                else f"all {min(counts)}"
                + ("" if min(counts) == max(counts) else f"-{max(counts)}")
                + " seeds it has a score on"
            )
            warnings.warn(
                f"method {m!r} scored the same on {seeds} (to float32 "
                "rounding) in every metric: it is deterministic or ignores the "
                "seed. Its comparisons are masked in each metric where the other "
                "method is constant too; the rest measure only the other "
                "method's seed variance.",
                UserWarning,
                stacklevel=2,
            )

    if pooled_constant:
        # With equal seed counts n, the statistic is Welch's (the one-sample
        # t-test's against the constant mean, n - 1 degrees of freedom), but
        # ttest_ind reads it at 2n - 2: under a true null it rejects this
        # often. The fewest seeds of any such pair inflate it most.
        n = min(pooled_constant)
        rate = 2 * stats.t.sf(stats.t.isf(alpha / 2, 2 * n - 2), n - 1)
        warnings.warn(
            f"test='ttest_ind' compared {len(pooled_constant)} pair(s) of a "
            "method constant across seeds with a varying one: it pools their "
            "variances as if equal, which a constant method breaks, so at "
            f"{n} seeds it rejects a true null about {rate:.1%} of the time "
            f"instead of {alpha:.0%}. Use test='welch' for such pairs.",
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

    ``p_value`` is twice the share of resamples in the smaller tail, at or
    beyond 0 on one side (a resample at exactly 0 is in both), capped at 1,
    with the standard +1 smoothing (``(t + 1) / (n_resamples + 1)``) so it is
    never exactly 0. The interval runs between the order statistics of the
    resampled means that leave out as many resamples in each tail as that
    p-value allows below ``alpha`` (Davison and Hinkley's ``(R + 1)`` rule),
    so it excludes 0 exactly when ``p_value < alpha``: the two can no longer
    disagree, as an interpolated percentile interval and this count did near
    ``alpha`` on scores with ties (binary accuracy). Every item's difference
    rounding (`_FLOAT32_ULPS` of its scores) reads as no difference: the
    observed difference as a zero-width interval, with ``p_value`` 1.
    ``n_resamples`` must be enough for some p-value to fall below ``alpha``
    (40 at 0.05), or this raises ValueError.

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
    _check_alpha(alpha)
    check_resamples(n_resamples, alpha)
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
        # The size of the scores each item subtracts, against which its
        # difference's rounding is judged (a difference's own size says
        # nothing of it), item by item (`_units_constant`).
        scales = np.maximum(np.abs(a), np.abs(b))
        done, values = _bootstrap_prelude(
            d, observed, codes, sizes, _stacklevel, scales=scales
        )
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


def _as_array(labels) -> np.ndarray | None:
    """``np.asarray(labels)``, or None for labels numpy cannot hold as one
    array (tuples of different lengths), which are grouped as given."""
    try:
        return np.asarray(labels)
    except ValueError:  # numpy 2: "inhomogeneous shape"
        return None


def check_cluster_labels_present(clusters) -> None:
    """Raise ValueError if any of ``clusters`` is missing (NaN or None).

    `compare_scores` calls this with its other checks: in `_cluster_units`
    alone, a missing label was found only by the item bootstrap, and never
    with ``item_bootstrap=0``."""
    # The labels both as given and as `np.asarray` makes them (by which
    # `_cluster_units` numbers them, where it groups alike). The array alone
    # misses a list of strings with a NaN among them (what a pandas text
    # column's `tolist()` gives): it holds strings, the NaN as "nan", one more
    # group. The labels as given alone miss a list of datetime64 scalars with
    # a NaT, which the array holds as None.
    given = clusters.tolist() if isinstance(clusters, np.ndarray) else list(clusters)
    held = _as_array(clusters)
    grouped = [] if held is None else held.tolist()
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
    labels must match.

    Labels group by equality, as given. A sequence (not an array) is not
    grouped as ``np.asarray`` holds it: numpy turns a mix of types into one,
    so ``1`` and ``"1"`` (both ``"1"``), or ``2**53`` and ``2**53 + 1`` beside
    a float label, shared a cluster, and it reads tuple labels (a composite
    ``(doc, passage)`` id) as a second dimension, refused as the wrong
    shape. Where numpy groups a sequence as equality does, its sorted codes
    are kept, so those labels resample as they always have."""
    is_array = isinstance(clusters, np.ndarray)
    given = clusters.tolist() if is_array else list(clusters)
    got = clusters.shape if is_array else (len(given),)
    if got != shape:
        raise ValueError(
            f"`clusters` must have one label per item, got {got} for {shape} items"
        )
    check_cluster_labels_present(clusters)
    if is_array and clusters.dtype.kind != "O":
        # Numpy holds the labels themselves. return_inverse gives every item
        # a code, so groups always partition the data (and it avoids an
        # O(n_groups * n) rescan).
        codes = np.unique(clusters, return_inverse=True)[1].ravel()
        return codes, np.bincount(codes).astype(float)
    # np.unique sorts, and mixed objects sort unreliably (mixed types raise;
    # NaN is unorderable), which silently splits equal labels into separate
    # codes. A dict factorization groups by equality directly.
    mapping: dict = {}
    codes = np.array(
        [mapping.setdefault(v, len(mapping)) for v in given], dtype=np.intp
    )
    if not is_array:
        coerced = _as_array(given)
        if coerced is not None and coerced.dtype.kind != "O" and coerced.shape == shape:
            numbered = np.unique(coerced, return_inverse=True)[1].ravel()
            # The same partition when each (equality, numpy) code pair is
            # one group of both.
            pairs = len(set(zip(codes.tolist(), numbered.tolist(), strict=True)))
            if pairs == len(mapping) == int(numbered.max()) + 1:
                codes = numbered
    return codes, np.bincount(codes).astype(float)


def _bootstrap_prelude(d, observed: float, codes, sizes, stacklevel: int, *, scales):
    """The checks before resampling one pair. Returns ``(result, None)`` when
    the pair needs no resampling, else ``(None, values)``: the per-item
    differences, or with clusters the per-cluster sums of them. ``scales``
    holds each item's larger score magnitude, against which the differences
    are judged constant or zero (`_units_constant`)."""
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
    # MEAN identical, which the item-level ptp() would miss. Judged to float32
    # rounding of the scores subtracted, as on the seed axis, so a difference
    # that is only rounding does not pass into a zero-width interval.
    unit_values = d if codes is None else sums / sizes
    # A cluster's mean difference rounds as its items' scores do on average.
    unit_scales = (
        scales if codes is None else np.bincount(codes, weights=scales) / sizes
    )
    if np.all(np.abs(unit_values) <= _FLOAT32_ULPS * unit_scales):
        # Every unit's difference is rounding at its own scale: no difference
        # (p=1), whether or not the units agree with each other. Asked first,
        # so it does not depend on whether they are judged constant. Not the
        # mean of the scales, which let one item scored near 1e9 make a
        # difference of 1 on 199 items scored near 2 read as rounding.
        return (observed, observed, observed, 1.0), None
    if _units_constant(unit_values, unit_scales):
        # Point-mass resample: naively a zero-width interval and the floor
        # p-value at any n. Constant but nonzero -> masked, as
        # compare_methods masks two constant methods.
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


def _bootstrap_p(tail: int, n_resamples: int) -> float:
    """The two-sided bootstrap p-value of a smaller tail of ``tail``
    resamples (at or beyond 0), with the +1 smoothing."""
    return min(1.0, 2.0 * (tail + 1) / (n_resamples + 1))


def _tail_allowance(alpha: float, n_resamples: int) -> int:
    """The most resamples the smaller tail may hold for the p-value to fall
    below ``alpha``, or -1 when even an empty tail does not (too few
    resamples). Found by the very float comparison significance takes, so an
    interval bounded by the order statistics past it excludes 0 exactly when
    the p-value is below ``alpha``."""
    t = math.ceil(alpha * (n_resamples + 1) / 2) - 2  # the exact answer, +-1
    while t >= 0 and not _bootstrap_p(t, n_resamples) < alpha:
        t -= 1
    while _bootstrap_p(t + 1, n_resamples) < alpha:
        t += 1
    return t


def check_resamples(n_resamples: int, alpha: float, name: str = "n_resamples") -> None:
    """Raise ValueError if ``n_resamples`` resamples cannot give a p-value
    below ``alpha``: the smallest is ``2 / (n_resamples + 1)``, so no
    interval at that level could exclude 0. ``name`` is the argument the
    caller took the count as."""
    if _tail_allowance(alpha, n_resamples) >= 0:
        return
    needed = max(1, math.floor(2 / alpha) - 1)
    while _tail_allowance(alpha, needed) < 0:
        needed += 1
    raise ValueError(
        f"{name}={n_resamples} resamples cannot resolve alpha={alpha}: the "
        f"bootstrap p-value is at least 2 / ({n_resamples} + 1) = "
        f"{_bootstrap_p(0, n_resamples):.3g}, so no item interval at that level "
        f"could exclude 0. Use at least {needed} resamples (the default, "
        "10,000, resolves it to about 0.0002)."
    )


def _bootstrap_summary(observed: float, means, alpha: float, n_resamples: int):
    # Two-sided: how many resamples are at or beyond 0 in the smaller tail?
    # A resample at exactly 0 is in both: with discrete scores (binary
    # accuracy) such ties are common.
    tail = int(min((means <= 0).sum(), (means >= 0).sum()))
    # The interval leaves out the resamples the p-value allows in each tail
    # (`_tail_allowance`, the (R + 1) rule): its low end is above 0 exactly
    # when at most that many are at or below 0, and its high end below 0
    # likewise, so it excludes 0 exactly when the p-value is below alpha. An
    # interpolated percentile interval did not: binary scores gave a 95%
    # interval that excluded 0 beside p = 0.0502.
    allowed = _tail_allowance(alpha, n_resamples)
    ordered = np.sort(means)
    return (
        observed,
        float(ordered[allowed]),
        float(ordered[n_resamples - 1 - allowed]),
        _bootstrap_p(tail, n_resamples),
    )
