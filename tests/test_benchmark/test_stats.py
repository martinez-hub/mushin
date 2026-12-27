import json
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import example, given, settings
from hypothesis import strategies as st

from _separated import separated, underpowered_warnings
from mushin.benchmark._aggregate import to_dataset
from mushin.benchmark._result import BenchmarkResult
from mushin.benchmark._stats import (
    _best_case_p,
    _bootstrap_prelude,
    available_tests,
    cohens_d,
    cohens_dz,
    compare_methods,
    confidence_interval,
    holm_correction,
    paired_item_bootstrap,
    warn_if_underpowered,
)

#: A score whose square is 0 in float64: the nightly run's draw in #634.
_TINY = 2.943867957350893e-186


def test_confidence_interval_brackets_mean():
    mean, lo, hi = confidence_interval([0.8, 0.82, 0.79, 0.81, 0.80])
    assert lo < mean < hi
    assert abs(mean - 0.804) < 1e-6


def test_confidence_interval_degenerate_for_constant_values():
    """A method constant across seeds gets the degenerate point, never NaN bounds.

    `confidence_interval` delegates to `scipy.stats.t.interval`, which returns
    `(nan, nan)` when the standard error is 0 (`inf * 0`). Without the explicit
    zero-sem guard this surfaces as NaN `ci_low`/`ci_high` in `.summary()` for a
    deterministic method — see `test_summary_bounds_finite_for_constant_method`.
    """
    assert confidence_interval([0.9, 0.9, 0.9]) == (0.9, 0.9, 0.9)
    # a single observation has no spread either
    assert confidence_interval([2.5]) == (2.5, 2.5, 2.5)
    # and the guard must not swallow a genuine interval
    mean, lo, hi = confidence_interval([0.9, 0.9, 0.9, 0.91])
    assert lo < mean < hi


def test_summary_bounds_finite_for_constant_method():
    """`.summary()` never reports NaN bounds for a method constant across seeds."""
    ds = xr.Dataset(
        {
            "accuracy": (
                ("method", "seed"),
                np.array([[0.90, 0.90, 0.90], [0.70, 0.71, 0.72]]),
            )
        },
        coords={"method": ["deterministic", "base"], "seed": [0, 1, 2]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comparisons = compare_methods(ds, test="welch")
        summary = BenchmarkResult(
            data=ds, comparisons=comparisons, alpha=0.05
        ).summary()
    row = summary[summary["method"] == "deterministic"].iloc[0]
    assert not np.isnan(row["ci_low"]) and not np.isnan(row["ci_high"])
    assert row["ci_low"] == row["ci_high"] == row["mean"] == 0.90


def test_cohens_d_zero_for_identical():
    assert cohens_d([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]) == 0.0


def test_cohens_d_zero_variance_same_means_is_zero():
    assert cohens_d([1.0, 1.0, 1.0], [1.0, 1.0, 1.0]) == 0.0


def test_cohens_d_zero_variance_different_means_is_infinite():
    # perfectly separated constant groups -> effect is infinite, not zero
    assert cohens_d([1.0, 1.0, 1.0], [0.0, 0.0, 0.0]) == float("inf")
    assert cohens_d([0.0, 0.0], [1.0, 1.0]) == float("-inf")


def test_cohens_d_zero_variance_means_equal_within_roundoff_is_zero():
    # constant groups whose means differ only by float roundoff -> no effect
    assert cohens_d([1.0, 1.0], [1.0 + 1e-13, 1.0 + 1e-13]) == 0.0


def test_holm_is_monotone_and_capped():
    corrected = holm_correction([0.01, 0.04, 0.03])
    assert all(0.0 <= c <= 1.0 for c in corrected)
    # Exact step-down values: sorted p = [0.01, 0.03, 0.04] scaled by [3, 2, 1]
    # = [0.03, 0.06, 0.04], then a running max -> [0.03, 0.06, 0.06], mapped
    # back to input order [0.01, 0.04, 0.03].
    assert np.allclose(corrected, [0.03, 0.06, 0.06])
    # ...and the step-down enforces monotonicity in ascending-p order.
    ascending = [corrected[i] for i in np.argsort([0.01, 0.04, 0.03])]
    assert all(a <= b + 1e-12 for a, b in zip(ascending, ascending[1:]))


def test_compare_flags_clear_difference_as_significant():
    rng = np.random.default_rng(0)
    results = {
        "ours": [{"accuracy": float(v)} for v in 0.90 + 0.01 * rng.standard_normal(8)],
        "base": [{"accuracy": float(v)} for v in 0.70 + 0.01 * rng.standard_normal(8)],
    }
    ds = to_dataset(results)
    df = compare_methods(ds, test="wilcoxon", alpha=0.05)

    row = df[df["metric"] == "accuracy"].iloc[0]
    assert row["significant"]
    assert row["mean_diff"] > 0


def test_welch_test_runs():
    results = {
        "a": [{"accuracy": 0.9}, {"accuracy": 0.92}, {"accuracy": 0.88}],
        "b": [{"accuracy": 0.7}, {"accuracy": 0.72}, {"accuracy": 0.68}],
    }
    ds = to_dataset(results)
    df = compare_methods(ds, test="welch", alpha=0.05)
    assert "p_value" in df.columns and len(df) == 1


def test_compare_default_wilcoxon_survives_identical_methods():
    # identical per-seed values must not crash. Both methods are constant across
    # seeds (zero within-group variance), so the comparison is masked (NaN p, not
    # significant): there is no sampling distribution to test, regardless of the
    # means matching.
    import math

    results = {
        "a": [{"accuracy": 1.0}, {"accuracy": 1.0}, {"accuracy": 1.0}],
        "b": [{"accuracy": 1.0}, {"accuracy": 1.0}, {"accuracy": 1.0}],
    }
    ds = to_dataset(results)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = compare_methods(ds, test="wilcoxon", alpha=0.05)
    row = df[df["metric"] == "accuracy"].iloc[0]
    assert math.isnan(row["p_value"])
    assert not row["significant"]


def test_holm_correction_is_nan_safe():
    # a NaN p-value must stay NaN and not corrupt the other corrected values
    corrected = holm_correction([0.01, float("nan"), 0.04])
    assert np.isnan(corrected[1])
    assert not np.isnan(corrected[0])
    assert not np.isnan(corrected[2])
    assert all(0.0 <= c <= 1.0 for c in corrected if not np.isnan(c))


def test_compare_single_seed_parametric_is_nan_not_significant():
    # one seed + a parametric test -> scipy returns a NaN p-value; it must be
    # surfaced as NaN and flagged not-significant rather than crashing or lying
    results = {"a": [{"accuracy": 0.9}], "b": [{"accuracy": 0.7}]}
    ds = to_dataset(results)
    df = compare_methods(ds, test="welch", alpha=0.05)
    row = df.iloc[0]
    assert np.isnan(row["p_value"])
    assert not row["significant"]


def test_warn_if_underpowered_fires_for_small_n_wilcoxon():
    with pytest.warns(UserWarning, match="cannot reach"):
        warn_if_underpowered("wilcoxon", n_seeds=3, alpha=0.05)


def test_warn_if_underpowered_silent_for_welch_small_n():
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning -> failure
        warn_if_underpowered("welch", n_seeds=3, alpha=0.05)


def test_compare_methods_warns_when_test_underpowered():
    # default wilcoxon over 3 seeds can never reach alpha=0.05 -> compare warns
    results = {
        "a": [{"accuracy": v} for v in (0.90, 0.91, 0.92)],
        "b": [{"accuracy": v} for v in (0.70, 0.71, 0.72)],
    }
    ds = to_dataset(results)
    with pytest.warns(UserWarning, match="cannot reach"):
        compare_methods(ds, test="wilcoxon", alpha=0.05)


def _underpowered(test: str, n_seeds: int, alpha: float = 0.05, **kwargs) -> list[str]:
    """The "cannot reach" warnings of one warn_if_underpowered call."""
    return underpowered_warnings(
        warn_if_underpowered, test, n_seeds=n_seeds, alpha=alpha, **kwargs
    )


def test_warn_if_underpowered_counts_the_holm_family():
    """Wilcoxon's best case at 6 seeds is p=0.03125: one pair clears alpha=0.05,
    but Holm multiplies the smallest of three pairs' p-values by 3."""
    assert _underpowered("wilcoxon", 6) == []
    (msg,) = _underpowered("wilcoxon", 6, n_comparisons=3)
    assert "with 6 seeds over 3 method pairs under correction='holm'" in msg
    assert "best-case p=0.03125, corrected 0.09375" in msg
    assert "compare fewer methods" in msg
    # 3 * 2 ** (1 - 7) = 0.047 clears alpha: the floor is 7 seeds, exactly.
    assert _underpowered("wilcoxon", 7, n_comparisons=3) == []
    # Four methods, six pairs: 6 * 2 ** (1 - 7) = 0.094 does not, 8 seeds do.
    assert _underpowered("wilcoxon", 7, n_comparisons=6)
    assert _underpowered("wilcoxon", 8, n_comparisons=6) == []


def test_warn_if_underpowered_blames_the_seeds_when_one_pair_cannot_reach_alpha():
    """Below the single-pair floor the family is not the reason, so the warning
    keeps the single-pair wording the statistics guide quotes."""
    (msg,) = _underpowered("wilcoxon", 3, n_comparisons=3)
    assert "with 3 seeds (best-case p=0.25)" in msg
    assert "method pairs" not in msg


@pytest.mark.parametrize(
    "correction, warns",
    [("holm", True), ("bonferroni", True), ("fdr_bh", False), ("none", False)],
)
def test_only_family_scaled_corrections_raise_the_seed_floor(correction, warns):
    """Benjamini-Hochberg leaves a family of equally extreme p-values as they
    are, and "none" adjusts nothing, so neither raises the bar above alpha."""
    msgs = _underpowered("wilcoxon", 6, n_comparisons=3, correction=correction)
    assert bool(msgs) is warns, msgs


def test_warn_if_underpowered_says_nothing_for_a_nan_best_case():
    """A parametric test at one seed has no sampling distribution (NaN p), which
    compare_methods reports as not significant; a floor of NaN is nothing to say,
    and before the family bar the NaN never compared true."""
    assert _underpowered("welch", 1) == []
    ds = to_dataset({"a": [{"accuracy": 0.9}], "b": [{"accuracy": 0.7}]})
    assert underpowered_warnings(compare_methods, ds, test="welch") == []


@pytest.mark.parametrize("test, n_seeds", [("wilcoxon", 6), ("welch", 1), ("bogus", 6)])
def test_warn_if_underpowered_rejects_an_unknown_correction(test, n_seeds):
    """A typo must not fall back to the laxer single-pair floor, whatever the
    probe says: also when the test is unknown or its best case is NaN."""
    with pytest.raises(ValueError, match="unknown correction 'Holm'"):
        warn_if_underpowered(test, n_seeds, 0.05, n_comparisons=3, correction="Holm")


@pytest.mark.parametrize(
    "kw",
    [
        {"test": ["wilcoxon"]},
        {"test": np.array("wilcoxon")},
        {"test": None},
        {"correction": ["holm"]},
        {"correction": np.array("holm")},
    ],
)
def test_compare_methods_reports_a_non_str_test_or_correction_as_unknown(kw):
    """Only a str names a test or correction. A list could not be looked up
    (unhashable), and a 0-d array compares equal to the name it holds, which
    let it past a membership test and then failed at the lookup."""
    ds = to_dataset({"a": [{"accuracy": 0.9}] * 3, "b": [{"accuracy": 0.7}] * 3})
    with pytest.raises(ValueError, match=f"unknown {next(iter(kw))} "):
        compare_methods(ds, **kw)


@pytest.mark.parametrize("n_comparisons", [0, -5])
def test_warn_if_underpowered_rejects_an_empty_family(n_comparisons):
    """A miscomputed pair count must not pass as the single-pair floor."""
    with pytest.raises(ValueError, match="n_comparisons must be at least 1"):
        warn_if_underpowered("wilcoxon", 6, 0.05, n_comparisons=n_comparisons)


def test_warn_if_underpowered_points_at_its_caller():
    def caller():
        warn_if_underpowered("wilcoxon", 3, 0.05)  # the line the warning names

    with pytest.warns(UserWarning, match="cannot reach") as rec:
        caller()
    assert rec[0].lineno == caller.__code__.co_firstlineno + 1


def test_warn_if_underpowered_matches_significance_at_exact_equality():
    """A pair is significant when its corrected p is strictly below alpha, so a
    best case that lands exactly on alpha cannot reach it and must warn."""
    assert _underpowered("wilcoxon", 4, alpha=0.125)  # 2 ** (1 - 4) == 0.125
    assert _underpowered("wilcoxon", 6, alpha=0.09375, n_comparisons=3)
    ds = separated(3, 6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert not compare_methods(ds, alpha=0.09375)["significant"].any()


def _compare_underpowered(ds: xr.Dataset, **kwargs) -> list[str]:
    return underpowered_warnings(compare_methods, ds, **kwargs)


def test_compare_methods_warns_for_three_methods_at_six_seeds():
    (msg,) = _compare_underpowered(separated(3, 6))
    assert "over 3 method pairs under correction='holm' (best-case" in msg
    assert "for metric" not in msg  # it holds for every metric: none is named
    assert _compare_underpowered(separated(3, 7)) == []
    assert _compare_underpowered(separated(2, 6)) == []


def test_compare_methods_without_a_family_correction_keeps_the_single_pair_floor():
    assert _compare_underpowered(separated(3, 6), correction="none") == []
    assert _compare_underpowered(separated(3, 6), correction="fdr_bh") == []
    assert _compare_underpowered(separated(3, 6), correction="bonferroni")


def _constant_from(ds: xr.Dataset, metric: str, first: int) -> None:
    """Make every method of ``metric`` from ``m{first}`` on constant across
    seeds, each at its own score above every varying one: their pairs are
    masked, and each is tested against the varying methods."""
    for i in range(first, ds.sizes["method"]):
        ds[metric].loc[{"method": f"m{i}"}] = 100.0 * i


def test_compare_methods_judges_the_family_without_masked_pairs():
    """A pair of two methods constant across seeds is masked (NaN p), which
    takes it out of the Holm family: four methods correct six pairs, which
    seven Wilcoxon seeds cannot carry, but with three constant the three
    masked pairs leave three, which they can."""
    assert _compare_underpowered(separated(4, 7))
    ds = separated(4, 7)
    _constant_from(ds, "score", 1)
    assert _compare_underpowered(ds) == []


@pytest.mark.parametrize("order", [("full", "masked"), ("masked", "full")])
def test_compare_methods_judges_the_family_per_metric(order):
    """One metric masks three pairs (family of three, which can reach alpha),
    the other corrects all six (which cannot): the warning names the metric
    it holds for, in either order, and the masked metric's other pairs are
    still significant."""
    ds = separated(4, 7, metrics=order)
    _constant_from(ds, "masked", 1)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = compare_methods(ds)
    msgs = [str(c.message) for c in caught if "cannot reach alpha" in str(c.message)]
    (msg,) = msgs
    assert "over 6 method pairs under correction='holm' for metric 'full' (" in msg
    assert "'masked'" not in msg
    masked = df[(df["metric"] == "masked") & (df["method_a"] == "m0")]
    assert masked["significant"].tolist() == [True, True, True]


def test_compare_methods_names_every_metric_a_family_puts_out_of_reach():
    """Two metrics share one family that cannot reach alpha while a third's can:
    one warning names the two, not one warning per metric."""
    ds = separated(4, 7, metrics=("a", "b", "masked"))
    _constant_from(ds, "masked", 1)
    (msg,) = _compare_underpowered(ds)
    assert "for metrics 'a', 'b' (" in msg


def test_compare_methods_blames_the_seeds_once_for_every_metric():
    """Below the single-pair floor the family does not matter, so metrics with
    different families share one unnamed warning."""
    ds = separated(3, 3, metrics=("full", "masked"))
    _constant_from(ds, "masked", 1)
    (msg,) = _compare_underpowered(ds)
    assert "with 3 seeds (best-case p=0.25)" in msg


def test_compare_methods_masks_zero_variance_methods():
    """Two methods each constant-across-seeds at different means have no sampling
    distribution -> masked (NaN p/effect, not significant), not a catastrophic-
    cancellation false positive. Matches the llm compare path."""
    import math

    import xarray as xr

    ds = xr.Dataset(
        {"acc": (("method", "seed"), np.array([[0.5, 0.5, 0.5], [0.8, 0.8, 0.8]]))},
        coords={"method": ["a", "b"], "seed": [0, 1, 2]},
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = compare_methods(ds, test="welch").iloc[0]
    assert math.isnan(row["p_value"])
    assert math.isnan(row["effect_size"])
    assert not row["significant"]


def test_compare_methods_warns_on_method_constant_in_every_metric():
    import xarray as xr

    ds = xr.Dataset(
        {"acc": (("method", "seed"), np.array([[1.0, 1.0, 1.0], [0.6, 0.7, 0.65]]))},
        coords={"method": ["det", "stoch"], "seed": [0, 1, 2]},
    )
    with pytest.warns(UserWarning, match="scored the same on all 3 seeds"):
        row = compare_methods(ds, test="welch").iloc[0]
    # Against a varying method it is tested all the same.
    assert 0.0 < row["p_value"] < 1.0


def _two_methods(a, b) -> xr.Dataset:
    return xr.Dataset(
        {"m": (("method", "seed"), np.array([a, b], dtype=float))},
        coords={"method": ["a", "b"], "seed": np.arange(len(a))},
    )


_EPS32 = float(np.finfo(np.float32).eps)


@pytest.mark.parametrize("scale", [1e6, 1.0, 1e-12])
def test_a_seed_spread_is_tested_at_any_scale(scale):
    """Regression (audit 6, B3): `np.allclose` called a method constant when
    its seed spread was within a relative 1e-5 of its size, or an absolute
    1e-8, and masked it as "identical": a metric near 1e6 varying by 3 seeds
    apart, or any metric below 1e-8. The same data gives the same p at any
    scale."""
    rng = np.random.default_rng(0)
    a = 1.0 + rng.normal(scale=3e-6, size=7)
    b = a + 4e-5  # every paired difference positive
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = compare_methods(_two_methods(a * scale, b * scale)).iloc[0]
    assert row["p_value"] == pytest.approx(0.015625)  # 7 seeds' exact floor
    assert bool(row["significant"])


def test_scores_that_differ_only_in_float32_rounding_are_constant():
    """Four float32 epsilons of the scores' size is rounding: two such methods
    are masked, and two varying methods that agree to it at every seed get
    p=1. A spread just past it is tested."""
    base = 0.5
    rounding = [base * (1 + k * _EPS32) for k in (0, 1, 2, 4)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        masked = compare_methods(_two_methods(rounding, [0.8] * 4)).iloc[0]
        a = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
        agree = compare_methods(_two_methods(a, a * (1 + 2 * _EPS32))).iloc[0]
    assert np.isnan(masked["p_value"])
    assert agree["p_value"] == 1.0
    past = [base * (1 + k * _EPS32) for k in (0, 3, 6, 9)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tested = compare_methods(_two_methods(past, [0.8] * 4), test="welch")
    assert not np.isnan(tested["p_value"].iloc[0])


def test_all_equal_infinities_are_constant():
    """A diverged loss that is inf on every seed is constant, not NaN-spread."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = compare_methods(_two_methods([np.inf] * 4, [np.inf] * 4)).iloc[0]
    assert np.isnan(row["p_value"]) and not bool(row["significant"])


@pytest.mark.parametrize(
    "test", ["wilcoxon", "ttest_rel", "welch", "ttest_ind", "mannwhitney"]
)
@pytest.mark.parametrize("jitter", [0.0, 1.0])
def test_a_constant_method_is_tested_against_a_varying_one(test, jitter):
    """Regression (audit 6, B3): a method constant across seeds masked every
    pair it was in, so one scoring AUROC 1.0 on every seed could never be
    found better than one that varies. Its pair is a valid test: the
    differences, or the other group, vary. A constant group that agrees only
    to float32 rounding (``jitter``) gets the same p, with no precision-loss
    warning from scipy's t-tests."""
    from scipy import stats

    rng = np.random.default_rng(1)
    varying = np.clip(0.9 + rng.normal(scale=0.02, size=7), 0, 0.99)
    constant = 1.0 - jitter * _EPS32 * np.array([0, 1, 0, 1, 0, 1, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        warnings.filterwarnings("ignore", "method 'a' scored the same")
        if test == "ttest_ind":  # its pooling against a constant, warned of
            warnings.filterwarnings("ignore", "test='ttest_ind' compared 1 pair")
        row = compare_methods(_two_methods(constant, varying), test=test).iloc[0]
    assert bool(row["significant"]) and np.isfinite(row["effect_size"])
    if test == "welch":
        # Against a constant, Welch's statistic is the one-sample test's
        # against the constant group's mean.
        one_sample = stats.ttest_1samp(varying, constant.mean()).pvalue
        assert row["p_value"] == pytest.approx(one_sample)
    if test == "wilcoxon":
        assert row["p_value"] == pytest.approx(0.015625)


def test_item_bootstrap_judges_rounding_against_the_scores():
    """The per-item differences are judged constant, or zero, against the
    size of the scores subtracted, not their own: differences of two systems
    near 1e6 that are only float32 rounding read as no difference, and real
    differences between scores below 1e-8 are resampled. `np.allclose` read
    the first as a masked shift and the second as no difference."""
    big = 1e6 + np.arange(30.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rounding = paired_item_bootstrap(
            big, big * (1 + _EPS32 * (np.arange(30) % 2)), n_resamples=200
        )
    assert rounding[3] == 1.0
    tiny = 1e-9 * np.linspace(1, 2, 30)
    shifted = tiny + 1e-10 * np.random.default_rng(2).normal(size=30)
    diff, lo, hi, p = paired_item_bootstrap(tiny + 3e-10, shifted, n_resamples=500)
    assert lo < hi and 0.0 < p < 1.0


def test_item_bootstrap_judges_each_item_at_its_own_scale():
    """Review of the float32 tolerance: one scale for every item, the largest
    score, let one item scored near 1e6 make the real differences of the
    other 199 read as rounding (a zero-width interval and p = 1). Each item
    is now judged against its own scores."""
    rng = np.random.default_rng(0)
    b = rng.uniform(1, 2, 200)
    a = b + rng.uniform(0, 0.3, 200)
    a[0] = b[0] = 1e6
    diff, lo, hi, p = paired_item_bootstrap(a, b, n_resamples=2000)
    assert lo < diff < hi and lo > 0.1 and p < 0.01


@pytest.mark.parametrize("clustered", [False, True])
def test_a_constant_difference_is_zero_only_where_every_item_rounds_to_it(
    clustered,
):
    """Review of the float32 tolerance: a difference the same on every item
    was judged zero against the mean of the items' scales, so one item
    scored near 1e9 made a difference of 1 on 199 items scored near 2 read
    as rounding (p = 1 and a zero-width interval). It is a constant nonzero
    difference: the bootstrap warns and bounds nothing. A difference that is
    rounding on every item, the one near 1e9 included, still reads as none."""
    a = np.array([2.0] * 199 + [1e9 + 1])
    b = np.array([1.0] * 199 + [1e9])
    clusters = np.arange(200) // 2 if clustered else None
    with pytest.warns(UserWarning, match="identical difference of 1"):
        diff, lo, hi, p = paired_item_bootstrap(
            a, b, n_resamples=200, clusters=clusters
        )
    assert diff == 1.0 and np.isnan(lo) and np.isnan(hi) and np.isnan(p)
    near = np.array([2.0] * 199 + [1e9])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        rounding = paired_item_bootstrap(
            near * (1 + _EPS32), near, n_resamples=200, clusters=clusters
        )
    assert rounding[3] == 1.0


def _rounding_pair(ulps, scales=None):
    """Scores whose differences are ``ulps`` float32 ulps of ``scales``
    (1 by default), each pair of scores of that size."""
    ulps = np.asarray(ulps, dtype=float)
    scales = np.ones_like(ulps) if scales is None else np.asarray(scales, float)
    d = ulps * _EPS32 * scales
    a = np.where(d >= 0, scales, scales + d)
    b = np.where(d >= 0, scales - d, scales)
    return a, b


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("first", [0, 3, -3])
def test_rounding_differences_read_as_none_whatever_the_item_order(clustered, first):
    """Review of the float32 tolerance: differences of 0, +3 and -3 float32
    ulps are each rounding (within 4 of 0), but +3 and -3 are 6 apart.
    Judged against the first item of the smallest scale, they were constant
    with the 0 first (p = 1) and not with a +3 first, where the resampling
    found them significant (p ~ 0.001). Each is rounding at its own scale,
    so the pair reads as no difference in any order."""
    ulps = [0.0] + [3.0] * 189 + [-3.0] * 10
    ulps.remove(first)
    ulps.insert(0, first)
    a, b = _rounding_pair(ulps)
    clusters = np.arange(200) // 2 if clustered else None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        diff, lo, hi, p = paired_item_bootstrap(
            a, b, n_resamples=200, clusters=clusters
        )
    assert p == 1.0 and lo == hi == diff


def _judged(d, scales):
    """What the bootstrap's checks make of these per-item differences:
    ``"none"`` (p = 1), ``"constant"`` (warned, NaN bounds) or
    ``"resampled"``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        done, _ = _bootstrap_prelude(d, float(d.mean()), None, None, 2, scales=scales)
    if done is None:
        return "resampled"
    return "none" if done[3] == 1.0 else "constant"


@settings(max_examples=200, deadline=None)
@given(
    items=st.lists(
        st.tuples(st.integers(-9, 9), st.sampled_from([0.5, 1.0, 2.0, 1e6])),
        min_size=2,
        max_size=12,
    ),
    data=st.data(),
)
def test_the_bootstrap_judges_rounding_whatever_the_item_order(items, data):
    """For any per-item differences of a few float32 ulps at mixed scales,
    whether the bootstrap reads no difference, a constant one, or resamples
    does not depend on the order of the items."""
    ulps, scales = (np.array(column, dtype=float) for column in zip(*items))
    a, b = _rounding_pair(ulps, scales)
    order = np.array(data.draw(st.permutations(range(len(items)))))
    d, size = a - b, np.maximum(np.abs(a), np.abs(b))
    assert _judged(d, size) == _judged(d[order], size[order])


def test_a_constant_infinite_method_gets_no_t_test_p_value():
    """Review: a method scoring inf on every seed (a diverged loss) is
    constant, and the t-tests' from-stats form gave it p = 0 against a varying
    method, where scipy's own t-tests give NaN. They give NaN now, which
    leaves the pair out of the correction family; a rank test still orders it.
    No numpy warning leaks from the effect size."""
    ds = _two_methods([np.inf] * 5, [1.0, 2.0, 3.0, 4.0, 5.0])
    for test in ("welch", "ttest_ind"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            warnings.simplefilter("error", RuntimeWarning)
            (row,) = compare_methods(ds, test=test).itertuples()
        assert np.isnan(row.p_value) and np.isnan(row.effect_size), test
        assert not row.significant
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        (row,) = compare_methods(ds, test="mannwhitney").itertuples()
    assert 0.0 < row.p_value < 0.05


def test_ttest_ind_warns_against_a_constant_method():
    """Review: against a constant method ttest_ind pools a zero variance with
    the other's, so its statistic is Welch's read at 2n - 2 degrees of freedom
    instead of n - 1: at 3 seeds a nominal 5% test rejects a true null about
    10.9% of the time. It warns once per call and names welch; welch does not."""
    from scipy import stats as scipy_stats

    rate = 2 * scipy_stats.t.sf(scipy_stats.t.isf(0.025, 4), 2)
    assert f"{rate:.1%}" == "10.9%"
    ds = xr.Dataset(
        {
            "m1": (("method", "seed"), [[0.5] * 3, [0.6, 0.7, 0.95]]),
            "m2": (("method", "seed"), [[0.5] * 3, [0.6, 0.8, 0.9]]),
        },
        coords={"method": ["a", "b"], "seed": [0, 1, 2]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_methods(ds, test="ttest_ind")
    pooled = [str(w.message) for w in caught if "test='ttest_ind'" in str(w.message)]
    assert pooled == [
        "test='ttest_ind' compared 2 pair(s) of a method constant across seeds "
        "with a varying one: it pools their variances as if equal, which a "
        "constant method breaks, so at 3 seeds it rejects a true null about "
        "10.9% of the time instead of 5%. Use test='welch' for such pairs."
    ]
    for test, data in (
        ("welch", ds),
        ("ttest_ind", _two_methods([1, 2, 3], [2, 4, 5])),
    ):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            compare_methods(data, test=test)
        assert not [w for w in caught if "pools their variances" in str(w.message)]


def test_effect_sizes_judge_equal_means_to_float32_rounding():
    """Review: `cohens_d` and `cohens_dz` decided between 0 and an infinite
    effect with `np.isclose`'s 1e-8 absolute floor, unlike compare_methods:
    two constant groups at 0 and 1e-9 had no effect. They use `_agree` now."""
    big = 1e6 * (1 + _EPS32)
    for effect in (cohens_d, cohens_dz):
        assert effect([1e6] * 3, [big] * 3) == 0.0
        assert effect([0.0] * 3, [1e-9] * 3) == float("-inf")
        assert effect([1e-9] * 3, [0.0] * 3) == float("inf")


def test_paired_test_reports_paired_effect_size():
    # For paired tests the effect size must be Cohen's d_z = mean(diff)/std(diff),
    # not the pooled independent-samples d (which ignores the pairing).
    a = np.array([1.0, 2.0, 3.0, 4.0])
    diffs = np.array([0.5, 0.6, 0.4, 0.5])
    b = a - diffs
    results = {
        "A": [{"m": float(v)} for v in a],
        "B": [{"m": float(v)} for v in b],
    }
    df = compare_methods(to_dataset(results), test="ttest_rel", alpha=0.05)
    expected = diffs.mean() / diffs.std(ddof=1)
    assert np.isclose(df["effect_size"].iloc[0], expected)


def test_unpaired_test_keeps_pooled_effect_size():
    a = [1.0, 2.0, 3.0, 4.0]
    b = [0.5, 1.4, 2.6, 3.5]
    results = {
        "A": [{"m": v} for v in a],
        "B": [{"m": v} for v in b],
    }
    df = compare_methods(to_dataset(results), test="welch", alpha=0.05)
    assert np.isclose(df["effect_size"].iloc[0], cohens_d(a, b))


def test_bh_correction_known_values():
    from mushin.benchmark._stats import bh_correction

    # classic BH: adjusted_i = min over j>=i of p_(j) * n / rank_j
    assert np.allclose(bh_correction([0.01, 0.02, 0.03, 0.04]), [0.04] * 4)
    # monotone from the top: rank-2's 0.03*3/2=0.045 is capped by rank-3's 0.04
    assert np.allclose(bh_correction([0.005, 0.04, 0.03]), [0.015, 0.04, 0.04])
    # NaNs stay NaN and are excluded from the family
    out = bh_correction([0.01, np.nan, 0.02])
    assert np.isnan(out[1]) and np.allclose([out[0], out[2]], [0.02, 0.02])


def test_bonferroni_correction_caps_at_one():
    from mushin.benchmark._stats import bonferroni_correction

    assert bonferroni_correction([0.01, 0.4, 0.6]) == [0.03, 1.0, 1.0]


def _three_method_ds():
    rng = np.random.default_rng(1)
    results = {
        m: [{"acc": float(v)} for v in base + 0.01 * rng.standard_normal(6)]
        for m, base in [("a", 0.9), ("b", 0.7), ("c", 0.5)]
    }
    return to_dataset(results)


def test_compare_methods_correction_options():
    ds = _three_method_ds()
    holm = compare_methods(ds, test="welch", correction="holm")
    none = compare_methods(ds, test="welch", correction="none")
    bh = compare_methods(ds, test="welch", correction="fdr_bh")
    assert np.allclose(none["p_corrected"], none["p_value"])
    assert (holm["p_corrected"] >= holm["p_value"] - 1e-15).all()
    assert (bh["p_corrected"] <= holm["p_corrected"] + 1e-15).all()  # BH less strict


def test_compare_methods_unknown_correction_raises():
    with pytest.raises(ValueError, match="correction"):
        compare_methods(_three_method_ds(), correction="fdr_by")


def test_incomplete_path_judges_constancy_on_the_completed_seeds():
    """Under allow_incomplete=True constancy is judged over the COMPLETED
    seeds: a NaN row must not hide that two methods are constant, which would
    sneak their pair past the mask into a reported significance. A constant
    method against a varying one is tested as usual."""
    ds = xr.Dataset(
        {
            "acc": (
                ("method", "seed"),
                [
                    [1.0, 1.0, 1.0, np.nan, 1.0],
                    [2.0, 2.0, 2.0, np.nan, 2.0],
                    [2.0, 3.0, 4.0, np.nan, 5.0],
                ],
            )
        },
        coords={"method": ["det", "det2", "stoch"], "seed": [0, 1, 2, 3, 4]},
        attrs={"mushin_failures": ["seed=3"]},
    )
    with pytest.warns(UserWarning):
        rows = compare_methods(ds, test="wilcoxon", allow_incomplete=True)
    pairs = rows.set_index(["method_a", "method_b"])
    masked = pairs.loc[("det", "det2")]
    assert np.isnan(masked["p_value"]) and np.isnan(masked["effect_size"])
    assert not bool(masked["significant"])
    # Four paired differences of -1, -2, -3, -4: the exact Wilcoxon p.
    assert pairs.loc[("det", "stoch"), "p_value"] == pytest.approx(0.125)


def _constant_warnings(ds):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_methods(ds, test="welch", allow_incomplete=True)
    return [str(w.message) for w in caught if str(w.message).startswith("method ")]


def test_the_constant_method_warning_counts_the_seeds_a_method_completed():
    """Under allow_incomplete, a method constant over the seeds it completed
    is warned of with those seeds counted, not the grid's.

    Regression: four completed seeds of five were "all 5 seeds"."""
    ds = xr.Dataset(
        {
            "acc": (
                ("method", "seed"),
                [[1.0, 1.0, 1.0, np.nan, 1.0], [2.0, 3.0, 4.0, np.nan, 5.0]],
            ),
            "f1": (
                ("method", "seed"),
                [[0.5, 0.5, 0.5, 0.5, 0.5], [2.0, 3.0, 4.0, 1.0, 5.0]],
            ),
        },
        coords={"method": ["det", "stoch"], "seed": [0, 1, 2, 3, 4]},
        attrs={"mushin_failures": ["seed=3"]},
    )
    (message,) = _constant_warnings(ds)
    assert message.startswith(
        "method 'det' scored the same on all 4-5 seeds it has a score on (to "
        "float32 rounding) in every metric:"
    )
    complete = ds.fillna(1.0)
    (message,) = _constant_warnings(complete)
    assert message.startswith(
        "method 'det' scored the same on all 5 seeds (to float32 rounding) in "
        "every metric:"
    )


def test_a_method_with_too_few_completed_seeds_is_not_called_deterministic():
    """Fewer than two completed seeds mask a method's comparisons (a pair is
    judged on the seeds both completed), but say nothing of the seed: the
    warning says which.

    Regression: a method that completed one seed of three was warned of as
    "identical scores across all 3 seeds: it is deterministic or ignores the
    seed"."""
    nan = np.nan
    ds = xr.Dataset(
        {"acc": (("method", "seed"), [[0.4, nan, nan], [0.6, 0.7, 0.65]])},
        coords={"method": ["sparse", "full"], "seed": [0, 1, 2]},
        attrs={"mushin_failures": ["method=sparse,seed=1", "method=sparse,seed=2"]},
    )
    (message,) = _constant_warnings(ds)
    assert message.startswith(
        "method 'sparse' has a score on fewer than two seeds in every metric "
        "(NaN on the others: a cell that failed or was skipped, or a metric its "
        "predictions leave undefined, such as a correlation over constant "
        "predictions): a comparison involving it has no sampling distribution "
        "and is masked"
    )
    assert "deterministic" not in message
    ds["f1"] = (("method", "seed"), [[0.3, 0.3, 0.3], [0.6, 0.7, 0.65]])
    (message,) = _constant_warnings(ds)
    assert message.startswith(
        "method 'sparse' has a score on fewer than two seeds in some metrics "
        "(NaN on the others: a cell that failed or was skipped, or a metric its "
        "predictions leave undefined, such as a correlation over constant "
        "predictions), and scored the same on every seed it has a score on in "
        "the others (to float32 rounding): where it has fewer than two, a "
        "comparison involving it has no sampling distribution and is masked"
    )


def test_a_metric_undefined_on_every_seed_is_not_called_unfinished():
    """A method whose predictions leave a metric undefined on every seed (a
    correlation over constant predictions is NaN) ran every seed: the
    warning says it has too few scores there, never that it completed too
    few seeds, and the dataset needs no `allow_incomplete`.

    Regression: 0.22.0's notebook 02 warned that a constant regressor
    "completed fewer than two seeds", though all three ran, so a reader
    looked for failed runs that were not there."""
    ds = xr.Dataset(
        {
            "mse": (("method", "seed"), [[5.7, 5.7, 5.7], [0.1, 0.2, 0.15]]),
            "pearson": (
                ("method", "seed"),
                [[np.nan, np.nan, np.nan], [0.9, 0.95, 0.92]],
            ),
        },
        coords={"method": ["bad", "good"], "seed": [0, 1, 2]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = compare_methods(ds, test="welch")
    (message,) = [
        str(w.message) for w in caught if str(w.message).startswith("method ")
    ]
    assert message.startswith(
        "method 'bad' has a score on fewer than two seeds in some metrics (NaN "
        "on the others: a cell that failed or was skipped, or a metric its "
        "predictions leave undefined"
    )
    assert "completed" not in message
    pairs = rows.set_index(["metric", "method_a", "method_b"])
    # The undefined metric's pair is masked; the defined one is tested.
    assert np.isnan(pairs.loc[("pearson", "bad", "good"), "p_value"])
    assert not np.isnan(pairs.loc[("mse", "bad", "good"), "p_value"])


def _messages(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [str(w.message) for w in caught]


def test_a_dataset_with_one_seed_gets_one_warning_for_the_grid():
    """One seed masks every pair because there is one seed, not because of
    any method: one warning says so.

    Regression: each method was warned of as one that "produced identical
    scores across all 1 seeds: it is deterministic or ignores the seed"."""
    ds = xr.Dataset(
        {
            "acc": (("method", "seed"), [[0.4], [0.6], [0.5]]),
            "f1": (("method", "seed"), [[0.3], [0.2], [0.1]]),
        },
        coords={"method": ["a", "b", "c"], "seed": [0]},
    )
    out = None

    def call():
        nonlocal out
        out = compare_methods(ds, test="welch")

    messages = _messages(call)
    assert messages == [
        "one seed per method: a seed-based test needs two or more, so every "
        "comparison is masked (NaN p-value, not significant), not tested. Run "
        "more seeds to compare the methods."
    ]
    assert out["p_value"].isna().all()
    assert not out["significant"].any()


def test_one_method_with_one_seed_has_no_pair_to_warn_of():
    ds = xr.Dataset(
        {"acc": (("method", "seed"), [[0.4]])},
        coords={"method": ["a"], "seed": [0]},
    )
    assert _messages(lambda: compare_methods(ds, test="welch")) == []


def test_incomplete_path_keeps_infinite_cells():
    """±Inf is a real completed value (e.g. diverged loss), not a missing cell:
    allow_incomplete must only drop NaN (failed/skipped) cells, so an Inf cell
    stays in the pairing instead of being silently excluded."""
    ds = xr.Dataset(
        {
            "loss": (
                ("method", "seed"),
                [[1.0, 2.0, np.inf, 4.0], [2.0, 3.0, 4.0, 5.0]],
            )
        },
        coords={"method": ["a", "b"], "seed": [0, 1, 2, 3]},
        attrs={"mushin_failures": ["elsewhere"]},
    )
    with pytest.warns(UserWarning):
        row = compare_methods(ds, test="wilcoxon", allow_incomplete=True).iloc[0]
    # the Inf pair participates: the mean difference is -Inf, not a finite
    # value computed over a silently reduced sample
    assert np.isinf(row["mean_diff"])


def test_paired_item_bootstrap_detects_consistent_difference():
    rng = np.random.default_rng(0)
    a = rng.normal(size=150) + 0.5
    b = a - 0.5 + rng.normal(scale=0.2, size=150)
    diff, lo, hi, p = paired_item_bootstrap(a, b, n_resamples=2000, seed=1)
    assert diff > 0 and lo > 0 and p < 0.05  # consistent per-item win


def test_paired_item_bootstrap_straddles_zero_when_items_disagree():
    """An aggregate edge built on inconsistent per-item wins is not robust."""
    rng = np.random.default_rng(7)
    n = 200
    adv = rng.choice([1.0, -1.0], size=n, p=[0.55, 0.45])
    base = rng.random(n)
    diff, lo, hi, p = paired_item_bootstrap(
        base + 0.5 * adv, base - 0.5 * adv, n_resamples=4000, seed=0
    )
    assert diff > 0  # A does lead on this eval set...
    assert lo < 0 < hi and p > 0.05  # ...but it would not survive other items


def test_paired_item_bootstrap_is_deterministic():
    a, b = [1.0, 2.0, 3.0, 4.0], [1.1, 1.8, 3.3, 3.6]
    assert paired_item_bootstrap(a, b, n_resamples=500, seed=3) == (
        paired_item_bootstrap(a, b, n_resamples=500, seed=3)
    )


def test_paired_item_bootstrap_rejects_ragged_and_handles_tiny_input():
    with pytest.raises(ValueError, match="equal-length"):
        paired_item_bootstrap([1.0, 2.0], [1.0])
    diff, lo, hi, p = paired_item_bootstrap([1.0], [0.0])
    assert diff == 1.0 and np.isnan(lo) and np.isnan(hi) and np.isnan(p)


def test_item_bootstrap_masks_constant_nonzero_difference():
    """A constant per-item difference has no sampling distribution.

    Every d_i identical makes the resampled distribution a point mass, which
    naively yields a zero-width CI and the floor p-value at ANY n — total
    domination on a small binary eval set is ordinary, not contrived. Mirror the
    seed axis: mask it instead of asserting certainty.
    """
    with pytest.warns(UserWarning, match="identical difference"):
        diff, lo, hi, p = paired_item_bootstrap(
            [1.0] * 4, [0.0] * 4, n_resamples=1000, seed=0
        )
    assert diff == 1.0
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(p)


def test_item_bootstrap_identical_systems_still_report_no_difference():
    """d == 0 everywhere is informative (they match), not a masked unknown."""
    a = np.arange(30) * 0.1
    diff, lo, hi, p = paired_item_bootstrap(a, a, n_resamples=500, seed=0)
    assert (diff, lo, hi, p) == (0.0, 0.0, 0.0, 1.0)


def test_item_bootstrap_warns_on_too_few_items():
    """The percentile bootstrap is ~49% false-positive at n=2, ~16% at n=5."""
    with pytest.warns(UserWarning, match="only 5 items"):
        paired_item_bootstrap(
            [1.0, 0.0, 1.0, 0.0, 1.0], [0.0, 1.0, 0.0, 1.0, 0.0], n_resamples=500
        )


def test_item_bootstrap_chunking_is_bit_identical_and_bounded():
    """Chunked resampling must consume the same rng stream as one big draw."""
    import mushin.benchmark._stats as st

    r = np.random.default_rng(0)
    a, b = r.normal(size=500), r.normal(size=500)
    small_budget = st._BOOTSTRAP_CELL_BUDGET
    try:
        # Chunked first: computed second, its means buffer could be the one the
        # unchunked call just freed, still holding the right values, which
        # would hide a block written to the wrong place.
        st._BOOTSTRAP_CELL_BUDGET = 5000  # many small chunks
        many = paired_item_bootstrap(a, b, n_resamples=2000, seed=1)
        st._BOOTSTRAP_CELL_BUDGET = 10**9  # effectively one chunk
        one = paired_item_bootstrap(a, b, n_resamples=2000, seed=1)
    finally:
        st._BOOTSTRAP_CELL_BUDGET = small_budget
    assert one == many
    # Against a reference built from one explicit draw, so no buffer reuse can
    # make two wrong answers agree.
    rng = np.random.default_rng(1)
    draw = rng.integers(0, 500, size=(2000, 500))
    ordered = np.sort((a - b)[draw].mean(axis=1))
    # The 50th smallest and largest of the 2000: a smaller tail of 49
    # resamples gives the p-value 2 * 50 / 2001 < 0.05, and one of 50 does not.
    assert (one[1], one[2]) == (float(ordered[49]), float(ordered[1950]))


def test_cluster_bootstrap_fixes_undercoverage_on_grouped_items():
    """Grouped items break independence; resampling items alone under-covers."""
    labels = np.repeat(np.arange(25), 8)
    cov_naive = cov_clustered = 0
    trials = 120
    for k in range(trials):
        r = np.random.default_rng(k)
        # items in a group share a group effect; the TRUE difference is 0
        d = r.normal(scale=1.0, size=25)[labels] + r.normal(scale=0.3, size=labels.size)
        a, b = d, np.zeros_like(d)
        _, lo, hi, _ = paired_item_bootstrap(a, b, n_resamples=600, seed=k)
        cov_naive += lo <= 0 <= hi
        _, lo2, hi2, _ = paired_item_bootstrap(
            a, b, clusters=labels, n_resamples=600, seed=k
        )
        cov_clustered += lo2 <= 0 <= hi2
    # naive badly under-covers; clustering recovers most of the nominal 95%
    assert cov_naive / trials < 0.75
    assert cov_clustered / trials > 0.85


def test_cluster_bootstrap_matches_naive_for_singleton_clusters():
    """One item per cluster is the un-clustered problem — the two must agree."""
    r = np.random.default_rng(0)
    a, b = r.normal(size=120), r.normal(size=120)
    naive = paired_item_bootstrap(a, b, n_resamples=3000, seed=1)
    singles = paired_item_bootstrap(
        a, b, clusters=np.arange(120), n_resamples=3000, seed=1
    )
    assert np.allclose(naive, singles)


def test_cluster_bootstrap_guards():
    with pytest.raises(ValueError, match="one label per item"):
        paired_item_bootstrap([1.0, 2.0, 3.0], [0.0, 0.0, 0.0], clusters=[1, 1])
    # a single cluster cannot be resampled -> NaN interval rather than a fake one
    diff, lo, hi, p = paired_item_bootstrap([1.0, 2.0], [0.0, 0.0], clusters=[7, 7])
    assert diff == 1.5 and np.isnan(lo) and np.isnan(hi) and np.isnan(p)


def test_cluster_bootstrap_rejects_nan_labels():
    """NaN labels would be silently dropped from every resample.

    `labels == nan` is False everywhere, so grouping by equality gives the NaN
    entry a zero-size group: those items vanish from the resampling while still
    counting toward the point estimate, yielding a CI that need not contain its
    own estimate. `pd.to_numeric(ids, errors="coerce")` produces exactly this.
    """
    labels = np.array([float(i // 3) for i in range(27)] + [np.nan] * 3)
    d = np.zeros(30)
    d[27:] = 50.0
    with pytest.raises(ValueError, match="missing label"):
        paired_item_bootstrap(d, np.zeros(30), clusters=labels, n_resamples=100)


def test_small_sample_warning_counts_clusters_not_items():
    """A 500-item, 4-cluster eval set is a 4-sample problem."""
    labels = np.repeat(np.arange(4), 125)
    rng = np.random.default_rng(1)
    d = rng.normal(scale=0.8, size=4)[labels] + rng.normal(scale=0.3, size=500)
    with pytest.warns(UserWarning, match="only 4 clusters"):
        paired_item_bootstrap(d, np.zeros(500), clusters=labels, n_resamples=400)


def test_cluster_bootstrap_masks_identical_cluster_means():
    """Degeneracy is a property of the resampled unit, not of the items.

    Items vary inside every group but each group mean is identical, so the
    cluster resample is a point mass — which the item-level ptp() cannot see.
    """
    labels = np.repeat(np.arange(6), 4)
    d = np.tile([1.0, 2.0, 3.0, 4.0], 6)  # every cluster mean is 2.5
    with pytest.warns(UserWarning, match="identical difference"):
        _, lo, hi, p = paired_item_bootstrap(
            d, np.zeros(24), clusters=labels, n_resamples=200
        )
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(p)


def test_effect_sizes_are_nan_for_single_observation():
    """Single-run inputs are ordinary via compare_scores; ddof=1 must not warn."""
    import warnings as _w

    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        assert np.isnan(cohens_d([1.0], [0.0]))
        assert np.isnan(cohens_dz([1.0], [0.0]))


def test_cluster_labels_reject_missing_values_of_any_dtype():
    """The float-only guard missed object dtype, the common pandas output.

    `df.to_numpy()[:, 0]` upcasts to object; NaN then skips a `dtype.kind == "f"`
    check and breaks np.unique's sort-based grouping, splitting every real group
    into singletons — silently degenerating back toward the naive bootstrap.
    """
    for dtype in (float, object):
        labels = np.array([0.0, np.nan, 0.0, 1.0, np.nan, 1.0] * 5, dtype=dtype)
        with pytest.raises(ValueError, match="missing label"):
            paired_item_bootstrap(
                np.arange(30.0), np.zeros(30), clusters=labels, n_resamples=50
            )
    with pytest.raises(ValueError, match="missing label"):
        paired_item_bootstrap(
            np.arange(6.0),
            np.zeros(6),
            clusters=np.array([1, 1, None, 2, 2, 2], dtype=object),
        )


def test_a_nan_among_string_labels_is_refused():
    """A list of strings with a NaN among them, as a pandas text column's
    `tolist()` gives, became a string array, the NaN the label "nan": one
    more group, never refused."""
    import pandas as pd

    labels = [f"p{i // 5}" for i in range(30)]
    labels[7] = float("nan")
    assert "nan" in np.asarray(labels).tolist()  # what the check used to read
    for passed in (labels, tuple(labels), pd.Series(labels)):
        with pytest.raises(ValueError, match="missing label"):
            paired_item_bootstrap(
                np.arange(30.0), np.zeros(30), clusters=passed, n_resamples=50
            )
    # and a list of datetime64 scalars with a NaT, which only the array holds
    # as missing (None), is refused still
    days = [np.datetime64("2020-01-01", "D")] * 29 + [np.datetime64("NaT", "D")]
    with pytest.raises(ValueError, match="missing label"):
        paired_item_bootstrap(
            np.arange(30.0), np.zeros(30), clusters=days, n_resamples=50
        )


def test_object_dtype_labels_without_nan_group_correctly():
    """String/object labels must group by equality, not by numpy's sort order."""
    labels = np.array(["p1", "p1", "p2", "p2", "p3", "p3"] * 5, dtype=object)
    rng = np.random.default_rng(0)
    d = rng.normal(scale=0.8, size=3)[np.tile([0, 1, 2], 10)] + rng.normal(
        scale=0.2, size=30
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clustered = paired_item_bootstrap(
            d, np.zeros(30), clusters=labels, n_resamples=800, seed=0
        )
        singles = paired_item_bootstrap(
            d, np.zeros(30), clusters=np.arange(30), n_resamples=800, seed=0
        )
    # 3 real groups must give a wider interval than 30 singleton "groups"
    assert (clustered[2] - clustered[1]) > (singles[2] - singles[1])


def test_cluster_degeneracy_tolerates_float_noise():
    """Exact `ptp == 0` missed rounding-degenerate cluster means."""
    labels = np.repeat(np.arange(6), 2)
    d = np.tile([0.1 + 0.2, 0.3 - 5e-17], 6)  # means equal only up to float noise
    with pytest.warns(UserWarning, match="identical difference"):
        _, lo, hi, p = paired_item_bootstrap(
            d, np.zeros(12), clusters=labels, n_resamples=200
        )
    assert np.isnan(lo) and np.isnan(hi) and np.isnan(p)


# --- paired_item_bootstraps: one pass over the resamples for every pair -------


def _per_pair(systems, pairs, **kw):
    """The batch result, computed the old way: one call per pair."""
    return [paired_item_bootstrap(systems[a], systems[b], **kw) for a, b in pairs]


def _with_warnings(fn):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn()
    return result, sorted(str(w.message) for w in caught)


@settings(max_examples=40, deadline=None)
@given(
    n_items=st.integers(1, 60),
    n_sys=st.integers(2, 4),
    binary=st.booleans(),
    n_clusters=st.one_of(st.none(), st.integers(1, 8)),
    nan_at=st.one_of(st.none(), st.integers(0, 59)),
    seed=st.integers(0, 10**6),
)
def test_paired_item_bootstraps_matches_the_per_pair_calls_bit_for_bit(
    n_items, n_sys, binary, n_clusters, nan_at, seed
):
    """Shared draws change nothing but the speed: every result, and every
    warning, is the one the per-pair call gives. Random scores, binary and
    float, with and without clusters, and pairs that need no resampling
    (identical systems, a constant shift, a NaN item)."""
    import itertools

    from mushin.benchmark._stats import paired_item_bootstraps

    rng = np.random.default_rng(seed)
    base = rng.random(n_items)
    systems = {}
    for i in range(n_sys):
        p = np.clip(base + 0.05 * i, 0, 1)
        systems[f"s{i}"] = (
            (rng.random(n_items) < p).astype(float)
            if binary
            else p + rng.normal(0, 0.1, n_items)
        )
    systems["same"] = systems["s0"].copy()  # a pair with no sampling distribution
    systems["shift"] = systems["s0"] + 0.5  # constant nonzero difference: masked
    if nan_at is not None:
        systems["holey"] = systems["s1"].copy()
        systems["holey"][nan_at % n_items] = np.nan  # its pairs return NaN early
    pairs = list(itertools.combinations(systems, 2))
    clusters = None if n_clusters is None else rng.integers(0, n_clusters, n_items)
    kw = dict(clusters=clusters, n_resamples=300, alpha=0.1, seed=3)
    batch, batch_warnings = _with_warnings(
        lambda: paired_item_bootstraps(systems, pairs, **kw)
    )
    single, single_warnings = _with_warnings(lambda: _per_pair(systems, pairs, **kw))
    # repr: NaN equal, and the types too.
    assert repr(batch) == repr(single)
    assert batch_warnings == single_warnings


def test_paired_item_bootstraps_rejects_systems_of_different_lengths():
    """A shared pass needs one eval set. Two lengths would resample every
    pair over the last pair's unit count, so they are refused up front."""
    from mushin.benchmark._stats import paired_item_bootstraps

    r = np.random.default_rng(0)
    systems = {
        "a": r.random(100),
        "b": r.random(100),
        "c": r.random(50),
        "d": r.random(50),
    }
    with pytest.raises(ValueError, match="same items"):
        paired_item_bootstraps(systems, [("a", "b"), ("c", "d")])
    with pytest.raises(ValueError, match="same items"):
        paired_item_bootstraps(systems, [("c", "d"), ("a", "b")])
    # Equal lengths, as one eval set gives, are fine in either order.
    assert len(paired_item_bootstraps(systems, [("a", "b")], n_resamples=50)) == 1


def test_paired_item_bootstraps_draws_each_block_once(monkeypatch):
    """The speedup: the index draws, most of the per-pair cost, happen once per
    block for every pair of the batch, not once per pair."""
    import itertools

    from mushin.benchmark._stats import paired_item_bootstraps

    draws = []
    real_default_rng = np.random.default_rng

    class CountingRng:
        def __init__(self, seed):
            self._rng = real_default_rng(seed)

        def integers(self, *args, **kwargs):
            draws.append(kwargs.get("size"))
            return self._rng.integers(*args, **kwargs)

    # The Generator type is immutable, so the module's factory is replaced.
    monkeypatch.setattr(np.random, "default_rng", CountingRng)
    r = real_default_rng(0)
    systems = {f"s{i}": r.random(100) for i in range(5)}
    pairs = list(itertools.combinations(systems, 2))  # 10 pairs
    paired_item_bootstraps(systems, pairs, n_resamples=1000)
    assert len(draws) == 1  # one block covers 1000 x 100 cells
    assert draws[0] == (1000, 100)

    # Many blocks: one draw per block, still shared, still the per-pair result.
    import mushin.benchmark._stats as st_module

    monkeypatch.setattr(
        st_module, "_BOOTSTRAP_CELL_BUDGET", 30_000
    )  # 300 resamples a block
    draws.clear()
    monkeypatch.setattr(np.random, "default_rng", real_default_rng)
    expected = _per_pair(systems, pairs, n_resamples=1000)
    monkeypatch.setattr(np.random, "default_rng", CountingRng)
    assert paired_item_bootstraps(systems, pairs, n_resamples=1000) == expected
    assert [d for d in draws] == [(300, 100), (300, 100), (300, 100), (100, 100)]


def test_paired_item_bootstraps_validates_each_pair_and_the_clusters_as_before():
    """Errors come from the pair, or the clusters, that the per-pair calls
    would have reported, with the same message."""
    from mushin.benchmark._stats import paired_item_bootstraps

    systems = {"a": np.arange(5.0), "b": np.arange(5.0) + 1, "short": np.arange(4.0)}
    with pytest.raises(ValueError, match="equal-length per-item scores"):
        paired_item_bootstraps(systems, [("a", "b"), ("a", "short")])
    with pytest.raises(ValueError, match="one label per item"):
        paired_item_bootstraps(systems, [("a", "b")], clusters=[0, 1])
    with pytest.raises(ValueError, match="missing label"):
        paired_item_bootstraps(systems, [("a", "b")], clusters=[0, 1, None, 1, 0])
    # Tiny inputs return before the labels are read, as the per-pair call does.
    tiny = {"a": np.array([1.0]), "b": np.array([2.0])}
    assert repr(paired_item_bootstraps(tiny, [("a", "b")], clusters=[0, 1, 2])) == repr(
        [paired_item_bootstrap(tiny["a"], tiny["b"], clusters=[0, 1, 2])]
    )
    assert paired_item_bootstraps(systems, []) == []


def test_paired_item_bootstrap_golden_values():
    """The exact numbers the bootstrap gave before its resampling loop was
    shared across pairs (#262), so a change to the estimator or the rng stream
    shows as a changed digit. The clusters have unequal sizes, so the ratio of
    sums (the estimator) and a mean of cluster means differ by value here (the
    interval bounds move by about 0.01), not only by round-off as they would
    with equal sizes. The interval bounds are order statistics of the
    resampled means (the (R + 1) rule) since the interval was made to exclude 0
    exactly when the p-value is below alpha; they were interpolated
    percentiles before, -0.0732 to 0.1630 and -0.0122 to 0.1446."""
    a = np.array([0.774, 0.439, 0.859, 0.697, 0.094, 0.976, 0.761, 0.786, 0.128, 0.45,
                  0.371, 0.927, 0.644, 0.823, 0.443, 0.227, 0.555, 0.064, 0.828, 0.632,
                  0.758, 0.355, 0.971, 0.893, 0.778, 0.195, 0.467, 0.044, 0.154, 0.683,
                  0.745, 0.968, 0.326, 0.37, 0.47, 0.189, 0.13, 0.476, 0.227, 0.67])  # fmt: skip
    b = np.array([0.437, 0.833, 0.7, 0.312, 0.832, 0.805, 0.387, 0.288, 0.682, 0.14,
                  0.2, 0.007, 0.787, 0.665, 0.705, 0.781, 0.459, 0.569, 0.14, 0.115,
                  0.668, 0.471, 0.565, 0.765, 0.635, 0.554, 0.559, 0.304, 0.031, 0.437,
                  0.215, 0.409, 0.853, 0.234, 0.058, 0.281, 0.294, 0.662, 0.557, 0.784])  # fmt: skip
    # Exact on the observed mean and the p-value (a ratio of counts); the
    # interval bounds are resampled means, whose last digit may move across
    # numpy builds (its summation order), so they get a tolerance far below
    # any estimator or rng change.
    plain = paired_item_bootstrap(a, b, n_resamples=500, seed=7)
    assert (plain[0], plain[3]) == (0.054174999999999994, 0.40718562874251496)
    np.testing.assert_allclose(plain[1:3], (-0.07395, 0.16945000000000002), rtol=1e-12)
    with pytest.warns(UserWarning, match="only 8 clusters"):
        clustered = paired_item_bootstrap(
            a,
            b,
            clusters=np.repeat(np.arange(8), [2, 3, 4, 5, 6, 6, 7, 7]),
            n_resamples=500,
            seed=7,
        )
    assert (clustered[0], clustered[3]) == (0.054174999999999994, 0.13972055888223553)
    np.testing.assert_allclose(
        clustered[1:3], (-0.01475862068965517, 0.14657142857142857), rtol=1e-12
    )


def test_cluster_label_shape_is_checked_against_the_scores_shape():
    """A column vector of scores with a flat label vector gets the one-label-
    per-item message, as before, not a bincount error from deeper down."""
    a = np.arange(5.0).reshape(5, 1)
    with pytest.raises(
        ValueError, match=r"one label per item, got \(5,\) for \(5, 1\) items"
    ):
        paired_item_bootstrap(a, a + 1, clusters=[0, 1, 0, 1, 0])


def test_compare_methods_refuses_metrics_whose_names_stringify_alike():
    """Two data variables named 1 and "1" are refused: the table names both
    "1", so their rows could not be told apart, and summary() marked each
    with the first one's significance. (#269 counted them as two metrics for
    the deterministic-method warning; refusing them leaves nothing to count.)"""
    scores = np.array([[1.0, 1.0, 1.0], [0.1, 0.2, 0.3]])
    ds = xr.Dataset(
        {1: (("method", "seed"), scores), "1": (("method", "seed"), scores.copy())},
        coords={"method": ["a", "b"], "seed": [0, 1, 2]},
    )
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        compare_methods(ds, test="welch")
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        BenchmarkResult(ds, compare_methods(ds.drop_vars(1), test="welch")).summary()


@pytest.mark.parametrize("test", ["welch", "ttest_ind", "ttest_rel"])
def test_parametric_tests_have_no_floor_for_the_family_to_raise(test):
    """A t-test's p-value falls without bound as the separation grows, so the
    probe's value is not a floor: three methods two seeds apart by 10000 are
    all significant under Holm at alpha=1e-6, and must not be told they
    cannot be (#269). Every parametric test takes the same branch."""
    scores = np.array([[0.0, 1.0], [10000.0, 10001.0], [20000.0, 20001.0]])
    ds = xr.Dataset(
        {"score": (("method", "seed"), scores)},
        coords={"method": ["a", "b", "c"], "seed": [0, 1]},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = compare_methods(ds, test=test, alpha=1e-6)
    assert df["significant"].all()
    assert not [c for c in caught if "cannot reach" in str(c.message)]
    # The floor is 0 whatever the family or alpha, so no correction raises it.
    assert _underpowered(test, 2, alpha=1e-12, n_comparisons=100) == []


def test_rank_probe_takes_the_exact_path_scipy_takes_for_real_data():
    """Identical paired differences are ties, which switch scipy's Wilcoxon to
    its asymptotic p-value at larger n (0.00018 at 14 seeds against the exact
    2 ** (1 - 14)); a probe built that way told 25 methods at 14 seeds, whose
    300 Holm-corrected pairs are all significant, that none could be
    (#269). The probe's differences are distinct, so it reaches the exact floor."""
    assert _best_case_p("wilcoxon", 14) == 2 ** (1 - 14)
    n_methods, n_seeds = 25, 14
    scores = np.array([(np.arange(n_seeds) + 1.0) * (i + 1) for i in range(n_methods)])
    ds = xr.Dataset(
        {"score": (("method", "seed"), scores)},
        coords={
            "method": [f"m{i}" for i in range(n_methods)],
            "seed": np.arange(n_seeds),
        },
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        df = compare_methods(ds)
    assert len(df) == 300 and df["significant"].all()
    assert not [c for c in caught if "cannot reach" in str(c.message)]


def _grid(scores, **attrs) -> xr.Dataset:
    scores = np.asarray(scores, dtype=float)
    return xr.Dataset(
        {"score": (("method", "seed"), scores)},
        coords={
            "method": [f"m{i}" for i in range(scores.shape[0])],
            "seed": np.arange(scores.shape[1]),
        },
        attrs=attrs,
    )


def test_compare_methods_refuses_a_dim_besides_method_and_seed():
    """A sweep over lr as well gives (method, seed, lr) scores. Each method's
    were read as one flat sample, so Wilcoxon over 3 seeds and 2 learning
    rates counted 6 pairs and reported p = 0.03 (where each learning rate
    alone gives 0.25, the floor at 3 seeds), and the t-tests raised a
    TypeError. Refused, naming the dim and what to do with it, before any
    test runs; a size-1 extra dim too, and summary() alike."""
    scores = np.stack(
        [np.arange(6.0).reshape(3, 2), np.arange(6.0).reshape(3, 2) + 10.0]
    )
    ds = xr.Dataset(
        {"acc": (("method", "seed", "lr"), scores)},
        coords={"method": ["a", "b"], "seed": [0, 1, 2], "lr": [0.1, 0.01]},
    )
    for test in ("wilcoxon", "welch", "ttest_rel"):
        with pytest.raises(ValueError, match=r"'acc' \('method', 'seed', 'lr'\).*'lr'"):
            compare_methods(ds, test=test)
    with pytest.raises(ValueError, match=r"ds\.sel\(\{'lr': value\}\)"):
        compare_methods(ds.isel(lr=[0]))
    with pytest.raises(ValueError, match="'lr'"):
        BenchmarkResult(ds, pd.DataFrame()).summary()
    # Selected away, as the message says, it compares.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert len(compare_methods(ds.sel(lr=0.1), test="welch")) == 1
    # A dataset without the method dim says which it lacks.
    with pytest.raises(ValueError, match=r"no 'method'.*rename"):
        compare_methods(ds.sel(lr=0.1).rename(method="hp"))


def test_a_nan_score_in_a_complete_grid_leaves_out_its_seed_and_warns():
    """A metric a seed's predictions leave undefined (a correlation over
    constant predictions) is NaN in a grid that recorded no failure. It made
    the pair's p-value NaN under every test, so the pair left the correction
    and read as not significant, with no warning, however clearly the other
    seeds separated the methods. Now the pair is compared on the seeds both
    methods have a score on, as under allow_incomplete, with a warning naming
    the metric, the method and the count."""
    a = [0.90, 0.91, 0.92, 0.93, 0.94, 0.95, 0.96, np.nan]
    b = [0.50, 0.51, 0.52, 0.53, 0.54, 0.55, 0.56, 0.57]
    ds = _grid([a, b])
    for test in ("wilcoxon", "welch", "mannwhitney", "ttest_ind"):
        with pytest.warns(UserWarning, match=r"metric 'score': method 'm0' on 1 of 8"):
            row = compare_methods(ds, test=test).iloc[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            shared = compare_methods(ds.isel(seed=slice(0, 7)), test=test).iloc[0]
        assert row["p_value"] == shared["p_value"] < 0.05
        assert row["significant"]
        assert row["mean_diff"] == shared["mean_diff"]
        assert row["effect_size"] == shared["effect_size"]


def test_underpowered_warning_counts_the_seeds_a_pair_is_tested_on():
    """Under allow_incomplete each pair is tested on the seeds both methods
    completed, but the underpowered warning judged the grid's seed count: a
    6-seed grid with 3 cells missing per method got no warning, though its
    pair was tested on 3 seeds, where Wilcoxon cannot go below p = 0.25."""
    acc = np.array(
        [[0.70, 0.71, 0.72] + [np.nan] * 3, [0.80, 0.82, 0.81] + [np.nan] * 3]
    )
    failed = [f"method={m},seed={s}" for m in "AB" for s in (3, 4, 5)]
    ds = _grid(acc, mushin_failures=json.dumps(failed))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_methods(ds, test="wilcoxon", allow_incomplete=True)
    reached = [str(c.message) for c in caught if "cannot reach" in str(c.message)]
    assert len(reached) == 1 and "with 3 seeds a pair" in reached[0]


@pytest.mark.parametrize(
    "alpha", [0, 0.0, 1, 1.0, -0.05, 5, 95, float("nan"), "0.05", None]
)
def test_alpha_outside_zero_to_one_is_refused(alpha):
    """alpha was never checked: alpha=5 flagged every pair significant, NaN
    none, and a confidence level (95) passed as alpha all of them, silently.
    Each entry point that takes it refuses it before computing anything."""
    ds = _grid([[0.1, 0.2, 0.3], [0.5, 0.6, 0.8]])
    match = "alpha must be a significance level strictly between 0 and 1"
    with pytest.raises(ValueError, match=match):
        compare_methods(ds, alpha=alpha)
    with pytest.raises(ValueError, match=match):
        confidence_interval([0.1, 0.2, 0.3], alpha=alpha)
    with pytest.raises(ValueError, match=match):
        paired_item_bootstrap(np.arange(30.0), np.zeros(30), alpha=alpha)


def test_alpha_above_one_half_warns_that_it_is_the_significance_level():
    """0.95 is a valid alpha but almost surely a confidence level passed as
    alpha, which flags nearly every pair: warned of, not refused."""
    ds = _grid([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.8, 0.9]])
    with pytest.warns(UserWarning, match=r"alpha=0\.95 is the significance level"):
        compare_methods(ds, test="welch", alpha=0.95)


def test_too_few_resamples_to_resolve_alpha_are_refused():
    """With R resamples the bootstrap p-value is at least 2 / (R + 1), so 30
    resamples can never give p < 0.05: no item interval could exclude 0, and
    the interval's own bounds would be the extreme resamples."""
    a, b = np.arange(30.0), np.zeros(30)
    with pytest.raises(ValueError, match=r"n_resamples=30 .*Use at least 40"):
        paired_item_bootstrap(a, b, n_resamples=30)
    assert paired_item_bootstrap(a, b, n_resamples=40)[3] < 0.05


@settings(deadline=None, max_examples=60)
@given(
    n=st.integers(20, 60),
    seed=st.integers(0, 2**32 - 1),
    alpha=st.sampled_from([0.01, 0.05, 0.1]),
    n_resamples=st.sampled_from([200, 1000, 2001]),
)
def test_item_interval_excludes_zero_exactly_when_item_p_is_below_alpha(
    n, seed, alpha, n_resamples
):
    """The interval was interpolated percentiles and the p-value a count with
    +1 smoothing in which a resample at exactly 0 sits in both tails: with
    binary scores, where such resamples are common, a 95% interval excluded 0
    beside p = 0.0502. The interval's bounds are now the order statistics the
    p-value's own threshold allows, so the two always agree."""
    rng = np.random.default_rng(seed)
    a = (rng.random(n) < 0.7).astype(float)
    b = (rng.random(n) < 0.5).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lo, hi, p = paired_item_bootstrap(
            a, b, alpha=alpha, n_resamples=n_resamples, seed=seed
        )
    if p == p:
        assert (lo > 0 or hi < 0) == (p < alpha)


def test_item_interval_agrees_with_item_p_on_binary_scores_at_the_boundary():
    """The counterexample: a 95% interval of (0.0165, 0.356) beside p = 0.0502."""
    # fmt: off
    a = [0, 0, 1, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0,
         1, 1, 0, 1, 1, 1, 1, 1, 1, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1, 0, 1, 1, 0, 1]
    b = [1, 1, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 1, 0, 1, 1, 0, 0, 0, 1, 0,
         0, 0, 1, 1, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 0, 1, 1, 1, 0, 0, 1, 1, 1]
    # fmt: on
    _, lo, hi, p = paired_item_bootstrap(np.array(a, float), np.array(b, float))
    assert p == pytest.approx(0.0502, abs=1e-4)
    assert lo <= 0 <= hi


@pytest.mark.parametrize(
    "a, b",
    [
        (
            [0.19723494729586855, 0.8081367518135681, 0.4888460361292599],
            [0.16804036774134096, 0.7640511534507866, 0.5621262140465692],
        ),
        (
            [0.5190957467905465, 0.9581999799237879, 0.11892989568066403],
            [0.49177612847599206, 0.9376547961552855, 0.16679469776372088],
        ),
    ],
)
def test_paired_effect_size_has_the_sign_of_mean_diff(a, b):
    """d_z divided mean(a - b) while mean_diff was mean(a) - mean(b): equal
    but for the last bits, where a rounding-level difference read as
    mean_diff 1.1e-16 beside effect_size -2.9e-16 in one row. A paired test's
    mean_diff is now the mean d_z divides."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = compare_methods(_grid([a, b]), test="ttest_rel").iloc[0]
    assert row["effect_size"] == 0 or np.sign(row["effect_size"]) == np.sign(
        row["mean_diff"]
    )


@settings(deadline=None)
@given(
    test=st.sampled_from(["wilcoxon", "ttest_rel", "welch", "mannwhitney"]),
    scores=st.integers(3, 6).flatmap(
        lambda n: st.lists(
            st.lists(st.floats(-1e3, 1e3), min_size=n, max_size=n),
            min_size=2,
            max_size=3,
        )
    ),
)
@example(test="wilcoxon", scores=[[0.0, 0.0, _TINY], [0.0, _TINY, 0.0]])
@example(test="ttest_rel", scores=[[5.0, 0.0, _TINY], [5.0, _TINY, 0.0]])
@example(test="wilcoxon", scores=[[0.0] * 6, [0.0] * 5 + [5e-324]])
@example(test="welch", scores=[[0.0] * 6, [0.0] * 5 + [5e-324]])
def test_effect_size_and_mean_diff_share_a_sign(test, scores):
    """Over any finite grid, every row's effect_size has mean_diff's sign, or
    is 0 (a difference at rounding level), or is masked (NaN). Regression
    (#634): the square of a score near 1e-186 is 0, so two methods with the
    same mean had no spread to divide by, and an effect_size of -inf."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = compare_methods(_grid(scores), test=test)
    for eff, diff in zip(df["effect_size"], df["mean_diff"]):
        assert eff != eff or eff == 0 or np.sign(eff) == np.sign(diff)


#: Scores whose products with any 2**k in [2**-900, 2**900] are normal
#: floats, so multiplying by it is exact.
_scalable = st.one_of(st.just(0.0), st.floats(1e-6, 1e3), st.floats(-1e3, -1e-6))


@settings(deadline=None)
@given(
    test=st.sampled_from(available_tests()),
    k=st.integers(-900, 900),
    scores=st.integers(2, 6).flatmap(
        lambda n: st.lists(
            st.lists(_scalable, min_size=n, max_size=n), min_size=2, max_size=3
        )
    ),
)
@example(test="ttest_rel", k=-617, scores=[[1.0, 2.0, 3.0], [2.0, 3.0, 5.0]])
@example(test="welch", k=-617, scores=[[1.0, 2.0, 3.0], [2.0, 3.0, 5.0]])
@example(test="ttest_ind", k=617, scores=[[1.0, 2.0, 3.0], [2.0, 3.0, 5.0]])
@example(test="welch", k=-617, scores=[[1.0, 1.0, 1.0], [2.0, 3.0, 5.0]])
def test_the_units_of_a_metric_do_not_change_its_statistics(test, k, scores):
    """Multiplying every score by 2**k, which floats do exactly, multiplies
    mean_diff and the confidence interval by it and changes no other column,
    to the last bit. Regression (#634): the variances were of the scores as
    given, whose squares are 0 under about 1e-154 and inf over about 1e154, so
    the paired t-test's p = 0.057 for [1, 2, 3] against [2, 3, 5] was 0 at
    2**-617 and 1 at 2**617, and the interval had no width."""
    unit = np.array(scores)
    scaled = np.ldexp(unit, k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = compare_methods(_grid(unit), test=test)
        got = compare_methods(_grid(scaled), test=test)
    want["mean_diff"] = np.ldexp(want["mean_diff"], k)
    pd.testing.assert_frame_equal(got, want, check_exact=True)
    for row, scaled_row in zip(unit, scaled, strict=True):
        interval = np.ldexp(confidence_interval(row), k)
        np.testing.assert_array_equal(confidence_interval(scaled_row), interval)


@pytest.mark.parametrize("test", ["welch", "ttest_ind", "mannwhitney"])
@pytest.mark.parametrize("k", [300, 0, -300])
@pytest.mark.parametrize("flip", [False, True])
def test_a_constant_method_far_larger_does_not_hide_the_other_s_spread(test, k, flip):
    """Each method's variance is taken at its own scale. Found in review of
    the fix for #634: at the larger one's, [1, 2, 3] beside a constant 2**700
    had no spread, and the effect_size was infinite."""
    grid = np.ldexp([[2.0**700] * 3, [1.0, 2.0, 3.0]], k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = compare_methods(_grid(grid[::-1] if flip else grid), test=test).iloc[0]
    pooled_sd = np.sqrt(0.5)  # of variances 0 and 1
    want = 2.0**700 / pooled_sd
    assert row["effect_size"] == pytest.approx(-want if flip else want)


@pytest.mark.parametrize("k", [600, 0, -600])
@pytest.mark.parametrize("flip", [False, True])
def test_a_constant_method_far_larger_keeps_welch_s_degrees_of_freedom(k, flip):
    """Welch's degrees of freedom take the fourth power of the spread, which
    at the scale of a constant 2**330 is 0 for [1, 2, 3], where its square is
    not: p = 1e-100, at the 1 degree scipy then falls back on, for 1e-200."""
    grid = np.ldexp([[2.0**330] * 3, [1.0, 2.0, 3.0]], k)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        df = compare_methods(_grid(grid[::-1] if flip else grid), test="welch")
    # Student's two-sided p at 2 degrees of freedom is 1 / t**2 for large t,
    # and t is 2**330 over the standard error, sqrt(1 / 3).
    assert df["p_value"].iloc[0] == pytest.approx(2.0**-660 / 3, rel=1e-6, abs=0)


def test_cluster_labels_are_grouped_by_equality_not_by_numpy_coercion():
    """Cluster labels went through np.asarray, so labels numpy coerces to one
    value shared a cluster: 1 and "1" both read "1", and 2**53 and 2**53 + 1
    beside a float label both read 9007199254740992.0. Tuple labels, a
    composite (document, passage) id, were refused as "got (6, 2) labels for
    (6,) items"."""
    rng = np.random.default_rng(0)
    a, b = rng.random(40), rng.random(40)
    codes = np.repeat(np.arange(4), 10)

    def clustered(labels):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return paired_item_bootstrap(a, b, clusters=labels, n_resamples=500)

    # Four distinct labels are four clusters, as their codes are.
    mixed = [[1, "1", 2, "2"][c] for c in codes]
    with pytest.warns(UserWarning, match="only 4 clusters"):
        paired_item_bootstrap(a, b, clusters=mixed, n_resamples=500)
    big = [[2**53, 2**53 + 1, 0.5, 1.5][c] for c in codes]
    assert clustered(big) == clustered(codes)
    tuples = [[("d0", 0), ("d0", 1), ("d1", 0), ("d1", 1)][c] for c in codes]
    assert clustered(tuples) == clustered(codes)
    # Labels numpy reads plainly keep the numbering they always had, so a
    # result is unchanged.
    assert clustered([f"g{c}" for c in codes]) == clustered(codes)
