# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs of the evaluation layer's statistics.

One test per bug fixed in ``mushin.benchmark``'s statistics: the effect sizes,
the corrections, ``to_dataset``, the underpowered-test warning, the
incompleteness guard, constant-method masking, the rank tests' ties,
``allow_incomplete`` and
``BenchmarkResult.summary``. Each quantifies over the inputs the bug lived in
and asserts the invariant its fix restored; the originally reported input is
pinned with ``@example``. The ``compare`` facades, the LLM layer and ``Study``
have their own files: ``test_regressions_stats_compare.py``,
``test_regressions_stats_llm.py`` and ``test_regressions_stats_study.py``.
"""

from __future__ import annotations

import io
import itertools
import json
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st
from scipy import stats

from mushin.benchmark import (
    BenchmarkResult,
    IncompleteSweepError,
    compare_methods,
)
from mushin.benchmark._aggregate import to_dataset
from mushin.benchmark._stats import (
    _CORRECTIONS,
    _best_case_p,
    _mannwhitney_p,
    _wilcoxon_p,
    available_corrections,
    available_tests,
    cohens_d,
)

TESTS = available_tests()
CORRECTIONS = available_corrections()
PAIRED_TESTS = ("wilcoxon", "ttest_rel")
# The tests whose p-values are discrete, with a floor at a given seed count.
RANK_TESTS = ("wilcoxon", "mannwhitney")

# What a sweep records for a failed or skipped cell (see workflows.to_xarray).
COMBO = st.builds(
    "method_index={},seed={}".format, st.integers(0, 9), st.integers(0, 99)
)
# Method/metric names: any printable text. Control characters are left out
# because numpy's fixed-width str dtype drops trailing NULs from coordinates.
NAME = st.text(st.characters(blacklist_categories=("Cc", "Cs")), min_size=1, max_size=8)


def _dataset(values, methods=None, metric="score", attrs=None) -> xr.Dataset:
    """A (method, seed) dataset of one metric from a ``(k, n)`` array."""
    values = np.asarray(values, dtype=float)
    methods = methods or [f"m{i}" for i in range(values.shape[0])]
    ds = xr.Dataset(
        {metric: (("method", "seed"), values)},
        coords={"method": list(methods), "seed": np.arange(values.shape[1])},
    )
    ds.attrs.update(attrs or {})
    return ds


def _quietly(fn, *args, **kwargs):
    """Call ``fn`` with its warnings (underpowered, constant method, scipy's
    small-sample notes) silenced: these tests judge results, not warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fn(*args, **kwargs)


def _with_warnings(fn, *args, **kwargs):
    """``(result, [warning message, ...])`` of one call."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args, **kwargs)
    return result, [str(w.message) for w in caught]


def _same(x, y) -> bool:
    """Equal, counting NaN as equal to NaN."""
    if isinstance(x, float) and isinstance(y, float):
        return (math.isnan(x) and math.isnan(y)) or x == y
    return x == y


def _row(df: pd.DataFrame, a: str, b: str, metric: str = "score") -> pd.Series:
    match = df[(df["metric"] == metric) & (df["method_a"] == a) & (df["method_b"] == b)]
    assert len(match) == 1, (a, b, metric)
    return match.iloc[0]


def _best_case(n_methods: int, n_seeds: int, masked=()) -> np.ndarray:
    """Scores as separated as a rank test can see: every pair's paired
    differences are distinct and of one sign (Wilcoxon's exact floor), and the
    methods' ranges do not overlap (Mann-Whitney's). A masked method is constant
    across seeds, at a score that keeps its range apart from the others': its
    pair with another masked method leaves the family, and its pairs with the
    varying ones reach the same floor (Mann-Whitney's only with the constant
    group's ties counted exactly)."""
    i = np.arange(n_methods, dtype=float)[:, None]
    s = np.arange(n_seeds, dtype=float)[None, :]
    scores = i * 1000.0 + (s + 1.0) * (i + 1.0)
    for m in masked:
        scores[m] = m * 1000.0
    return scores


def _flagged(messages: list[str], metrics) -> set[str]:
    """The metrics the "cannot reach alpha" warnings say no pair can be
    significant in: those a warning names, or every metric for an unscoped one."""
    flagged: set[str] = set()
    for msg in messages:
        if "cannot reach alpha" not in msg:
            continue
        scope = re.search(r" for metrics? (.*?) \(best-case", msg)
        if scope is None:
            flagged |= set(metrics)
        else:
            flagged |= set(re.findall(r"'([^']*)'", scope.group(1)))
    return flagged


# --- Effect sizes -------------------------------------------------------------

# Dyadic values (k / 2**e): sums and means of copies are exact in binary
# floating point, so a constant group's variance is exactly zero, the case the
# bug lived in.
DYADIC = st.builds(
    lambda k, e: k / 2**e, st.integers(-(10**6), 10**6), st.integers(0, 20)
)


@settings(deadline=None)
@given(x=DYADIC, y=DYADIC, na=st.integers(2, 8), nb=st.integers(2, 8))
@example(x=1.0, y=0.0, na=3, nb=3)
@example(x=0.0, y=1.0, na=2, nb=2)
def test_cohens_d_of_constant_groups_is_signed_infinity_unless_the_means_match(
    x, y, na, nb
):
    """Two groups with no within-group variance are perfectly separated when
    their means differ, so Cohen's d is infinite with the sign of the difference
    (0 only when the means match), and swapping the groups negates it.

    Regression: 0.2.0 (8237f58, #23): `cohens_d` returned 0.0 for constant groups
    whose means differ, hiding a real difference."""
    d = cohens_d([x] * na, [y] * nb)
    if np.isclose(x, y):
        assert d == 0.0
    else:
        assert d == math.copysign(math.inf, x - y)
    assert cohens_d([y] * nb, [x] * na) == -d


def _paired_columns(n_min: int, n_max: int, lo: int = 0, hi: int = 50):
    """Three integer columns of one length: two methods' scores and a per-seed
    offset. Integers keep ``(a + s) - (b + s) == a - b`` exact."""
    return st.integers(n_min, n_max).flatmap(
        lambda n: st.tuples(
            *(st.lists(st.integers(lo, hi), min_size=n, max_size=n) for _ in "ab"),
            st.lists(st.integers(-1000, 1000), min_size=n, max_size=n),
        )
    )


@settings(deadline=None)
@given(test=st.sampled_from(PAIRED_TESTS), columns=_paired_columns(3, 9))
@example(test="wilcoxon", columns=([10, 30, 20, 40], [8, 29, 17, 37], [0, 100, -50, 7]))
def test_paired_effect_size_ignores_a_per_seed_effect_shared_by_the_methods(
    test, columns
):
    """A paired test compares methods seed by seed, so adding any per-seed
    offset to both methods (a shared random effect) changes neither its p-value
    nor its effect size, which is d_z over the per-seed differences.

    Regression: 0.9.0 (78e8386, #109): paired tests reported the pooled-variance
    d, which ignores the pairing and moves with the shared per-seed effect."""
    a, b, shift = (np.asarray(c, dtype=float) for c in columns)
    shifted = (a + shift, b + shift)
    # A method constant across seeds is masked (no effect size at all), and
    # whether it is constant moves with the offsets; keep to methods that vary
    # either way.
    for v in (a, b, *shifted):
        assume(len(set(v.tolist())) > 1)
    base = _row(_quietly(compare_methods, _dataset([a, b]), test=test), "m0", "m1")
    moved = _row(
        _quietly(compare_methods, _dataset(list(shifted)), test=test), "m0", "m1"
    )
    assert _same(moved["effect_size"], base["effect_size"])
    assert _same(moved["p_value"], base["p_value"])
    d = a - b
    if d.std(ddof=1) > 0:
        assert base["effect_size"] == pytest.approx(d.mean() / d.std(ddof=1))


# --- Corrections --------------------------------------------------------------

P_VALUE = st.floats(0.0, 1.0)


@settings(deadline=None)
@given(
    correction=st.sampled_from(CORRECTIONS),
    pvalues=st.lists(P_VALUE, min_size=1, max_size=10),
    nan_at=st.lists(st.integers(0, 10), max_size=4),
)
@example(correction="holm", pvalues=[0.01, 0.04], nan_at=[1])
def test_a_nan_p_value_is_outside_the_family_the_correction_adjusts(
    correction, pvalues, nan_at
):
    """Inserting NaN p-values anywhere leaves them NaN and corrects the others
    exactly as if the NaNs were absent; the corrected values stay in
    ``[p, 1]`` and keep the raw p-values' order.

    Regression: 0.2.0 (dd74948, #14): `holm_correction` counted a NaN p-value
    (a single-seed parametric test) in the family size, over-correcting the
    valid ones."""
    correct = _CORRECTIONS[correction]
    with_nan = list(pvalues)
    for i in sorted(nan_at):
        with_nan.insert(min(i, len(with_nan)), math.nan)
    out = correct(with_nan)
    assert [math.isnan(c) for c in out] == [math.isnan(p) for p in with_nan]
    valid = [c for c in out if not math.isnan(c)]
    np.testing.assert_allclose(valid, correct(pvalues), rtol=1e-12, atol=0)
    for p, c in zip(pvalues, valid):
        assert p <= c <= 1.0
    for (p, c), (q, e) in itertools.combinations(zip(pvalues, valid), 2):
        if p < q:
            assert c <= e


# --- to_dataset ---------------------------------------------------------------

METRIC_POOL = ("acc", "loss", "f1")


@st.composite
def _results(draw):
    """Per-method lists of per-seed metric dicts, ragged or not: each method
    draws its seed count and each seed its metric keys from small pools, so
    uniform and ragged shapes (an empty method included) both come up."""
    methods = draw(st.lists(NAME, min_size=1, max_size=4, unique=True))
    uniform_n = draw(st.integers(0, 3))
    uniform_keys = draw(st.sets(st.sampled_from(METRIC_POOL), min_size=1))
    ragged = draw(st.booleans())
    results = {}
    for m in methods:
        n = draw(st.integers(0, 3)) if ragged else uniform_n
        rows = []
        for _ in range(n):
            keys = (
                draw(st.sets(st.sampled_from(METRIC_POOL), min_size=1))
                if ragged
                else uniform_keys
            )
            rows.append({k: draw(st.floats(-1e6, 1e6)) for k in sorted(keys)})
        results[m] = rows
    return results


@settings(deadline=None)
@given(results=_results())
@example(results={"a": [], "b": [{"acc": 0.5}]})
@example(results={"a": [{"acc": 0.9}, {"acc": 0.8}], "b": [{"acc": 0.7}]})
@example(results={"a": [{"acc": 0.9}], "b": [{"f1": 0.7}]})
def test_to_dataset_round_trips_a_rectangular_grid_and_refuses_a_ragged_one(results):
    """``to_dataset`` either stacks every (method, seed, metric) value where
    ``.sel`` finds it again, when every method has the same number (at least
    one) of seeds and every seed the same metrics, or refuses with a "ragged"
    ``ValueError``; it never truncates, pads or crashes on another error.

    Regression: 0.2.0 (dd74948, #14): ragged results were stacked unchecked
    (truncated, or an IndexError/KeyError); 0.4.0 (cf10162, #49): a method with
    no seeds raised an IndexError instead of the legible error."""
    counts = {len(rows) for rows in results.values()}
    keys = {frozenset(row) for rows in results.values() for row in rows}
    if 0 in counts or len(counts) > 1 or len(keys) > 1:
        with pytest.raises(ValueError, match="ragged"):
            to_dataset(results)
        return
    ds = to_dataset(results)
    assert [str(m) for m in ds["method"].values] == list(results)
    assert set(ds.data_vars) == set(next(iter(keys)))
    for m, rows in results.items():
        for s, row in enumerate(rows):
            for k, v in row.items():
                assert float(ds[k].sel({"method": m}).isel(seed=s)) == v


# --- The underpowered-test warning --------------------------------------------


@st.composite
def _family_case(draw):
    """A rank test, k methods, a seed count, a correction, per-metric masks, and
    an alpha that is either arbitrary or exactly a multiple of the best-case
    pair p-value (the boundary that significance, ``p < alpha``, excludes)."""
    test = draw(st.sampled_from(RANK_TESTS))
    k = draw(st.integers(2, 5))
    n = draw(st.integers(2, 12))
    correction = draw(st.sampled_from(CORRECTIONS))
    metrics = draw(st.lists(st.sampled_from(METRIC_POOL), min_size=1, unique=True))
    masks = {m: draw(st.sets(st.integers(0, k - 1), max_size=k - 1)) for m in metrics}
    pair = _best_case(2, n)
    p_best = float(
        _quietly(compare_methods, _dataset(pair), test=test)["p_value"].iloc[0]
    )
    pairs = k * (k - 1) // 2
    alpha = draw(
        st.floats(1e-4, 0.5)
        | st.sampled_from([f * p_best for f in range(1, pairs + 1) if f * p_best < 1])
    )
    return test, k, n, correction, alpha, masks


def _family_dataset(k, n, masks) -> xr.Dataset:
    return xr.Dataset(
        {
            m: (("method", "seed"), _best_case(k, n, masked))
            for m, masked in masks.items()
        },
        coords={"method": [f"m{i}" for i in range(k)], "seed": np.arange(n)},
    )


@settings(deadline=None)
@given(case=_family_case())
@example(case=("wilcoxon", 3, 6, "holm", 0.05, {"acc": set()}))
@example(case=("wilcoxon", 4, 7, "bonferroni", 0.05, {"acc": set()}))
@example(case=("wilcoxon", 2, 5, "holm", 0.0625, {"acc": set()}))
@example(case=("wilcoxon", 3, 6, "holm", 0.05, {"acc": {0}, "loss": set()}))
@example(case=("wilcoxon", 4, 5, "holm", 0.05, {"acc": {0, 2}}))
@example(case=("mannwhitney", 2, 2, "holm", 1 / 3, {"acc": {0}}))
@example(case=("mannwhitney", 2, 9, "holm", 3e-4, {"acc": {0}}))
def test_the_underpowered_warning_holds_for_exactly_the_metrics_no_pair_can_win(case):
    """On perfectly separated methods, the "cannot reach alpha" warning covers
    a metric (by name, or every metric when unscoped) exactly when no pair of
    that metric is significant after the correction over that metric's own
    family of pairs (a pair of two constant methods leaves the family).

    Regression: 0.17.0 (5d9ccc4, #269): the warning judged a single pair, so it
    stayed silent at 6 Wilcoxon seeds with 3 methods under Holm, where no pair
    can be significant; and a best case landing exactly on alpha did not warn.
    And once a constant method was tested against a varying one, scipy's
    Mann-Whitney took its normal approximation on the constant group's ties:
    p = 0.22 at 2 seeds, below the floor of 1/3 the warning named, and at 9
    seeds the tie correction went below the approximate floor."""
    test, k, n, correction, alpha, masks = case
    ds = _family_dataset(k, n, masks)
    df, messages = _with_warnings(
        compare_methods, ds, test=test, alpha=alpha, correction=correction
    )
    flagged = _flagged(messages, masks)
    for metric in masks:
        rows = df[df["metric"] == metric]
        if rows["p_value"].isna().all():
            continue  # every pair masked: no family to judge
        assert (metric in flagged) == (not rows["significant"].any()), metric


# --- The incompleteness guard -------------------------------------------------

COMBOS = st.lists(COMBO, max_size=3, unique=True)


def _attr(combos: list[str], form: str):
    """``combos`` as the attr value a writer of that vintage stored."""
    if form == "json":  # current writers
        return json.dumps(combos)
    if form == "list":  # legacy in-memory datasets
        return list(combos)
    if form == "tuple":
        return tuple(combos)
    if form == "ndarray":  # a legacy multi-element list read back by netCDF4
        return np.array(combos)
    raise AssertionError(form)


@settings(deadline=None)
@given(
    failures=COMBOS,
    skipped=COMBOS,
    form=st.sampled_from(["json", "list"]),
    nan=st.lists(st.booleans(), min_size=8, max_size=8),
    allow_incomplete=st.booleans(),
)
@example(
    failures=[],
    skipped=["method_index=1,seed=3"],
    form="json",
    nan=[False] * 7 + [True],
    allow_incomplete=False,
)
def test_compare_methods_refuses_exactly_the_sweeps_that_recorded_missing_cells(
    failures, skipped, form, nan, allow_incomplete
):
    """``compare_methods`` raises ``IncompleteSweepError``, counting each kind,
    exactly when the dataset records failed or skipped cells and
    ``allow_incomplete`` is off; with it on, it warns instead. NaN cells with no
    such record never trigger the guard.

    Regression: 0.10.0 (72752a8, #136): the guard keyed only on
    `mushin_failures`, so a `sample=` or budget-limited sweep (recorded under
    `mushin_skipped`) was compared silently over a partial grid."""
    values = np.arange(8, dtype=float).reshape(2, 4) * [[1], [3]]
    values[np.array(nan).reshape(2, 4)] = np.nan
    attrs = {}
    for key, combos in (("mushin_failures", failures), ("mushin_skipped", skipped)):
        if combos:
            attrs[key] = _attr(combos, form)
    ds = _dataset(values, attrs=attrs)
    missing = bool(failures or skipped)
    if missing and not allow_incomplete:
        with pytest.raises(IncompleteSweepError) as err:
            _quietly(compare_methods, ds)
        msg = str(err.value)
        failed = re.search(r"(\d+) run\(s\) failed", msg)
        not_run = re.search(r"(\d+) cell\(s\) not run", msg)
        assert (int(failed.group(1)) if failed else 0) == len(failures)
        assert (int(not_run.group(1)) if not_run else 0) == len(skipped)
        assert all(c in msg for c in failures + skipped)
        return
    _, messages = _with_warnings(compare_methods, ds, allow_incomplete=allow_incomplete)
    assert any("incomplete sweep" in m for m in messages) == missing


@settings(deadline=None)
@given(
    key=st.sampled_from(["mushin_failures", "mushin_skipped"]),
    combos=st.lists(COMBO, min_size=1, max_size=4, unique=True),
    form=st.sampled_from(["json", "list", "tuple", "ndarray", "netcdf", "bare"]),
)
@example(key="mushin_failures", combos=["method_index=0,seed=1"], form="json")
@example(key="mushin_failures", combos=["method_index=0,seed=1"], form="bare")
def test_the_recorded_missing_cells_are_counted_as_cells_in_any_vintage(
    key, combos, form
):
    """However a sweep's failed or skipped cells were stored (a JSON string, a
    raw list or tuple, the ndarray or bare string netCDF4 reads a legacy list
    back as) and also after a real netCDF round trip, ``compare_methods``
    refuses the dataset naming each cell, and counts cells, not characters.

    Regression: 0.9.0 (78e8386, #109): `mushin_failures` became a JSON string so
    it survives netCDF, and a string attr made `compare_methods` count its
    characters as failed runs."""
    ds = _dataset(_best_case(2, 3))
    if form == "netcdf":
        ds.attrs[key] = json.dumps(combos)
        ds = xr.open_dataset(
            io.BytesIO(bytes(ds.to_netcdf(engine="scipy"))), engine="scipy"
        )
    elif form == "bare":
        # netCDF4 collapses a legacy one-element list to its only string.
        assume(len(combos) == 1)
        ds.attrs[key] = combos[0]
    else:
        ds.attrs[key] = _attr(combos, form)
    with pytest.raises(IncompleteSweepError) as err:
        _quietly(compare_methods, ds)
    msg = str(err.value)
    counted = re.search(r"(\d+) (?:run|cell)\(s\)", msg)
    assert int(counted.group(1)) == len(combos), msg
    assert all(c in msg for c in combos)


# --- Constant (zero-variance) methods -----------------------------------------


def _assert_only_constant_pairs_masked(
    ds: xr.Dataset, constant: set[str], **kwargs
) -> None:
    """Every pair of two ``constant`` methods is NaN and not significant; every
    other pair is tested as it would be alone, and corrected over the pairs
    tested (a NaN pair leaves the family)."""
    full = _quietly(compare_methods, ds, **kwargs)
    correct = _CORRECTIONS[kwargs.get("correction", "holm")]
    tested = []
    for row in full.itertuples(index=False):
        if row.method_a in constant and row.method_b in constant:
            assert math.isnan(row.p_value), row
            assert math.isnan(row.p_corrected), row
            assert math.isnan(row.effect_size), row
            assert not row.significant, row
            continue
        pair = ds.sel({"method": [row.method_a, row.method_b]})
        ref = _row(
            _quietly(compare_methods, pair, **kwargs), row.method_a, row.method_b
        )
        for col in ("mean_diff", "effect_size", "p_value"):
            assert _same(getattr(row, col), float(ref[col])), (col, row, ref)
        tested.append(row)
    pvalues = [row.p_value for row in tested]
    expected = correct(pvalues) if len(pvalues) > 1 else pvalues
    for row, pc in zip(tested, expected, strict=True):
        assert _same(row.p_corrected, float(pc)), (row, pc)
        assert row.significant == (pc < kwargs.get("alpha", 0.05)), row


@st.composite
def _with_constant_methods(draw):
    """``(values, constant)``: k methods over n seeds of small integer scores,
    the ``constant`` ones constant across seeds and every other one varying."""
    k = draw(st.integers(2, 5))
    n = draw(st.integers(3, 8))
    constant = draw(st.sets(st.integers(0, k - 1), min_size=1))
    rows = []
    for i in range(k):
        if i in constant:
            rows.append([draw(st.integers(0, 20))] * n)
        else:
            row = draw(st.lists(st.integers(0, 20), min_size=n, max_size=n))
            assume(len(set(row)) > 1)
            rows.append(row)
    return np.array(rows, dtype=float), {f"m{i}" for i in constant}


@settings(deadline=None)
@given(
    case=_with_constant_methods(),
    test=st.sampled_from(TESTS),
    correction=st.sampled_from(CORRECTIONS),
)
@example(
    case=(np.array([[5, 5, 5], [1, 2, 3], [2, 4, 9]], dtype=float), {"m0"}),
    test="welch",
    correction="holm",
)
@example(
    case=(np.array([[5, 5, 5], [7, 7, 7], [2, 4, 9]], dtype=float), {"m0", "m1"}),
    test="mannwhitney",
    correction="holm",
)
def test_only_a_pair_of_constant_methods_is_masked(case, test, correction):
    """A method with the same score at every seed has no sampling distribution,
    but its pair with a varying method has one (the paired differences, or the
    other group, vary). So only a pair of two constant methods is NaN and never
    significant; every other pair gets the p-value it gets alone, and the
    correction runs over those pairs only.

    Regression: 0.4.0 (cf10162, #49): `compare` ran the test on constant methods,
    reporting catastrophic-cancellation significance (p~1e-32) and counting
    those pairs in the Holm family. Then every pair with a constant method was
    masked, so a method scoring AUROC 1.0 on every seed could never be found
    better than one that varies."""
    values, constant = case
    ds = _dataset(values)
    _assert_only_constant_pairs_masked(ds, constant, test=test, correction=correction)
    full = _quietly(compare_methods, ds, test=test, correction=correction)
    one_constant = full[
        full["method_a"].isin(constant) != full["method_b"].isin(constant)
    ]
    assert not one_constant["p_value"].isna().any(), one_constant


@st.composite
def _incomplete_with_constant_methods(draw):
    """A grid with NaN (missing) cells where ``m0`` and ``m1`` are each
    constant over the seeds they completed (at least two, with at least one
    missing). The other methods' scores are distinct across seeds, so none is
    constant on any two of them."""
    k = draw(st.integers(2, 4))
    n = draw(st.integers(3, 8))
    rows = []
    for _ in range(2):
        const = np.full(n, float(draw(st.integers(-20, 20))))
        holes = draw(st.sets(st.integers(0, n - 1), min_size=1, max_size=n - 2))
        const[list(holes)] = np.nan
        rows.append(const)
    for _ in range(k - 2):
        row = np.array(
            draw(st.lists(st.integers(-50, 50), min_size=n, max_size=n, unique=True)),
            dtype=float,
        )
        mask = draw(st.lists(st.booleans(), min_size=n, max_size=n))
        row[np.array(mask)] = np.nan
        rows.append(row)
    return np.array(rows)


@settings(deadline=None)
@given(
    values=_incomplete_with_constant_methods(),
    test=st.sampled_from(TESTS),
    correction=st.sampled_from(CORRECTIONS),
)
@example(
    values=np.array(
        [[7, 7, np.nan, 7, 7], [2, np.nan, 2, 2, 2], [1, 9, 4, 2, 8], [3, 5, 6, 0, 11]]
    ),
    test="welch",
    correction="holm",
)
def test_constant_methods_are_judged_on_their_completed_seeds(values, test, correction):
    """On a partial grid compared with ``allow_incomplete=True``, a method
    constant over the seeds it completed counts as constant: its pair with
    another such method is NaN and out of the family, as on a complete grid,
    and its pairs with the varying methods are tested over the seeds both
    completed.

    Regression: 0.10.1 (2aa2ff1, #147): constancy was judged with the NaN cells
    in, which defeat `allclose`, so a deterministic method leaked into a
    reported significance on the `allow_incomplete` path."""
    ds = _dataset(values, attrs={"mushin_skipped": json.dumps(["seed=2"])})
    _assert_only_constant_pairs_masked(
        ds, {"m0", "m1"}, test=test, correction=correction, allow_incomplete=True
    )


# --- The rank tests' ties --------------------------------------------------------

#: scipy's permutation test over every split (or sign pattern) of the seeds:
#: the exact p-value, on every supported scipy version.
EVERY_ARRANGEMENT = stats.PermutationMethod(n_resamples=np.inf)
#: Small integer scores, so ties are common.
TIED = st.lists(st.integers(0, 4), min_size=2, max_size=6)


@settings(deadline=None)
@given(a=TIED, b=TIED)
@example(a=[0, 0], b=[1, 2])
@example(a=[0, 1, 1], b=[2, 3, 3])
@example(a=[5] * 6, b=[1, 2, 3, 4, 5, 6])
def test_mannwhitney_gives_the_exact_p_value_with_ties(a, b):
    """``mannwhitney``'s p-value is the permutation test's over every split of
    the pooled seeds, a tie scored at its mid-rank, however the scores tie.

    Regression: scipy's ``mannwhitneyu`` takes its normal approximation on any
    tie, which at a few seeds is far below the exact value: 0.22 for [0, 0]
    against [1, 2], where p is 1/3. Once a constant method (tied with itself on
    every seed) was tested against a varying one, that made a pair significant
    below the floor the underpowered warning named."""
    expected = stats.mannwhitneyu(a, b, method=EVERY_ARRANGEMENT).pvalue
    assert math.isclose(_mannwhitney_p(a, b), expected, rel_tol=1e-12)


@settings(deadline=None)
@given(d=st.lists(st.integers(-3, 3), min_size=2, max_size=7).filter(any))
@example(d=[4, 3, 2, 1, -1, -2])
@example(d=[1, -1, 2, -2, 3, 0])
def test_wilcoxon_gives_the_exact_p_value_with_ties_and_zeros(d):
    """``wilcoxon``'s p-value is the permutation test's over every sign pattern
    of the nonzero differences (a zero dropped, scipy's default), a tie scored
    at its mid-rank, on any scipy version.

    Regression: scipy 1.13, the floor, compared tied ranks with the untied
    distribution (0.3125 for 4, 3, 2, 1, -1, -2, exactly 0.34375) and took the
    normal approximation on any zero (0.50 for 1, -1, 2, -2, 3, 0, exactly
    0.6875); later releases count the sign patterns, so the same scores got
    another p-value on another scipy."""
    a = np.asarray(d, dtype=float)
    b = np.zeros(len(d))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scipy's notes on zeros and sample size
        expected = stats.wilcoxon(a, b, method=EVERY_ARRANGEMENT).pvalue
    assert math.isclose(_wilcoxon_p(a, b), expected, rel_tol=1e-12)


@settings(deadline=None)
@given(
    test=st.sampled_from(RANK_TESTS),
    n=st.integers(2, 12),
    data=st.data(),
)
@example(test="mannwhitney", n=2, data=None)
@example(test="mannwhitney", n=9, data=None)
def test_no_tie_takes_a_rank_test_below_its_floor(test, n, data):
    """No scores at ``n`` seeds a method, tied or not, give a rank test a
    p-value below the floor ``_best_case_p`` reports, which the underpowered
    warning promises no pair can beat. A method constant across seeds and
    entirely below the other is the tied case closest to it.

    Regression: on a constant method's ties, scipy's Mann-Whitney gave 0.22 at
    2 seeds (floor 1/3) and, through its tie correction, 1.6e-4 at 9 (its
    approximate floor 4.1e-4)."""
    if data is None:  # the reported case: a constant method below the other
        a, b = [0.0] * n, [float(i) for i in range(1, n + 1)]
    else:
        a = data.draw(st.lists(st.integers(0, 4), min_size=n, max_size=n))
        b = data.draw(st.lists(st.integers(0, 4), min_size=n, max_size=n))
        assume(any(x != y for x, y in zip(a, b, strict=True)))
    p = (_wilcoxon_p if test == "wilcoxon" else _mannwhitney_p)(a, b)
    assert p >= _best_case_p(test, n)


# --- allow_incomplete ---------------------------------------------------------


@st.composite
def _partial_grid(draw):
    """k methods' scores, distinct across seeds within each method (so no
    method is constant on any two seeds), with NaN (missing) cells anywhere."""
    k = draw(st.integers(2, 4))
    n = draw(st.integers(3, 8))
    rows = []
    for _ in range(k):
        row = np.array(
            draw(st.lists(st.integers(-50, 50), min_size=n, max_size=n, unique=True)),
            dtype=float,
        )
        row[np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)))] = np.nan
        rows.append(row)
    return np.array(rows)


@settings(deadline=None)
@given(
    values=_partial_grid(),
    test=st.sampled_from(TESTS),
    correction=st.sampled_from(CORRECTIONS),
)
@example(
    values=np.array([[1, 5, np.nan, 2, 9], [3, 4, 8, np.nan, 0]]),
    test="wilcoxon",
    correction="holm",
)
def test_allow_incomplete_compares_each_pair_over_the_seeds_both_completed(
    values, test, correction
):
    """With ``allow_incomplete=True`` each pair's p-value, effect size and mean
    difference are those of comparing the two methods over only the seeds
    both completed; a pair with fewer than two such seeds is NaN and not
    significant.

    Regression: 0.10.0 (39bfef2, #140): the NaN cells were fed to the tests, so
    every statistic of a partial grid came out NaN."""
    ds = _dataset(values, attrs={"mushin_failures": json.dumps(["seed=0"])})
    full = _quietly(
        compare_methods, ds, test=test, correction=correction, allow_incomplete=True
    )
    for row in full.itertuples(index=False):
        a = ds["score"].sel({"method": row.method_a}).values
        b = ds["score"].sel({"method": row.method_b}).values
        both = ~np.isnan(a) & ~np.isnan(b)
        if both.sum() < 2:
            assert math.isnan(row.p_value) and math.isnan(row.effect_size), row
            assert not row.significant
            continue
        pair = _dataset([a[both], b[both]], methods=[row.method_a, row.method_b])
        ref = _row(
            _quietly(compare_methods, pair, test=test), row.method_a, row.method_b
        )
        for col in ("mean_diff", "effect_size", "p_value"):
            assert _same(getattr(row, col), float(ref[col])), (col, row, ref)


_CELL = st.integers(-20, 20).map(float) | st.sampled_from([math.inf, -math.inf])
_COMPLETE_GRID = st.tuples(st.integers(2, 3), st.integers(2, 6)).flatmap(
    lambda kn: st.lists(
        st.lists(_CELL, min_size=kn[1], max_size=kn[1]), min_size=kn[0], max_size=kn[0]
    )
)


@settings(deadline=None)
@given(
    values=_COMPLETE_GRID,
    test=st.sampled_from(TESTS),
    correction=st.sampled_from(CORRECTIONS),
)
@example(
    values=[[math.inf, 1.0, 2.0, 3.0], [0.0, 5.0, 1.0, 2.0]],
    test="wilcoxon",
    correction="holm",
)
def test_allow_incomplete_changes_nothing_on_a_grid_with_no_missing_cell(
    values, test, correction
):
    """``allow_incomplete`` drops only missing (NaN) cells, so on a grid with
    none it gives exactly the default comparison, also when cells hold ±Inf (a
    diverged loss is a completed value).

    Regression: 0.10.1 (2aa2ff1, #147): `allow_incomplete=True` dropped ±Inf
    cells as if they were missing."""
    assume(np.isinf(values).any())
    ds = _dataset(values)
    plain = _quietly(compare_methods, ds, test=test, correction=correction)
    lenient = _quietly(
        compare_methods, ds, test=test, correction=correction, allow_incomplete=True
    )
    pd.testing.assert_frame_equal(plain, lenient)


# --- BenchmarkResult.summary --------------------------------------------------


_METHODS_AND_REFERENCE = st.lists(NAME, min_size=2, max_size=4, unique=True).flatmap(
    lambda methods: st.tuples(st.just(methods), st.sampled_from(methods) | NAME)
)


@settings(deadline=None)
@given(case=_METHODS_AND_REFERENCE)
@example(case=(["ours", "base"], "Ours"))
def test_summary_marks_against_a_compared_method_or_refuses(case):
    """``summary(reference=...)`` with one of the compared methods marks the
    others against it (never the reference itself); with any other name it
    raises instead of returning a table with every marker blank.

    Regression: 0.10.1 (2aa2ff1, #147): an unknown reference silently blanked
    every significance marker."""
    methods, reference = case
    ds = _dataset(_best_case(len(methods), 6), methods=methods)
    result = BenchmarkResult(ds, _quietly(compare_methods, ds, test="welch"))
    if reference not in methods:
        with pytest.raises(ValueError, match="not one of the compared methods"):
            result.summary(reference=reference)
        return
    table = result.summary(reference=reference)
    assert set(table["method"]) == set(methods)
    assert (table.loc[table["method"] == reference, "significant_vs_ref"] == "").all()
