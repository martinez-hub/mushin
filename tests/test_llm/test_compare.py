import warnings

import numpy as np
import pandas as pd
import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st

from mushin.benchmark import BenchmarkResult
from mushin.benchmark._stats import holm_correction
from mushin.llm import compare_scores


def _runs(means, n_items=4):
    """The (run, item) scores of a system whose run ``k`` scores ``means[k]``
    on every item."""
    return np.repeat(np.asarray(means, dtype=float)[:, None], n_items, axis=1)


def _quietly(scores, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compare_scores(scores, **kwargs)


def test_clear_winner_flagged_significant():
    """Both systems vary from run to run, so their pair is tested, and a gap
    of about 0.35 over 5 runs is significant under Welch."""

    def graded(p, k):
        return (np.random.default_rng(k).random((5, 200)) < p).astype(float)

    result = compare_scores({"good": graded(0.85, 0), "bad": graded(0.5, 1)})
    assert isinstance(result, BenchmarkResult)
    (row,) = result.comparisons.itertuples()
    assert row.metric == "score"
    assert row.significant
    assert abs(row.mean_diff) > 0.15


def test_warns_on_systems_that_score_the_same_on_every_run():
    """A system that ignores the seed repeats its scores: duplicated points,
    not a sample. mushin says so, and the pair of two such systems is masked
    rather than reported significant (or with an effect size of inf)."""
    with pytest.warns(UserWarning, match="scored the same on all"):
        result = compare_scores({"a": _runs([1.0] * 4), "b": _runs([0.5] * 4)})
    assert not result.comparisons["significant"].any()
    assert result.comparisons[["p_value", "effect_size"]].isna().all().all()


def test_sub_epsilon_within_group_variance_is_masked():
    """Runs that differ only by about 1e-9 have no real sampling distribution:
    masked, not significant through catastrophic cancellation."""
    jitter = 1e-9 * np.arange(4)
    result = _quietly({"A": _runs(0.5 + jitter), "B": _runs(0.9 + jitter)})
    assert result.comparisons["p_value"].isna().all()
    assert not result.comparisons["significant"].any()


def test_surviving_pairs_recorrected_over_reduced_family():
    """With the pair of two zero-variance systems masked, the other pairs are
    Holm-corrected over the reduced family (not the full one), and
    `significant` is derived from those corrected p-values."""
    # Three varying systems (A, B, D) and two constant ones (C, E), whose pair
    # alone is masked.
    means = {
        "A": [0.84, 0.87, 0.90, 0.93, 0.96],
        "B": [0.575, 0.6075, 0.64, 0.6725, 0.705],
        "D": [0.495, 0.5275, 0.56, 0.5925, 0.625],
        "C": [0.68, 0.68, 0.68, 0.68, 0.68],
        "E": [0.3, 0.3, 0.3, 0.3, 0.3],
    }
    r = _quietly({name: _runs(m) for name, m in means.items()})

    comps = r.comparisons
    pair = comps.method_a.isin(["C", "E"]) & comps.method_b.isin(["C", "E"])
    survivors, masked = comps[~pair], comps[pair]
    assert masked["p_value"].isna().all() and len(masked) == 1
    assert len(survivors) == 9 and survivors["p_value"].notna().all()

    # p_corrected is Holm over ONLY the survivors' raw p-values (a family of 9),
    # not the 10 pairs: the smallest p-values are far from 1, so a family that
    # counted the masked pair would correct them by another factor.
    expected = holm_correction(survivors["p_value"].tolist())
    assert np.allclose(survivors["p_corrected"].tolist(), expected)
    assert min(expected) * 10 / 9 < 1
    for _, row in survivors.iterrows():
        assert row["significant"] == bool(row["p_corrected"] < r.alpha)


def test_item_bootstrap_contradicts_seed_significance():
    """The point of the item bootstrap: seed-significant != robust to the eval set.

    Two systems whose per-item advantage is inconsistent (A wins 55% of items,
    loses 45%) but whose per-seed means barely move. The seed test sees a huge
    effect; the item bootstrap shows the difference would not survive a different
    sample of items.
    """
    rng = np.random.default_rng(7)
    n = 200
    adv = rng.choice([1.0, -1.0], size=n, p=[0.55, 0.45])
    base = rng.random(n)

    def scores(sign):
        noise = [np.random.default_rng(1000 + s).standard_normal(n) for s in range(5)]
        return base + 0.5 * sign * adv + 0.01 * np.array(noise)

    row = _quietly({"A": scores(+1), "B": scores(-1)}).comparisons.iloc[0]
    assert row["significant"]  # seed-based test is confident...
    assert row["item_ci_low"] < 0 < row["item_ci_high"]  # ...items are not
    assert row["item_p"] > 0.05


def test_item_bootstrap_can_be_disabled():
    rng = np.random.default_rng(0)
    scores = {"a": rng.random((3, 10)), "b": rng.random((3, 10))}
    assert "item_diff" in compare_scores(scores).comparisons.columns
    off = compare_scores(scores, item_bootstrap=0).comparisons
    assert not [c for c in off.columns if c.startswith("item_")]


def test_item_p_is_corrected_over_the_systems_pairs():
    """Three systems make three pairs: `item_p_corrected` is `item_p` under
    the correction asked for, over those three, as `p_corrected` is on the
    seed axis. One pair has nothing to correct for."""
    rng = np.random.default_rng(0)
    scores = {
        f"s{k}": (rng.random((2, 300)) < 0.5 + 0.05 * k).astype(float) for k in range(3)
    }
    comps = _quietly(scores, item_bootstrap=200).comparisons
    assert len(comps) == 3
    item_p = comps["item_p"].to_numpy()
    corrected = comps["item_p_corrected"].to_numpy()
    np.testing.assert_allclose(corrected, holm_correction(item_p))
    assert not np.allclose(corrected, item_p)  # so the check discriminates
    raw = _quietly(scores, item_bootstrap=200, correction="none").comparisons
    assert raw["item_p_corrected"].tolist() == raw["item_p"].tolist()
    two = {k: scores[k] for k in ("s0", "s1")}
    (row,) = _quietly(two, item_bootstrap=200).comparisons.itertuples()
    assert row.item_p_corrected == row.item_p


def test_one_system_makes_an_empty_table_with_every_column():
    """A single system has no pair to compare: no rows, and the columns two
    systems' table has, so code that reads them does not fail."""
    rng = np.random.default_rng(0)
    scores = {"a": rng.random((3, 10)), "b": rng.random((3, 10))}
    one = compare_scores({"a": scores["a"]})
    assert len(one.comparisons) == 0
    assert list(one.comparisons.columns) == list(
        compare_scores(scores).comparisons.columns
    )
    np.testing.assert_allclose(one.data["score"].values[0], scores["a"].mean(axis=1))


@pytest.mark.parametrize("name", ["accuracy", 1])
def test_metric_name_names_the_variable_and_the_rows(name):
    """By ``str()``, as the comparison table names metrics."""
    rng = np.random.default_rng(0)
    scores = {"a": rng.random((3, 10)), "b": rng.random((3, 10))}
    result = compare_scores(scores, metric_name=name)
    assert list(result.data.data_vars) == [str(name)]
    assert result.comparisons["metric"].tolist() == [str(name)]
    assert result.comparisons["item_diff"].notna().all()


@pytest.mark.parametrize(
    "kw",
    [
        {"test": "bogus"},
        {"test": np.array("welch")},  # equal to a name, yet not one
        {"correction": "bogus"},
        {"correction": ["holm"]},
    ],
)
def test_an_unknown_test_or_correction_is_refused(kw):
    with pytest.raises(ValueError, match=f"unknown {next(iter(kw))} "):
        compare_scores({"a": [1.0, 0.0] * 10, "b": [0.0, 1.0] * 10}, **kw)


def test_no_systems_are_refused():
    with pytest.raises(ValueError, match="`scores` is empty"):
        compare_scores({})


def test_compare_scores_from_precomputed_per_item_scores():
    """Bring-your-own scores: a single run gives item stats, no seed inference."""
    r = np.random.default_rng(0)
    a = (r.random(200) < 0.75).astype(float)
    b = (r.random(200) < 0.60).astype(float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_scores({"gpt": a, "claude": b})
    row = res.comparisons.iloc[0]
    assert np.isnan(row["p_value"])  # one run -> no decoding-noise inference
    assert row["item_ci_low"] < row["item_diff"] < row["item_ci_high"]
    assert row["item_diff"] > 0


def test_compare_scores_two_dimensional_gives_both_dimensions():
    r = np.random.default_rng(1)
    a = np.stack([(r.random(150) < 0.8).astype(float) for _ in range(5)])
    b = np.stack([(r.random(150) < 0.5).astype(float) for _ in range(5)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_scores({"a": a, "b": b})
    row = res.comparisons.iloc[0]
    assert not np.isnan(row["p_value"])  # seeds present
    assert not np.isnan(row["item_ci_low"])  # items too
    assert res.data.sizes["seed"] == 5


def test_compare_scores_clusters_widen_the_interval():
    """Ignoring grouped items is overconfident; `clusters=` corrects it."""
    r = np.random.default_rng(3)
    labels = np.repeat(np.arange(20), 10)
    d = r.normal(scale=0.8, size=20)[labels] + r.normal(scale=0.3, size=200)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        flat = compare_scores({"x": d, "y": np.zeros(200)}).comparisons.iloc[0]
        clus = compare_scores(
            {"x": d, "y": np.zeros(200)}, clusters=labels
        ).comparisons.iloc[0]
    width = lambda row: row["item_ci_high"] - row["item_ci_low"]  # noqa: E731
    assert width(clus) > 2 * width(flat)


def test_compare_scores_rejects_mismatched_item_counts():
    with pytest.raises(ValueError, match="SAME items"):
        compare_scores({"a": [1.0, 0.0, 1.0], "b": [1.0, 0.0]})


@pytest.mark.parametrize(
    "scores,kwargs,match",
    [
        ({"a": [1.0, np.nan, 0.0] * 7, "b": [0.0] * 21}, {}, "NaN or infinite"),
        ({"a": [1.0, np.inf, 0.0] * 7, "b": [0.0] * 21}, {}, "NaN or infinite"),
        ({"a": [], "b": []}, {}, "is empty"),
        ({"a": 5.0, "b": 5.0}, {}, "is a scalar"),
        ({"a": np.zeros((2, 2, 2)), "b": np.zeros((2, 2, 2))}, {}, "1-D .*or 2-D"),
        (
            {"a": [1.0, 0.0] * 10, "b": [0.0, 1.0] * 10},
            {"clusters": [1, 2, 3]},
            "one label per item",
        ),
    ],
)
def test_compare_scores_rejects_malformed_input(scores, kwargs, match):
    with pytest.raises((ValueError, TypeError), match=match):
        compare_scores(scores, **kwargs)


def _as_text(f, kind):
    """``f`` written as a CSV holds it, as text of ``kind``."""
    text = repr(f)
    return {"str": text, "np_str": np.str_(text), "bytes": text.encode()}[kind]


# A score compare_scores is given: (the float it is read as, or the error it
# raises; the score).
_SCORE = st.one_of(
    st.booleans().map(lambda b: (float(b), b)),
    st.integers(-1000, 1000).map(lambda i: (float(i), i)),
    st.floats(-1e6, 1e6).map(lambda f: (f, f)),
    st.fractions(-1000, 1000, max_denominator=1000).map(lambda q: (float(q), q)),
    st.floats(-1e3, 1e3, width=32).map(lambda f: (f, np.float32(f))),
    st.floats(-1e3, 1e3, width=32).flatmap(
        lambda f: st.sampled_from(
            [torch.tensor(f), torch.tensor(f, dtype=torch.bfloat16), np.array(f)]
        ).map(lambda x: (float(x), x))
    ),
    # Numeric text, as a CSV's columns hold it, is read with float().
    st.tuples(st.floats(-1e6, 1e6), st.sampled_from(["str", "np_str", "bytes"])).map(
        lambda fk: (fk[0], _as_text(*fk))
    ),
    st.sampled_from(["x", "", "0,5"]).map(lambda t: (ValueError, t)),
    # Not numbers: read by np.asarray(raw, dtype=float) as byte codes, NaN, a
    # real part, a count of units.
    st.sampled_from([b"0.5", b"12"]).flatmap(
        lambda b: st.sampled_from([bytearray, memoryview]).map(
            lambda kind: (TypeError, kind(b))
        )
    ),
    st.just((TypeError, None)),
    st.complex_numbers(max_magnitude=1e3).map(lambda c: (TypeError, c)),
    st.tuples(
        st.integers(0, 10**5),
        st.sampled_from(["D", "s", "ns"]),
        st.sampled_from([np.datetime64, np.timedelta64]),
    ).map(lambda nuk: (TypeError, nuk[2](nuk[0], nuk[1]))),
    st.just((TypeError, {"score": 0.5})),
)


@pytest.mark.filterwarnings("error")
@given(
    scores=st.lists(_SCORE, min_size=1, max_size=4),
    form=st.sampled_from([list, tuple, "object_array", "two_runs"]),
)
# The reported inputs: a bytearray, a complex number, a timedelta in
# nanoseconds and None, each read as a number.
@example(scores=[(TypeError, bytearray(b"12")), (1.0, 1.0)], form=list)
@example(scores=[(TypeError, 1 + 0j), (1.0, 1.0)], form=list)
@example(scores=[(1.0, 1.0), (TypeError, np.timedelta64(5, "ns"))], form="two_runs")
@example(scores=[(TypeError, None), (1.0, 1.0)], form=list)
# Numeric text, as a CSV holds it, is still read.
@example(scores=[(0.8, "0.8"), (0.25, b"0.25")], form=list)
# A 0-d tensor or array, which an object array holds as one object.
@example(
    scores=[(0.5, torch.tensor(0.5, dtype=torch.float64)), (0.25, np.array(0.25))],
    form=list,
)
def test_compare_scores_reads_numbers_and_numeric_text_and_refuses_anything_else(
    scores, form
):
    """`compare_scores` reads each score that is a number, by the rule a
    metric value follows, or numeric text, as a CSV holds it, with float();
    anything else raises TypeError naming the system and the item, and text
    float() cannot read raises ValueError.

    Regression: round 2 (C3). `np.asarray(raw, dtype=float)` read a
    bytearray as its byte codes, a complex number as its real part, a
    timedelta64 as its count of units and None as NaN."""
    from mushin.llm._compare import _score_array

    expected = [e for e, _ in scores]
    values = [x for _, x in scores]
    if form == "object_array":
        raw = np.empty(len(values), dtype=object)
        for i, x in enumerate(values):
            raw[i] = x
    elif form == "two_runs":
        raw = [values, list(values)]
    else:
        raw = form(values)
    bad = [i for i, e in enumerate(expected) if isinstance(e, type)]
    if bad:
        with pytest.raises(expected[bad[0]]) as e:
            _score_array("sysA", raw)
        where = f"item {bad[0]}" if form != "two_runs" else f"run 0, item {bad[0]}"
        assert f"scores for 'sysA' hold {values[bad[0]]!r} at {where}" in str(e.value)
    else:
        got = _score_array("sysA", raw)
        assert got.tolist() == (expected if form != "two_runs" else [expected] * 2)


@pytest.mark.parametrize(
    "raw, where",
    [
        ([1.0, bytearray(b"12"), 0.0], "item 1"),
        ([[1.0, 0.0], [None, 1.0]], "run 1, item 0"),
        (np.array([1, 2], dtype="m8[ns]"), "item 0"),
    ],
)
def test_compare_scores_names_the_system_and_item_that_is_not_a_number(raw, where):
    """End to end, the TypeError names the system and the item."""
    other = np.zeros(np.shape(np.asarray(raw, dtype=object)))
    with pytest.raises(TypeError, match=rf"scores for 'gpt' hold .* at {where},"):
        compare_scores({"base": other, "gpt": raw}, item_bootstrap=0)


@pytest.mark.parametrize(
    "bad, error, match",
    [
        ("x", TypeError, "must be an int"),
        (3.5, TypeError, "must be an int"),
        (True, TypeError, "must be an int"),
        (-1, ValueError, "must be >= 0"),
        # 30 resamples can never give item_p below 0.05 (its floor is 2/31).
        (30, ValueError, r"item_bootstrap=30 .*at least 40"),
    ],
)
def test_compare_scores_rejects_bad_item_bootstrap(bad, error, match):
    with pytest.raises(error, match=match):
        compare_scores({"a": [1.0, 0.0] * 10, "b": [0.0, 1.0] * 10}, item_bootstrap=bad)


@pytest.mark.parametrize(
    "test", ["wilcoxon", "ttest_rel", "welch", "ttest_ind", "mannwhitney"]
)
def test_compare_scores_single_run_is_clean_under_error_warnings(test):
    """The documented 1-D path must not emit numpy RuntimeWarnings.

    Parametrized over every test: ttest_rel/ttest_ind divide by zero on a
    single run, and whether that surfaces as a RuntimeWarning is scipy-version
    dependent — it reached CI only via the min-versions job.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        warnings.simplefilter("ignore", UserWarning)
        res = compare_scores(
            {"a": np.array([1.0, 0.0, 1.0] * 10), "b": np.array([0.0, 1.0, 0.0] * 10)},
            test=test,
        )
    row = res.comparisons.iloc[0]
    # a single run cannot support seed-based inference, but items still can
    assert np.isnan(row["p_value"])
    assert not np.isnan(row["item_p"])


def test_compare_scores_single_run_has_no_seed_floor_to_warn_about():
    """The default welch test at one run has a NaN best-case p-value: no
    sampling distribution, reported as not significant above. That is nothing
    to warn about; a "cannot reach alpha (best-case p=nan)" warning recommending
    the test in use crept in once with the family-aware seed floor."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        compare_scores(
            {"a": np.array([1.0, 0.0, 1.0] * 10), "b": np.array([0.0, 1.0, 0.0] * 10)}
        )
    assert not [c for c in caught if "cannot reach" in str(c.message)]


def test_compare_scores_single_run_warns_of_no_seed():
    """A single run's seed columns are masked as documented; its item-level
    columns are the comparison. No warning comes about its one seed.

    Regression: each system was warned of as one that "produced identical
    scores across all 1 seeds: it is deterministic or ignores the seed"."""
    one = {"a": np.array([1.0, 0.0, 1.0] * 10), "b": np.array([0.0, 1.0, 0.0] * 10)}
    for scores in (one, {k: v[None, :] for k, v in one.items()}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = compare_scores(scores)
        assert [str(c.message) for c in caught] == []
        assert np.isnan(res.comparisons.iloc[0]["p_value"])


def test_compare_scores_column_vector_warns_but_runs():
    """(n, 1) is legal (n runs of 1 item) but is usually a transposed column."""
    with pytest.warns(UserWarning, match="runs of 1 item"):
        res = compare_scores(
            {
                "a": np.array([[1.0], [0.0], [1.0], [0.0]]),
                "b": np.array([[0.0], [1.0], [0.0], [1.0]]),
            }
        )
    assert res is not None


def test_item_bootstrap_rows_map_to_their_own_pair_and_metric():
    """Three systems and two per-item metrics: every row's item_diff is the
    mean per-item difference of that row's pair on that row's metric, so a
    batch result cannot land on another pair's or another metric's row."""
    rng = np.random.default_rng(0)
    arrays = {
        name: rng.random((3, 200)) + shift
        for name, shift in [("a", 0), ("b", 0.1), ("c", 0.3)]
    }
    result = compare_scores(arrays, metric_name="acc", item_bootstrap=200)
    comps = result.comparisons
    assert len(comps) == 3
    for row in comps.itertuples():
        expected = (
            arrays[row.method_a].mean(axis=0).mean()
            - arrays[row.method_b].mean(axis=0).mean()
        )
        assert row.item_diff == pytest.approx(expected)
        assert row.mean_diff == pytest.approx(expected)


def test_compare_scores_refuses_pandas_scores_whose_items_do_not_line_up():
    """compare_scores pairs item i with item i, and dropped a pandas index:
    per-item scores keyed by item id, in another order for one system, were
    paired with the wrong items, so a real difference read as item_p 0.54
    where the aligned items give 0.0002. Refused, saying how to align them."""
    rng = np.random.default_rng(0)
    items = [f"q{i}" for i in range(200)]
    difficulty = rng.uniform(0, 1, 200)
    a = pd.Series(difficulty + 0.02 + rng.normal(0, 0.01, 200), index=items)
    b = pd.Series(difficulty + rng.normal(0, 0.01, 200), index=items)
    shuffled = b.sample(frac=1, random_state=1)
    with pytest.raises(ValueError, match=r"in another order.*reindex"):
        compare_scores({"A": a, "B": shuffled})
    with pytest.raises(ValueError, match="label other items"):
        compare_scores({"A": a, "B": b.rename(lambda i: i + "x")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        aligned = compare_scores({"A": a, "B": shuffled.reindex(a.index)})
        plain = compare_scores({"A": a.to_numpy(), "B": b.to_numpy()})
    row = aligned.comparisons.iloc[0]
    assert row["item_p"] < 0.001
    assert row["item_p"] == plain.comparisons.iloc[0]["item_p"]
    # DataFrames (seeds by items) label their items by their columns.
    frame = pd.DataFrame([a, a + 0.01])
    with pytest.raises(ValueError, match="in another order"):
        compare_scores({"A": frame, "B": frame[list(reversed(items))]})


@pytest.mark.parametrize("item_bootstrap", [10_000, 0])
@pytest.mark.parametrize("missing", ["nan among strings", "None", "float nan"])
def test_missing_cluster_labels_are_refused(missing, item_bootstrap):
    """A missing label was found only by the item bootstrap, so never with
    ``item_bootstrap=0``."""
    text = [f"g{i // 4}" for i in range(12)]
    labels = {
        "nan among strings": [*text[:2], float("nan"), *text[3:]],
        "None": [None] + [1] * 11,
        "float nan": np.where(np.arange(12) == 5, np.nan, np.arange(12) // 4),
    }[missing]
    rng = np.random.default_rng(0)
    scores = {"a": rng.normal(size=(3, 12)), "b": rng.normal(size=(3, 12))}
    with pytest.raises(ValueError, match="missing label"):
        compare_scores(scores, clusters=labels, item_bootstrap=item_bootstrap)


def test_system_names_that_collide_are_refused():
    rng = np.random.default_rng(0)
    runs = rng.random((3, 10))
    with pytest.raises(ValueError, match=r"'s' and 's\\x00' become 's'"):
        compare_scores({"s": runs, "s\x00": runs})


@pytest.mark.parametrize("names", [[0, 1], [0.5, 1.5], ["a", 1]])
def test_systems_named_by_anything_but_str_get_their_item_bootstrap(names):
    """Every check accepts a system named by an int or a float (its rows are
    named by str()), but the item bootstrap looked each row's str() name up
    in a dict keyed by the names as given: KeyError '0'."""
    rng = np.random.default_rng(0)
    scores = {n: rng.random((3, 30)) + i * 0.1 for i, n in enumerate(names)}
    row = _quietly(scores).comparisons.iloc[0]
    renamed = _quietly(
        {f"s{i}": v for i, v in enumerate(scores.values())}
    ).comparisons.iloc[0]
    assert [row["method_a"], row["method_b"]] == [str(n) for n in names]
    for column in ("item_diff", "item_ci_low", "item_ci_high", "item_p"):
        assert row[column] == renamed[column]


@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.1, float("nan")])
def test_compare_scores_refuses_alpha_outside_zero_to_one(alpha):
    match = "alpha must be a significance level strictly between 0 and 1"
    with pytest.raises(ValueError, match=match):
        compare_scores({"a": np.ones(30), "b": np.zeros(30)}, alpha=alpha)
