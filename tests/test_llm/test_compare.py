import warnings

import numpy as np
import pytest
import torch
from hypothesis import example, given
from hypothesis import strategies as st

from mushin.benchmark import BenchmarkResult
from mushin.llm import compare_llms


def _data(n=8):
    # input is "i", reference is "yes" for even i else "no"
    return [{"input": i, "reference": "yes" if i % 2 == 0 else "no"} for i in range(n)]


def exact(output, reference):
    return float(output == reference)


def test_clear_winner_flagged_significant():
    import random

    n = 12
    data = _data(n)
    truth = ["yes" if i % 2 == 0 else "no" for i in range(n)]

    def good(inputs, seed):  # ~85% correct, varies by seed (deterministic per seed)
        rng = random.Random(seed)
        return [truth[i] if rng.random() > 0.15 else "no" for i in inputs]

    def bad(inputs, seed):  # ~50% correct, varies by seed
        rng = random.Random(seed + 991)
        return [truth[i] if rng.random() > 0.5 else "no" for i in inputs]

    result = compare_llms(
        {"good": good, "bad": bad}, data, metric=exact, seeds=range(5), test="welch"
    )
    assert isinstance(result, BenchmarkResult)
    # The clear winner must actually be FLAGGED significant (the point of the
    # test): both systems have real across-seed variance, so the comparison is
    # not masked, and the ~0.35 gap is significant at 5 seeds under Welch.
    row = result.comparisons[result.comparisons["metric"] == "score"].iloc[0]
    assert bool(row["significant"])
    assert abs(float(row["mean_diff"])) > 0.15


def test_seed_controlled_variance_and_reproducible():
    data = _data()

    def stochastic(inputs, seed):
        # seed flips one example's answer -> small reproducible variance
        out = ["yes" if i % 2 == 0 else "no" for i in inputs]
        out[seed % len(out)] = "no"
        return out

    r1 = compare_llms({"s": stochastic}, data, metric=exact, seeds=range(3))
    r2 = compare_llms({"s": stochastic}, data, metric=exact, seeds=range(3))
    assert r1.data["score"].values.tolist() == r2.data["score"].values.tolist()


def test_torchmetrics_scalar_and_dict_battery():
    from torchmetrics.text import WordErrorRate

    class FakeDictMetric(WordErrorRate):
        # returns a dict from compute() to exercise expansion
        def compute(self):
            v = float(super().compute())
            return {"a": v, "b": 1.0 - v}

    data = [{"input": i, "reference": "the cat"} for i in range(4)]

    def sysA(inputs, seed):
        return ["the cat"] * len(inputs)

    result = compare_llms(
        {"A": sysA},
        data,
        metric={"wer": WordErrorRate(), "split": FakeDictMetric()},
        seeds=range(2),
    )
    assert "wer" in result.data.data_vars
    assert "split_a" in result.data.data_vars and "split_b" in result.data.data_vars


def test_per_example_dict_metric_is_averaged():
    """A dict metric whose values are per-example tensors (e.g. BERTScore returns
    per-prediction precision/recall/f1) is averaged over examples instead of
    raising on float() of a multi-element tensor."""
    import numpy as np
    import torch
    from torchmetrics.text import WordErrorRate

    class PerExampleMetric(WordErrorRate):
        def update(self, preds, target):
            self._n = len(list(preds))

        def compute(self):
            return {
                "precision": torch.linspace(0.0, 1.0, self._n),  # per-example vector
                "recall": torch.full((self._n,), 0.5),
            }

    data = [{"input": i, "reference": "x"} for i in range(4)]

    def sysA(inputs, seed):
        return ["y"] * len(inputs)

    result = compare_llms(
        {"A": sysA}, data, metric={"bert": PerExampleMetric()}, seeds=range(2)
    )
    assert "bert_precision" in result.data.data_vars
    assert "bert_recall" in result.data.data_vars
    # averaged over the 4 examples: mean(linspace(0,1,4)) == 0.5, mean(0.5...) == 0.5
    assert np.isclose(float(result.data["bert_precision"].mean()), 0.5)
    assert np.isclose(float(result.data["bert_recall"].mean()), 0.5)


# An element of a per-example sequence a torchmetrics metric computed:
# (the float it is, or None when it is not a number; the element).
_PER_EXAMPLE = st.one_of(
    st.booleans().map(lambda b: (float(b), b)),
    st.integers(-1000, 1000).map(lambda i: (float(i), i)),
    st.floats(-1e6, 1e6).map(lambda f: (f, f)),
    st.fractions(-1000, 1000, max_denominator=1000).map(lambda q: (float(q), q)),
    st.floats(-1e3, 1e3, width=32).map(lambda f: (f, np.float32(f))),
    st.builds(
        torch.tensor,
        st.floats(-1e3, 1e3, width=32),
        dtype=st.sampled_from([torch.float32, torch.bfloat16]),
    ).map(lambda t: (float(t.to(torch.float64)), t)),
    # Not numbers, text float() would read among them.
    st.sampled_from(["0.5", "1", "nan", "x"]).map(lambda t: (None, t)),
    st.sampled_from([b"0.5", b"5"]).flatmap(
        lambda b: st.sampled_from([bytes, bytearray, memoryview, np.bytes_]).map(
            lambda kind: (None, kind(b))
        )
    ),
    st.just((None, None)),
    st.complex_numbers(max_magnitude=1e3).map(lambda c: (None, c)),
    st.just((None, {"f1": 0.5})),
)


@pytest.mark.filterwarnings("error")
@given(
    elements=st.lists(_PER_EXAMPLE, min_size=1, max_size=4),
    form=st.sampled_from([list, tuple, "object_array"]),
)
@example(elements=[(None, bytearray(b"5")), (1.0, 1.0)], form=list)
# Alone, or beside others of its length, numpy reads into a bytes-like value.
@example(elements=[(None, bytearray(b"5"))], form=list)
@example(elements=[(None, memoryview(b"5")), (None, memoryview(b"0"))], form=tuple)
@example(elements=[(None, None), (0.5, 0.5)], form=list)
@example(elements=[(None, "0.5"), (0.5, 0.5)], form=tuple)
def test_a_torchmetrics_value_averages_its_numbers_and_refuses_anything_else(
    elements, form
):
    """A torchmetrics metric's per-example sequence scores as the mean of the
    numbers it holds, each a number by the rule a plain callable's score
    follows; one that holds anything else raises TypeError naming it.

    Regression: R14. `np.asarray(value, dtype=float)` read text as the
    number it spells, None as NaN and a bytearray as its byte codes, and
    failed on a bfloat16 tensor."""
    from mushin.llm._compare import _to_scalar

    expected = [e for e, _ in elements]
    if form == "object_array":
        value = np.empty(len(elements), dtype=object)
        for i, (_, x) in enumerate(elements):
            value[i] = x
    else:
        value = form(x for _, x in elements)
    if None in expected:
        with pytest.raises(TypeError, match="not a number") as e:
            _to_scalar(value, "bert_f1")
        assert "'bert_f1'" in str(e.value)
    else:
        assert _to_scalar(value, "bert_f1") == float(np.mean(expected))


def test_a_score_returned_as_text_is_refused_naming_the_example():
    """A plain callable that returns the judge's reply text rather than a
    number is refused, naming the metric and the example, where it was scored
    as the number the text spells."""

    def as_text(output, reference):
        return "0.8" if output == reference else "0.2"

    with pytest.raises(TypeError, match=r"'score' failed on example 0: .*not a number"):
        compare_llms(
            {"A": lambda inputs, seed: ["yes"] * len(inputs)},
            _data(2),
            metric=as_text,
            seeds=[0, 1],
            item_bootstrap=0,
        )


def test_cache_skips_recalls(tmp_path):
    data = _data(4)
    calls = {"n": 0}

    def counting(inputs, seed):
        calls["n"] += len(inputs)
        return ["yes" if i % 2 == 0 else "no" for i in inputs]

    compare_llms({"c": counting}, data, metric=exact, seeds=range(2), cache=tmp_path)
    first = calls["n"]
    compare_llms({"c": counting}, data, metric=exact, seeds=range(2), cache=tmp_path)
    assert calls["n"] == first  # second run fully cached -> no new calls


def test_empty_inputs_rejected():
    with pytest.raises(ValueError):
        compare_llms({"a": lambda i, s: []}, [], metric=exact)


def test_real_squad_dict_metric_expands():
    """A real dict-returning torchmetrics metric works when output/reference are
    shaped to its update() contract, and expands to one data variable per key."""
    from torchmetrics.text import SQuAD

    data = [
        {
            "input": i,
            "reference": {
                "answers": {"answer_start": [0], "text": ["cat"]},
                "id": str(i),
            },
        }
        for i in range(4)
    ]

    def sysA(inputs, seed):
        return [{"prediction_text": "cat", "id": str(i)} for i in inputs]

    result = compare_llms({"A": sysA}, data, metric=SQuAD(), seeds=range(2))
    # single dict metric -> bare subkeys
    assert "exact_match" in result.data.data_vars
    assert "f1" in result.data.data_vars
    assert float(result.data["exact_match"].sel({"method": "A"}).mean()) == 100.0


def test_cache_rejects_non_serializable_output(tmp_path):
    data = _data(2)

    class NotJSON:  # a non-serializable system output
        pass

    def weird(inputs, seed):
        return [NotJSON() for _ in inputs]

    with pytest.raises(TypeError, match="JSON-serializable"):
        compare_llms({"w": weird}, data, metric=exact, seeds=range(1), cache=tmp_path)


def test_warns_on_deterministic_zero_variance_system():
    """A system that ignores the seed yields identical scores across seeds; the
    seeds are duplicated points, so mushin warns that significance is unreliable."""
    data = _data(6)

    def deterministic(inputs, seed):  # ignores seed entirely
        return ["yes" if i % 2 == 0 else "no" for i in inputs]

    def other(inputs, seed):
        return ["yes"] * len(inputs)

    with pytest.warns(UserWarning, match="scored the same on all"):
        result = compare_llms(
            {"a": deterministic, "b": other}, data, metric=exact, seeds=range(4)
        )
    # zero-variance systems must NOT be reported significant (no duplicated-point
    # false positive), and the p-value is NaN.
    assert not result.comparisons["significant"].any()
    assert result.comparisons["p_value"].isna().all()


def test_actual_seed_values_preserved():
    data = _data(4)

    def sysA(inputs, seed):
        return ["yes" if i % 2 == 0 else "no" for i in inputs]

    result = compare_llms({"A": sysA}, data, metric=exact, seeds=[13, 21])
    assert result.data.coords["seed"].values.tolist() == [13, 21]


def test_zero_variance_masked_per_metric():
    """Masking is per-metric: a metric that's constant across seeds is masked,
    while a metric that varies in the same run is left as a real test. Masking
    one metric does not emit the whole-system 'scored the same' warning,
    which is reserved for systems constant in *every* metric."""
    import warnings

    data = _data(6)

    def A(inputs, seed):
        out = ["yes" if i % 2 == 0 else "no" for i in inputs]
        out[seed % len(out)] = "no"  # varies with seed
        return out

    def B(inputs, seed):
        out = ["yes" if i % 2 == 0 else "no" for i in inputs]
        out[(seed + 1) % len(out)] = "yes"  # varies differently
        return out

    def const(o, r):
        return 1.0  # constant for every example/seed -> zero variance

    metric = {"const": const, "acc": exact}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = compare_llms({"A": A, "B": B}, data, metric=metric, seeds=range(4))

    msgs = [str(w.message) for w in caught]
    assert not any("scored the same on all" in m for m in msgs)
    comps = result.comparisons
    const_row = comps[comps["metric"] == "const"].iloc[0]
    acc_row = comps[comps["metric"] == "acc"].iloc[0]
    assert const_row["p_value"] != const_row["p_value"]  # NaN -> masked
    assert acc_row["p_value"] == acc_row["p_value"]  # real p-value -> not masked


def test_holm_recorrected_over_surviving_pairs():
    """When two zero-variance systems' pair is masked, the other pairs are
    Holm-corrected over the reduced family (not over-corrected), and a
    constant system against a varying one is one of them."""
    import warnings

    from mushin.benchmark._stats import holm_correction

    data = _data(8)

    def A(inputs, seed):
        out = ["yes" if i % 2 == 0 else "no" for i in inputs]
        out[seed % len(out)] = "no"
        return out

    def B(inputs, seed):
        out = ["yes" if i % 3 == 0 else "no" for i in inputs]
        out[(seed + 1) % len(out)] = "yes"
        return out

    def C(inputs, seed):  # constant -> zero variance in `score`
        return ["yes"] * len(inputs)

    def D(inputs, seed):  # constant too, at another score
        return ["no"] * len(inputs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compare_llms(
            {"A": A, "B": B, "C": C, "D": D}, data, metric=exact, seeds=range(5)
        )

    comps = r.comparisons
    both_constant = comps.method_a.isin(["C", "D"]) & comps.method_b.isin(["C", "D"])
    assert comps[both_constant]["p_value"].isna().all()
    survivors = comps[~both_constant]
    assert len(survivors) == 5 and survivors["p_value"].notna().all()
    expected = holm_correction(survivors["p_value"].tolist())
    assert survivors["p_corrected"].tolist() == pytest.approx(expected)


def test_empty_seeds_rejected_before_instantiating_systems():
    """The empty-seeds guard fires before `as_system` instantiates configs, so a
    hydra-zen system (which may load a large model) is not built just to fail."""
    # A config whose _target_ cannot be imported: if instantiation ran first we'd
    # get an import error, not the seeds ValueError.
    bad_config = {"_target_": "this.module.does.not.exist"}
    with pytest.raises(ValueError, match="seed"):
        compare_llms({"a": bad_config}, _data(2), metric=exact, seeds=[])


def test_duplicate_seeds_rejected_before_running_systems():
    """Duplicate seeds are the same trial; counting them as independent samples
    would inflate significance, so they are rejected before any system call."""
    calls = {"n": 0}

    def sys(inputs, seed):
        calls["n"] += 1
        return ["yes"] * len(inputs)

    with pytest.raises(ValueError, match="duplicate"):
        compare_llms({"s": sys}, _data(2), metric=exact, seeds=[0, 0, 1])
    assert calls["n"] == 0  # rejected before any (token-spending) system call


def test_cache_normalizes_output_json_form(tmp_path):
    """A fresh cached run scores the JSON-normalized output (tuple -> list), so it
    matches what a later cache replay scores."""
    data = _data(3)

    def sys(inputs, seed):
        return [("a", i) for i in inputs]  # tuples (JSON-encoded as lists)

    def is_list(output, reference):
        return float(isinstance(output, list))

    r1 = compare_llms({"s": sys}, data, metric=is_list, seeds=range(1), cache=tmp_path)
    r2 = compare_llms({"s": sys}, data, metric=is_list, seeds=range(1), cache=tmp_path)
    assert float(r1.data["score"].mean()) == 1.0  # fresh run already normalized
    assert r1.data["score"].values.tolist() == r2.data["score"].values.tolist()


@pytest.mark.parametrize(
    "kw",
    [
        {"test": "bogus"},
        {"test": np.array("welch")},  # equal to a name, yet not one
        {"correction": ["holm"]},
    ],
)
def test_unknown_test_rejected_before_running_systems(kw):
    calls = {"n": 0}

    def sys(inputs, seed):
        calls["n"] += 1
        return ["yes"] * len(inputs)

    with pytest.raises(ValueError, match=f"unknown {next(iter(kw))} "):
        compare_llms({"s": sys}, _data(2), metric=exact, **kw)
    assert calls["n"] == 0  # validated before any (token-spending) system call


def test_colliding_metric_output_names_rejected():
    """A dict metric that expands to a name already used by another battery entry
    must raise, not silently overwrite (which would report the wrong metric)."""
    from torchmetrics.text import WordErrorRate

    class FakeDictMetric(WordErrorRate):
        def compute(self):
            v = float(super().compute())
            return {"a": v, "b": 1.0 - v}  # -> split_a / split_b

    data = [{"input": i, "reference": "the cat"} for i in range(4)]

    def sysA(inputs, seed):
        return ["the cat"] * len(inputs)

    def collide(o, r):
        return 1.0

    # "split" expands to split_a/split_b; the second entry is also named "split_a".
    metric = {"split": FakeDictMetric(), "split_a": collide}
    with pytest.raises(ValueError, match="colliding"):
        compare_llms({"A": sysA}, data, metric=metric, seeds=range(2))


def test_empty_metric_battery_rejected():
    calls = {"n": 0}

    def sys(inputs, seed):
        calls["n"] += 1
        return ["yes"] * len(inputs)

    with pytest.raises(ValueError, match="metric.*empty"):
        compare_llms({"s": sys}, _data(2), metric={})
    assert calls["n"] == 0  # rejected before any system call


def test_score_is_cache_independent_for_structured_outputs(tmp_path):
    """A structured (non-string) output scores the same with and without `cache=`;
    the cache is an optimization, not a result-changing switch."""

    def sys(inputs, seed):
        return [("out", i) for i in inputs]  # tuples -> JSON-normalized to lists

    def is_list(output, reference):
        return float(isinstance(output, list))

    data = _data(3)
    no_cache = compare_llms({"s": sys}, data, metric=is_list, seeds=range(1))
    cached = compare_llms(
        {"s": sys}, data, metric=is_list, seeds=range(1), cache=tmp_path
    )
    assert (
        no_cache.data["score"].values.tolist() == cached.data["score"].values.tolist()
    )
    assert float(no_cache.data["score"].mean()) == 1.0  # both see a list, not a tuple


def test_structured_output_matches_identical_structured_reference():
    """Output and reference are normalized on equal footing, so a structured label
    (e.g. a tuple) matches an identical output instead of failing because the
    output was JSON-normalized to a list while the reference stayed a tuple."""
    data = [
        {"input": i, "reference": ("even" if i % 2 == 0 else "odd", i)}
        for i in range(4)
    ]

    def sysA(inputs, seed):
        return [("even" if i % 2 == 0 else "odd", i) for i in inputs]

    def exact(output, reference):
        return float(output == reference)

    r = compare_llms({"A": sysA}, data, metric=exact, seeds=range(2))
    assert float(r.data["score"].mean()) == 1.0  # both round-trip to lists -> equal


def test_sub_epsilon_within_group_variance_is_masked():
    """A system whose seed-to-seed scores differ only at sub-epsilon scale has no
    real sampling distribution, so it is masked rather than reported significant
    via catastrophic cancellation."""
    data = _data(4)

    def sysA(inputs, seed):
        return ["x"] * len(inputs)

    def sysB(inputs, seed):
        return ["y"] * len(inputs)

    def metric(output, reference, seed=0):
        # near-constant per system: ~1e-9 jitter is within np.allclose, so there is
        # no meaningful variance, but the two systems' means differ widely.
        base = 0.5 if output == "x" else 0.9
        return base + seed * 1e-9

    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compare_llms(
            {"A": sysA, "B": sysB}, data, metric=metric, seeds=range(4)
        )
    # both systems are effectively constant -> every comparison masked, not "significant"
    assert result.comparisons["p_value"].isna().all()
    assert not result.comparisons["significant"].any()


def test_masked_rows_have_nan_effect_size():
    """A masked (no-sampling-distribution) row reports NaN effect_size rather than
    a meaningless ±inf/huge standardized effect next to significant=False."""
    import warnings

    data = _data(6)

    def const_a(inputs, seed):  # constant: 0.5 accuracy
        return ["yes"] * len(inputs)

    def const_b(inputs, seed):  # constant: 1.0 accuracy (different mean)
        return ["yes" if i % 2 == 0 else "no" for i in inputs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compare_llms(
            {"a": const_a, "b": const_b}, data, metric=exact, seeds=range(3)
        )
    assert r.comparisons["effect_size"].isna().all()
    assert r.comparisons["p_value"].isna().all()
    assert not r.comparisons["significant"].any()


def test_system_receives_actual_seed_values():
    """The system callable is invoked with the requested seed values (not 0..n-1)."""
    data = _data(3)
    seen = set()

    def sysA(inputs, seed):
        seen.add(seed)
        return ["yes" if i % 2 == 0 else "no" for i in inputs]

    compare_llms({"A": sysA}, data, metric=exact, seeds=[5, 9])
    assert seen == {5, 9}


def test_surviving_pairs_recorrected_over_reduced_family():
    """With the pair of two zero-variance systems masked, the other pairs are
    Holm-corrected over the reduced family (not the full one), and
    `significant` is derived from those corrected p-values."""
    import warnings

    import numpy as np

    from mushin.benchmark._stats import holm_correction

    data = _data(4)
    # Three varying systems (A, B, D) and two constant ones (C, E), whose pair
    # alone is masked. Per-seed scores are set directly via a seed-aware metric
    # so the p-values are controlled.
    means = {
        "A": [0.84, 0.87, 0.90, 0.93, 0.96],
        "B": [0.575, 0.6075, 0.64, 0.6725, 0.705],
        "D": [0.495, 0.5275, 0.56, 0.5925, 0.625],
        "C": [0.68, 0.68, 0.68, 0.68, 0.68],
        "E": [0.3, 0.3, 0.3, 0.3, 0.3],
    }

    def make(name):
        def s(inputs, seed):
            return [name] * len(inputs)

        return s

    def metric(output, reference, seed=0):
        return means[output][seed]

    systems = {name: make(name) for name in means}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = compare_llms(systems, data, metric=metric, seeds=range(5))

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


def test_dict_without_input_key_is_treated_as_bare_input():
    from mushin.llm._compare import _normalize_examples

    inputs, refs = _normalize_examples(
        [{"prompt": "hi"}, {"input": "x", "reference": "y"}]
    )
    assert inputs == [{"prompt": "hi"}, "x"]  # bare dict input vs example wrapper
    assert refs == [None, "y"]


def test_bare_two_tuple_is_an_input_not_split_into_reference():
    """A 2-tuple is a bare input kept intact (e.g. (system_prompt, user_prompt)),
    NOT split into (input, reference) — references come only via the dict form."""
    from mushin.llm._compare import _normalize_examples

    inputs, refs = _normalize_examples(
        [("system", "user"), {"input": "x", "reference": "y"}]
    )
    assert inputs == [("system", "user"), "x"]  # tuple passed through whole
    assert refs == [None, "y"]


@pytest.mark.parametrize("kind", ["DictConfig", "MappingProxyType", "UserDict"])
def test_an_example_may_be_any_mapping(kind):
    """Regression: only a ``dict`` was read as an ``{"input", "reference"}``
    example. Examples written in a Hydra config (OmegaConf ``DictConfig``s)
    or any other mapping were taken as bare inputs: the system got the whole
    mapping and every reference was None, so a perfect system scored 0."""
    import types
    from collections import UserDict

    from omegaconf import OmegaConf

    plain = [{"input": i, "reference": "even" if i % 2 else "odd"} for i in range(8)]
    make = {
        "DictConfig": lambda: list(OmegaConf.create(plain)),
        "MappingProxyType": lambda: [types.MappingProxyType(d) for d in plain],
        "UserDict": lambda: [UserDict(d) for d in plain],
    }[kind]
    received = []

    def perfect(inputs, seed):
        received.extend(inputs)
        return ["even" if x % 2 else "odd" for x in inputs]

    def exact_match(output, reference):
        return float(output == reference)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a constant system warns
        result = compare_llms(
            {"perfect": perfect}, make(), exact_match, seeds=range(2), item_bootstrap=0
        )
    assert received[:8] == list(range(8))  # the inputs, not the mappings
    assert float(result.data["score"].mean()) == 1.0


def test_metric_failure_reraise_survives_multi_arg_exceptions():
    """The 'metric failed on example i' re-raise must not itself crash when the
    original exception type has a multi-arg constructor (UnicodeDecodeError et
    al.) — the context must reach the user, not a TypeError from the re-raise."""
    import pytest

    from mushin.llm._compare import _score_one

    def bad_metric(o, r):
        raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "boom")

    with pytest.raises(RuntimeError, match="failed on example 0") as ei:
        _score_one("m", bad_metric, ["out"], ["ref"], seed=0)
    assert isinstance(ei.value.__cause__, UnicodeDecodeError)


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
    data = [{"input": i, "reference": None} for i in range(n)]

    def make(sign):
        def system(inputs, seed):
            r = np.random.default_rng(1000 + seed)
            return [
                float(base[i] + 0.5 * sign * adv[i] + 0.01 * r.standard_normal())
                for i in inputs
            ]

        return system

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_llms(
            {"A": make(+1), "B": make(-1)},
            data=data,
            metric=lambda o, r: o,
            seeds=range(5),
            test="welch",
        )
    row = res.comparisons.iloc[0]
    assert row["significant"]  # seed-based test is confident...
    assert row["item_ci_low"] < 0 < row["item_ci_high"]  # ...items are not
    assert row["item_p"] > 0.05


def test_item_bootstrap_absent_for_torchmetrics_metrics():
    """torchmetrics metrics expose no per-item scores, so item columns are NaN."""
    import torchmetrics.text  # noqa: F401 - declared: must import, not skip
    from torchmetrics.text import BLEUScore

    data = [{"input": i, "reference": ["the cat sat"]} for i in range(6)]

    def system(inputs, seed):
        return ["the cat sat" for _ in inputs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_llms(
            {"x": system, "y": system},
            data=data,
            metric={"bleu": BLEUScore(), "exact": lambda o, r: float(o == r[0])},
            seeds=range(3),
        )
    bleu = res.comparisons[res.comparisons["metric"].str.contains("bleu")]
    assert (
        bleu[["item_diff", "item_ci_low", "item_ci_high", "item_p"]].isna().all().all()
    )
    exact = res.comparisons[res.comparisons["metric"] == "exact"]
    assert exact["item_diff"].notna().all()


def test_item_bootstrap_can_be_disabled():
    data = [{"input": i, "reference": None} for i in range(10)]

    def system(inputs, seed):
        r = np.random.default_rng(seed)
        return [float(r.random()) for _ in inputs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_llms(
            {"a": system, "b": system},
            data=data,
            metric=lambda o, r: o,
            seeds=range(3),
            item_bootstrap=0,
        )
    assert "item_diff" not in res.comparisons.columns


def test_item_bootstrap_validated_before_any_system_call():
    """A bad value must not surface only after every paid system call has run."""
    calls = []

    def spy(inputs, seed):
        calls.append(1)
        return ["x"] * len(inputs)

    for bad, exc in ((-1, ValueError), ("10", TypeError), (3.5, TypeError)):
        with pytest.raises(exc):
            compare_llms(
                {"a": spy, "b": spy},
                data=[{"input": 1}],
                metric=lambda o, r: 1.0,
                item_bootstrap=bad,
            )
    assert calls == []


def test_item_columns_populated_for_non_string_metric_keys():
    """compare_methods stringifies metric names; per-item keys must match."""
    data = [{"input": i, "reference": None} for i in range(40)]

    def mk(offset):
        def system(inputs, seed):
            r = np.random.default_rng(seed)
            return [float(offset + 0.1 * r.standard_normal()) for _ in inputs]

        return system

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_llms(
            {"a": mk(0.7), "b": mk(0.5)},
            data=data,
            metric={1: lambda o, r: o},  # int key, not str
            seeds=range(4),
        )
    assert res.comparisons["item_diff"].notna().all()


def test_compare_scores_from_precomputed_per_item_scores():
    """Bring-your-own scores: a single run gives item stats, no seed inference."""
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

    other = np.zeros(np.shape(np.asarray(raw, dtype=object)))
    with pytest.raises(TypeError, match=rf"scores for 'gpt' hold .* at {where},"):
        compare_scores({"base": other, "gpt": raw}, item_bootstrap=0)


def test_compare_scores_rejects_bad_item_bootstrap():
    from mushin.llm import compare_scores

    with pytest.raises(TypeError, match="must be an int"):
        compare_scores({"a": [1.0, 0.0] * 10, "b": [0.0, 1.0] * 10}, item_bootstrap="x")


@pytest.mark.parametrize(
    "test", ["wilcoxon", "ttest_rel", "welch", "ttest_ind", "mannwhitney"]
)
def test_compare_scores_single_run_is_clean_under_error_warnings(test):
    """The documented 1-D path must not emit numpy RuntimeWarnings.

    Parametrized over every test: ttest_rel/ttest_ind divide by zero on a
    single run, and whether that surfaces as a RuntimeWarning is scipy-version
    dependent — it reached CI only via the min-versions job.
    """
    import warnings as _w

    from mushin.llm import compare_scores

    with _w.catch_warnings():
        _w.simplefilter("error", RuntimeWarning)
        _w.simplefilter("ignore", UserWarning)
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
    from mushin.llm import compare_scores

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
    from mushin.llm import compare_scores

    one = {"a": np.array([1.0, 0.0, 1.0] * 10), "b": np.array([0.0, 1.0, 0.0] * 10)}
    for scores in (one, {k: v[None, :] for k, v in one.items()}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res = compare_scores(scores)
        assert [str(c.message) for c in caught] == []
        assert np.isnan(res.comparisons.iloc[0]["p_value"])


def test_compare_llms_with_one_seed_warns_once_that_every_pair_is_masked():
    """compare_llms has no single-run mode: one seed there is a seed count
    too small to test, said once for the grid."""

    def system(inputs, seed):
        return list(inputs)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        res = compare_llms(
            {"a": system, "b": system, "c": system},
            [str(i) for i in range(30)],
            lambda o, r: float(len(o) % 2),
            seeds=[0],
            item_bootstrap=0,
        )
    # Not the DeprecationWarning compare_llms gives on every call (0.22),
    # whose advice also names seeds.
    seed_warnings = [
        str(c.message)
        for c in caught
        if "seed" in str(c.message).lower()
        and not issubclass(c.category, DeprecationWarning)
    ]
    assert len(seed_warnings) == 1
    assert seed_warnings[0].startswith("one seed per method: ")
    assert res.comparisons["p_value"].isna().all()


def test_clusters_validated_before_any_system_call():
    """`clusters` was the only compare_llms argument checked after the token spend."""
    calls = []

    def spy(inputs, seed):
        calls.append(1)
        return ["x"] * len(inputs)

    with pytest.raises(ValueError, match="one label per item"):
        compare_llms(
            {"a": spy, "b": spy},
            data=[{"input": i} for i in range(30)],
            metric=lambda o, r: 1.0,
            seeds=[0, 1, 2],
            clusters=[1, 2, 3, 4, 5],
        )
    assert calls == []


def _labels_with_a_missing_one(n):
    labels = [f"g{i // 4}" for i in range(n)]
    labels[2] = float("nan")
    return labels


@pytest.mark.parametrize("item_bootstrap", [10_000, 0])
@pytest.mark.parametrize("missing", ["nan among strings", "None", "float nan"])
def test_missing_cluster_labels_are_refused_before_any_system_call(
    missing, item_bootstrap
):
    """A missing label was found only by the item bootstrap: after every
    system call, and never with ``item_bootstrap=0``."""
    labels = {
        "nan among strings": _labels_with_a_missing_one(12),
        "None": [None] + [1] * 11,
        "float nan": np.where(np.arange(12) == 5, np.nan, np.arange(12) // 4),
    }[missing]
    calls = []

    def spy(inputs, seed):
        calls.append(1)
        return [0.5] * len(inputs)

    with pytest.raises(ValueError, match="missing label"):
        compare_llms(
            {"a": spy, "b": spy},
            data=[{"input": i} for i in range(12)],
            metric=lambda o, r: o,
            seeds=[0, 1, 2],
            clusters=labels,
            item_bootstrap=item_bootstrap,
        )
    assert calls == []


def test_compare_scores_refuses_a_missing_cluster_label_without_a_bootstrap():
    from mushin.llm import compare_scores

    rng = np.random.default_rng(0)
    with pytest.raises(ValueError, match="missing label"):
        compare_scores(
            {"a": rng.normal(size=(3, 12)), "b": rng.normal(size=(3, 12))},
            clusters=_labels_with_a_missing_one(12),
            item_bootstrap=0,
        )


@pytest.mark.parametrize(
    ("cls", "name"),
    [
        ("BLEUScore", "bleu_score"),
        ("SacreBLEUScore", "sacre_bleu_score"),
        ("CHRFScore", "chrf_score"),
        ("InfoLM", "info_lm"),
        ("CharErrorRate", "char_error_rate"),
        ("Perplexity", "perplexity"),
    ],
)
def test_a_class_name_keeps_its_acronym_whole_in_snake_case(cls, name):
    from mushin.llm._compare import _snake

    assert _snake(cls) == name


def test_a_bare_torchmetrics_metric_is_named_by_its_class_in_snake_case():
    """``BLEUScore()`` alone was named ``b_l_e_u_score``."""
    import torchmetrics.text  # noqa: F401 - declared: must import, not skip
    from torchmetrics.text import BLEUScore

    data = [{"input": i, "reference": ["the cat sat"]} for i in range(4)]

    def system(inputs, seed):
        return ["the cat sat"] * len(inputs)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        res = compare_llms(
            {"a": system, "b": system}, data, metric=BLEUScore(), seeds=[0, 1, 2]
        )
    assert list(res.data.data_vars) == ["bleu_score"]


def test_compare_scores_column_vector_warns_but_runs():
    """(n, 1) is legal (n runs of 1 item) but is usually a transposed column."""
    from mushin.llm import compare_scores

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
    import numpy as np

    from mushin.llm import compare_scores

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


def test_item_p_is_corrected_within_each_metric_not_across_metrics():
    """Two per-item metrics and three systems: each metric's three comparisons
    form their own Holm family, as on the seed axis, not one family of six."""
    import numpy as np

    from mushin.benchmark._stats import holm_correction
    from mushin.llm import compare_llms

    def system(k):
        def run(inputs, seed):
            rng = np.random.default_rng(100 * k + seed)
            return [x if rng.random() < 0.5 + 0.1 * k else "miss" for x in inputs]

        return run

    data = [{"input": f"q{i}", "reference": f"q{i}"} for i in range(300)]
    metrics = {
        "exact": lambda out, ref: float(out == ref),
        "length": lambda out, ref: float(len(out) == len(ref)),
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        comps = compare_llms(
            {f"s{k}": system(k) for k in range(3)},
            data,
            metric=metrics,
            seeds=range(2),
            item_bootstrap=200,
        ).comparisons
    assert sorted(comps["metric"].unique()) == ["exact", "length"]
    for metric, rows in comps.groupby("metric"):
        assert len(rows) == 3
        np.testing.assert_allclose(
            rows["item_p_corrected"].to_numpy(),
            holm_correction(rows["item_p"].to_numpy()),
        )
    # The two families differ from one family of six, so the check discriminates.
    one_family = holm_correction(comps["item_p"].to_numpy())
    assert not np.allclose(comps["item_p_corrected"].to_numpy(), one_family)


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("wrap", [np.array, lambda v: [v]], ids=["ndarray", "list"])
def test_a_callable_scoring_one_number_in_a_container_is_that_number(wrap):
    """A plain-callable metric returning its score as a one-element array or
    list scores that number, under -W error too (float() of a 1-d numpy array
    is deprecated in NumPy 1.25 and an error from NumPy 2.5)."""

    def wrapped(output, reference):
        return wrap([exact(output, reference)])

    def system(inputs, seed):
        return ["yes" if (i + seed) % 3 else "no" for i in inputs]

    data = _data()
    with warnings.catch_warnings():
        # Every warning but compare_llms' own deprecation (0.22) stays an error.
        warnings.filterwarnings(
            "ignore", r"mushin\.llm\.compare_llms is deprecated", DeprecationWarning
        )
        plain = compare_llms({"s": system}, data, metric=exact, seeds=range(3))
        boxed = compare_llms({"s": system}, data, metric=wrapped, seeds=range(3))
    assert boxed.data["score"].values.tolist() == plain.data["score"].values.tolist()


def test_system_and_metric_names_that_collide_are_refused_before_any_call(tmp_path):
    calls = []

    def system(inputs, seed):
        calls.append(seed)
        return ["yes" for _ in inputs]

    with pytest.raises(ValueError, match=r"'s' and 's\\x00' become 's'"):
        compare_llms(
            {"s": system, "s\x00": system},
            _data(),
            metric=exact,
            seeds=range(3),
            cache=tmp_path / "cache",
        )
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        compare_llms({"s": system}, _data(), metric={1: exact, "1": exact})
    assert calls == []
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("name", [None, "split"])
def test_a_dict_metric_whose_keys_read_alike_is_refused_not_overwritten(name):
    """Its keys are written as text (`str(k)`, or `<name>_<k>`), so 1 and "1"
    would overwrite one another."""
    from torchmetrics.text import WordErrorRate

    class AlikeKeys(WordErrorRate):
        def compute(self):
            return {1: 0.25, "1": 0.75}

    def system(inputs, seed):
        return ["the cat"] * len(inputs)

    data = [{"input": i, "reference": "the cat"} for i in range(4)]
    metric = AlikeKeys() if name is None else {name: AlikeKeys()}
    with pytest.raises(ValueError, match="1 and '1' read '1'"):
        compare_llms({"A": system}, data, metric=metric, seeds=range(2))


@pytest.mark.parametrize("names", [[0, 1], [0.5, 1.5], ["a", 1]])
def test_systems_named_by_anything_but_str_get_their_item_bootstrap(names):
    """Every check accepts a system named by an int or a float (its rows are
    named by str()), but the item bootstrap looked each row's str() name up
    in a dict keyed by the names as given: KeyError '0', and compare_llms
    raised it only after calling every system on every seed."""
    from mushin.llm import compare_scores

    rng = np.random.default_rng(0)
    scores = {n: rng.random((3, 30)) + i * 0.1 for i, n in enumerate(names)}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = compare_scores(scores).comparisons.iloc[0]
        renamed = compare_scores(
            {f"s{i}": v for i, v in enumerate(scores.values())}
        ).comparisons.iloc[0]
    assert [row["method_a"], row["method_b"]] == [str(n) for n in names]
    for column in ("item_diff", "item_ci_low", "item_ci_high", "item_p"):
        assert row[column] == renamed[column]

    def system(inputs, seed):
        return [f"{x}-{seed}" for x in inputs]

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = compare_llms(
            {n: system for n in names},
            ["q1", "q2", "q3"],
            lambda o, r: float(len(o)),
            seeds=[0, 1, 2],
            item_bootstrap=100,
        )
    assert result.comparisons["item_diff"].notna().all()


def test_compare_scores_refuses_pandas_scores_whose_items_do_not_line_up():
    """compare_scores pairs item i with item i, and dropped a pandas index:
    per-item scores keyed by item id, in another order for one system, were
    paired with the wrong items, so a real difference read as item_p 0.54
    where the aligned items give 0.0002. Refused, saying how to align them."""
    import pandas as pd

    from mushin.llm import compare_scores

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


@pytest.mark.parametrize("alpha", [0, 1, 1.5, -0.1, float("nan")])
def test_compare_scores_and_compare_llms_refuse_alpha_outside_zero_to_one(alpha):
    """Never checked before: compare_llms called every system on every seed
    and then compared at the nonsense level."""
    from mushin.llm import compare_scores

    match = "alpha must be a significance level strictly between 0 and 1"
    with pytest.raises(ValueError, match=match):
        compare_scores({"a": np.ones(30), "b": np.zeros(30)}, alpha=alpha)
    calls = []

    def system(inputs, seed):
        calls.append(seed)
        return list(inputs)

    with pytest.raises(ValueError, match=match):
        compare_llms({"s": system}, _data(), metric=exact, alpha=alpha)
    assert calls == []


def test_an_item_bootstrap_too_small_for_alpha_is_refused_before_any_call():
    """30 resamples can never give item_p below 0.05 (its floor is 2/31)."""
    from mushin.llm import compare_scores

    with pytest.raises(ValueError, match=r"item_bootstrap=30 .*at least 40"):
        compare_scores({"a": np.ones(30), "b": np.zeros(30)}, item_bootstrap=30)
    calls = []

    def system(inputs, seed):
        calls.append(seed)
        return list(inputs)

    with pytest.raises(ValueError, match=r"item_bootstrap=30"):
        compare_llms({"s": system}, _data(), metric=exact, item_bootstrap=30)
    assert calls == []
