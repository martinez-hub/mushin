# Understanding the statistics

mushin's statistical comparison layer is designed to give you honest answers:
not just *which method scored higher on average*, but *whether that difference
is reliable* given the seed-to-seed variance of training.

## The tests

Pass `test=` to `compare`, `compare_methods`, `Study`, `compare_llms` or
`compare_scores` to select the pairwise significance test:

| `test=` | Underlying scipy call | Paired? | When to use |
|---|---|---|---|
| `"wilcoxon"` | `scipy.stats.wilcoxon` | Yes | Default (`compare_llms` and `compare_scores` default to `welch`). Non-normal distributions, ordinal metrics. Needs 6+ seeds to reach `alpha=0.05` for two methods, more for more: see [below](#underpowered-test-warning) |
| `"ttest_rel"` | `scipy.stats.ttest_rel` | Yes | Paired t-test on the per-seed differences; assumes they are roughly normal |
| `"welch"` | `scipy.stats.ttest_ind(equal_var=False)` | No | Gaussian metrics, unequal variance; good general choice |
| `"ttest_ind"` | `scipy.stats.ttest_ind(equal_var=True)` | No | Independent t-test, equal variance assumed |
| `"mannwhitney"` | `scipy.stats.mannwhitneyu` | No | Non-normal, independent samples |

**Paired vs independent:** Paired tests (`wilcoxon`, `ttest_rel`) compare
seed-matched values (seed 0 of method A vs seed 0 of method B). Use them when
the same seeds are used for both methods (the common case in mushin). Independent
tests (`welch`, `ttest_ind`, `mannwhitney`) treat the two groups as unrelated.

## Holm–Bonferroni correction

When you compare K methods on M metrics, mushin runs K×(K-1)/2 pairwise tests
per metric. Without correction, running many tests inflates the probability of a
false positive. mushin applies the **Holm–Bonferroni step-down correction** per
metric: it sorts the raw p-values, then adjusts the significance threshold for
each test in proportion to how many tests remain. The corrected p-values are
stored in `result.comparisons["p_corrected"]`.

The family-wise error rate is controlled at your chosen `alpha` (default 0.05).

Pass `correction=` to `compare`/`compare_methods`/`compare_llms` to choose the
scheme: `"holm"` (default, family-wise error control), `"bonferroni"` (more
conservative), `"fdr_bh"` (Benjamini–Hochberg false-discovery-rate control,
less strict, common for large method×metric grids), or `"none"` for raw
p-values (e.g. to apply your own correction downstream).

Note the correction family is **one metric's method pairs**, not the whole
battery: scanning for "significant on *any* metric" across many metrics still
inflates family-wise error; pre-register the metric you care about, or apply
your own battery-wide correction to the raw p-values.

## Effect size

In addition to the p-value, mushin reports **Cohen's d** as
`result.comparisons["effect_size"]`, matched to the test: paired tests
(`wilcoxon`, `ttest_rel`) report the paired *d<sub>z</sub>*: mean of the
per-seed differences over their standard deviation, while unpaired tests
report the classic pooled-variance d. Both measure the magnitude of the
difference in units of standard deviations:

| |d| | Interpretation |
|---|---|
| < 0.2 | Negligible |
| 0.2 – 0.5 | Small |
| 0.5 – 0.8 | Medium |
| > 0.8 | Large |

A significant p-value with a small effect size means the difference is real but
may not matter in practice. A large effect size with a non-significant p-value
often means you have too few seeds.

## Single-seed behavior

With only one seed per method, there is no within-group variance. scipy tests
return a NaN p-value in this case. mushin treats NaN as *not significant* rather
than producing a false positive. NaN p-values are excluded from the Holm
correction so they cannot corrupt the correction of valid pairs. A dataset with
one seed gets one warning that every pair is masked. `compare_scores` given a
single run (1-D scores) does not warn: its item-level columns are the
comparison there.

## Underpowered-test warning

Some tests cannot reach a given `alpha` no matter how large the between-method
difference is, if the seed count is too low. For example, Wilcoxon over 3 seeds
has a best-case p-value of 0.25; it can never reach the default `alpha=0.05`.
mushin warns you:

```
UserWarning: test='wilcoxon' cannot reach alpha=0.05 with 3 seeds
(best-case p=0.25); use more seeds or a parametric test such as test='welch'.
```

**Solutions:**
- Switch to `test="welch"` (parametric; can reach significance with 3 seeds).
- Increase the number of seeds. A paired Wilcoxon's best-case two-sided p-value
  is `2 ** (1 - n_seeds)`, so it first clears `alpha=0.05` at **6** seeds
  (0.0313); 5 seeds still bottom out at 0.0625 and keep the warning.

That floor is for one pair. With `k` methods there are `m = k * (k - 1) / 2`
pairs, and the Holm (or Bonferroni) correction makes the smallest p-value clear
`alpha / m`, so Wilcoxon needs at least 6 seeds for 2 methods, 7 for 3 and 8
for 4. The warning counts the pairs the correction adjusts, per metric: a method
that is constant across seeds in one metric is masked there and leaves that
metric's family, so the warning names the metrics it holds for when it does not
hold for all of them. When the pairs are what puts `alpha` out of reach, it says
so:

```
UserWarning: test='wilcoxon' cannot reach alpha=0.05 with 6 seeds over 3 method
pairs under correction='holm' (best-case p=0.03125, corrected 0.09375); use more
seeds, compare fewer methods, or a parametric test such as test='welch'.
```

`correction="fdr_bh"` and `correction="none"` leave the bar at `alpha`, so the
single-pair floor applies however many methods there are.

## Interpreting the summary table

```python
result.summary()
# method | metric   | mean  | ci_low | ci_high | significant_vs_ref
# cnn    | accuracy | 0.963 | 0.951  | 0.975   |
# mlp    | accuracy | 0.941 | 0.928  | 0.954   | *
```

- `mean`: average metric value across seeds.
- `ci_low` / `ci_high`: the `1 - alpha` confidence interval of the mean
  (Student-t based): 95% at the default `alpha=0.05`.
- `significant_vs_ref`: `"*"` if the method differs significantly from the
  reference (first method listed) after the chosen `correction` (Holm by
  default).

!!! tip "Pitfalls"
    - **Wilcoxon with few seeds:** Cannot reach p < 0.25 with 3 seeds. Use
      `test="welch"` instead.
    - **p-value vs effect size:** Statistical significance does not imply
      practical significance. Check `effect_size` alongside `p_corrected`.
    - **Single seed:** NaN p-value → not significant. Always use multiple seeds
      for meaningful comparisons.

## See also

- [Comparing methods](compare.md): the `compare` API
- [API Reference: benchmark](../reference/benchmark.md)
