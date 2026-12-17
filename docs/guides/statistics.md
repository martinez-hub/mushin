# Understanding the statistics

mushin's statistical comparison layer is designed to give you honest answers:
not just *which method scored higher on average*, but *whether that difference
is reliable* given the seed-to-seed variance of training.

## The tests

Pass `test=` to `compare`, `compare_methods` or `compare_scores` to select the pairwise significance test:

| `test=` | Underlying scipy call | Paired? | When to use |
|---|---|---|---|
| `"wilcoxon"` | `scipy.stats.wilcoxon`, exact with ties ([below](#ties-in-the-rank-tests)) | Yes | Default (`compare_scores` defaults to `welch`). Non-normal distributions, ordinal metrics. Needs 6+ seeds to reach `alpha=0.05` for two methods, more for more: see [below](#underpowered-test-warning) |
| `"ttest_rel"` | `scipy.stats.ttest_rel` | Yes | Paired t-test on the per-seed differences; assumes they are roughly normal |
| `"welch"` | `scipy.stats.ttest_ind(equal_var=False)` | No | Gaussian metrics, unequal variance; good general choice |
| `"ttest_ind"` | `scipy.stats.ttest_ind(equal_var=True)` | No | Independent t-test, equal variance assumed |
| `"mannwhitney"` | `scipy.stats.mannwhitneyu`, exact with ties ([below](#ties-in-the-rank-tests)) | No | Non-normal, independent samples |

**Paired vs independent:** Paired tests (`wilcoxon`, `ttest_rel`) compare
seed-matched values (seed 0 of method A vs seed 0 of method B). Use them when
the same seeds are used for both methods (the common case in mushin). Independent
tests (`welch`, `ttest_ind`, `mannwhitney`) treat the two groups as unrelated.

## The data it compares

`compare_methods` compares one score per method and seed: every data variable
of the dataset must have exactly the dims `method` and `seed`. A sweep over
another parameter as well (`lr`) gives a dataset with that dim too, which it
refuses with a `ValueError` naming the dim, even at size 1: read as more
seeds, each value of it would count as another sample and give a p-value
the seeds cannot support. Compare at one value of it (`ds.sel(lr=0.01)`, or a
loop over its values) or average over it (`ds.mean("lr")`) first.
`BenchmarkResult.summary()` refuses such a dataset too.

Each pair is compared on the seeds both its methods have a score on (not
NaN): its test, `mean_diff` and `effect_size` alike. A NaN score is a cell
that failed or was skipped, which `compare_methods` refuses unless you pass
`allow_incomplete=True`, or a metric that a seed's predictions leave
undefined, such as a correlation over constant predictions. The sweep keeps
no record of the second kind, so `compare_methods` warns of it, naming the
metric, the method and how many seeds it lacks: the pair is tested on fewer
seeds, and the NaN may mark the seed a method did worst on. A pair left with
fewer than two shared seeds is masked (NaN p-value, not significant).

### Ties in the rank tests

Scores tie often: accuracy on a small evaluation set, or a method that scores
the same on every seed. With a tie, scipy's `mannwhitneyu` takes its normal
approximation, which at a few seeds is far below the exact p-value: 0.22 for
`[0, 0]` against `[1, 2]`, where the scores are one of six equally likely
splits of the seeds and the exact p-value is 1/3. What scipy's `wilcoxon` does
with tied or zero differences depends on its version. So mushin computes both
tests' p-values itself where it can count every arrangement of the seeds: it
counts the rank statistic's distribution over every split of the pooled seeds
(`mannwhitney`) or every sign pattern of the nonzero differences (`wilcoxon`,
which drops a zero difference as scipy does), scoring a tie at its mid-rank.
That is the permutation test scipy recommends for small tied samples.
`mannwhitney` is exact up to 32 seeds a method and `wilcoxon` up to 50, tied or
not; past that both use scipy's normal approximation. No tie gives either test
a p-value below its floor at that number of seeds, the floor the
[underpowered-test warning](#underpowered-test-warning) reports.

## Holm–Bonferroni correction

When you compare K methods on M metrics, mushin runs K×(K-1)/2 pairwise tests
per metric. Without correction, running many tests inflates the probability of a
false positive. mushin applies the **Holm–Bonferroni step-down correction** per
metric: it sorts the raw p-values, then adjusts the significance threshold for
each test in proportion to how many tests remain. The corrected p-values are
stored in `result.comparisons["p_corrected"]`.

The family-wise error rate is controlled at your chosen `alpha` (default 0.05).
`alpha` is a significance level, strictly between 0 and 1: any other value
raises a `ValueError` before anything is computed (in `compare` and `Study`,
before any model runs or trains), and a value above 0.5, which reads like a
confidence level (0.95 for 95%), warns.

Pass `correction=` to `compare`/`compare_methods`/`compare_scores` to choose the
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
difference in units of standard deviations. `mean_diff` is `method_a` minus
`method_b`; under a paired test it is the mean of the per-seed differences,
the numerator of d<sub>z</sub>, so the two always share a sign:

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
for 4. The warning counts the pairs the correction adjusts, per metric: a pair
of two methods constant across seeds in one metric is masked there and leaves
that metric's family (see below), so the warning names the metrics it holds for
when it does not hold for all of them. When the pairs are what puts `alpha` out
of reach, it says so:

```
UserWarning: test='wilcoxon' cannot reach alpha=0.05 with 6 seeds over 3 method
pairs under correction='holm' (best-case p=0.03125, corrected 0.09375); use more
seeds, compare fewer methods, or a parametric test such as test='welch'.
```

`correction="fdr_bh"` and `correction="none"` leave the bar at `alpha`, so the
single-pair floor applies however many methods there are.

A pair is tested on the seeds both its methods have a score on, so where a
NaN score is left out (under `allow_incomplete=True`, say), the warning judges
each pair by its own seeds, not the grid's: a 6-seed grid with 3 cells
failed per method warns that Wilcoxon `cannot reach alpha=0.05 with 3 seeds a
pair (those both its methods have a score on)`.

## Methods constant across seeds

A method is constant on a metric when its scores agree to float32 rounding: a
peak-to-peak spread of at most 4 float32 epsilons of their largest magnitude
(all-equal infinities count too), or it has a score on fewer than two seeds.
A NaN score is left out: a cell that failed or was skipped (compared under
`allow_incomplete=True`), or a metric its predictions leave undefined, such
as a correlation over constant predictions.
The tolerance is relative, so a metric's units do not decide it. It is float32
rounding because metrics are mostly computed in float32 (torchmetrics), and a
GPU reduction can round a deterministic method's score differently from run to
run in its last bits.

- **A pair of two constant methods is masked**: `p_value`, `p_corrected` and
  `effect_size` are NaN, `significant` is False, and the pair is left out of
  the correction family. Neither has a sampling distribution, whether or not
  their scores match.
- **A constant method against a varying one is tested as usual.** The paired
  differences, or the other group, still vary, so the test measures the
  varying method's seed variance against the constant score: a model that
  scores AUROC 1.0 on every seed can be found better than one that varies.
  Under `welch` and `ttest_ind` the constant group enters as its mean with no
  spread, so Welch's test is then the one-sample t-test against that mean.
  `ttest_ind` assumes the two groups' variances are equal, which a constant
  method breaks: it then rejects a true null more often than `alpha` (about
  11% of the time at a nominal 5% over 3 seeds), so it warns and names
  `welch`, the test to use for such a pair. Against a constant method, read
  `mean_diff` rather than `effect_size`, which divides by the other method's
  spread alone and can run to the hundreds of thousands.
- **Two methods that vary but agree** to the same rounding at every seed get
  `p_value` 1.0 (two constant ones are masked, as above).
- A method constant in every metric warns that it `scored the same on all N
  seeds (to float32 rounding) in every metric`: it is deterministic or
  ignores the seed. The seeds it has a score on are counted, not the grid's
  (`all 4-5 seeds it has a score on`), and a method with a score on fewer
  than two seeds in a metric is warned of as such instead (`has a score on
  fewer than two seeds`), since that says nothing of the seed.

- **A method scoring `inf`** on every seed (a diverged loss) gets a NaN
  p-value from the t-tests, as scipy gives on such scores, which leaves the
  pair out of the correction family. A rank test (`wilcoxon`, `mannwhitney`)
  can still order it.

The tolerance is a threshold, so it has an edge. A method whose scores differ
by just over 4 epsilons on one seed counts as varying, and against a constant
method its test finds the two perfectly separated (a p-value near 0), where
just under it the pair is masked. Neither reading is wrong: the gap between the
means is real on every seed, and what changes is whether there is seed variance
to test it against. The edge matters for a metric near 0 computed by
cancellation from inputs near 1, such as ECE (per-bin accuracy minus
confidence) or a loss near 0. Its rounding is about one float32 epsilon in
absolute terms, which a tolerance relative to the score cannot see, so a method
that ignores the seed can test as varying there. No tolerance can tell rounding
from seed variance without knowing how a score was computed. If you know a
metric's resolution, round it to that before comparing:

```python
from mushin.benchmark import compare_methods

ds = result.data.copy()
ds["ece"] = ds["ece"].round(6)  # below 1e-6, ECE here is rounding
comparisons = compare_methods(ds, test="welch")
```

The item bootstrap of `compare_llms` and `compare_scores` judges its per-item
differences the same way, each against the size of the two scores it
subtracts: a difference that is only rounding reads as no difference, and one
item scored near 1e6 does not hide real differences on the others.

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
