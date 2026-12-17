# LLM evaluation

!!! note "Requires the `eval` extra"
    LLM evaluation (`compare_scores`, `llm_judge`) is part of mushin's optional
    evaluation layer, installed with `pip install "mushin-py[eval]"`. See
    [Installation](../install.md#optional-extras).

!!! warning "`compare_llms` is deprecated in 0.22 and removed in 0.23"
    `compare_llms` ran your systems as well as comparing them, and from 0.23
    mushin keeps only the comparison: score each item yourself, as the
    Quickstart below does, and pass the scores to `compare_scores`, which runs
    the same tests, corrections and item-level bootstrap. Its `System`,
    `Metric` and `Example` aliases go with it; `compare_scores` and
    `llm_judge` stay. [Moving off `compare_llms`](#moving-off-compare_llms)
    gives the replacement for each of its arguments.

The "vibes eval" problem: it's common to eyeball a handful of outputs and
declare a new prompt or model "better", but that impression may be pure
sampling noise. Run each system across reproducible stochastic seeds, score
every item, and `mushin.llm.compare_scores` reports pairwise significance
across the seeds (Holm-corrected by default; pass `correction=` for Bonferroni,
Benjamini–Hochberg FDR, or none) and across the items. The same statistical
spine that powers `mushin.benchmark.compare` for torch models works here; you
bring the systems, data, and metric.

> **Prefer to follow along?** [Notebook 05: LLM evaluation](../notebooks/05_llm_eval.ipynb)
> runs a full example with outputs and a per-seed score plot.

## Quickstart

```python
--8<--
examples/compare_llms_demo.py:systems
--8<--
```

Each system is a callable `system(inputs, seed) -> outputs`. The seed is
passed so each system can wire it to its own sampling parameter (provider
`seed` param, local RNG, temperature). Run each one once per seed, score every
output, and compare the scores:

```python
--8<--
examples/compare_llms_demo.py:scores
--8<--
```

A system's scores are one row per seed and one score per item, and every
system scores the same items in the same order: item *i* of one system is
paired with item *i* of the others. mushin manages no concurrency or rate
limiting; the loop that calls your systems does.

## Moving off `compare_llms`

`compare_llms(systems, data, metric, seeds)` ran the Quickstart's loop for you
and compared the scores as `compare_scores` does, with the same tests,
corrections and item-level bootstrap: `run(data)` in
[`examples/compare_llms_demo.py`](https://github.com/martinez-hub/mushin/blob/main/examples/compare_llms_demo.py)
makes the Quickstart's comparison through `compare_llms`, and the test suite
checks that the two agree. The loop differs from it in four ways:

- `compare_scores` numbers the runs `0, 1, ...` on its `seed` axis, where
  `compare_llms` labelled them with your seeds; `run_with_scores` relabels
  them with `result.data.assign_coords(seed=list(SEEDS))`.
- `compare_scores` averages a system's item scores with NumPy, where
  `compare_llms` summed them in order, so a mean can differ in its last
  digit.
- `compare_llms` checked its arguments before it called a system: the test and
  correction names, one `clusters=` label per item, and no seed given twice (a
  repeated seed is the same trial, not another sample). `compare_scores`
  checks its own when you call it, after the systems have run, and cannot
  see your seeds. Keep the scores apart from the comparison, as `score_items`
  does, or save them, so a mistake in the comparison costs no calls; and give
  each seed once.
- `compare_llms` passed each output and reference through JSON before the
  metric saw them, so a tuple became a list and a dict's integer keys became
  strings. The loop hands your metric what the system returned; convert there
  if your metric relied on that.

Each of its other arguments has a replacement:

| `compare_llms` took | in its place |
| --- | --- |
| `metric=`, a callable | call it on each output and its reference in the loop, as the Quickstart calls `exact_match` |
| `metric=llm_judge(...)` | the same, passing the trial's seed, `judge(output, reference, seed=seed)`, as `compare_llms` did, so a stochastic judge is tied to the trial |
| `metric=`, a dict of metrics | one `compare_scores` call per metric, with `metric_name=` naming it |
| `metric=`, a torchmetrics metric | a sweep whose task returns it ([below](#a-metric-with-no-per-item-scores)); `compare_llms` gave it no item statistics either |
| `test=`, `alpha=`, `correction=`, `item_bootstrap=`, `clusters=` | the same arguments of `compare_scores` |
| a hydra-zen config as a system | `hydra_zen.instantiate` it once, before the loop, as `compare_llms` did |
| `cache=` | keep each system's outputs yourself (a JSON file per system and seed, say) and score from them, or use your harness's cache |

### A metric with no per-item scores

A corpus-level metric (corpus BLEU, a torchmetrics error rate over the whole
run) scores a run at once, so there are no per-item scores for
`compare_scores`, and `compare_llms` gave it only the seed-axis test (its item
columns were `NaN`). Run the systems as a mushin sweep over `method` and
`seed` whose task returns the metric, and compare the methods with
`compare_methods` on the dataset the sweep returns:

```python
--8<--
examples/compare_llms_demo.py:corpus
--8<--
```

That gives the seed-axis columns `compare_llms` gave for such a metric, which
the test suite checks too. The sweep records each cell's result as it
finishes, so running it again with `resume=True` runs only the cells a
previous run did not finish.

## Seeds and stochasticity

Each `(system, seed)` pair is one "trial": one row of a system's scores.
mushin means the row into a single score for that trial, and the variance
**across seeds** is what the significance test operates on.

A deterministic system (same output for every seed) produces zero
within-system variance. Two such systems have no seed variance to test, so
their comparison is masked (**not** significant) rather than a false positive.
A deterministic system against a stochastic one is tested on the stochastic
one's seed variance. That is exactly the same behavior as the torch path (see
[Methods constant across seeds](statistics.md#methods-constant-across-seeds)).

!!! danger "Seeds alone answer the *smaller* question"
    Seed variance is decoding/judge noise. It says nothing about the **eval set**,
    which is itself a sample, and "would this hold on a different 200 prompts?"
    is usually both the question you care about and the far larger uncertainty.
    A worked case in this repo's tests has a seed SD of `0.001` against an item
    SD of `1.0` (~1000x): the seed test returns `p = 5e-15` for a difference
    whose item-level interval straddles 0 (`item_p = 0.22`, i.e. ~11% of
    resampled eval sets reverse the winner).

    That is why `compare_scores` also runs a **paired item-level bootstrap** and
    puts it in the same table; see [Item-level uncertainty](#item-level-uncertainty).
    Read both. A seed-significant result whose item interval straddles 0 is not
    a result you should report.

More seeds (`SEEDS = range(10)` in the Quickstart) narrow the confidence interval, so prefer more when you can afford
them; how many you need depends on the effect size and the seed-to-seed
variance, not on a fixed threshold. What a given seed count can rule out is
fixed, though: the parametric tests (`welch`, the default, and `ttest_rel`) can
reach `alpha` at 3 seeds, while the rank tests have a floor below which no
effect size reaches it. `wilcoxon` needs 6 seeds and `mannwhitney` 4 for two
systems, because a paired Wilcoxon bottoms out at p = 0.25 over 3 seeds; with
more systems the default Holm correction raises the floor (7 Wilcoxon seeds for
3 systems, 8 for 4; see
[Understanding the statistics](statistics.md#underpowered-test-warning)).
`compare_scores` warns when the test you chose cannot reach `alpha` for the system
pairs it corrects over (the warning comes from `compare_methods` and calls them
method pairs, as the comparisons table calls systems `method_a` and
`method_b`).

!!! warning "Paired tests need a *shared* per-seed random effect"
    `wilcoxon`/`ttest_rel` pair trial *k* of one system with trial *k* of the
    other. That pairing is only meaningful when seed *k* induces a shared
    random effect across systems (e.g. both score the same seed-*k* data
    subsample). For independent systems whose seed only drives their own
    sampling (the typical API-backed setup), the trials are uncorrelated and
    the pairing assumption does not hold; stick with the default `welch`.

## Item-level uncertainty

Alongside the seed-based test, `compare_scores` resamples the **eval items** with
replacement (a paired bootstrap, Koehn 2004) and reports five extra columns on
`result.comparisons`:

| column | meaning |
| --- | --- |
| `item_diff` | mean per-item difference (seed-averaged) |
| `item_ci_low` / `item_ci_high` | bootstrap CI on that difference (per-comparison, **not** simultaneous) |
| `item_p` | two-sided bootstrap p-value, per comparison |
| `item_p_corrected` | the same p-value under the `correction=` you chose |

Comparing three systems gives three pairs on *both* axes, so `item_p` needs the
same multiplicity correction as `p_value`. Use `item_p_corrected` next to
`p_corrected`: mixing a corrected seed p with a raw item p understates one of
the two risks. With a single comparison the two columns are equal.

```python
row = result.comparisons.iloc[0]
row["p_value"]  # decoding noise only
row["item_ci_low"], row["item_ci_high"]  # would other prompts agree?
```

Two caveats worth knowing:

- **Only for per-item scores.** A corpus-level metric exposes only an
  aggregate, and scoring it per example would change what it means (corpus
  BLEU is not the mean of sentence BLEU); compare it across seeds alone, as
  [A metric with no per-item scores](#a-metric-with-no-per-item-scores) does.
- **It does not rescue two deterministic systems.** Item variance exists at
  temperature 0, so the bootstrap still answers the eval-set question there,
  but the seed-based columns of their pair remain masked.

Pass `item_bootstrap=0` to skip it, or a different resample count (default
`10_000`). The interval's bounds are resampled differences: the order
statistics past the resamples that `item_p` allows in each tail, so the
interval excludes 0 exactly when `item_p` is below `alpha`. (Per-item
differences that are all float32 rounding read as no difference: `item_p` 1,
with a zero-width interval at the observed difference.) The smallest
`item_p` that `item_bootstrap` resamples can give is
`2 / (item_bootstrap + 1)`, so a count that cannot go below `alpha` (fewer
than 40 at `alpha=0.05`) raises a `ValueError` before anything runs.

### Grouped items need `clusters=`

Eval items are often **not independent**: several questions about one passage,
several prompts from one document. Those items share whatever makes their source
easy or hard, so resampling them individually treats correlated observations as
independent and reports an interval that is too narrow.

Pass a per-item group label and the bootstrap resamples **whole groups** instead:

```python
result = compare_scores(scores, clusters=passage_id_per_item)
```

In this repo's tests (25 groups of 8, true difference 0), ignoring the grouping
covers a nominal 95% interval only about half the time; clustering restores it to
~93% and widens the interval roughly 3x. If your items are genuinely independent,
omit it; with one item per group the two paths are numerically identical.

!!! warning "Few clusters are still unreliable"
    The correction fixes the *unit* of resampling, not the sample size. With a
    handful of groups the interval is still miscalibrated, measured ~53%
    false-positive rate at 2 clusters and ~15% at 5, against a nominal 5%. What
    counts is the number of **groups**, not items: a 500-item eval set with 4
    passages is a 4-sample problem. `mushin` warns below ~20 groups. NaN or
    `None` group labels are rejected outright, before any system runs, because
    an unlabelled item would otherwise be dropped from every resample while
    still counting toward the point estimate.

## Bring your own scores

If another harness already produced per-item results (inspect-ai, lm-eval-harness,
your own runner), pass them to `compare_scores` as they are, as the Quickstart
passes its own:

```python
from mushin.llm import compare_scores

result = compare_scores(
    {"gpt": gpt_per_item_scores, "claude": claude_per_item_scores},
    clusters=passage_id_per_item,  # optional
)
```

Each system maps to either a 1-D sequence of per-item scores (a single run: the
item-level columns are populated and the seed-based ones are masked, because one
run says nothing about decoding noise) or a 2-D `(n_seeds, n_items)` array, which
gives both dimensions. Systems must cover the same items in the same order; call
once per metric. Items are paired by position, except that scores given as a
pandas `Series` (or a `DataFrame`, runs by items) carry their items' labels:
two systems whose labels differ, or list the same items in another order,
raise a `ValueError`, so reindex one by the other's labels first
(`scores["b"].reindex(scores["a"].index)`). A system may be named by any
value, such as an integer id; the rows name it by `str()`.

Each score is a number (a bool counts as 0 or 1), or numeric text as a CSV
holds it (`"0.8"`), read with `float()`. Anything else, such as `None`, a
complex number, a timedelta or a bytearray, raises a `TypeError` naming the
system and the item, rather than being read as NaN, a real part, a count of
units or byte codes. A `np.longdouble` score is read as the nearest float64;
a finite one past float64's range raises an `OverflowError` naming the system
and the item, as `float(10**400)` raises one, and so does text `float()` reads
as infinite though it spells a finite number (`"1e400"`); text that spells an
infinity (`"inf"`) is refused with NaN, as before.

## Using another harness (Inspect AI)

You ran the same eval on two models with [Inspect AI](https://inspect.aisi.org.uk).
One scored 60%, the other 56.7%. **Should you switch?**

Inspect runs the evaluation and reports those headline numbers; it does not tell
you whether the gap is real. A gap can be luck in two ways, and mushin measures
both:

| the question | what could go wrong | where the evidence comes from |
| --- | --- | --- |
| Would a **re-run** agree? | models sample randomly, so the score wiggles run to run | Inspect's `--epochs` repeats |
| Would **other questions** agree? | you picked 50 questions; another 50 might rank them the other way | a bootstrap over the eval items |

A difference worth acting on has to survive both. The second is usually the
larger risk, and it is the one most harnesses never report.

See it work with no install and no eval run:

```bash
pip install "mushin-py[eval]"
python examples/inspect_ai_compare.py --demo
```

That runs two scenarios with **known ground truth** (two identical models, and
one genuinely better), so you can check the verdicts rather than trust them:

```
SCENARIO 1 — the two models are IDENTICAL  (any gap here is luck)
Mean score per model (recomputed from the per-sample scores):
   gpt-4                             50.8%  (5 epoch(s))
   claude-3-5                        46.0%  (5 epoch(s))

gpt-4 leads claude-3-5 by 4.8 points. Is that real?
   would a RE-RUN agree?          could be re-run noise (p=0.2484)
   would OTHER QUESTIONS agree?   NOT established (p=0.2560, 95% CI [-3.6, +13.2] points includes 0 — another question set could flip it)
   -> not a difference you can defend
```

On your own logs:

```bash
inspect eval theory_of_mind.py --model openai/gpt-4 --epochs 5
inspect eval theory_of_mind.py --model anthropic/claude-3-5-sonnet --epochs 5
python examples/inspect_ai_compare.py logs/*.eval
```

The two tools line up directly: an Inspect **sample** is a mushin **item**, and
an Inspect **epoch** is a mushin **run**, so `--epochs 5` gives both dimensions.

!!! warning "Match questions by id, not position"
    The comparison pairs question *i* of one model with question *i* of the
    other. Two Inspect logs can list their samples in different orders (retries,
    parallelism, a shuffled dataset), so matching positionally would compare
    "capital of France" against "solve this integral" and report a confident,
    meaningless answer. `scores_from_logs` matches on `sample.id` and raises if
    the models did not answer the same questions. Do the same in any adapter you
    write.

    Ids alone are not enough, though: Inspect numbers samples `1..N` *within a
    task*, so logs from two different tasks have colliding ids that pair up
    perfectly and mean nothing. `scores_from_logs` also refuses logs whose
    `eval.task` differs.

[`examples/inspect_ai_compare.py`](https://github.com/martinez-hub/mushin/blob/main/examples/inspect_ai_compare.py)
carries the adapter, about 70 lines to copy. mushin takes no Inspect AI
dependency, so the adapter does not ship as an import. It also converts Inspect's `"C"`/`"I"`
verdicts. If your questions are grouped (several per passage), pass the group ids as
`clusters=` (see [Grouped items](#grouped-items-need-clusters)). It is positional
against the item axis, which is the **sorted question-id order** that
`scores_from_logs` returns as its second value; build the labels from that list,
not from the log order.

## `llm_judge`

Turn a judge LLM into a pointwise metric. You supply the judge callable
`judge(prompt, seed) -> reply` (wrapping any provider/local model); mushin
handles the prompt template, seed passing, and reply parsing:

```python
from mushin.llm import llm_judge


def my_judge(prompt, seed):
    # call your preferred provider here
    ...


judge = llm_judge(my_judge, rubric="Is this answer factually correct?")
score = judge(output, reference, seed=seed)  # in the scoring loop, per trial
```

Pass the trial's seed, as the Quickstart passes it to each system, so a
stochastic judge is reproducible per trial; without it the judge gets the
`seed=` given to `llm_judge` (0 by default) on every trial.

The default template asks the judge to "Reply with `yes` or `no`, or
`score: <a number from 0 to 1>`. A reply read by its verdict or leading number
is refused if it mentions a score in any other form. One read by its labels is
refused unless every mention states the score read." The default `parse` reads
the reply by a small, fixed grammar. The reply is stripped and its line breaks
(`\r\n`, `\r`, a Unicode line separator) read as `\n`; then the first of these
rules that applies decides:

1. **JSON.** The whole reply, optionally in one code fence (three backticks,
   or three backticks and `json`, on the line before it, and three on the line
   after), is one JSON object (read as `json.loads` with `strict=False` does). A top-level key equal to `score` ignoring case
   (`Score`, `SCORE`; not `accuracy_score`, nor a `score` nested in another
   key) holds a JSON number, or a string the number grammar below reads whole
   (`"8/10"`): that is the score (`{"score": 0.7, "reason": "..."}` reads
   0.7). Two such keys must agree. Any other
   JSON-object reply is refused: one with no such key, one that states its
   `score` key twice, one whose `score` is not one number.
2. **Labels.** A label is `score` not preceded by a letter or digit
   (`final_score:` counts; `subscore:` does not), then optional `*`, `_` or
   `` ` `` marks and blanks, then `:`, `=`, or their fullwidth forms `：`, `＝`
   (`Score: 0.8`, `**Score**: 0.8`, `score = 0.8` read 0.8). Its value,
   after whitespace, is a number by the grammar, optionally wrapped once in
   `()`, `[]`, quotes (straight or curly) or the same run of marks on both
   sides (`score: (0.8)`, `score: "0.8"`, `score: **0.8**` read 0.8). A label
   counts only outside braces: inside them it is a mention (below), so
   `No. The candidate wrote {score: 0.9}.` and `{score: 0.6}` are refused.
   Braces are counted outside backtick code spans and fences, and an escaped
   one (`\{`, `\}`) is not counted, so a stray brace in code or in LaTeX
   leaves the labels after it read (`` `function f() {` `` then `Score: 0.6`
   reads 0.6); an unclosed `{` elsewhere makes every label after it a
   mention. If any label's value is
   not one readable number, the reply is refused (`score: high`,
   `**Score:** 0.8`, whose `**` closes nothing). If all labels agree (the same
   value, or the same float: `1/3` and `0.3333333333333333`), that is the
   score; labels that differ are refused.
3. **Verdict.** The first word, after optional marks, is `yes` or `no`, a
   whole word: 1.0 or 0.0, whatever follows (`No. The date is wrong.` reads
   0.0), unless it mentions a score (below): `No. A score of 1 would need a
   citation.` is refused.
4. **Leading number.** The reply opens with a number by the grammar: that is
   the score (`0.8 because it is mostly right` reads 0.8). A bare integer
   followed by more text is refused as more likely a count (`0 issues found`,
   `1. The answer...`).
5. **Anything else is refused**, with a message that gives these formats.

A **number** is an optional sign (`+`, `-`, `−`), digits with an optional
point or a point then digits (`0.8`, `.5`, `1.`; any script's decimal digits,
`０.８`, `٠.٨`), and an optional exponent (`1e-3`), then optionally `/N`, `%`
or `out of N`, blanks allowed around each (`8/10`, `8 / 10`, `80%`,
`80 percent`, `8 out of 10`), which is divided out. It is read exactly, never
in part: it is refused when it runs on, that is when it is followed

- by characters other than whitespace and then a digit (`0,8`, `0.5.3`,
  `8/10/2`, `1_000`, a superscript: `0.9²`);
- by an `e` and a sign or a digit, blanks before it or not (`1e-`, `0.8 E5`);
- by blanks and a number (`0.5 0.9`, `1 000`);
- by a range: a dash, `to` or `or` and a number (`0.8 - 0.9`, `0.7 to 0.8`),
  or a dash that ends its line (`0.8 -` with `0.9` on the next), though a
  list item on the next line is not one (`0.9` then `- 2 issues` reads 0.9);
- by a list: `,` or `;` and a number that ends its line or that another such
  pair follows (`0.5, 0.6`; `0.8, 2 minor issues` reads 0.8);
- by an operator (`x`, `×`, `*`, `+`, `=`) and a number (`0.5 x 2`,
  `8/10 = 0.8`; `8/10` reads 0.8);
- by `of` and a number (`1 of 5`, perhaps a rank), or by `out of` and no
  number it reads (`1 out of ten`).

The score must lie in [0, 1].

The **scale rule**: a reply that names a range other than 0 to 1 (`a 1-10
scale`, `a 1 to 10 scale`, `a scale of 10` or `a 10-point scale`, read as 1 to
10, `a scale from 1 to 10`, `scale: 1-10`, `Scale used: 1-10`, or before a
label's colon, `Score (1-10):`; a JSON key or string counts, as in
`{"score": 1, "scale": "1-10"}`) may give its score on that scale. A score
with no `/N`, `%` or `out of N` that lies inside that range is refused
(`On a 1-10 scale, score: 1`). One outside it is read (`On a 1-10 scale,
score: 0.8` reads 0.8), as is one that carries its scale (`On a 1-10 scale,
score: 8/10` reads 0.8) and any score beside a 0-1 scale.

Nothing else is read, but a score the reply mentions in another form must
not contradict the score read. A reply read by its verdict or leading number
is refused if it mentions a score in any other form. One read by its labels is
refused unless every mention states the score read. A **mention** is:

- the word `score` (not preceded by a letter or digit) with a number after it
  on its line, not as a label: `score 0.9`, `a score of 1`, `the score is
  0.8`, `Score (1-10): 2`;
- a `<score>...</score>` element;
- a Markdown heading that ends in `score` (`### Score`) over a line that
  opens with a number;
- a label inside braces.

A mention's number is read by the same grammar, and one that does not read
(the `1-10` of `Score (1-10): 2`, a run-on number) counts as a different
score. A reply read by its verdict (rule 3) or its leading number (rule 4) is
refused beside any mention, even one that states the same score: `Yes, score
0.2`, `Yes. I give it a score of 1.`, `Yes.` over `### Score` and `0`, and
`No. A score of 1 would need a citation.` are refused. A reply read by its
labels is refused beside a mention that states another score
(`Score: 0.4` then `Overall, the score is 0.9.`, or `Score: 0.4` then
`<score>0.9</score>`), and
read beside one that states the same (`Score: 0.8` then `the score is 0.8.`
reads 0.8). A whole JSON reply (rule 1) is not checked. A judge prompted with
the default template should reply in one of the forms above; pass your own
`parse=` for another reply format or scale.

See [API Reference: llm](../reference/llm.md) for the full signature.

## Pitfalls

- **Deterministic / seed-ignoring systems → false significance.** If a system
  ignores the seed (temperature 0, or an API call with no seed param), its
  scores are identical across all seeds: duplicated points, not independent
  samples. Two such systems with different means would otherwise get a tiny
  p-value (false significance), so their comparison is masked, and
  `compare_scores` **warns** when a system scored the same on all seeds.
  Against a system that varies, a seed-ignoring one is still tested, but that
  test measures only the other system's seed variance. Wire the seed to sampling
  (temperature, a provider seed) to get real variance, or treat that system's
  score as a single point estimate rather than a distribution.
- **Too few seeds for the chosen test.** The rank tests can't reach p < 0.05
  below their floor (`wilcoxon` needs 6 seeds and `mannwhitney` 4 for two
  systems, more under Holm for more systems; a paired Wilcoxon bottoms out at
  p = 0.25 over 3 seeds); `compare_scores` warns when the test you picked cannot
  reach `alpha` for the system pairs it corrects over. The parametric
  tests (`welch`, the default, and `ttest_rel`) can reach `alpha` at 3 seeds,
  but how many seeds you actually need depends on the effect size and the
  seed-to-seed variance.
- **Wrong output length.** A system must return one output per input, in
  order. The Quickstart's `zip(..., strict=True)` raises if it returns too
  many or too few, where a plain `zip` would pair outputs with the wrong
  references, or silently drop items.
- **Seeds must be unique.** Each seed is one trial; a repeated seed is the same
  `(system, seed)` trial, not an independent sample, so duplicates would
  understate variance and inflate significance. `compare_scores` sees only the
  rows you pass, so it cannot tell; use `range(n)` or check your seeds.
  (`compare_llms` refused a repeated seed with a `ValueError`.)
- **System names must stay distinct as labels.** The result's `method`
  coordinate holds what numpy makes of the names: it drops trailing NUL
  characters and turns names of mixed types into strings, so `"a"` and
  `"a\x00"`, or `1` and `"1"`, would be one system. `compare_scores` raises a
  `ValueError` naming them, as `compare_llms` did (before any system ran, and
  for battery keys that read the same as text, `1` and `"1"`).

## `compare_llms` (deprecated)

`compare_llms` still runs in 0.22, and warns. What follows is what it did,
for code that calls it until it moves to `compare_scores`
([Moving off `compare_llms`](#moving-off-compare_llms)).

### Metric options

#### Plain callable

A per-example scorer `(output, reference) -> float`. mushin means the
per-example scores into one value per `(system, seed)`. A score is a number (a
bool counts as 0 or 1), or holds exactly one, as a one-element list, array or
tensor. Text is not read as a number, even text that spells one: a scorer that
returns a judge's reply as it came (`"0.8"`) raises a `TypeError`, so convert
it with `float()` or parse it, as [`llm_judge`](#llm_judge)'s `parse`
does. A `np.longdouble` is read as the nearest float64, and a finite number
past float64's range raises an `OverflowError` rather than scoring as
infinity.

```python
def exact_match(output, reference):
    return float(output.strip() == reference.strip())


result = compare_llms(systems, data, metric=exact_match, seeds=range(5))
```

#### torchmetrics text metrics

Pass any `torchmetrics.Metric` object. mushin calls `metric.update(outputs,
references)` with the full batch then `metric.compute()`, resetting between
`(system, seed)` pairs. The error-rate metrics, which take flat string lists,
plug in directly:

```python
from torchmetrics.text import CharErrorRate, WordErrorRate

result = compare_llms(
    systems,
    data,  # each example's `reference` is a plain string
    metric={"wer": WordErrorRate(), "cer": CharErrorRate()},
    seeds=range(5),
)
```

A metric whose `compute()` returns a **dict** (e.g. `SQuAD` → `exact_match`,
`f1`) expands into one data variable per key. In a **named battery**
(`metric={"squad": SQuAD()}`) each key is prefixed with your name →
`squad_exact_match`, `squad_f1`; a **single bare metric** (`metric=SQuAD()`)
keeps the raw subkeys → `exact_match`, `f1`. A metric value that is a
**per-example sequence/tensor** (e.g. `BERTScore`'s per-prediction
`precision`/`recall`/`f1`) is averaged over the examples to a single trial score.
Each value it holds must be a number, as a plain callable's score must; text,
`None` or a complex value raises a `TypeError` naming the metric.

!!! warning "Shape `output`/`reference` to the metric"
    mushin passes your raw `output`s and `reference`s straight to
    `metric.update(outputs, references)`; it does **not** reshape them. Each
    torchmetrics text metric expects a specific shape, so shape your example
    `reference` (and `output`) accordingly:

    | metric | `output` | `reference` (per example) |
    |---|---|---|
    | `WordErrorRate`, `CharErrorRate`, `MatchErrorRate` | `str` | `str` |
    | `BLEUScore`, `SacreBLEUScore`, `CHRFScore` | `str` | **`list[str]`** (one or more references) |
    | `SQuAD` | `{"prediction_text": str, "id": str}` | `{"answers": {...}, "id": str}` |

    Passing a plain `str` reference to `BLEUScore` does **not** error but scores
    wrong; passing plain strings to `SQuAD` raises. If a metric doesn't fit this
    `(output, reference)` shape, wrap it in a plain `Callable[[output,
    reference], float]` instead.

!!! note "Extra deps"
    Some torchmetrics text metrics need optional packages. `WordErrorRate`,
    `CharErrorRate`, `BLEUScore`, and `SQuAD` work without extras.
    `ROUGEScore` needs `nltk` (`uv add nltk`) for its default `rougeLsum` key
    and for `use_stemmer=True`; `ROUGEScore(rouge_keys=("rouge1", "rouge2",
    "rougeL"))` does without. `rougeLsum` also needs NLTK's sentence
    tokenizer, which torchmetrics downloads on first use; on a machine
    without internet, download it beforehand (`nltk.download("punkt_tab")`
    for current torchmetrics releases).

#### A battery of metrics

Pass a `dict[str, Metric]` to score with multiple metrics at once; each
becomes its own data variable in the result:

```python
result = compare_llms(
    systems,
    data,
    metric={"exact": exact_match, "wer": WordErrorRate()},
    seeds=range(5),
)
```

### Hydra-zen system configs

Systems can be hydra-zen configs (`builds(...)` output) instead of raw
callables. mushin instantiates each system **once** before the seed loop, so a
heavy local model loads a single time and is reused across all seeds:

```python
from hydra_zen import builds
from mushin.llm import compare_llms

HFGeneratorConf = builds(
    MyHFGenerator,  # your class wrapping HF from_pretrained
    model_name="mistralai/Mistral-7B-v0.1",
    device_map="auto",  # shard across CPU/GPU automatically
    torch_dtype="float16",
)

result = compare_llms(
    systems={"mistral": HFGeneratorConf, "baseline": baseline_system},
    data=eval_data,
    metric=exact_match,
    seeds=range(5),
)
```

mushin delegates the actual device placement and loading to the loader class;
it only `instantiate`s and calls it. API systems simply omit device fields.

### Output cache

Pass `cache=<dir>` to enable an on-disk output cache. mushin stores system
outputs keyed by `(system_name, seed, sha256(input))` in JSONL files.
Subsequent runs replay cached outputs without calling the system, essential
for resuming after failures or re-scoring with a different metric:

```python
result = compare_llms(
    systems,
    data,
    metric=exact_match,
    seeds=range(5),
    cache="./eval_cache",
)
```

The cache stores **outputs only** (not metric scores) so you can freely change
the metric and re-run without re-calling the systems.

Each system's outputs go in a directory of their own, named by a slug of the
system's name and 8 hex digits of its hash, which holds a `system.json` naming
the system. Two names can share that directory name (about one pair in 4e9),
so a system finding another's name there uses a directory named by its full
hash instead, and never replays the other's outputs. A directory an older
mushin wrote, which has no `system.json`, is read and written as before.

A line of the cache that cannot be read (a write cut off by a crash, or an
edit) is skipped, with one warning per file naming it and how many lines it
skipped, and an input whose output was only on such a line is sent to the
system again. Under `-W error` the warning is logged on the `mushin` logger
instead of raised.

!!! warning "The cache cannot see inside your system"
    The key is the *dict name* plus seed and input; nothing about what the
    callable actually does. If you change the model, prompt template, or
    decoding parameters behind a name and reuse the same `cache=` dir, the old
    outputs are replayed and your comparison is silently stale. Any change to
    a system means a fresh cache directory (or a new system name).

### Pitfalls of `compare_llms`

- **Metric output names must not collide.** In a battery, a dict-returning
  metric expands to `<name>_<subkey>`. If that collides with another entry (e.g.
  `{"squad": SQuAD(), "squad_f1": custom}` produces two `squad_f1`), it
  raises a `ValueError` rather than silently overwriting one score. Rename the
  battery key to disambiguate.
- **Cache keys and input types.** The cache key is a **type-preserving** hash of
  the input's content, so distinct inputs never collide: `{1: "x"}` vs
  `{"1": "x"}`, or a tuple vs a list, hash differently (plain JSON would
  conflate them). A numpy array or a torch tensor is keyed by its dtype, shape
  and every value (two images that differ in one pixel get two keys), a tensor
  subclass with its attributes too, and any other object, a numpy masked
  array included, by its pickle. An input that is none of these and cannot be
  pickled raises a `TypeError` naming it, before any system runs. A pickle
  can change with the library that makes it (a new pandas, say); a changed
  key is a cache miss, never another input's output. Strings and dicts of
  them key the same in every run, so prefer them for reliable cache hits.
- **Cached outputs must be JSON-serializable.** With `cache=`, system outputs
  are written as JSON; a non-serializable output (e.g. a custom object) raises a
  clear `TypeError`. Return strings or plain JSON-friendly values, or run
  without a cache.
- **Caching assumes per-input outputs.** On a partial cache hit, mushin calls
  the system on **only the missing inputs**, so a system's `output[i]` must
  depend solely on `input[i]` and the seed, not on which *other* inputs share
  the batch. This holds for the usual one-prompt-one-completion systems. If your
  system's per-item output depends on batch composition, don't use the cache.
  This also covers **duplicate inputs**: a compliant system returns the *same*
  output for the same `(input, seed)`, so the cache correctly serves one value
  for every occurrence. A system that returns *different* completions for
  repeated occurrences of one input under a single seed depends on
  occurrence/position (the same batch-composition dependence) so don't cache it
  (deduplicate the eval set, or run without a cache).

## See also

- [API Reference: llm](../reference/llm.md)
- [Comparing methods](compare.md): the torch equivalent
- [Understanding the statistics](statistics.md): tests, Holm correction, effect size
