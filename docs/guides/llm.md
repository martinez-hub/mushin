# LLM evaluation

!!! note "Requires the `eval` extra"
    LLM evaluation (`compare_llms`, `llm_judge`) is part of mushin's optional
    evaluation layer, installed with `pip install "mushin-py[eval]"`. See
    [Installation](../install.md#optional-extras).

The "vibes eval" problem: it's common to eyeball a handful of outputs and
declare a new prompt or model "better", but that impression may be pure
sampling noise. `mushin.llm.compare_llms` runs each system across
reproducible stochastic seeds, scores every `(system, seed)` pair with a
user-supplied metric, and reports pairwise significance (Holm-corrected by
default; pass `correction=` for Bonferroni, Benjamini–Hochberg FDR, or none). The
same statistical spine that powers `mushin.benchmark.compare` for torch
models works here; you just bring the systems, data, and metric.

> **Prefer to follow along?** [Notebook 05: LLM evaluation](../notebooks/05_llm_eval.ipynb)
> runs a full `compare_llms` example with outputs and a per-seed score plot.

## Quickstart

```python
--8<--
examples/compare_llms_demo.py:run
--8<--
```

`systems` maps a name to a callable `system(inputs, seed) -> outputs`. The
seed is passed so each system can wire it to its own sampling parameter
(provider `seed` param, local RNG, temperature). mushin manages no concurrency
or rate limiting; that's the system's responsibility.

## Seeds and stochasticity

Each `(system, seed)` pair is one "trial". mushin runs each system once per
seed and computes a single aggregate score (mean over examples) for that trial.
The variance **across seeds** is what the significance test operates on.

A deterministic system (same output for every seed) produces zero
within-system variance. mushin reports this as **not** significant rather than
producing a false positive. That is exactly the same behavior as the torch path.

!!! danger "Seeds alone answer the *smaller* question"
    Seed variance is decoding/judge noise. It says nothing about the **eval set**,
    which is itself a sample, and "would this hold on a different 200 prompts?"
    is usually both the question you care about and the far larger uncertainty.
    A worked case in this repo's tests has a seed SD of `0.001` against an item
    SD of `1.0` (~1000x): the seed test returns `p = 5e-15` for a difference
    whose item-level interval straddles 0 (`item_p = 0.23`, i.e. ~12% of
    resampled eval sets reverse the winner).

    That is why `compare_llms` also runs a **paired item-level bootstrap** and
    puts it in the same table; see [Item-level uncertainty](#item-level-uncertainty).
    Read both. A seed-significant result whose item interval straddles 0 is not
    a result you should report.

```python
result = compare_llms(
    {"gpt4": gpt4_system, "claude": claude_system},
    data=eval_data,
    metric=exact_match,
    seeds=range(10),  # 10 seeds → more power
    test="welch",
)
```

More seeds narrow the confidence interval, so prefer more when you can afford
them; how many you need depends on the effect size and the seed-to-seed
variance, not on a fixed threshold. What a given seed count can rule out is
fixed, though: the parametric tests (`welch`, the default, and `ttest_rel`) can
reach `alpha` at 3 seeds, while the rank tests have a floor below which no
effect size reaches it. `wilcoxon` needs 6 seeds and `mannwhitney` 4 for two
systems, because a paired Wilcoxon bottoms out at p = 0.25 over 3 seeds; with
more systems the default Holm correction raises the floor (7 Wilcoxon seeds for
3 systems, 8 for 4; see
[Understanding the statistics](statistics.md#underpowered-test-warning)).
`compare_llms` warns when the test you chose cannot reach `alpha` for the system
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

Alongside the seed-based test, `compare_llms` resamples the **eval items** with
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

- **Only for per-item metrics.** Plain callables (including `llm_judge`) are
  scored per example, so they get item statistics. torchmetrics metrics are
  `update(batch)` → `compute()` and expose only an aggregate, so their item
  columns are `NaN`; scoring them per example would change what the metric
  means (corpus BLEU is not the mean of sentence BLEU).
- **It does not rescue a deterministic system.** Item variance exists at
  temperature 0, so the bootstrap still answers the eval-set question there,
  but the seed-based columns remain masked.

Pass `item_bootstrap=0` to skip it, or a different resample count (default
`10_000`).

### Grouped items need `clusters=`

Eval items are often **not independent**: several questions about one passage,
several prompts from one document. Those items share whatever makes their source
easy or hard, so resampling them individually treats correlated observations as
independent and reports an interval that is too narrow.

Pass a per-item group label and the bootstrap resamples **whole groups** instead:

```python
result = compare_llms(..., clusters=passage_id_per_item)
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
    passages is a 4-sample problem. `mushin` warns below ~20 groups. NaN group
    labels are rejected outright, because an unlabelled item would otherwise be
    dropped from every resample while still counting toward the point estimate.

## Bring your own scores

If another harness already produced per-item results (inspect-ai, lm-eval-harness,
your own runner), you do not have to hand mushin your execution loop to get the
analysis:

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
once per metric.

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
   gpt-4        50.8%  (5 epoch(s))
   claude-3-5   46.0%  (5 epoch(s))

gpt-4 leads claude-3-5 by 4.8 points. Is that real?
   would a RE-RUN agree?          could be re-run noise (p=0.2484)
   would OTHER QUESTIONS agree?   NOT established (p=0.2560, 95% CI [-3.6, +13.2] points includes 0)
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

## Metric options

### Plain callable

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

### torchmetrics text metrics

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
    `CharErrorRate`, `BLEUScore`, and `SQuAD` work without extras. `ROUGEScore`
    needs `nltk`; install it separately (`uv add nltk`) and run
    `nltk.download("punkt")` before use.

### A battery of metrics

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

### `llm_judge`

Turn a judge LLM into a pointwise metric. You supply the judge callable
`judge(prompt, seed) -> reply` (wrapping any provider/local model); mushin
handles the prompt template, seed passing, and reply parsing:

```python
from mushin.llm import llm_judge


def my_judge(prompt, seed):
    # call your preferred provider here
    ...


metric = llm_judge(my_judge, rubric="Is this answer factually correct?")
result = compare_llms(systems, data, metric=metric, seeds=range(5))
```

The judge is asked to reply `yes`/`no` or `score: <0-1>`. The default `parse`
reads every score the reply states, in every form it states one (a `score: X`
label, a `<score>X</score>` element, a `### Score` heading, or the `score` of
a reply that is one JSON object), and reads the reply when they all agree;
else a leading `yes`/`no`, else a leading number. `X` may be written `0.8`, `.5`, `1e-3`,
`8/10`, `8 out of 10`, `8 (out of 10)`, `80%` or `80 percent`, and must lie in
[0, 1]. Its digits may be any script's decimal digits (`０.８`, `٠.٨`), a
fullwidth full stop or an Arabic decimal separator between two of them is a
point (`٠٫٨`), and a minus sign (`−`), a fullwidth hyphen-minus or a fullwidth
plus sign directly before a digit reads as `-` or `+`. It may be wrapped once
in quotes (straight or curly), guillemets, parentheses, brackets or angle
brackets (`score: "0.8"`, `score: “0.8”`, `score: «0.8»`, `score: (0.8)`,
`score: <0.8>`). Markdown emphasis around the label or the number is skipped
(`**Score:** 0.8`, `` score: `0.8` ``, `**(0.8)**`), the label's colon or
equals sign may be fullwidth (`score：0.8`), and a label may follow an
underscore (`final_score: 0.8`) but not a letter or digit (`subscore:` is not
a label). An equation whose sides agree states one score
(`Score: 8/10 = 0.8` reads 0.8, as does `Score: 1/3 = 0.3333333333333333`,
whose sides are the same float); one whose sides differ is refused, a rounded
side among them (`Score: 5/6 = 0.83`: write `5/6` alone). A label may
name its scale before the colon: `Score (0-1): 0.75` reads 0.75,
`Score out of 10: 7` reads 0.7, and another range (`Score (1-10): 7`) is a
scale the reply names, as below.
A Markdown heading `### Score` is read by the number on the next line; a bare
integer there is read only when it ends its clause (`1`, `1.`,
`1 - fully correct`), since `1 issue found` is a count.

A `score` with no colon, or followed by `is` or `of`, is a label too when its
line states nothing else: an optional lead, the label, the number, and then
only closing punctuation or Markdown marks. The lead is any of `yes`, `no`,
`overall`, `final`, `in summary`, an article (`a`, `an`, `the`) or a
possessive (`my`, `our`, `your`, `his`, `her`, `its`, `their`), each with its
punctuation and marks: `yes, score 0.2`, `the score is 0.8`,
`Overall, the score is 0.8.` and `My final score is 0.8.` read, so a hedged
reply's number is read rather than its verdict. With any other text on its
line it is prose and is not read: in
`No, the answer does not deserve a score of 1.`,
`No. A score of 1, however, would require a citation.` and `Score: 0.8`
followed by `Accuracy score 1, style score 0.6`, the verdict or the labelled
score is the reply's, and `score 0.8 because it is good` is refused;
`a high score` states none.

A reply that is one JSON object, whole, as a JSON-mode judge writes it (in a
code fence or not), states the score of its top-level `score` key, in any case
(`Score`, `SCORE`, but not `accuracy_score`): a number, or a string holding
one number. Its other keys (its reasons) are not read:
`{"score": 0.7, "reason": "A score of 1 would need..."}` reads 0.7. A `score`
nested in another key scores a part, and is not read either, so a reply whose
only `score` is nested (`{"criteria": [{"score": 1}], "overall_score": 0.4}`)
is refused. Two top-level keys must agree (`{"score": 0.8, "Score": 0.9}` is
refused), and a JSON object that states its `score` key twice is refused. Its
keys and strings, at any depth, may name a scale as prose does (below):
`{"score": 1, "scale": "1-10"}` names a 1-10 scale, as `Scale used: 1-10`
does, and is refused. The reply is read leniently about line breaks, as
json's `strict=False` is about control characters: a Unicode line separator,
a form feed or a vertical tab, between tokens or in a string, is read as a
space.

Any other `{...}` in a reply, JSON or not, quotes something: the candidate's
output, the reference, a dict or a code block. It is neither a statement of
the judge's nor read for labels or scales, and a quoted key (`"score": 0.9`)
is never a label. So `No. The prediction {"label": "POSITIVE", "score": 0.99}
is wrong.` reads 0.0, from its verdict, and a JSON object beside other text
states nothing, even when the judge wrote it as its own:
`{"score": 0.4}` then `<score>0.9</score>` reads 0.9, and two JSON objects (a
judge that corrects itself) are refused, since the reply then states no
score. A reply that is one brace block and not JSON quotes nothing, and is
read as text: `{score: 0.6}` reads 0.6, where `No. Its config is {score: 1}`
reads 0.0.

A `<score>...</score>` element states the one number it holds when it stands
alone on its lines: nothing but blanks and Markdown marks shares its first and
last line (`<score>0.8</score>`, `**<score>0.8</score>**`, or
`<reasoning>...</reasoning>` then `<score>0.8</score>` on the next line). In a
line of other text it quotes something, as a `{...}` does:
`No. The prediction <score>0.9</score> is wrong.` reads 0.0, and a reply of
one line, `<reasoning>...</reasoning><score>0.8</score>`, is refused. Every
statement of the reply counts the same, wherever it is: `<score>0.4</score>`
then `Overall, the score is 0.9.` states two scores and is refused. Any line
break, a Windows `\r\n`, a lone `\r` or a Unicode line separator, ends a line
as `\n` does.

A scale the reply names (on any line, before or after its score, or in a
label's header), stated with numbers other than 0 to 1 (`a 1-10 scale`,
`a scale from 1 to 10`, `Score (1-10):`, or its top alone, `a scale of 10` or
`a 10-point scale`, read as 1 to the top), puts a bare number inside it in
doubt: such a number may be a score on that scale, not on 0 to 1, so the
reply is refused, whatever else it states (`On a 1-10 scale, score: 1`;
`Score (1-10): 8` then `Score: 0.8`; `{"score": 1, "reason": "Poor on a 1-10
scale."}`). A number outside the
range cannot be on that scale and is read (`0.8` beside a 1-10 scale), as is
a score that carries its scale (`8/10`, `8 out of 10`, `80%`) and any score
beside a 0-1 scale (`0.8 (on a 0-1 scale)`), as the prompt asks for
`score: <0-1>`. The word alone names no scale
(`the scale of the issue is small. score: 0.3` reads 0.3).

A reply it cannot read as exactly one score raises a `ValueError` rather than
being scored in part or guessed at:

- a number that runs on into more of one, or that a second number follows:
  followed by a digit (a superscript too: `0.9²`), by punctuation and a digit
  (`0,8`, `0.5.3`, `1:2`), by blanks and a number (`0.5 0.9`, `1 000`), by a
  slash, a range or `to`/`or` and a number (`8 / 10 / 2`, `0.8 - 0.9`,
  `0.7 to 0.8`), by an operator and a number (`0.5 x 2`, `8/10 = 0.9`), by a
  spaced exponent (`0.8 E5`), or by a range mark that ends its line (`0.8 -`
  with `0.9` on the next). A blank is any horizontal whitespace, a no-break
  space included, but not a line break, so a list item may follow the score
  on the next line (`0.9` then `- 2 issues`);
- a list: a number followed by `,` or `;` and a number that ends the line or
  starts another such pair (`0.5, 0.6`, `1, 2, 3`). `0.8, 2 minor issues`
  reads 0.8;
- a number followed by `of` and a number (`1 of 5`, perhaps a rank, or
  `80% of 10`), or by `out of` and no number (`1 out of ten`: number words are
  not read);
- a bare number inside a scale the reply names other than 0 to 1, beside
  any other statement or none (above): write it as `N/M` or `N out of M`,
  which is read whatever scale the reply names (`On a 1-10 scale, score: 8/10`
  reads 0.8);
- a `score:` followed by no number (`score: high`, `score: N/A`) when no other
  label states one: the reply used the label, so its leading `yes`/`no` is
  not read in its place;
- two statements that differ, in whatever forms
  (`relevance_score: 0.3, fluency_score: 0.9`, `<score>0.4</score>` then
  `Overall, the score is 0.9.`), and a statement whose number is refused, beside
  statements that agree or not (`<score>0.8</score>` then `Score: 0.8-0.85`);
- a leading bare integer followed by text, wrapped or not (`"0 issues found"`,
  `"(1) The answer..."`, more likely a count or a numbered list).

Pass your own `parse=` for another reply format or scale.

See [API Reference: llm](../reference/llm.md) for the full signature.

## Hydra-zen system configs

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

## Output cache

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

## Pitfalls

- **Deterministic / seed-ignoring systems → false significance.** If a system
  ignores the seed (temperature 0, or an API call with no seed param), its
  scores are identical across all seeds: duplicated points, not independent
  samples. Two such systems with different means would otherwise get a tiny
  p-value (false significance), so `compare_llms` **warns** when it detects a
  system with identical scores across all seeds. Wire the seed to sampling
  (temperature, a provider seed) to get real variance, or treat that system's
  score as a single point estimate rather than a distribution.
- **Too few seeds for the chosen test.** The rank tests can't reach p < 0.05
  below their floor (`wilcoxon` needs 6 seeds and `mannwhitney` 4 for two
  systems, more under Holm for more systems; a paired Wilcoxon bottoms out at
  p = 0.25 over 3 seeds); `compare_llms` warns when the test you picked cannot
  reach `alpha` for the system pairs it corrects over. The parametric
  tests (`welch`, the default, and `ttest_rel`) can reach `alpha` at 3 seeds,
  but how many seeds you actually need depends on the effect size and the
  seed-to-seed variance.
- **Wrong output length.** A system must return exactly `len(inputs)` outputs
  in the same order; mushin raises `ValueError` immediately if it doesn't.
- **Seeds must be unique.** Each seed is one trial; a repeated seed is the same
  `(system, seed)` trial, not an independent sample, so duplicates would
  understate variance and inflate significance. `compare_llms` rejects a
  non-unique `seeds` with a `ValueError` (before any system runs).
- **Metric output names must not collide.** In a battery, a dict-returning
  metric expands to `<name>_<subkey>`. If that collides with another entry (e.g.
  `{"squad": SQuAD(), "squad_f1": custom}` produces two `squad_f1`), `compare_llms`
  raises a `ValueError` rather than silently overwriting one score. Rename the
  battery key to disambiguate.
- **System names must stay distinct as labels.** The result's `method`
  coordinate holds what numpy makes of the names: it drops trailing NUL
  characters and turns names of mixed types into strings, so `"a"` and
  `"a\x00"`, or `1` and `"1"`, would be one system. `compare_llms` raises a
  `ValueError` naming them before any system runs, and likewise for battery
  keys that read the same as text (`1` and `"1"`).
- **Cache keys and input types.** The cache key is a **type-preserving** hash of
  the input, so distinct inputs never collide: `{1: "x"}` vs `{"1": "x"}`, or a
  tuple vs a list, hash differently (plain JSON would conflate them). Use
  JSON-friendly inputs (strings, numbers, lists, dicts); arbitrary objects fall
  back to `repr()`, which may not be stable across runs, so prefer simple strings
  or dicts as inputs for reliable cache hits.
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
