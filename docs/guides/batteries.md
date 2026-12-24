# Built-in batteries

!!! note "Requires the `eval` extra"
    The batteries are part of mushin's optional evaluation layer:
    `pip install "mushin-py[eval]"`. See
    [Installation](../install.md#optional-extras).

mushin ships **three** benchmark batteries as first-class, reusable
[tasks](custom.md#define-a-reusable-task): `classification`, `segmentation` and
`regression`. Each is a registered `Task`: a metric battery
(built on [torchmetrics](https://lightning.ai/docs/torchmetrics/)), a `predict_fn` that
extracts `(predictions, probabilities)` from a model, and the subset of metrics
that consume probabilities. List them at runtime:

```python
from mushin.benchmark import list_tasks

list_tasks()  # {name: description} for every registered task
```

Every battery flows through the same [`compare`](compare.md)
machinery: the same pairwise significance tests and Holm correction. Pass the task name
as `task="<name>"`; mushin runs each model over your `data` loader (which yields
`(x, y)` batches), calls `predict_fn(model, x)`, updates the battery's metrics
against `y`, and returns a `BenchmarkResult` with `.summary()`, `.comparisons`,
and `.data`. You are not limited to these three: for object detection,
retrieval, image quality, audio or any other domain, build the torchmetrics
metrics you want into a `Task` of your own (see
[Bring your own torchmetrics](custom.md#bring-your-own-torchmetrics)).

Each section below gives an **illustrative real-model recipe** (bring your own
weights, not run here) and a **runnable toy** that is exactly the CI-tested code
from `examples/batteries.py`.

!!! note "The `predict_fn` contract"
    `predict_fn(model, x)` must return a `(preds, probs)` tuple. `probs` may be
    `None` when the battery has no probability metrics. When a real model's output
    does not already match the battery's expected format, override `predict_fn` to
    adapt it: the recipes below show exactly where.

## Walkthrough: comparing two classifiers

Before the per-battery reference, here is one end-to-end comparison run through
the whole machinery: code cell, then its real output, cell by cell. It answers
the question `compare` exists for: **is method A really better than method B, or
is the gap just noise?** All numbers below are the verbatim output of the toy in
`examples/batteries.py` (fully seeded, so you get the same values).

### 1. Build the data and two models

Two classifiers over a 4-class problem, evaluated across **8 seeds**. Each seed
memorizes the true labels then corrupts a fraction of its own predictions with a
per-seed RNG, so accuracy genuinely varies from seed to seed (real
within-method variance, not a deterministic constant). `strong` corrupts ~15% of
labels, `weak` ~40%:

```python
--8<--
examples/batteries.py:walkthrough
--8<--
```

### 2. Run the comparison and read the summary

```python
result = run_walkthrough()  # returns a BenchmarkResult
print(result.summary().to_string(index=False))
```

```text
method    metric     mean   ci_low  ci_high significant_vs_ref
strong  accuracy 0.859375 0.824157 0.894593
strong        f1 0.858928 0.823638 0.894217
strong precision 0.860580 0.825959 0.895202
strong    recall 0.859348 0.824177 0.894519
strong     auroc 0.906214 0.882756 0.929672
strong       ece 0.140488 0.105270 0.175706
  weak  accuracy 0.597500 0.564284 0.630716                  *
  weak        f1 0.596200 0.562269 0.630131                  *
  weak precision 0.599170 0.566766 0.631575                  *
  weak    recall 0.598655 0.565313 0.631997                  *
  weak     auroc 0.732234 0.710031 0.754437                  *
  weak       ece 0.402363 0.369147 0.435579                  *
```

`strong` (the first method) is the reference. Each `weak` row carries a `*` in
`significant_vs_ref`: `weak` differs significantly from `strong` on **every**
metric. The `mean` ± the `[ci_low, ci_high]` 95% CI (`1 - alpha`, at the
default `alpha=0.05`) is the per-method effect
size you would report; the CIs for `strong` and `weak` accuracy (`0.824–0.895`
vs `0.564–0.631`) do not overlap.

### 3. The payoff: pairwise significance

`result.comparisons` is the raw pairwise table the `*` markers come from:

```python
print(result.comparisons.to_string(index=False))
```

```text
   metric method_a method_b  mean_diff  effect_size      p_value  p_corrected  significant
 accuracy   strong     weak   0.261875     6.395643 4.271657e-09 4.271657e-09         True
       f1   strong     weak   0.262728     6.345039 4.630911e-09 4.630911e-09         True
precision   strong     weak   0.261410     6.517591 3.383477e-09 3.383477e-09         True
   recall   strong     weak   0.260693     6.359941 4.561598e-09 4.561598e-09         True
    auroc   strong     weak   0.173980     6.368445 4.492403e-09 4.492403e-09         True
      ece   strong     weak  -0.261875    -6.395643 4.271657e-09 4.271657e-09         True
```

A real, non-NaN verdict: accuracy differs by `+0.262` (Welch's t-test
`p = 4.27e-09`, Cohen's `d ≈ 6.4`), `significant = True`. `p_corrected` is the
Holm-adjusted p-value within each metric, over its method pairs (not across
the six metrics: see [Statistics](statistics.md)). With two methods each
metric has one pair, so it equals `p_value` here.

### 4. The underlying per-seed data

Every scalar above is aggregated from the `(method, seed)` grid in
`result.data`: one accuracy (etc.) per seed, which is exactly the spread the
test consumes:

```python
result.data
```

```text
<xarray.Dataset> Size: 880B
Dimensions:    (method: 2, seed: 8)
Coordinates:
  * method     (method) <U6 48B 'strong' 'weak'
  * seed       (seed) int64 64B 0 1 2 3 4 5 6 7
Data variables:
    accuracy   (method, seed) float64 128B 0.83 0.88 0.84 ... 0.575 0.6 0.585
    f1         (method, seed) float64 128B 0.8284 0.8785 0.842 ... 0.6013 0.5836
    precision  (method, seed) float64 128B 0.8283 0.8795 ... 0.6037 0.5863
    recall     (method, seed) float64 128B 0.8286 0.8785 0.843 ... 0.6 0.5886
    auroc      (method, seed) float64 128B 0.886 0.9193 0.8947 ... 0.7329 0.725
    ece        (method, seed) float64 128B 0.1699 0.1199 ... 0.3999 0.4149
```

### Interpretation

The summary reports what each method scores; the CIs quantify how confident that
estimate is (they shrink as you add seeds). The significance verdict answers the
*comparative* question: with `strong` accuracy per seed clustered near `0.86` and
`weak` near `0.60`, and the two bands separated by far more than their
seed-to-seed jitter, Welch's t-test returns `p = 4.27e-09`, far below
`alpha`. Holm corrects within each metric, over its method pairs: with two
methods it has nothing to correct, and six metrics tested at once are six
chances of a false positive, so name the metric you care about in advance (or
correct across the metrics yourself). The verdict
is trustworthy precisely **because** each method carries real variance across
seeds: had a method scored the same on every seed (a deterministic model that
ignores the seed), `compare` would warn, and had both methods done so, it
would mask their comparison rather than treat the duplicated points as
independent samples: the same guard the
[LLM path](llm.md#seeds-and-stochasticity) uses. This is also why the seed grid
matters for resilience: a long real training sweep can lose individual
`(method, seed)` cells to crashes. Under `on_error="nan"` it records them, a
comparison of the partial grid raises
[`IncompleteSweepError`](resilience.md), and `resume=True` runs only the lost
cells again rather than the whole sweep.

## Classification

Multiclass classification: `accuracy`, `f1`, `precision`, `recall`, `auroc`,
`ece` (expected calibration error). **Requires `num_classes`.** The default
predict_fn reads `model(x)` as `(N, num_classes)` logits, softmaxes them into
`probs`, and argmaxes into `preds`, so a standard image classifier needs no
override.

### Real-model recipe

A fine-tuned **ViT** or **ResNet-50** returns class logits directly, so the
default predict_fn applies as-is:

```python
# Bring your own weights (not run here).
import torch
from mushin.benchmark import compare

# vit_seeds / resnet_seeds: each a list of fine-tuned nn.Module (one per seed),
# in eval mode, that map an (N, 3, H, W) image batch to (N, num_classes) logits.
result = compare(
    methods={"vit": vit_seeds, "resnet50": resnet_seeds},
    data=val_loader,  # yields (images, labels); labels are (N,) class ids
    task="classification",
    num_classes=1000,
    test="welch",
)
result.summary()  # accuracy / f1 / precision / recall / auroc / ece + significance
```

### Runnable toy

```python
--8<--
examples/batteries.py:classification
--8<--
```

**Output** (from running the toy):

```text
method    metric     mean   ci_low  ci_high significant_vs_ref
  good  accuracy 1.000000 1.000000 1.000000
  good        f1 1.000000 1.000000 1.000000
  good precision 1.000000 1.000000 1.000000
  good    recall 1.000000 1.000000 1.000000
  good     auroc 1.000000 1.000000 1.000000
  good       ece 0.000091 0.000091 0.000091
   bad  accuracy 0.276042 0.195243 0.356841                  *
   bad        f1 0.268352 0.221906 0.314797                  *
   bad precision 0.298513 0.252285 0.344741                  *
   bad    recall 0.273085 0.206776 0.339394                  *
   bad     auroc 0.479942 0.387758 0.572127                  *
   bad       ece 0.212327 0.081076 0.343579                  *
```

The `good` models memorize the labels (perfect, zero-variance scores); the `bad`
untrained baselines land near chance. `good` scores the same on every seed, so
`compare` warns that it is deterministic, and its comparison with `bad`
measures only `bad`'s seed variance: Welch's test then asks whether `bad`'s
seeds could average `good`'s constant score, and they cannot. Two methods that
both score the same on every seed have no seed variance to test at all, and
their comparison is masked (`significant_vs_ref` blank). See the
[walkthrough](#walkthrough-comparing-two-classifiers) for a version with real
seed variance on both sides.

## Segmentation

Semantic segmentation over per-pixel class labels: `miou`, `dice` (macro Dice /
F1), `pixel_acc`, `precision`, `recall`. **Requires `num_classes`.** The default
predict_fn reads `model(x)` as `(N, C, H, W)` logits and argmaxes over the channel
dim to a `(N, H, W)` label map. Pass `ignore_index` to exclude void/boundary
pixels (see the [Segmentation guide](segmentation.md)).

### Real-model recipe

**SAM 3.1** (Segment Anything) emits object masks, not a per-pixel class map, so
you override `predict_fn` to fold its masks into a `(N, H, W)` label tensor whose
values are class ids in `[0, num_classes)`:

```python
# Bring your own weights (not run here).
import torch
from mushin.benchmark import compare


def sam_predict(model, x):
    """Adapt SAM-style output to the segmentation contract: (preds, probs).

    preds must be a (N, H, W) long tensor of class labels; probs may be None
    (the battery has no probability metrics). Fill in the mask -> class-label
    mapping for your prompts / label scheme.
    """
    n, _, h, w = x.shape
    outputs = model(
        x
    )  # e.g. per-image list of {"masks": (K, H, W) bool, "labels": (K,)}

    preds = x.new_zeros((n, h, w), dtype=torch.long)  # 0 = background
    for i, out in enumerate(outputs):
        for mask, label in zip(out["masks"], out["labels"]):
            preds[i][mask.bool()] = int(label)  # paint each mask with its class id
    return preds, None


result = compare(
    methods={"sam": sam_seeds},  # each a list of models (one per seed), eval mode
    data=val_loader,  # yields (images, masks); masks are (N, H, W) labels
    task="segmentation",
    num_classes=21,
    predict_fn=sam_predict,
    test="welch",
)
result.summary()  # miou / dice / pixel_acc / precision / recall + significance
```

### Runnable toy

```python
--8<--
examples/batteries.py:segmentation
--8<--
```

**Output** (from running the toy):

```text
method    metric     mean   ci_low  ci_high significant_vs_ref
  good      miou 1.000000 1.000000 1.000000
  good      dice 1.000000 1.000000 1.000000
  good pixel_acc 1.000000 1.000000 1.000000
  good precision 1.000000 1.000000 1.000000
  good    recall 1.000000 1.000000 1.000000
   bad      miou 0.105903 0.105903 0.105903
   bad      dice 0.160738 0.160738 0.160738
   bad pixel_acc 0.317708 0.317708 0.317708
   bad precision 0.105903 0.105903 0.105903
   bad    recall 0.333333 0.333333 0.333333
```

The `good` models paint the exact ground-truth mask (perfect scores); the `bad`
models predict all-background, so `miou`/`precision` collapse while `pixel_acc`
(`0.318`) still reflects the background-heavy label distribution.

## Regression

Scalar regression: `mse`, `mae`, `rmse`, `r2`, `pearson`, `spearman`. **No
`num_classes`.** This is a single-target battery: predictions and targets are
continuous tensors of shape `(N,)` or `(N, 1)`. The passthrough predict_fn feeds
`model(x)` straight to the metrics against the target (no probabilities).

### Real-model recipe

An **aesthetic / image-quality scorer** (a model that regresses a scalar quality
score per input) needs no override; its scalar output is the prediction:

```python
# Bring your own weights (not run here).
from mushin.benchmark import compare

# scorer_seeds: each a list of models (one per seed) mapping an (N, ...) input
# batch to an (N,) scalar-score tensor.
result = compare(
    methods={"aesthetic_scorer": scorer_seeds},
    data=val_loader,  # yields (inputs, scores); scores are (N,) floats
    task="regression",
    test="welch",
)
result.summary()  # mse / mae / rmse / r2 / pearson / spearman + significance
```

### Runnable toy

```python
--8<--
examples/batteries.py:regression
--8<--
```

**Output** (from running the toy):

```text
method   metric      mean    ci_low   ci_high significant_vs_ref
  good      mse  0.000000  0.000000  0.000000
  good      mae  0.000000  0.000000  0.000000
  good     rmse  0.000000  0.000000  0.000000
  good       r2  1.000000  1.000000  1.000000
  good  pearson  1.000000  1.000000  1.000000
  good spearman  1.000000  1.000000  1.000000
   bad      mse  5.076190  5.076190  5.076190
   bad      mae  1.911885  1.911885  1.911885
   bad     rmse  2.253040  2.253040  2.253040
   bad       r2 -0.253489 -0.253489 -0.253489
   bad  pearson       NaN       NaN       NaN
   bad spearman  0.000000  0.000000  0.000000
```

The `good` model fits the affine relation exactly (zero error, `r2 = 1`); the
`bad` constant-`0` predictor has no variance, so `pearson` is undefined (`NaN`)
and `r2` goes negative (worse than predicting the mean).

## See also

- [Comparing methods](compare.md): the `compare` API, statistical tests, and reading the result
- [Custom metrics & predict_fn](custom.md): override a battery, register your own task, or build one from torchmetrics
- [Segmentation guide](segmentation.md): `ignore_index` and segmentation specifics
- [Understanding the statistics](statistics.md): tests, Holm correction, effect size
- [API Reference: benchmark](../reference/benchmark.md)
