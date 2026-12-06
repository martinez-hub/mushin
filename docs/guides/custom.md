# Custom metrics & predict_fn

!!! note "Requires the `eval` extra"
    Tasks, batteries, and `compare` are mushin's optional evaluation layer:
    install them with `pip install "mushin-py[eval]"`. Importing them without it
    raises a clear install hint. See [Installation](../install.md#optional-extras).

mushin's metric batteries and prediction logic are fully replaceable.

!!! note "`compare` and `Study` both take them"
    `metrics`, `predict_fn`, and `prob_metrics` are arguments of **`compare`**,
    and `Study` (and `Study.from_checkpoints`) take them too and forward them
    to `compare`. To reuse one evaluation across calls, pass a `Task` object
    (or a registered task name) as `task=` instead: its
    `battery`/`predict_fn`/`prob_metrics` are honored. See
    [Define a reusable task](#define-a-reusable-task) below.

## Custom metrics dict

Pass a `metrics` dict to `compare` to replace the default battery:

```python
from torchmetrics.classification import MulticlassF1Score, MulticlassAccuracy

# cnn_models is a list of trained nn.Module (one per seed)
compare(
    methods={"cnn": cnn_models},
    data=val_loader,
    task="classification",  # still sets the default predict_fn
    metrics={
        "accuracy": MulticlassAccuracy(num_classes=10, average="micro"),
        "f1_macro": MulticlassF1Score(num_classes=10, average="macro"),
        "f1_weighted": MulticlassF1Score(num_classes=10, average="weighted"),
    },
    # num_classes is not required when metrics is provided
)
```

Each value must be a `torchmetrics.Metric` instance. The keys become the
data variable names in `result.data`. A metric's `compute()` returns one
number: a scalar, or a tensor, numpy array, list or tuple holding exactly one
value, in any shape, which mushin reads with `.item()`. A `compute()` that
returns a dict of such numbers gives one data variable per key. A value
holding more than one number, or one that is not a number, raises a
`TypeError` saying so. Text is not a number here, even text that spells one
(`"0.5"`, `b"0.5"`): convert it with `float()` in `compute()`. A
`np.longdouble` is read as the nearest float64, and a finite number past
float64's range (`np.longdouble("1e400")`, `10**400`) raises an
`OverflowError`, as `float(10**400)` does, rather than scoring as infinity.

### prob_metrics

Some metrics require class probabilities rather than hard predictions (e.g.
AUROC, ECE). mushin uses a `prob_metrics` frozenset to know which metrics to
feed probabilities to. With the task's own battery, the default is the task's
built-in set. A `metrics=` dict of your own gets none by default, even for an
entry named like a built-in one (`"auroc"`), so name every entry that takes
probabilities:

```python
from torchmetrics.classification import MulticlassAUROC, MulticlassAccuracy

# cnn_models is a list of trained nn.Module (one per seed)
compare(
    methods={"cnn": cnn_models},
    data=val_loader,
    task="classification",
    metrics={
        "accuracy": MulticlassAccuracy(num_classes=10, average="micro"),
        "auroc": MulticlassAUROC(num_classes=10),
    },
    prob_metrics=frozenset({"auroc"}),  # feed probabilities only to auroc
    num_classes=10,
)
```

## Custom predict_fn

The default `predict_fn` calls the model, takes the argmax over class logits,
and returns `(predictions, softmax_probabilities)`. Replace it when your model
returns something other than a plain `(N, C)` or `(N, C, H, W)` logit tensor.

### Adapting torchvision segmentation models

torchvision segmentation models return a dict `{"out": logits, ...}`. Here is
the adapter from the segmentation example:

```python
--8<--
examples/segmentation_demo.py:dict_predict
--8<--
```

Pass it to `compare`:

```python
# fcn_models is a list of trained nn.Module (one per seed)
compare(
    {"fcn": fcn_models},
    data=val_loader,
    task="segmentation",
    num_classes=21,
    ignore_index=255,
    predict_fn=torchvision_seg_predict,
)
```

### predict_fn contract

The `predict_fn` signature is:

```python
def predict_fn(model: nn.Module, x: Tensor) -> tuple[Tensor, Tensor]:
    ...
    return predictions, probabilities
```

- `predictions`: long tensor of class indices: `(N,)` for classification,
  `(N, H, W)` for segmentation.
- `probabilities`: float tensor of per-class probabilities: `(N, C)` for
  classification, `(N, C, H, W)` for segmentation.

If no probabilities are available, return predictions twice; the second element
is only consumed by metrics listed in `prob_metrics`.

!!! tip "Pitfalls"
    - **Always return a 2-tuple:** The evaluation loop always unpacks both
      elements. Returning only `predictions` will raise a `ValueError`.
    - **prob_metrics mismatch:** If you add a probability-based metric but
      forget to add its name to `prob_metrics`, it receives hard predictions
      and will likely error or silently produce wrong results.
    - **Metric state:** torchmetrics metrics are stateful; mushin calls
      `.reset()` before each model evaluation. Do not share metric instances
      across calls.

## Define a reusable task

The per-call `metrics=` / `predict_fn=` overrides are the quick path. To reuse a
configuration across many `compare(...)` calls, build a `Task` and (optionally)
register it under a name:

```python
from torchmetrics.classification import MulticlassAccuracy

from mushin import Task, compare, register_task, list_tasks

acc_only = Task(
    battery=lambda num_classes, ignore_index=None: {
        "accuracy": MulticlassAccuracy(num_classes=num_classes, average="micro"),
    },
    predict_fn=lambda model, x: (model(x).argmax(-1), model(x).softmax(-1)),
    prob_metrics=frozenset(),  # which metric names consume probabilities
    description="accuracy-only classification",
)

# Use it inline (no global state):
compare(methods=..., data=..., task=acc_only, num_classes=3)

# Or name it once and reuse by string:
register_task("acc_only", acc_only)
compare(methods=..., data=..., task="acc_only", num_classes=3)

list_tasks()  # name-sorted: {"acc_only": "accuracy-only ...", "audio": "...", ...}
```

You can also import a built-in battery and tweak it:

```python
from mushin.benchmark import classification_battery

battery = classification_battery(num_classes=10)
del battery["ece"]  # drop a metric you do not want
compare(
    methods=...,
    data=...,
    metrics=battery,
    # A battery passed as metrics= gets no prob_metrics by default:
    # name the entries that take probabilities.
    prob_metrics=frozenset({"auroc"}),
)
```

## Bring your own torchmetrics

torchmetrics covers many more domains than classification, segmentation and
regression (audio, image quality, retrieval, detection, …), and any of them
works through a `Task` of your own. That is also what replaces the detection,
retrieval, image-quality and audio batteries: they are deprecated in 0.22 and
removed in 0.23, with their built-in tasks (`task="detection"`,
`"retrieval"`, `"image_quality"`, `"audio"`) and the `detection`, `image` and
`audio` extras. Each was a few torchmetrics metrics, which a `Task` holds just
as well, with exactly the metrics you want:

- `battery` builds the metrics. `compare` calls it as
  `battery(num_classes, ignore_index=ignore_index)`, so give it both
  parameters, even when it uses neither.
- `predict_fn(model, x)` returns `(preds, probs)`. For these domains the
  model's output is the prediction and there are no probabilities, so it
  returns `(model(x), None)`.
- `requires_num_classes=False`, so `compare` does not ask for `num_classes`.

The audio battery, rebuilt with the two metrics that need no extra package:

```python
from torchmetrics.audio import (
    ScaleInvariantSignalDistortionRatio,
    ScaleInvariantSignalNoiseRatio,
)

from mushin.benchmark import Task, compare, register_task


def audio_metrics(num_classes=None, ignore_index=None):
    # compare calls battery(num_classes, ignore_index=ignore_index); audio needs neither.
    return {
        "si_sdr": ScaleInvariantSignalDistortionRatio(),
        "si_snr": ScaleInvariantSignalNoiseRatio(),
    }


def enhanced_waveform(model, x):
    return model(x), None  # the prediction, and no probabilities


audio_task = Task(
    battery=audio_metrics,
    predict_fn=enhanced_waveform,
    requires_num_classes=False,
    description="Speech enhancement (si_sdr, si_snr).",
)

# val_loader yields (noisy, clean) pairs of (N, T) waveforms
result = compare({"demucs": demucs_seeds}, data=val_loader, task=audio_task)

# Or register it once and pass its name:
register_task("audio_metrics", audio_task)
result = compare({"demucs": demucs_seeds}, data=val_loader, task="audio_metrics")
```

`Study(task=audio_task)` takes it too. Give a registered task a name of your
own: until 0.23 the built-in tasks hold `"audio"`, `"detection"`,
`"retrieval"` and `"image_quality"`, and `register_task` refuses a taken name
without `overwrite=True`.

The deprecated batteries held these metrics, which you can pick from:

| Battery | torchmetrics metrics | Needs, beyond the `eval` extra |
|---|---|---|
| `audio_battery` | `torchmetrics.audio`: `ScaleInvariantSignalDistortionRatio`, `ScaleInvariantSignalNoiseRatio`, `ShortTimeObjectiveIntelligibility(fs=16000)` | `pystoi`, for STOI |
| `image_quality_battery` | `torchmetrics.image`: `StructuralSimilarityIndexMeasure(data_range=1.0)`, `PeakSignalNoiseRatio(data_range=1.0)`, `MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)`, `LearnedPerceptualImagePatchSimilarity(normalize=True)` | `torchvision` and `lpips`, for LPIPS |
| `detection_battery` | `torchmetrics.detection`: `MeanAveragePrecision(box_format="xyxy")`, `IntersectionOverUnion`, `GeneralizedIntersectionOverUnion`, `CompleteIntersectionOverUnion`, `DistanceIntersectionOverUnion` | `torchvision` and `pycocotools` |
| `retrieval_battery` | `torchmetrics.retrieval`: `RetrievalMAP`, `RetrievalNormalizedDCG`, `RetrievalMRR`, `RetrievalPrecision`, `RetrievalRecall` | nothing |

Two of them take more than the metrics:

- **Detection.** `MeanAveragePrecision.compute()` returns a dict that also
  holds per-class tensors (`classes`, `map_per_class`, `mar_100_per_class`),
  and a value holding more than one number is refused (see
  [Custom metrics dict](#custom-metrics-dict)). Subclass it and drop those
  keys in `compute()`, as the battery did. The battery also turned COCO's
  `-1` (a size bucket with no ground truth) into `NaN`, which leaves the
  bucket out of the significance tests. Its `predict_fn` returned
  `(model(x), None)` for a torchvision detector, which returns a `list[dict]`
  with `boxes`, `scores` and `labels` per image.
- **Retrieval.** torchmetrics' retrieval metrics score documents grouped by
  query, as `metric.update(preds, target, indexes=indexes)`, so the `Task`
  takes an `update_fn` (see
  [Custom update step](#custom-update-step-update_fn)) that unpacks a
  `(relevance, indexes)` target. Each batch yields `(x, (relevance, indexes))`:
  `relevance` holds each document's target, binary 0/1 for every retrieval
  metric but `RetrievalNormalizedDCG` (which takes graded relevance), and
  `indexes` the id of the query each document belongs to.

```python
from torchmetrics.retrieval import RetrievalMRR, RetrievalNormalizedDCG

from mushin.benchmark import Task


def retrieval_metrics(num_classes=None, ignore_index=None):
    return {"ndcg": RetrievalNormalizedDCG(), "mrr": RetrievalMRR()}


def scores(model, x):
    return model(x), None  # one relevance score per (query, document) pair


def grouped_update(battery, preds, probs, target):
    relevance, indexes = target  # each batch yields (x, (relevance, indexes))
    for metric in battery.values():
        metric.update(preds, relevance, indexes=indexes)


retrieval_task = Task(
    battery=retrieval_metrics,
    predict_fn=scores,
    requires_num_classes=False,
    description="Retrieval (ndcg, mrr).",
    update_fn=grouped_update,
)
```

Distribution-level metrics (FID, KID, Inception Score) are not supported by
the streaming `compare` loop.

## More built-in tasks

Beyond `classification`, `segmentation`, and `detection`, mushin ships these
batteries. Each is `requires_num_classes=False`; the default `predict_fn` returns
`(model(x), None)` and metrics consume the model output against the target.

!!! warning "Deprecated"
    The `image_quality`, `audio` and `retrieval` tasks below, like
    `detection`, are deprecated in 0.22 and removed in 0.23, with their
    batteries and the `image` and `audio` extras: see
    [Bring your own torchmetrics](#bring-your-own-torchmetrics). `regression`
    stays.

| task | default metrics | `target` (the `y` in each batch) |
|---|---|---|
| `regression` | mse, mae, rmse, r2, pearson, spearman | continuous tensor `(N,)` or `(N, 1)`: single-target only |
| `image_quality` | ssim, psnr, ms_ssim, lpips | reference image `(N, C, H, W)`: `ms_ssim` needs `H, W > 160` |
| `audio` | si_sdr, si_snr, stoi | reference waveform `(N, T)` |
| `retrieval` | retrieval_map, ndcg, mrr, precision, recall | a `(relevance, indexes)` tuple: `relevance` binary 0/1 (only `ndcg` accepts graded) |

Notes on the contracts: `regression` is single-target: multi-output `(N, D>1)`
targets crash `pearson`/`spearman` (build a custom `Task` with `num_outputs=D` for
those). `retrieval`'s `relevance` must be binary for `retrieval_map`/`mrr`/
`precision`/`recall`; only `ndcg` handles graded judgments. `image_quality`'s
`ms_ssim` needs images larger than 160 px per side (torchmetrics' 5-scale default);
drop it or customize it for smaller images.

```python
from mushin import compare

compare(methods=..., data=regression_loader, task="regression")
```

**Optional extras.** `image_quality` needs `pip install mushin-py[image]`
(torchvision + lpips) and `audio` needs `pip install mushin-py[audio]`
(just pystoi; PESQ is excluded, since `pesq` ships only as source and needs a C
compiler). Both extras are deprecated with their batteries. These batteries are
all-or-nothing: they raise a clear error if the extra is missing. For just the core metrics (e.g. SSIM alone), pass an
explicit `metrics={...}` or build a custom `Task`. Distribution-level metrics
(FID, KID, Inception Score) are not supported by the streaming `compare` loop.

**Retrieval data contract.** Retrieval metrics score documents grouped by query,
so each batch yields `y = (relevance, indexes)`: `relevance` is the per-document
target and `indexes` assigns each document to a query. This is wired through the
task's `update_fn`.

### Custom update step (`update_fn`)

Most tasks update metrics as `metric.update(preds, target)`. When a metric needs a
different call (like retrieval's `indexes`), give the `Task` an `update_fn` that
owns the per-batch dispatch:

```python
from mushin import Task


def my_update(battery, preds, probs, target):
    for metric in battery.values():
        metric.update(preds, target)  # or any signature your metrics need


task = Task(battery=..., predict_fn=..., update_fn=my_update)
```

`update_fn(battery, preds, probs, target)` is called once per batch; when it is
`None` (the default), mushin uses the standard `(preds, target)` loop.

## See also

- [Comparing methods](compare.md)
- [Segmentation guide](segmentation.md): `ignore_index` and dict-output models
- [API Reference: benchmark](../reference/benchmark.md)
