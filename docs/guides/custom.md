# Custom metrics & predict_fn

!!! note "Requires the `eval` extra"
    Tasks, batteries, and `compare` are mushin's optional evaluation layer:
    install them with `pip install "mushin-py[eval]"`. Importing them without it
    raises a clear install hint. See [Installation](../install.md#optional-extras).

mushin's metric batteries and prediction logic are fully replaceable.

!!! note "`compare` takes them"
    `metrics`, `predict_fn`, and `prob_metrics` are arguments of **`compare`**
    (the deprecated `Study` and `Study.from_checkpoints` forward them to
    it). To reuse one evaluation across calls, pass a `Task` object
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

list_tasks()  # {"acc_only": "accuracy-only ...", "classification": "...", ...}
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
works through a `Task` of your own, with exactly the metrics you want:

- `battery` builds the metrics. `compare` calls it as
  `battery(num_classes, ignore_index=ignore_index)`, so give it both
  parameters, even when it uses neither.
- `predict_fn(model, x)` returns `(preds, probs)`. For these domains the
  model's output is the prediction and there are no probabilities, so it
  returns `(model(x), None)`.
- `requires_num_classes=False`, so `compare` does not ask for `num_classes`.

Two audio metrics, for example:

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

`register_task` refuses a taken name without `overwrite=True`.

Metrics to pick from, by domain. They are the ones mushin's own detection,
retrieval, image-quality and audio batteries held until 0.23 removed them:

| Domain | torchmetrics metrics | Packages to install, beyond the `eval` extra |
|---|---|---|
| Audio: `(N, T)` waveforms | `torchmetrics.audio`: `ScaleInvariantSignalDistortionRatio`, `ScaleInvariantSignalNoiseRatio`, `ShortTimeObjectiveIntelligibility(fs=16000)` | `pystoi`, for STOI |
| Image quality: `(N, C, H, W)` images in `[0, 1]` | `torchmetrics.image`: `StructuralSimilarityIndexMeasure(data_range=1.0)`, `PeakSignalNoiseRatio(data_range=1.0)`, `MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0)`, `LearnedPerceptualImagePatchSimilarity(normalize=True)` | `torchvision` and `lpips`, for LPIPS |
| Object detection | `torchmetrics.detection`: `MeanAveragePrecision(box_format="xyxy")`, `IntersectionOverUnion`, `GeneralizedIntersectionOverUnion`, `CompleteIntersectionOverUnion`, `DistanceIntersectionOverUnion` | `torchvision` and `pycocotools` |
| Retrieval | `torchmetrics.retrieval`: `RetrievalMAP`, `RetrievalNormalizedDCG`, `RetrievalMRR`, `RetrievalPrecision`, `RetrievalRecall` | nothing |

Three of them take more than the metrics.

**Image quality.** `MultiScaleStructuralSimilarityIndexMeasure` needs images of
at least 176 px per side at its default five scales. torch 2.16 refuses the
weights torchmetrics ships for `LearnedPerceptualImagePatchSimilarity` (1.9.0
and earlier: an `UnpicklingError` that mentions `weights_only`), as they are in
torch's format from before 1.6. Until a torchmetrics release fixes that, set
`TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1` in the environment of the run. It applies
to every `torch.load` in the process that does not say `weights_only` itself, so
load only files you trust there.

**Object detection.** Each batch yields `(images, targets)`: a list of image
tensors, and a list of dicts with `boxes` (`[N, 4]`, xyxy) and `labels` (`[N]`).
`MeanAveragePrecision` returns a dict that also holds per-class tensors, and
`compare` refuses a value that holds more than one number (see
[Custom metrics dict](#custom-metrics-dict)), so leave those out. It also gives
`-1` for a size bucket with no ground truth: make that `NaN`, which the
significance tests leave out.

```python
import torch
from torchmetrics.detection import IntersectionOverUnion, MeanAveragePrecision

from mushin.benchmark import Task


class ScalarMAP(MeanAveragePrecision):
    def compute(self):
        per_class = {"classes", "map_per_class", "mar_100_per_class"}
        return {
            name: torch.tensor(float("nan")) if value == -1 else value
            for name, value in super().compute().items()
            if name not in per_class
        }


def detection_metrics(num_classes=None, ignore_index=None):
    return {"map": ScalarMAP(box_format="xyxy"), "iou": IntersectionOverUnion()}


def detections(model, x):
    # A torchvision detector in eval mode returns a dict of `boxes`, `scores`
    # and `labels` per image, which is what the metrics take.
    return model(x), None


detection_task = Task(
    battery=detection_metrics,
    predict_fn=detections,
    requires_num_classes=False,
    description="Object detection (mAP, mAR, IoU).",
)
```

**Retrieval.** torchmetrics' retrieval metrics score documents grouped by query,
as `metric.update(preds, target, indexes=indexes)`, so the `Task` takes an
`update_fn` (see [Custom update step](#custom-update-step-update_fn)) that
unpacks a `(relevance, indexes)` target. Each batch yields
`(x, (relevance, indexes))`: `relevance` holds each document's target, binary
0/1 for every retrieval metric but `RetrievalNormalizedDCG` (which takes graded
relevance), and `indexes` the id of the query each document belongs to.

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

!!! warning "Score every document above 0"
    torchmetrics 1.8.1 and later count a document scored 0 or below as not
    retrieved, in every retrieval metric above but `RetrievalNormalizedDCG`. A
    model whose every score is negative (a negative distance, say) then gets 0,
    however well it ranks, with no warning. To rank every document, score each
    above 0 with a map that keeps their order:
    `torch.where(s >= 0, 1 + s, 1 / (1 - s))`. `s.exp()` keeps the order only
    while every score is between about -87 and 88 in float32: beyond, it
    underflows to 0 or overflows to inf, and the scores it maps there tie.

Distribution-level metrics (FID, KID, Inception Score) are not supported by
the streaming `compare` loop.

### Custom update step (`update_fn`)

Most tasks update metrics as `metric.update(preds, target)`. When a metric needs a
different call (like the retrieval metrics' `indexes`), give the `Task` an `update_fn` that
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
