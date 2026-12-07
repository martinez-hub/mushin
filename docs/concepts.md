# Core concepts

## Workflows: sweep → dataset

A mushin **workflow** is a sweep-and-collect pattern. You define your experiment
as a `task(...)` method and run it across a grid of hyperparameters. mushin uses
Hydra under the hood to launch one job per configuration, each in its own
directory, and assembles the returned metrics into a labeled `xarray.Dataset`.

The dataset dimensions are your swept parameters (e.g. `lr`,
`seed`), and the data variables are whatever your `task` returns (e.g.
`accuracy`, `loss`). This gives you a structured, labeled result rather than a
list of floats.

See [Workflows & sweeps](guides/workflows.md) and the
[API Reference: workflows](reference/workflows.md).

## Frameworks: Lightning-first, sweep layer agnostic

> **Prefer to follow along?** [Notebook 06: scikit-learn, no torch](notebooks/06_sklearn_framework_agnostic.ipynb)
> runs a full sweep with no torch anywhere.

mushin is built on Hydra (its configs are often written with hydra-zen), with
[PyTorch Lightning](https://lightning.ai/) as its first-class deep-learning
path. The two layers differ in how tied to Lightning they are:

**The sweep layer is framework-agnostic.** `MultiRunMetricsWorkflow` never
inspects your model; it only sweeps configurations and collects the `dict` your
`task` returns. Whatever you train inside `task` is your business, so you can
sweep scikit-learn, XGBoost, JAX, or plain NumPy and still get the labeled
`xarray.Dataset` back:

```python
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class RidgeSweep(MultiRunMetricsWorkflow):
    @staticmethod
    def task(alpha: float, seed: int) -> dict:
        from sklearn.linear_model import Ridge  # nothing here requires torch

        model = Ridge(alpha=alpha, random_state=seed).fit(X_train, y_train)
        return dict(r2=model.score(X_val, y_val))


wf = RidgeSweep()
wf.run(alpha=multirun([0.1, 1.0, 10.0]), seed=multirun([0, 1, 2]))
ds = wf.to_xarray()  # dims (alpha, seed), data var r2
```

For a complete, runnable version see
[`examples/sklearn_sweep.py`](https://github.com/martinez-hub/mushin/blob/main/examples/sklearn_sweep.py)
(a `LogisticRegression` sweep: pure scikit-learn, no torch).

**Some convenience and evaluation tools are PyTorch/Lightning-specific.** These
assume torch models and won't apply to a scikit-learn estimator:

- `HydraDDP` and `MetricsCallback`: Lightning strategy/callback.
- Auto-tuning (`tune_batch_size` / `tune_learning_rate`): drives Lightning's
  `Tuner`. Deprecated in 0.22, removed in 0.23.
- `compare` and the batteries (`classification`, `segmentation`, `detection`,
  `regression`, `retrieval`, `image_quality`, `audio`) take
  `torch.nn.Module` models and score them with `torchmetrics`. The
  `detection`, `retrieval`, `image_quality` and `audio` batteries are
  deprecated in 0.22 and removed in 0.23.

The rest of the evaluation layer reads numbers, not models:
[`compare_methods`](reference/benchmark.md) tests any sweep's `(method, seed)`
dataset, a scikit-learn one included, `compare_scores` tests per-item scores
from any source, and `compare_llms` scores any callable systems.

The evaluation layer (`compare`, `compare_methods`, the batteries, LLM eval,
`Study`) is the
optional [`eval` extra](install.md#optional-extras)
(`pip install "mushin-py[eval]"`), so the core sweep→dataset install stays lean.

There is no scikit-learn *integration*, only the framework-neutral workflow
that happily wraps it.

## The (method × seed) dataset

Reproducible comparison requires running each method across multiple seeds.
mushin structures the evaluation results as an `xarray.Dataset` with dimensions
`method` and `seed`:

```
<xarray.Dataset> Dimensions: (method: 2, seed: 3)
  Coordinates:
    method  (method)  <U3     'cnn'  'mlp'
    seed    (seed)    int64   0  1  2
  Data variables:
    accuracy   (method, seed)  float64  ...
    f1         (method, seed)  float64  ...
```

This structure makes it natural to:
- Compute per-method means: `ds["accuracy"].mean("seed")`
- Slice a single method: `ds.sel({"method": "cnn"})` (a dict: `method` is
  also a keyword of `.sel()`, so `ds.sel(method="cnn")` selects nothing)
- Export to NetCDF for later analysis: `ds.to_netcdf("results.nc")`

## Statistical comparison: why seeds + significance

Training a model is stochastic (random initialization, data shuffling). A single
run can produce an outlier. By running each method with multiple seeds, mushin
captures the natural variance of training and uses it to answer the question: *is
the observed difference likely to hold up on a new seed?*

mushin applies a pairwise significance test (Wilcoxon, Welch, a paired or
independent t-test, or Mann-Whitney U; `compare`, `compare_methods` and `Study`
default to Wilcoxon, the LLM comparisons to Welch) and corrects for multiple
comparisons, with the Holm–Bonferroni procedure by default.

See [Understanding the statistics](guides/statistics.md) for details on test
selection and the Holm correction.

## The task registry seam

`compare` and `Study` accept a `task=` parameter that selects the metric battery
and the default prediction logic:

| `task=` | Battery | Default predict_fn |
|---|---|---|
| `"classification"` | accuracy, f1, precision, recall, auroc, ece | softmax over the last dim, argmax |
| `"segmentation"` | miou, dice, pixel_acc, precision, recall | softmax over the class dim, argmax per pixel |

Five more batteries ship (`detection`, `regression`, `retrieval`,
`image_quality`, `audio`); for all seven see the
[batteries guide](guides/batteries.md); register your own with `register_task`.
`detection`, `retrieval`, `image_quality` and `audio` are deprecated in 0.22
and removed in 0.23: build the torchmetrics metrics you want into a `Task`
instead (see
[Bring your own torchmetrics](guides/custom.md#bring-your-own-torchmetrics)).

You can override either end:
- Pass `metrics=` to replace the battery entirely.
- Pass `predict_fn=` to adapt models that return dicts or non-standard tensors.

See [Custom metrics & predict_fn](guides/custom.md).

## Working directories

!!! warning "Relative paths inside `task()`"
    Each run executes inside Hydra's own per-job output directory, **not** the
    directory you launched from. A relative path like `open("data/train.csv")`
    will silently resolve against the wrong place. Anchor paths to the launch
    directory with [`mushin.original_cwd()`][mushin.original_cwd]:

    ```python
    import mushin

    path = mushin.original_cwd() / "data" / "train.csv"
    ```
