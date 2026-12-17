# Studies

!!! warning "Deprecated in 0.22, removed in 0.23"
    `Study` warns with a `DeprecationWarning` when one is made, and is removed
    in mushin 0.23. It runs two steps you can write in a few lines: a sweep
    that trains each method for each seed, then `mushin.compare` on the
    trained models. [Moving off Study](#moving-off-study) shows them; they give
    the same `BenchmarkResult`.

!!! note "Requires the `eval` extra"
    `Study` builds on `compare`, mushin's optional evaluation layer:
    `pip install "mushin-py[eval]"`. See [Installation](../install.md#optional-extras).

`Study` combines a multi-seed training sweep with `compare` into a single call:
define your training functions once, specify seeds and evaluation data, and get
back a `BenchmarkResult`: no intermediate bookkeeping, no manual checkpoint
management.

## Moving off Study

[`examples/train_then_compare.py`](https://github.com/martinez-hub/mushin/blob/main/examples/train_then_compare.py)
runs both steps on synthetic data, and the test suite checks that it gives the
result a `Study` of the same models gives. First, a sweep whose task trains one
model and saves it at a path named by its method and seed:

```python
--8<--
examples/train_then_compare.py:train
--8<--
```

Then run the sweep and pass the saved models to `mushin.compare`, with the
evaluation arguments you gave `Study` (`task`, `num_classes`, `test` and the
rest; the defaults are the same):

```python
--8<--
examples/train_then_compare.py:lazy
examples/train_then_compare.py:run
--8<--
```

`LoadedOnAccess` loads each model only when `compare` reaches it, as `Study`
did, so one model is in memory at a time; a list of loaded models works too.
The sweep is an ordinary one: `on_error="nan"`, `resume=True` and
`capture_env=True` work on it as they did on a `Study`'s training (`run`
passes them to the sweep), and `run` raises `IncompleteSweepError` while a
training run is missing rather than compare the methods on the seeds that
trained, as `Study.run` did (see the
[Resilient & resumable sweeps guide](resilience.md)).

`Study.run` checked the evaluation arguments (the method names, `task`,
`num_classes`, the test and correction names) before it trained anything;
`compare` checks them when it is called, after training. If it refuses one,
fix it and call `run` again with `resume=True`: every model is saved, so the
sweep trains none of them again. `compare` also numbers each method's models
`0, 1, ...` on its `seed` axis, where `Study` labelled them with the seeds, so
`run` relabels them.

To compare checkpoints you already have, in place of
`Study.from_checkpoints(checkpoints, load_fn, data, ...).run()`, call
`compare` on them:

```python
from mushin import compare

result = compare(
    {
        method: [load_fn(path) for path in paths]
        for method, paths in checkpoints.items()
    },
    data,
    num_classes=10,
)
```

This loads every model first; a `LoadedOnAccess` of each method's paths, as
above, loads one at a time.

If your task can score its model itself, it needs no checkpoint at all: return
the metrics from the sweep's task, with the methods swept as `method`, and
compare them with `mushin.benchmark.compare_methods(ds)` on the dataset the
sweep returns, as [From exploration to a paper](exploration-to-paper.md) does.

> **Prefer to follow along?** [Notebook 03: Train, then compare](../notebooks/03_study.ipynb)
> runs both steps end to end with outputs and a plot.

## Full motion: train + compare

The example below trains a CNN and MLP across seeds using `Study`, writing
checkpoints to disk and comparing the loaded models:

### Defining train functions

```python
--8<--
examples/study_mnist.py:train_fn
--8<--
```

Each `train_fn(seed: int) -> str` trains a model for the given seed, saves it,
and returns the checkpoint path. `Study` calls every `train_fn` for every seed,
each in its run's own directory (Hydra changes into it, so a relative path in
`train_fn` resolves there, not where you launched), and puts each checkpoint at
`<working_dir>/study_checkpoints/m<i>__seed<seed>.ckpt`, `i` being the method's
position:

- a checkpoint saved under the run's own directory, as above, is **moved** there;
- one saved anywhere else is **copied** there, and the original is left where it
  is. A method may return the same file for every seed (a pretrained baseline,
  say), and a file of yours is never deleted.

### Running the study

```python
--8<--
examples/study_mnist.py:run
--8<--
```

`Study` parameters:

| Parameter | Description |
|---|---|
| `methods` | Dict mapping method name to a `train_fn(seed: int) -> str` (returns checkpoint path). |
| `load_fn` | Callable that loads a checkpoint path into a `torch.nn.Module`. |
| `seeds` | List of integer seeds to train each method on. |
| `data` | Re-iterable data loader for evaluation. |
| `num_classes` | Number of classes: required for the `classification`/`segmentation` batteries, ignored for the others. |
| `task` | Any registered task (default `"classification"`): `classification`, `segmentation`, `detection`, `regression`, `retrieval`, `image_quality`, `audio`, or a custom `Task` (see `list_tasks()`). |
| `test` | Statistical test: `"welch"`, `"wilcoxon"`, `"mannwhitney"`, etc. |
| `alpha` | Significance threshold (default `0.05`). |
| `correction` | Multiple-comparison correction: `"holm"` (default), `"bonferroni"`, `"fdr_bh"` or `"none"`. |
| `ignore_index` | For segmentation: label to exclude (e.g. void class). |
| `predict_fn` | `(model, x) -> (preds, probs)`; defaults to the task's. |
| `metrics` | A battery of your own, replacing the task's (as for [`compare`](compare.md)). |
| `prob_metrics` | The battery entries fed probabilities instead of hard predictions. |
| `working_dir` | Directory of the training sweep, with the checkpoints in its `study_checkpoints`. Default: a new `multirun/<date>/<time>` under the current directory. |
| `on_error` | `"raise"` (default) raises a failed training run's error; `"nan"` records it, and `run()` then raises `IncompleteSweepError`. Under either, every other run still trains. |
| `resume` | `True` re-runs only the failed/missing `(method, seed)` runs in `working_dir` and reuses the rest, unless the methods changed (see below); it requires `working_dir`. |
| `capture_env` | `True` writes a full dependency snapshot alongside the per-run provenance. |

After `study.run()`, the checkpoint paths are stored at `study.checkpoints`
(`dict[str, list[str]]`) and `study.working_dir` names the directory the sweep
ran in, as an absolute path: the one given, resolved, or the new one. It is set
as soon as training starts, so after a run that failed it names the directory
to resume.

### Resilient and resumable studies

A `Study` runs a real training sweep, so long runs can die partway. The same
resilience the workflows have applies here: with `on_error="nan"` a failed
training run is recorded rather than crashing the whole study, and
`Study.run()` then raises `IncompleteSweepError`; you fix the cause and re-run
with `resume=True` (same `working_dir`, which `study.working_dir` names) to
train only what's missing, then it proceeds to `compare`. Statistics never run
on an incomplete study. See the
[Resilient & resumable sweeps guide](resilience.md) for the full loop.

A resume reuses a checkpoint only if nothing it could depend on changed. The
sweep's fingerprint covers the methods together: renaming, reordering, adding
or removing a method, or editing any method's code, re-trains **every** method,
with a warning; so does editing a project file that a method's module imports.
That costs re-training, but never compares a checkpoint trained by other code.

## Annotated output

```python
result.summary()
# method | metric    | mean   | ci_low | ci_high | significant_vs_ref
# cnn    | accuracy  | 0.963  | 0.951  | 0.975   |
# mlp    | accuracy  | 0.941  | 0.928  | 0.954   | *

result.data
# xarray.Dataset, dims (method, seed): one variable per metric
result.comparisons
# tidy DataFrame: pairwise p-values, effect sizes, Holm-corrected significance
```

`"*"` in `significant_vs_ref` means the method differs significantly from the
reference (the first method listed) after Holm correction.

## Eval-only: from_checkpoints

Already have checkpoints? Skip training entirely:

```python
Study.from_checkpoints(
    checkpoints={
        "cnn": ["cnn_seed0.pt", "cnn_seed1.pt", "cnn_seed2.pt"],
        "mlp": ["mlp_seed0.pt", "mlp_seed1.pt", "mlp_seed2.pt"],
    },
    load_fn=lambda p: torch.load(p, weights_only=False),
    data=val_loader,
    num_classes=10,
    test="welch",
).run()
```

`Study.from_checkpoints` takes the same evaluation parameters as `Study.__init__`
but accepts a pre-built `checkpoints` dict instead of `methods` and `seeds`.

!!! tip "Pitfalls"
    - **train_fn must return a path:** If it returns `None`, `Study` raises
      a `ValueError`. Always return the saved checkpoint path.
    - **Re-iterable data:** `data` must be a `DataLoader`, not a one-shot
      iterator, that gives the same batches on every pass (`shuffle=False`,
      no random transforms): it is evaluated once per model, and a pass
      that gives other batches raises a `ValueError`.
    - **Relative paths in train_fn:** each `train_fn` runs in its run's own
      directory, so a relative path to your data resolves there. Use an
      absolute path for anything outside the run.
    - **Two studies, one directory:** give each its own `working_dir` (or
      leave it unset, and each gets a new one): a second study in the same
      `working_dir` writes over the first's checkpoints.

## See also

- [Comparing methods guide](compare.md): details on statistical tests and results
- [API Reference: study](../reference/study.md)
