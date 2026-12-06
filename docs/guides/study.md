# Studies

!!! note "Requires the `eval` extra"
    `Study` builds on `compare`, mushin's optional evaluation layer:
    `pip install "mushin-py[eval]"`. See [Installation](../install.md#optional-extras).

`Study` combines a multi-seed training sweep with `compare` into a single call:
define your training functions once, specify seeds and evaluation data, and get
back a `BenchmarkResult`: no intermediate bookkeeping, no manual checkpoint
management.

> **Prefer to follow along?** [Notebook 03: Studies](../notebooks/03_study.ipynb)
> runs a full `Study` (train + compare) end to end with outputs and a plot.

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
      iterator; it is evaluated once per model.
    - **Relative paths in train_fn:** each `train_fn` runs in its run's own
      directory, so a relative path to your data resolves there. Use an
      absolute path for anything outside the run.
    - **Two studies, one directory:** give each its own `working_dir` (or
      leave it unset, and each gets a new one): a second study in the same
      `working_dir` writes over the first's checkpoints.

## See also

- [Comparing methods guide](compare.md): details on statistical tests and results
- [API Reference: study](../reference/study.md)
