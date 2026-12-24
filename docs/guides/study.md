# Train, then compare

`compare` scores models you have already trained. To train them first, sweep a
task that trains one model and saves it over your methods and seeds, then pass
the saved models to `mushin.compare`. You get a `BenchmarkResult`: a score per
method and seed, with the statistics.

!!! note "Requires the `eval` extra"
    `compare` is part of mushin's optional evaluation layer:
    `pip install "mushin-py[eval]"`. See [Installation](../install.md#optional-extras).

> **Prefer to follow along?** [Notebook 03: Train, then compare](../notebooks/03_study.ipynb)
> runs both steps end to end with outputs and a plot.

## Train each method for each seed

The code here is from
[`examples/train_then_compare.py`](https://github.com/martinez-hub/mushin/blob/main/examples/train_then_compare.py),
which runs on synthetic data in a few seconds. The task trains one model and
saves it at a path named by its method and seed:

```python
--8<--
examples/train_then_compare.py:train
--8<--
```

## Compare the saved models

Run the sweep, then pass the saved models to `mushin.compare`:

```python
--8<--
examples/train_then_compare.py:lazy
examples/train_then_compare.py:run
--8<--
```

`LoadedOnAccess` loads each model only when `compare` reaches it, so one model
is in memory at a time; a list of loaded models works too. `compare` numbers
each method's models `0, 1, ...` on its `seed` axis, so `run` relabels them with
the seeds. `compare` takes the evaluation arguments (`task`, `num_classes`,
`test` and the rest): see [Comparing methods](compare.md).

```python
result.summary()  # a row per method and metric: mean, 95% CI, significance
result.data  # xarray.Dataset, dims (method, seed): one variable per metric
result.comparisons  # tidy DataFrame: pairwise p-values, effect sizes, Holm-corrected
```

## When a training run fails

The sweep is an ordinary one, so `on_error="nan"`, `resume=True` and
`capture_env=True` work on it (`run` passes them on). With `on_error="nan"` a
failed training run is recorded and the others still train. `run` then raises
`IncompleteSweepError` rather than compare the methods on the seeds that
trained; fix the cause and call it again with `resume=True` to train only what
is missing. See [Resilient & resumable sweeps](resilience.md).

`compare` checks its arguments (the method names, `task`, `num_classes`, the
test and correction names) when it is called, after training. If it refuses one,
fix it and call `run` again with `resume=True`: every model is saved, so the
sweep trains none of them again.

## Compare checkpoints you already have

Call `compare` on them:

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

## Without checkpoints

If your task can score its model itself, it needs no checkpoint at all: return
the metrics from the sweep's task, with the methods swept as `method`, and
compare them with `mushin.benchmark.compare_methods(ds)` on the dataset the
sweep returns, as [From exploration to a paper](exploration-to-paper.md) does.

!!! tip "Pitfalls"
    - **Absolute paths:** each cell runs in its own directory, so a relative
      path in the task, to your data or to the checkpoints, resolves there.
    - **One directory per sweep:** the checkpoints are named by method and seed
      only, so a second sweep that saves to the same directory writes over the
      first's.
    - **Re-iterable data:** `compare` goes through `data` once per model, so
      pass a `DataLoader` that gives the same batches every time
      (`shuffle=False`, no random transforms), not a one-shot iterator.

## See also

- [Comparing methods](compare.md): the batteries, the statistical tests and the result
- [Resilient & resumable sweeps](resilience.md): failed runs, resume and provenance
