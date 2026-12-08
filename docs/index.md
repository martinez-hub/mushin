# mushin

Boilerplate-free, reproducible machine-learning experiment sweeps: a framework-agnostic
sweep engine built on [Hydra](https://hydra.cc), with
first-class [PyTorch Lightning](https://lightning.ai/) integration.

`mushin` is the evaluate-and-report layer sitting on top of Hydra and,
for deep learning, Lightning. Define your experiment as a function, sweep over
parameters with Hydra, and get results back as a labeled `xarray.Dataset`, not
rows in a dashboard you have to export.

!!! tip "Highlights"
    - **`@mushin.sweep`.** The boilerplate-free core: decorate a function and
      `experiment.run(...)` returns the labeled dataset. See the
      [quickstart](quickstart.md).
    - **Resilient & resumable sweeps:** `on_error="nan"` fail-soft plus a durable
      `resume=True` that survives a hard process kill or SLURM preemption without
      recomputing finished cells. See [resilience](guides/resilience.md).
    - **Laptop → cluster, one code path:** out-of-process launchers
      (`launcher="joblib"` / submitit) and multi-GPU / multi-node training
      (`HydraDDP` / `HydraFSDP`, GPU packing). These were validated on real
      cluster hardware with mushin 0.7.0; mushin's own SLURM launcher, used since
      0.20.0, has not yet run on a cluster
      ([#419](https://github.com/martinez-hub/mushin/issues/419)).
      See [multi-node training](guides/multinode.md).
    - **Lean core, opt-in eval:** the evaluation layer (`compare`, the batteries,
      LLM eval) is the optional
      [`eval` extra](install.md#optional-extras); a plain install is just the
      sweep → dataset core.

    See the full [changelog](changelog.md) for every release.

## Three pillars

**Sweeps → datasets.**
`MultiRunMetricsWorkflow` runs a Hydra multirun, collects your returned
metrics, and assembles them into a labeled `xarray.Dataset` keyed by
the swept parameters.

**`compare` with statistics.** *(optional [`eval` extra](install.md#optional-extras):
`pip install "mushin-py[eval]"`)*
`benchmark.compare` evaluates a set of trained models on a standard metric
battery (torchmetrics), then runs pairwise significance tests (scipy) with
multiple-comparison correction (Holm by default; also Bonferroni/FDR/none).
The result is a `BenchmarkResult` with a paper-ready
`.summary()`, tidy `.comparisons` DataFrame, and a labeled `.data` dataset.

**Train, then compare.**
A sweep that trains each method for each seed saves its models, and `compare`
scores them: the two pillars above, joined, in a few lines
([Moving off Study](guides/study.md#moving-off-study) shows them). `Study`,
which ran both in one call, is deprecated in 0.22 and removed in 0.23.

## Quick example

```python
import torch as tr
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class LRSweep(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr: float, seed: int) -> dict:
        tr.manual_seed(seed)
        # ... train a model, then evaluate it ...
        acc = ...  # your validation accuracy
        return dict(accuracy=acc)


wf = LRSweep()
wf.run(lr=multirun([0.01, 0.1, 1.0]), seed=multirun([0, 1, 2]))  # 9 runs

ds = wf.to_xarray()
# <xarray.Dataset> Dimensions: (lr: 3, seed: 3)
#   Data variables: accuracy (lr, seed)

ds["accuracy"].mean("seed")  # average over seeds, per learning rate
```

## Get started

- [Install](install.md): pip, extras, and the support matrix
- [Quickstart](quickstart.md): run the flagship sweep example end-to-end
- [Tutorial](tutorial.md): a longer guided pass through a real sweep
- [Core concepts](concepts.md): the mental model behind workflows and datasets
- [Example notebooks](notebooks/01_sweep_to_dataset.ipynb): eight runnable
  notebooks, executed in CI: sweeps → datasets, compare & batteries, train then compare,
  resilient sweeps, LLM eval, scikit-learn, analyzing results, and LLM examples
  end to end
- [Guides](guides/workflows.md): workflows, compare, segmentation, and `Study`
  and the MCP server (both deprecated in 0.22, removed in 0.23)
- [API Reference](reference/benchmark.md): full auto-generated docs
