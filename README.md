<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/martinez-hub/mushin/main/logos/mushin-dark.png">
    <img src="https://raw.githubusercontent.com/martinez-hub/mushin/main/logos/mushin-light.png" alt="mushin logo" width="200">
  </picture>
</p>

<h1 align="center">mushin</h1>

<p align="center">
  <a href="https://github.com/martinez-hub/mushin/actions/workflows/ci.yml"><img src="https://github.com/martinez-hub/mushin/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/mushin-py/"><img src="https://img.shields.io/pypi/v/mushin-py.svg" alt="PyPI"></a>
  <a href="https://github.com/martinez-hub/mushin/releases/latest"><img src="https://img.shields.io/github/v/release/martinez-hub/mushin?label=release" alt="Latest release"></a>
  <a href="https://pypi.org/project/mushin-py/"><img src="https://img.shields.io/pypi/pyversions/mushin-py.svg" alt="Python versions"></a>
  <a href="LICENSE.txt"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://doi.org/10.5281/zenodo.21436444"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21436444.svg" alt="DOI"></a>
</p>

<p align="center">
  <b>Boilerplate-free, reproducible machine-learning experiment sweeps</b>:<br>
  a framework-agnostic sweep engine built on
  <a href="https://hydra.cc">Hydra</a>,
  with first-class <a href="https://lightning.ai/">PyTorch Lightning</a> integration.
</p>

<p align="center"><a href="https://martinez-hub.github.io/mushin/"><b>Documentation</b></a></p>

Decorate an experiment, sweep over parameters, and get the results back as a
labeled `xarray.Dataset`, not rows in a dashboard you have to export.

- **Boilerplate-free:** one decorator, no subclassing, no callbacks. Results come
  back as a labeled dataset you can slice and plot.
- **Reproducible:** every run captures its config + provenance, and sweeps
  resume durably after a hard kill or cluster preemption.
- **Scalable:** the *same* task runs in-process, across cores, or on a multi-node
  SLURM cluster; change only the launcher. The cluster path was validated on
  real GPU hardware with mushin 0.7.0; mushin's own SLURM launcher, used since
  0.20.0, has not yet run on a cluster
  ([#419](https://github.com/martinez-hub/mushin/issues/419)).
- **Framework-agnostic:** your task just returns a `dict`, so scikit-learn,
  XGBoost, or any Python model works, not only PyTorch.

## Quickstart

```python
import mushin


@mushin.sweep
def experiment(lr, seed):
    # ... train a model with this lr/seed, then evaluate it ...
    acc = ...  # your validation accuracy
    return dict(accuracy=acc)  # whatever you return becomes a data variable


ds = experiment.run(
    lr=mushin.multirun([0.01, 0.1, 1.0]),
    seed=mushin.multirun([0, 1, 2]),
)  # 9 runs, returned as a labeled xarray.Dataset
# <xarray.Dataset> Dimensions: (lr: 3, seed: 3)
#   Data variables: accuracy (lr, seed)

ds["accuracy"].mean("seed")  # average over seeds, per learning rate

# Prefer pandas? One call gives a tidy table — no xarray required:
experiment.workflow.to_dataframe()  #    lr  seed  accuracy
# 0  0.01    0      ...
```

The decorator version above runs every cell in this process;
[`examples/parallel_sweep.py`](examples/parallel_sweep.py) runs it across worker
processes (`launcher="joblib"`, which needs `pip install hydra-joblib-launcher`),
and [`examples/sweep_to_dataset.py`](examples/sweep_to_dataset.py) runs a sweep
in-process with the class API. Need the full tool (`.failures`, provenance, custom
analysis)? Drop to `experiment.workflow`, or subclass
`MultiRunMetricsWorkflow`.

Prefer to start from a notebook? There are
[eight runnable ones](https://martinez-hub.github.io/mushin/notebooks/01_sweep_to_dataset/),
executed in CI so they cannot rot: sweeps → datasets,
[compare & batteries](https://martinez-hub.github.io/mushin/notebooks/02_compare_and_batteries/),
[train, then compare](https://martinez-hub.github.io/mushin/notebooks/03_study/),
[resilient sweeps](https://martinez-hub.github.io/mushin/notebooks/04_resilience/),
[LLM eval](https://martinez-hub.github.io/mushin/notebooks/05_llm_eval/),
[scikit-learn](https://martinez-hub.github.io/mushin/notebooks/06_sklearn_framework_agnostic/),
[analyzing results](https://martinez-hub.github.io/mushin/notebooks/07_analyzing_results/)
and [LLM examples](https://martinez-hub.github.io/mushin/notebooks/08_llm_examples/).

## Using mushin with an AI agent

mushin ships a guide for AI coding agents that set up experiments: which API to
use, a tested template, the pitfalls that give wrong results, and what to check
before reporting. From mushin 0.16, `python -m mushin guide` prints the copy
for the installed version (install it with `pip install "mushin-py[eval]"` for
the template's statistics, not `pip install mushin`). The
[For AI agents](https://martinez-hub.github.io/mushin/for-agents/) page has a
block to paste into your project's `AGENTS.md` or `CLAUDE.md`, and
[`llms.txt`](https://martinez-hub.github.io/mushin/llms.txt) indexes the docs.
On mushin 0.10 to 0.15, point the agent at the
[raw guide](https://raw.githubusercontent.com/martinez-hub/mushin/main/src/mushin/agent_guide.md)
instead; before 0.10, upgrade first.

In Claude Code, the guide is also a skill, `/mushin:guide`, installed from
this repository's plugin marketplace (Claude Code 2.1.275 or later; the
[For AI agents](https://martinez-hub.github.io/mushin/for-agents/) page has
the two-step form for older versions):

```text
/plugin install mushin --marketplace martinez-hub/mushin
```

and, with the [`mushin-mcp`](https://martinez-hub.github.io/mushin/guides/mcp/)
server connected (deprecated in 0.22, removed in 0.23), the
`/mushin:guide (MCP)` prompt.

## What else it does

Each links to a guide with a runnable example:

- **[Compare methods with statistics](https://martinez-hub.github.io/mushin/guides/compare/)**:
  `benchmark.compare` runs a metric battery (torchmetrics) across seeds and returns
  a labeled dataset *plus* significance (scipy); a sweep that trains each method
  across seeds feeds it straight in.
- **[Compare LLM systems](https://martinez-hub.github.io/mushin/guides/llm/)**:
  the same significance spine for LLM evals, with Holm-corrected p-values across
  seeds and a bootstrap across the eval items.
- **[Built-in batteries](https://martinez-hub.github.io/mushin/guides/batteries/)**:
  classification, segmentation and regression; the detection, retrieval,
  image-quality and audio batteries are deprecated in 0.22 and removed in 0.23.
- **[Resilient & resumable sweeps](https://martinez-hub.github.io/mushin/guides/resilience/)**:
  `on_error="nan"`, durable `resume=True` across hard kills/preemption, and per-run
  provenance.
- **[Parallel & out-of-process launchers](https://martinez-hub.github.io/mushin/guides/workflows/#parallel-out-of-process-launchers)**:
  `run(..., launcher="joblib")` or submitit; stdlib-picklable dispatch.
- **[Multi-node & sharded training](https://martinez-hub.github.io/mushin/guides/multinode/)**:
  `HydraDDP` / `HydraFSDP` and `pin_gpu_round_robin` GPU packing, validated on a real
  SLURM cluster with mushin 0.7.0 (not since; see
  [#419](https://github.com/martinez-hub/mushin/issues/419)).
- **[Auto-tuning](https://martinez-hub.github.io/mushin/guides/auto-tuning/)**:
  `tune_batch_size` / `tune_learning_rate`, pinned for reproducibility.
  Deprecated in 0.22, removed in 0.23.
- **[Analyze from Claude Code (MCP)](https://martinez-hub.github.io/mushin/guides/mcp/)**:
  an optional read-only MCP server to load and inspect completed runs.
  Deprecated in 0.22, removed in 0.23.

## Installation

```bash
pip install mushin-py           # the sweep -> dataset core
pip install "mushin-py[eval]"   # + compare, metric batteries, LLM eval
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv add mushin-py                # the sweep -> dataset core
uv add "mushin-py[eval]"        # + compare, metric batteries, LLM eval
```

(`uv pip install mushin-py` also works outside a uv project.)

The PyPI distribution is **`mushin-py`**, but you `import mushin`: the same
pattern as `scikit-learn` → `sklearn`.

The core install is the sweep → dataset workflow. The **`eval`** extra adds the
evaluation layer (`compare`, the metric batteries, LLM evaluation) and
its heavier dependencies (torchmetrics, scipy), keeping the core lean; using
those features without it raises a clear install hint. The other extras are
`viz`, `netcdf`, `detection`, `image`, `audio`, `mcp`, `slurm`, `zen` and `lightning`;
the three battery extras pull in `eval` for you. `detection`, `image`, `audio`
and `mcp` are deprecated in 0.22 and removed in 0.23. `zen` is hydra-zen, and
`lightning` is torch and PyTorch Lightning (for `HydraDDP`, `MetricsCallback`,
the tuners and torch-format files): mushin still installs them in this release
and installs them only with those extras from the next, so if your code
imports hydra-zen, or torch or Lightning, depend on `mushin-py[zen]` or
`mushin-py[lightning]`. Combine them with commas, e.g.
`"mushin-py[eval,viz]"`, which works verbatim with `pip install`, `uv add`, or
`uv pip install`.

Supported Python: **3.11 – 3.15**.
See the [install guide](https://martinez-hub.github.io/mushin/install/) for the
full extras table and the platform/torch/NumPy support matrix.

## Versioning & scope

mushin follows SemVer with pre-1.0 semantics: **a minor bump (0.8 → 0.9) may
contain breaking changes**, always listed with migration notes in the
[changelog](CHANGELOG.md); patch releases never break. The public API is the
top-level `mushin` namespace plus the documented `mushin.workflows`,
`mushin.benchmark` and `mushin.llm` symbols. Underscore modules are internal. The project's scope is
deliberately narrow: **boilerplate-free, reproducible sweep → dataset**, with
an optional evaluation layer behind the `eval` extra. It complements, and
does not replace, experiment trackers like W&B or TensorBoard (see the
[workflows guide](https://martinez-hub.github.io/mushin/guides/workflows/) for
using both together).

## Citation

If you use mushin in your research, please cite it (the concept DOI always
resolves to the latest release):

```bibtex
@software{martinez_mushin,
  author  = {Martínez-Martínez, Josué},
  title   = {mushin: boilerplate-free, reproducible machine-learning experiment sweeps},
  year    = {2026},
  version = {0.21.0},
  doi     = {10.5281/zenodo.21436444},
  url     = {https://github.com/martinez-hub/mushin}
}
```

GitHub's "Cite this repository" button (from [`CITATION.cff`](CITATION.cff))
generates this for you.

## Contributing

Issues and pull requests are welcome. Local development uses
[uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest tests/ --hypothesis-profile fast   # tests
uv run ruff check . && uv run ruff format --check .
```

Or `make check` (lint + format + spell + tests, as CI runs). See
[`CONTRIBUTING.md`](CONTRIBUTING.md).

## Disclaimer

`mushin` is a maintained, standalone carve-out of the `rai_toolbox.mushin`
subpackage from MIT Lincoln Laboratory's
[responsible-ai-toolbox](https://github.com/mit-ll-responsible-ai/responsible-ai-toolbox)
(no longer maintained). This is a fork/extraction, not a replacement endorsed by
MIT-LL; the original MIT copyright is retained (see [`LICENSE.txt`](LICENSE.txt)).
`hydra-zen`, which mushin's configs are often written with, is actively
maintained by the same group.
