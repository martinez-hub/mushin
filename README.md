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
  <a href="https://pypi.org/project/mushin-py/"><img src="https://img.shields.io/pypi/pyversions/mushin-py.svg" alt="Python versions"></a>
  <a href="https://github.com/martinez-hub/mushin/blob/main/LICENSE.txt"><img src="https://img.shields.io/badge/License-MIT-yellow.svg" alt="License: MIT"></a>
  <a href="https://doi.org/10.5281/zenodo.21436444"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.21436444.svg" alt="DOI"></a>
</p>

<p align="center">
  <b>Boilerplate-free, reproducible machine-learning experiment sweeps</b>:<br>
  a framework-agnostic sweep engine built on
  <a href="https://hydra.cc">Hydra</a>,
  with first-class <a href="https://lightning.ai/">PyTorch Lightning</a> integration.
</p>

<p align="center"><a href="https://martinez-hub.github.io/mushin/"><b>Documentation</b></a></p>

Decorate an experiment, sweep its parameters, and get the results back as a
labeled `xarray.Dataset`, not rows in a dashboard you have to export.

- **Boilerplate-free:** one decorator, no subclassing, no callbacks.
- **Reproducible:** every run records its config and provenance, and
  `resume=True` picks up an interrupted sweep without recomputing finished cells.
- **Scalable:** the same task runs in-process, across cores or on SLURM; change
  only the launcher.
- **Framework-agnostic:** a task returns a `dict`, so scikit-learn, XGBoost or
  any Python code works, not only PyTorch.

## Installation

```bash
pip install mushin-py                # the sweep -> dataset core
pip install "mushin-py[eval]"        # + compare, metric batteries, LLM evaluation
pip install "mushin-py[lightning]"   # + torch and PyTorch Lightning, for multi-GPU training
```

The package is `mushin-py`, but you `import mushin`. It supports Python 3.11 to
3.15. Since 0.23 the core no longer brings torch, PyTorch Lightning or hydra-zen;
the [install guide](https://martinez-hub.github.io/mushin/install/) lists every
extra and the supported platforms.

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
experiment.workflow.to_dataframe()  # or a tidy pandas table: lr, seed, accuracy
```

Next: the [tutorial](https://martinez-hub.github.io/mushin/tutorial/), the
[example scripts](https://martinez-hub.github.io/mushin/examples/), or
[eight runnable notebooks](https://martinez-hub.github.io/mushin/notebooks/01_sweep_to_dataset/).

## Guides

- [Workflows and launchers](https://martinez-hub.github.io/mushin/guides/workflows/):
  the class API, parallel runs, and use beside W&B or TensorBoard.
- [Resilient sweeps](https://martinez-hub.github.io/mushin/guides/resilience/):
  keep going past failed cells, and resume after a kill or preemption.
- [SLURM](https://martinez-hub.github.io/mushin/guides/slurm/) and
  [multi-node training](https://martinez-hub.github.io/mushin/guides/multinode/):
  submit cells as jobs, and train with `HydraDDP` or `HydraFSDP`. CI runs the
  launcher and `HydraDDP` on real SLURM clusters, without GPUs; the last run on
  GPU nodes was with mushin 0.7.0
  ([#419](https://github.com/martinez-hub/mushin/issues/419)).
- [Comparing methods](https://martinez-hub.github.io/mushin/guides/compare/):
  metric batteries across seeds, with significance tests.
- [LLM evaluation](https://martinez-hub.github.io/mushin/guides/llm/):
  the same statistics for LLM systems, across seeds and eval items.

## AI agents

`python -m mushin guide` prints a usage guide for coding agents that matches the
installed version. In Claude Code it is also a skill, `/mushin:guide`, which one
command installs (Claude Code 2.1.275 or later):

```text
/plugin install mushin --marketplace martinez-hub/mushin
```

[For AI agents](https://martinez-hub.github.io/mushin/for-agents/) covers other
agents and older versions.

## Versioning

mushin is pre-1.0: a minor release may break the public API, with migration
notes in the
[changelog](https://github.com/martinez-hub/mushin/blob/main/CHANGELOG.md); a
patch release never does. The public API is the top-level `mushin` namespace and
the documented `mushin.workflows`, `mushin.benchmark` and `mushin.llm` symbols.

## Citation

The DOI always resolves to the latest release.

```bibtex
@software{martinez_mushin,
  author  = {Martínez-Martínez, Josué},
  title   = {mushin: boilerplate-free, reproducible machine-learning experiment sweeps},
  year    = {2026},
  version = {0.22.6},
  doi     = {10.5281/zenodo.21436444},
  url     = {https://github.com/martinez-hub/mushin}
}
```

## Contributing

Issues and pull requests are welcome:
[`CONTRIBUTING.md`](https://github.com/martinez-hub/mushin/blob/main/CONTRIBUTING.md)
has the setup and the checks to run.

## Origin

mushin is a standalone continuation of `rai_toolbox.mushin`, from MIT Lincoln
Laboratory's
[responsible-ai-toolbox](https://github.com/mit-ll-responsible-ai/responsible-ai-toolbox)
(no longer maintained). MIT-LL does not endorse it. The original MIT copyright is
retained in [`LICENSE.txt`](https://github.com/martinez-hub/mushin/blob/main/LICENSE.txt).
