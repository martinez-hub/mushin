# Install

## Basic install

```bash
pip install mushin-py
```

Already use [uv](https://docs.astral.sh/uv/)?

```bash
uv pip install mushin-py
# or, inside a uv project:
uv add mushin-py
```

!!! note "Install name vs. import name"
    The PyPI distribution is **`mushin-py`**, but you `import mushin`: the
    same pattern as `scikit-learn` → `sklearn`.

## Optional extras

The core install is the sweep → dataset workflow. The **evaluation layer**
(`compare`, the metric batteries, and LLM evaluation) is the `eval`
extra, and training with PyTorch Lightning is the `lightning` extra.
Accessing a feature without its extra raises an `ImportError` that says what
to install.

| Extra | What it adds | Install |
|---|---|---|
| `eval` | `compare`, metric batteries, LLM eval (adds torch, torchmetrics, scipy) | `pip install "mushin-py[eval]"` |
| `viz` | matplotlib (for plotting results) | `pip install "mushin-py[viz]"` |
| `netcdf` | netCDF4 (save/load datasets as `.nc` files) | `pip install "mushin-py[netcdf]"` |
| `slurm` | the Hydra launcher behind `launcher="submitit_slurm"`, which submits each cell to a SLURM cluster (adds hydra-submitit-launcher) | `pip install "mushin-py[slurm]"` |
| `zen` | hydra-zen, to build configs with `builds` and `make_config` | `pip install "mushin-py[zen]"` |
| `lightning` | torch and PyTorch Lightning, for `HydraDDP`, `HydraFSDP`, `MetricsCallback`, and reading torch-format checkpoints and `*.pt` metrics | `pip install "mushin-py[lightning]"` |

Combine extras with commas, e.g. `pip install "mushin-py[eval,viz]"`.

!!! note "Upgrading from 0.22 or earlier"
    `pip install mushin-py` used to install torch, PyTorch Lightning and
    hydra-zen too. Since 0.23 only the extras do, so add the ones your code
    needs to your requirements:

    - `mushin-py[lightning]` if you use `HydraDDP`, `HydraFSDP`,
      `MetricsCallback`, `submitit_slurm_config`, `seed_everything_per_rank`
      or `load_from_checkpoint`, read torch-format (`*.pt`) metrics, or your
      own code imports torch or Lightning. The `eval` extra brings torch, but
      not Lightning.
    - `mushin-py[zen]` if your code imports hydra-zen (`builds`,
      `make_config`). mushin itself does not: see
      [hydra-zen](guides/workflows.md#hydra-zen) in the workflows guide.

    An environment you upgrade in place keeps the three packages; a new one
    does not have them.

## Support matrix

| Platform | Python | torch (`eval` and `lightning` extras) | NumPy |
|---|---|---|---|
| Linux / Windows / macOS (Apple Silicon) | 3.11 – 3.15 | ≥ 2.8 (≥ 2.15 on 3.15) | ≥ 2 |

A few notes:

- **pytorch-lightning ≥ 2.4** comes with the `lightning` extra, on all
  platforms.
- **Apple Silicon (M-series)**: fully supported. The whole test suite runs on
  Apple Silicon every day, on Python 3.11 and 3.15. The sweep engine has no
  device code, and training on the M-series GPU goes through Lightning's MPS accelerator: build
  your `Trainer` with `accelerator="mps"` (or `"auto"`, which selects MPS)
  inside your task. The eval layer follows your model's device, and provenance records the MPS chip. The
  multi-GPU / cluster features
  (`HydraDDP`/`HydraFSDP`, `pin_gpu_round_robin`, `submitit_slurm_config`) are
  simply not applicable on a single-chip Mac; `launcher="joblib"` still
  parallelizes sweep *cells* across CPU cores as usual.
- **Intel macOS (x86_64)** is not supported: PyTorch publishes no x86_64 macOS
  wheels after torch 2.2, and the `eval` and `lightning` extras require
  torch ≥ 2.8. The core has no torch, so it installs there, but nothing tests
  it. The last release series that supports Intel Macs is 0.14.x, which supports them
  on Python 3.10 and 3.11 (newer Pythons are unsupported there, and torch 2.2
  has no wheels for Python 3.13+): `python3.11 -m pip install "mushin-py<0.15"`.
- **Python 3.10** is not supported: it reached end-of-life on 2026-10-01,
  and `mushin` requires Python ≥ 3.11.
- **Python 3.15** needs, for torch, 2.15 or later, the first release with 3.15
  wheels, and on a Mac those wheels need macOS 14 or later. Its PyYAML
  should be 6.0.4 or later, the first release with 3.15 wheels: pip builds
  an older one from source, and without libyaml's headers that build has no
  C parser, so mushin reads each run's `hydra.yaml` through OmegaConf
  instead (the same results, more slowly when you reload a large sweep).
- These floors are enforced by the `min-versions` CI job, which tests at them
  (Python 3.11 on Linux): a quick case of each test on every pull request that
  changes code, and the whole suite every night.
