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
extra. Accessing those features without it raises a clear install hint.

| Extra | What it adds | Install |
|---|---|---|
| `eval` | `compare`, metric batteries, LLM eval, and until 0.23 the deprecated `Study` (adds torchmetrics, scipy) | `pip install "mushin-py[eval]"` |
| `viz` | matplotlib (for plotting results) | `pip install "mushin-py[viz]"` |
| `netcdf` | netCDF4 (save/load datasets as `.nc` files) | `pip install "mushin-py[netcdf]"` |
| `mcp` | MCP server (`mushin-mcp`) for Claude Code integration. Deprecated in 0.22, removed in 0.23 with the server: see [the MCP guide](guides/mcp.md) | `pip install "mushin-py[mcp]"` |
| `slurm` | the Hydra launcher behind `launcher="submitit_slurm"`, which submits each cell to a SLURM cluster (adds hydra-submitit-launcher) | `pip install "mushin-py[slurm]"` |
| `zen` | hydra-zen, to build configs with `builds` and `make_config` (installed with mushin until the next release; see below) | `pip install "mushin-py[zen]"` |
| `lightning` | torch and PyTorch Lightning, for `HydraDDP`, `HydraFSDP`, `MetricsCallback`, the tuners, and reading torch-format checkpoints and `*.pt` metrics (installed with mushin until the next release; see below) | `pip install "mushin-py[lightning]"` |
| `detection` / `image` / `audio` | extra metric batteries (imply `eval`). Deprecated in 0.22, removed in 0.23 with those batteries: see [Bring your own torchmetrics](guides/custom.md#bring-your-own-torchmetrics) | `pip install "mushin-py[detection]"` |

Combine extras with commas, e.g. `pip install "mushin-py[eval,viz]"`.

!!! note "hydra-zen becomes the `zen` extra"
    mushin no longer imports hydra-zen: the task wrapper and the
    `multirun`/`hydra_list` markers it used from hydra-zen are its own. This
    release still installs hydra-zen with mushin; the next one installs it
    only with the `zen` extra. If your code imports hydra-zen (`builds`,
    `make_config`, as the guides' examples do), add `mushin-py[zen]`, or
    hydra-zen itself, to your dependencies now. See
    [hydra-zen](guides/workflows.md#hydra-zen) in the workflows guide.

!!! note "torch and Lightning become the `lightning` extra"
    The sweep → dataset core runs without torch or PyTorch Lightning. This
    release still installs both with mushin; the next one installs them only
    with the `lightning` extra (the `eval` extra brings torch too, through
    torchmetrics, but not Lightning). If you use `HydraDDP`, `HydraFSDP`,
    `MetricsCallback`, `submitit_slurm_config`, `seed_everything_per_rank`,
    the tuners (deprecated in 0.22) or `load_from_checkpoint`, read
    torch-format (`*.pt`) metrics, or your own code imports torch or
    Lightning, add `mushin-py[lightning]` (or torch and pytorch-lightning
    themselves) to your dependencies now.
    Without them, each of these raises an `ImportError` that names the extra.

## Support matrix

| Platform | Python | torch | NumPy |
|---|---|---|---|
| Linux / Windows / macOS (Apple Silicon) | 3.11 – 3.15 | ≥ 2.4.1 (≥ 2.15 on 3.15) | ≥ 2 |

A few notes:

- **pytorch-lightning ≥ 2.4** is installed with mushin on all platforms in
  this release; from the next, the `lightning` extra installs it and torch.
- **Apple Silicon (M-series)**: fully supported. The CI suite runs on Apple
  Silicon on every pull request. The sweep engine has no device code, and
  training on the M-series GPU goes through Lightning's MPS accelerator: build
  your `Trainer` with `accelerator="mps"` (or `"auto"`, which selects MPS)
  inside your task. Auto-tuning (deprecated in 0.22) and the eval layer
  follow your model's device, and provenance records the MPS chip. The
  multi-GPU / cluster features
  (`HydraDDP`/`HydraFSDP`, `pin_gpu_round_robin`, `submitit_slurm_config`) are
  simply not applicable on a single-chip Mac; `launcher="joblib"` still
  parallelizes sweep *cells* across CPU cores as usual.
- **Intel macOS (x86_64)** is not supported: PyTorch publishes no x86_64 macOS
  wheels after torch 2.2, and `mushin` requires torch ≥ 2.4.1 and NumPy 2. The
  last release series that supports Intel Macs is 0.14.x, which supports them
  on Python 3.10 and 3.11 (newer Pythons are unsupported there, and torch 2.2
  has no wheels for Python 3.13+): `python3.11 -m pip install "mushin-py<0.15"`.
- **Python 3.10** is not supported: it reached end-of-life on 2026-10-01,
  and `mushin` requires Python ≥ 3.11.
- **Python 3.15** needs torch 2.15 or later, the first release with 3.15
  wheels, and on a Mac those wheels need macOS 14 or later. Its PyYAML
  should be 6.0.4 or later, the first release with 3.15 wheels: pip builds
  an older one from source, and without libyaml's headers that build has no
  C parser, so mushin reads each run's `hydra.yaml` through OmegaConf
  instead (the same results, more slowly when you reload a large sweep).
- The `detection`, `image` and `audio` extras install from wheels on every
  platform above, Windows included.
- These floors are enforced by the `min-versions` CI job, which runs the test
  suite at them (Python 3.11 on Linux) on every pull request that changes code.
