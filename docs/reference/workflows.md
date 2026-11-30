# workflows

::: mushin.sweep

## `mushin.multirun`

`multirun(values)` wraps a list (of ints, floats, bools, or strings) to mark it
as a **sweep axis**: Hydra runs one job per value and the values become an
`xarray` dimension. It behaves like a list (`multirun([1, 2, 3])`).

## `mushin.hydra_list`

`hydra_list(values)` wraps a list to pass it as a **single argument value** to
one job (no sweep); use it when the task parameter itself takes a list.

Both are mushin's own, also importable from `mushin.workflows`. They were
hydra-zen's `multirun` and `hydra_list`, re-exported, until mushin stopped
importing hydra-zen. `run()` still takes hydra-zen's, as mushin's, with a
`DeprecationWarning`; pass mushin's.

::: mushin.workflows.BaseWorkflow

::: mushin.workflows.MultiRunMetricsWorkflow

::: mushin.workflows.RobustnessCurve

::: mushin.workflows.ConfigValidationError

## Running on SLURM

The resources of a sweep whose cells each run as one SLURM job, for
`run(launcher="submitit_slurm", launcher_config=...)`; the way to collect a
sweep submitted with `wait=False` once its jobs have ended; and the way to
cancel the jobs such a sweep left queued or running. For a cell trained with
DDP, a task per GPU, see [`submitit_slurm_config`](lightning.md).

::: mushin.slurm
    options:
      heading_level: 3

::: mushin.collect
    options:
      heading_level: 3

::: mushin.cancel
    options:
      heading_level: 3

## Resuming

A task that declares a `mushin_resume` parameter receives one of these per
cell; the [resilience guide](../guides/resilience.md) shows the pattern.

::: mushin.ResumeContext
    options:
      heading_level: 3
