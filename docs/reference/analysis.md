# analysis

Offline, dependency-free views of a sweep directory. Each reads the per-cell
status and metrics sidecars directly (no Hydra composition or xarray), so they
load instantly and work mid-sweep; `show` also reads the sweep's
`multirun.yaml` for the latest run's progress. See the
[exploration → paper guide](../guides/exploration-to-paper.md) for how they fit an
exploration workflow.

::: mushin.show

::: mushin.best

::: mushin.diff

::: mushin.export.table
