# MLXP 1.0.5 (on Hydra 1.3.8), Python 3.13

PyPI name `MLXP`, `Requires-Python >=3.8`; it runs on 3.13. No telemetry. MLXP launches
through Hydra, so "Hydra" below is a feature it inherits. `D` is
<https://inria-thoth.github.io/mlxp/pages/master>, `S` is `site-packages`.

## Probes (version manager off, its default)

- **fresh**: 12 cells, right dataset. MLXP's own: the grid (from Hydra), a numbered directory
  per run, `log_metrics`, the run's status, the `Reader` and its query. By hand: lines 10-13
  (which cells to skip) and 20-23 (pandas to xarray). The docs put the grid on the command line
  (`optimizer.lr=0.01,0.1`); here it is in `hydra.sweeper.params` of `config.yaml`, a Hydra
  option, because the `extended` probe edits a file. Saved per run: config, host, interpreter,
  times, status; no git commit, no versions.
- **again**: 0 computed, because of lines 10-13. Alone MLXP would compute all 12 again: "Every
  time main.py is executed with an active logger, the log_id of the new run is incremented by 1"
  (D/easy_logging.html). The query is MLXP's documented one (`"info.status == 'COMPLETE' & ..."`,
  D/easy_reading.html); using it to skip is ours. MLXP still makes 12 new runs, `COMPLETE` and
  without a score, which `dropna` (line 22) leaves out; they would hide a cell whose scored run
  was deleted. Its documented resume is for one run, by number and not by config: "you need to
  force the log_id using the option logger.forced_log_id" (D/easy_logging.html).
- **killed**: 5 finished, 0 computed again. `COMPLETE` is written after the task returns
  (`S/mlxp/launcher.py:278-287`); a killed run stays `RUNNING` and is not matched. A kill in the
  few milliseconds between `train` and that write would lose one cell.
- **failing**: the other 11 finish, then exit 1. MLXP saves the status `FAILED` and raises again
  (`S/mlxp/launcher.py:291-303`); Hydra goes on (`S/hydra/core/utils.py:191`) and raises at the
  end (`S/hydra/_internal/core_plugins/basic_sweeper.py:180`). The next run computes 1 cell.
- **extended**: 4 new, 0 old: the query compares the config, not the position in the grid.
- **edited**: STALE: 0 computed, the old dataset. Nothing compares code.
- **parallel**: 2 at a time, by two overrides, through Hydra's joblib plugin, which MLXP's docs do
  not mention; its own way is a job scheduler. Line 12 gives each reader its own database
  (`dst_dir`, documented): with one shared by two processes, 1 of 4 trials ended in a
  `JSONDecodeError`.

## The version manager

VARIANT

## Questions

- **SLURM**: its own feature: `mlxpsub script.sh` turns a script with `#SBATCH` lines into one job
  per cell. "MLXP supports multiple job schedulers, including SLURM, OAR, TORQUE, SGE, MWM and
  LSF." (D/getting_started.html). Checked only with a stand-in for `sbatch` (12 scripts written,
  one of them run). It does not wait, so the dataset would be made by a second script.
- **Labeled arrays or DataFrame**: DataFrames: pandas, or its own lazy `mlxp.DataFrame` with
  `groupby`, `aggregate`, `filter` and `select`; no xarray. This study keeps every seed, so nothing
  is aggregated; a mean over seeds would be
  `runs.groupby(["config.method", "config.n_train"]).aggregate((mean, "test.accuracy"))`.
  CHECK
- **Statistical tests between methods**: no (no mention in the documentation or the code).
- **Changes to the project's code**: not detected; see the version manager.
- **What it does that a small sweep library does not**: metrics per step, checkpoints and typed
  artifacts; queries over all runs; lazy loading; submission to six schedulers from the user's own
  batch script; runs from a copy of the last commit.
