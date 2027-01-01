# MLXP 1.0.5 (on Hydra 1.3.8), Python 3.13
PyPI name `MLXP`, `Requires-Python >=3.8`; it runs on 3.13. No telemetry. MLXP launches through Hydra,
so "Hydra" below is a feature it inherits. `D` is <https://inria-thoth.github.io/mlxp/pages/master>,
`S` is `site-packages`. "By hand" marks trials outside the harness, with a stand-in for `model.py`.

## Probes (version manager off, its default)
- **fresh**: 12 cells, right dataset. The tool's: the grid (Hydra), a numbered directory per run,
  `log_metrics`, the run's status, the `Reader` and its query. Written by us: the query in `cell` (which
  cells to skip) and pandas to xarray. The docs put the grid on the command line (`optimizer.lr=0.01,0.1`,
  D/easy_launching.html); here it is in `config.yaml`, by Hydra's `hydra.sweeper.params`, because `extended`
  edits a file; the `+` is there because the three are not declared, which would take three lines more. Saved per run: config, host, interpreter, times, status; no git commit, no versions.
- **again**: 0 computed, because of our query. Alone MLXP would compute all 12 again: "Every time main.py
  is executed with an active logger, the log_id of the new run is incremented by 1" (D/easy_logging.html).
  The query is the documented one (`info.status == 'COMPLETE' & ...`, D/easy_reading.html); using it to skip
  is ours. MLXP still makes 12 new runs, `COMPLETE` and without a score, which `dropna` leaves
  out; they would hide a cell whose scored run was deleted. The documented resume is for one run, by number
  and not by config: "you need to force the log_id using the option logger.forced_log_id" (same page). By
  hand: `load_checkpoint(name)` misses what `log_checkpoint(name)` saved, unless given `pickle/name`.
- **killed**: 5 finished, 0 computed again. `COMPLETE` is written after the task returns
  (`S/mlxp/launcher.py:278-287`); a killed run stays `RUNNING` and is not matched. A kill between the end of
  `train` and that write would lose one cell.
- **failing**: the other 11 finish, then exit 1. MLXP saves the status `FAILED` and raises again
  (`S/mlxp/launcher.py:291-303`); Hydra goes on (`S/hydra/core/utils.py:191`) and raises at the end
  (`S/hydra/_internal/core_plugins/basic_sweeper.py:180`). The next run computes 1 cell.
- **extended**: 4 new, 0 old: the query compares the config, not the position in the grid. The reader "allows
  filtering the database by the values taken by some of its fields" (D/easy_reading.html).
- **edited**: STALE: 0 computed, the old dataset. Nothing records or compares code; a run saves only its working
  directory (`S/mlxp/launcher.py:186`), and a query sees only `config.` and `info.` (D/easy_reading.html).
- **parallel**: 2 at a time, by two overrides, through a Hydra plugin that MLXP's docs do not mention: "a launcher
  for parallel tasks based on Joblib.Parallel" (<https://hydra.cc/docs/1.3/plugins/joblib_launcher/>). MLXP's
  own way is a job scheduler. Line 12 gives each reader its own database (`dst_dir`, D/easy_reading.html): by
  hand, with one shared by two processes, 1 of 4 trials ended in a `JSONDecodeError`.

## The version manager
Off by default (`use_version_manager: false`, D/configuring_mlxp.html) and meant for the delay before a job
starts: "This typically happens when submitting jobs to a cluster queue." (D/easy_versioning.html). It clones
the last commit into `.work_dir/<repo>/<hash>` and runs there. The full probes with `use_version_manager:
true` and `interactive_mode: false` in `configs/mlxp.yaml` give the same, but **fresh** saves the commit
(`version_manager` in `info.yaml`) and the project's `requirements.txt`, its pins and not what is installed.
**edited** is still 0 computed and the old dataset: the edit is not committed, and MLXP only warns
"Uncommitted changes will not be taken into account" (`S/mlxp/version_manager.py:27`).

By hand: with the commit added to the query, the edit is still not seen until it is committed;
then all 12 are computed (the read at the end needs the commit too, or finds two scores per cell). In
interactive mode, the default, MLXP offers to commit. A local run only changes directory and `sys.path`
(`S/mlxp/launcher.py:425`): a module imported at the top of the script, as `model` is here, stays the edited
one while `info.yaml` names the last commit; imported inside the function, it is the committed one.

## Questions
- **SLURM**: its own feature: `mlxpsub script.sh` makes one job per cell from a script with `#SBATCH` lines.
  "MLXP supports multiple job schedulers, including SLURM, OAR, TORQUE, SGE, MWM and LSF."
  (D/getting_started.html). It does not wait. By hand, with a stand-in `sbatch`: 12 scripts written, one run.
- **Labeled arrays or DataFrame**: pandas, or its own lazy `mlxp.DataFrame` (`groupby`, `aggregate`, `filter`);
  no xarray. The study keeps every seed, so nothing is aggregated. The mean over seeds is
  `runs.groupby(["config.method", "config.n_train"]).aggregate((mean, "test.accuracy"))` (by hand; after a
  second run it raises `KeyError` until our skipped runs are left out).
- **Statistical tests between methods**: no. **Changes to the project's code**: not detected, see above.
- **Beyond a small sweep library**: metrics per step, checkpoints, typed artifacts, queries over all runs,
  six schedulers from the user's own batch script, runs from a copy of the last commit.
