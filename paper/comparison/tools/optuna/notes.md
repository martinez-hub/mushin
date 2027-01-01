# Optuna 5.1.0, Python 3.13

Docs quoted: `D` = <https://optuna.readthedocs.io/en/stable> (5.1.0). Source: the installed `optuna/`.

`sweep.py` does not use `GridSampler`: it queues each cell with `enqueue_trial`
(D/tutorial/20_recipes/008_specify_params.html) and runs the queue. Optuna's exhaustive
samplers never retry a failed cell and cannot grow a grid (last section). The hand-written
part is lines 26-31: keep COMPLETE and WAITING trials, queue the other cells.

## Probes
- **fresh**: 12 computed. Storage, resume (`load_if_exists=True`) and the result table are Optuna's.
  Neither git commit nor library versions are recorded (`set_user_attr` would, by hand).
- **again**: 0 computed; lines 26-31 leave the queue empty, so `n_trials=0`.
- **killed**: 0 of 5 finished cells again. The cell cut off stays RUNNING in the study ("they will be left
  on the storage with their states `RUNNING`", D/faq.html); line 26 ignores it and queues the cell again.
  The cells still WAITING are Optuna's queue and are taken up as they are.
- **failing**: the other 11 finish and the script exits 0, by Optuna's `catch=`: "A study continues to run
  even when a trial raises one of the exceptions specified in this argument" (`study/study.py`). The next run
  computes 1 cell, by lines 26-30. `catch=` is off by default: without it (dummy `train`) the script exits 1
  at the failed cell with 7 others done, and the next run computes the 5 missing.
- **extended**: 4 new, 0 old, by lines 26-30. `seed` must be a `suggest_int`: a categorical one raises
  "CategoricalDistribution does not support dynamic value space" (`distributions.py:657`).
- **edited**: 0 computed, stale dataset. Optuna does not look at code, so an edit to
  the body of `train` and one to a constant are missed alike. The user renames the study.
- **parallel**: 2 at a time by `n_jobs=2`, which is threads: "It is recommended to use process-based
  parallelization if `func` is CPU bound" (`study/study.py:466`).
  `JournalStorage` rather than the shorter `"sqlite:///study.db"` because "We would never recommend SQLite3 for
  parallel optimization", first of all to "concurrently evaluate trials enqueued by `enqueue_trial()`" (D/faq.html).

## Limit of this script
One copy at a time: it takes every RUNNING trial for dead. Two copies started together (tried with a dummy
`train`) ran one cell twice and 11 points off the grid, since both count the same queue, and ended with an error.

## The grid sampler instead (ran)
`GridSampler` with `load_if_exists=True`, 22 lines, resumes the grid itself: 0 cells computed when run
again, and 0 of 5 finished ones after the kill; both edits return the old results, as here. But a failed cell is never run again
(0 computed by the next run, a hole in the dataset), and after a seed was added to the grid the 4 new cells
were computed and the 12 old ones again: a larger grid is another one to the sampler. So the script here queues the cells by hand.
With `seed` as a categorical parameter instead of an integer, the larger grid computes nothing at all: every trial raises
"CategoricalDistribution does not support dynamic value space", which `catch=Exception` hides.

## Questions
- **SLURM**: does not submit. The user writes the sbatch file; workers share a storage: "launch it from multiple nodes or
  SLURM array jobs" (D/tutorial/20_recipes/014_ablation_study_by_optuna.html, with `BruteForceSampler`).
- **Arrays**: a DataFrame (`trials_dataframe`), no xarray; line 36 converts it with pandas.
- **Tests between methods**: none. `WilcoxonPruner` tests "between the current trial and the current best
  trial" (`pruners/_wilcoxon.py:30`), to stop a trial early.
- **Code changes**: not detected.
- **More than a small library**: search (TPE, GP, CMA-ES, NSGA-II, ...), pruning, multi-objective and
  conditional spaces, plots and parameter importance, a dashboard (`optuna-dashboard`), RDB/Redis/gRPC storage for many nodes.
- **Telemetry**: none found in the installed source.

## Optuna's own exhaustive samplers, same study
Tried by hand with a dummy `train`, not with `probes.py`. `GridSampler` script: SQLite, `if not sampler.is_exhausted(study)`, `catch=`.
- `GridSampler`, run again: 0 computed (without the `is_exhausted` guard it computes one cell again).
- `GridSampler`, killed: a cell left RUNNING is computed again without heartbeats, the finished ones are not.
- `GridSampler`, failing: the next run computes 0 and the cell stays NaN: "visited" is `t.state.is_finished()`, FAIL included
  (`samplers/_grid.py:256`). Extended: all 16 computed, as a grid of another length is another space (`_grid.py:283`).
- Heartbeats and `RetryHeartbeatStaleTrialCallback` (`RetryFailedTrialCallback` until 4.9.0) change neither:
  they retry trials whose process died, not those that raised. `JournalStorage` has no heartbeats.
- `BruteForceSampler`, which the ablation tutorial recommends: "treats `FAIL` trials as visited and will not re-sample them", a
  RUNNING one "blocks that parameter combination" unless `avoid_premature_stop=True`; a longer seed range raises `ValueError`.
- `enqueue_trial(skip_if_exists=True)` looks at no trial's state (`study/study.py:1095`), so it skips failed and cut-off cells too.
