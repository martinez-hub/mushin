# Ray Tune 2.61.0 (Python 3.13)

Docs: `D` = https://docs.ray.io/en/releases-2.61.0/tune. Source: `ray/tune/` as installed. The
restore, the storage and the result table are Tune's. Written by hand: lines 39-47 (which cells have
no result, sent as a new experiment), line 31 (a setting, not the default) and the joining of the
tables (line 48).

- **fresh**: 12 cells, dataset right. Tune writes `result.json`, `progress.csv`, `params.json` and a
  TensorBoard file per trial, unasked. "Tune automatically uses loggers for TensorBoard, CSV, and
  JSON formats." (D/api/logging.html). No git commit or package version is recorded.
- **again**: 0 cells. Tune's own `Tuner.restore`: "Finished trials are always added to the overview
  table. They will not be resumed." (`tuner.py:159`).
- **killed**: 1 of the 5 finished cells computed again (0 in a second, instrumented run).
  `Tuner.restore` runs again what the last snapshot in the storage does not have as ended; the
  trials' result files are copied there with it. By default it is made every "``max(10,
  time_per_checkpoint * 19)``" seconds (`execution/experiment_state.py:73`), so a kill loses about
  ten seconds of cells. Line 31 makes one at each step of Tune's loop: "TUNE_GLOBAL_CHECKPOINT_S:
  Time in seconds that limits how often experiment state is checkpointed" (D/api/env.html).
  Measured, an ended cell was in the storage after 0.02 s with it and 1.3 to 9.8 s without. The
  probe kills within about 0.05 s of the fifth cell's end, so it gives 0 or 1 by chance. Without
  line 31 it gave 1 twice: a cell takes 7 s or more here, and shorter ones would lose more. A
  restored run keeps the period it was first run with (`__setstate__`, `tune_controller.py`).
- **failing**: exits 0, 11 others finished, 1 cell computed next time. Tune keeps going after a
  failed trial by default, and `fit()` does not raise; `ResultGrid.errors` has the exceptions. A
  restore leaves an errored trial as it is unless `resume_errored=True` (from its last checkpoint)
  or `restart_errored=True` (from scratch, as a new trial) is given. Tested: both ran only the
  errored trials again. The script does not use them: a failed cell has no row, so lines 39-47
  submit it again.
- **extended**: 4 new cells, 0 old ones. By hand (lines 39-47). A restored grid cannot be extended:
  "Changing the hyperparameter search space then resuming is NOT supported by this API."
  (`tuner.py:214`). Tested: `Tuner.restore(..., param_space=<larger grid>)` runs nothing new and
  raises nothing (`tune.py:940` logs it, at debug level only); a new key is a `ValueError`. The
  FAQ says to do what the script does: 'Do this style of "iterative experimentation" with new Tune
  experiments' (D/faq.html).
- **edited**: 0 cells computed, the old dataset. Tune does not detect a change to the project's
  code. A restore compares the trainable's name only (`impl/tuner_internal.py:263`), so it treats an
  edit of the body of `train` and one of the constant `SPLIT` alike: it sees neither (the
  probe ran the second; the first is from the source).
- **parallel**: 2 cells at a time. Tune's own: "By default, Tune runs N concurrent trials, where N
  is the number of CPU cores on your machine." (D/tutorials/tune-resources.html). The script gives
  Ray one CPU, or two.
- Shorter form: the "Auto-resume" idiom of D/tutorials/tune-fault-tolerance.html (`if
  Tuner.can_restore(path): Tuner.restore(...) else: Tuner(...)`), about 25 lines. It cannot do
  **extended**: the new cells are left out silently. The probes were not run on it; a draft computed
  12 cells, then 0.
- SLURM: no submission. The user starts a Ray cluster inside an allocation: "you will want to start
  a Ray cluster in the sbatch job with multiple srun commands (tasks), and then execute your python
  script that uses Ray"
  (https://docs.ray.io/en/releases-2.61.0/cluster/vms/user-guides/community/slurm.html).
- Results: a pandas DataFrame (`ResultGrid.get_dataframe()`), no xarray. No statistical tests.
- What a small sweep library does not do: search algorithms (Optuna, Ax, BOHB, HyperOpt), early
  stopping (ASHA, HyperBand), population based training, trials spread over the nodes of a cluster
  with fractional GPUs, checkpoints that a trial resumes from, retries
  (`FailureConfig(max_failures)`), cloud storage, loggers for MLflow and W&B.
- Each trial is a new process, 6-7 s here with the imports. `reuse_actors=True` (off by default and
  here) ran the twelve cells in 18 s, not 86 s (shared machine).
- Telemetry: `ray.init()` turns usage statistics off itself in a release wheel
  (`ray/_private/worker.py:1872`); `RAY_USAGE_STATS_ENABLED=0` was set as well. Ray also writes to
  `/tmp/ray` and `~/.ray/auth_token`, outside the project.
