# Hydra: hydra-core 1.3.8, hydra-joblib-launcher 1.2.0, Python 3.13

Hydra's own: the grid (`config.yaml` 5-9), one directory per cell, the serial and parallel
launchers, the log and config of each cell. By hand: where a result goes, saving it, the skip
(`sweep.py` 13-15) and the table (`sweep.py` 20-21). Quotes are from <https://hydra.cc/docs/1.3/>
(the unversioned URLs show 1.4, a release candidate); paths are in the installed 1.3.8.

- **fresh**: 12 cells, right. Hydra writes `.hydra/{config,hydra,overrides}.yaml` and `sweep.log`
  per cell and `multirun.yaml` per sweep: the parameters and Hydra's version, no git commit and
  no package version. `configure_hydra/workdir/`: "Hydra automatically creates an output directory
  used to store log files and save yaml configs."
- **again**: 0 cells, by the hand-written skip. Hydra launches every cell each time, by default in
  a new directory (`tutorials/basic/running_your_app/working_directory/`: "Every time you run the
  app, a new output directory is created."). `config.yaml` 3-4 give a cell the same directory in
  every run, with Hydra's own `hydra.job.override_dirname`: "Enables the creation of an output
  directory which is based on command line overrides." (`configure_hydra/job/`). Without the skip
  (`sweep.py` 14 removed): 12 cells, right.
- **killed**: 5 finished, 0 computed again, by the same skip: each cell saves its result as it
  ends. Without the skip: all 5 again.
- **failing**: exits 1; the 11 others finish; the next run computes 1. The first two are Hydra's
  own: `run_job` keeps a cell's exception (`hydra/core/utils.py` 188-193) and the sweeper raises
  it once the batch is over (`hydra/_internal/core_plugins/basic_sweeper.py` 179-181: "access the
  result to trigger an exception in case the job failed."); `@hydra.main` then exits with 1, so
  the table is not made.
- **extended**: 4 new, 0 old. The skip again. Hydra's default `subdir: ${hydra.job.num}`
  (`hydra/conf/hydra/output/default.yaml`) would not do, as a longer grid renumbers the cells:
  "Serial job number within this current sweep run." (`configure_hydra/job/`).
- **edited**: 0 cells, the OLD dataset. Hydra does not look at the code, and the skip looks only
  for the file. Without the skip: 12 cells, right. The same holds for a default changed in
  `config.yaml` but not swept: `override_dirname` leaves it out. The documentation warns of edits
  while a sweep runs: "If you change code or configs after launching a job/sweep, the final
  composed configs might be impacted." (`tutorials/basic/running_your_app/multi-run/`).
- **parallel**: 2 at a time, from the command line alone (`plugins/joblib_launcher/`: "Once
  installed, add hydra/launcher=joblib to your command line.").

Choices. The grid is in `hydra.sweeper.params`, so that it is kept in a file and the harness can
extend it, with a `+` because `config.yaml` does not declare the three parameters (declaring them
takes three lines more); it can as well be typed, `python sweep.py -m method=logistic,forest ...`, five lines
less in `config.yaml`. Hydra ships an experimental `PickleJobInfoCallback` that saves each cell's
return value in `.hydra/job_return.pickle` (`hydra/experimental/callbacks.py`), meant for
re-running a job; the skip must still be written, and must check the saved status, so it takes
more code (11 lines more). `@hydra.main` returns nothing after a multirun, so the table is
read from disk: a cell taken out of the grid stays in it.

Questions
- SLURM: by a plugin of the Hydra project, `plugins/submitit_launcher/`: "The Submitit Launcher
  plugin provides a SLURM Launcher based on Submitit." Not run here. The skip is inside the
  cell, so a second run would submit the finished cells too.
- Labeled arrays or a DataFrame: neither. Statistical tests: none. Changes to the project's code:
  not detected, nor recorded.
- What it does that a small sweep library does not: configurations composed from groups of files
  and overridden from the command line, with tab completion ("dynamically create a hierarchical
  configuration by composition and override it through config files and the command line",
  `intro/`); typed configs from dataclasses; objects built from a config (`instantiate`);
  search, by the Optuna, Ax and Nevergrad sweeper plugins ("enables Hydra applications to utilize
  Optuna for the optimization of the parameters of experiments", `plugins/optuna_sweeper/`);
  launchers for joblib, SLURM, RQ and Ray; callbacks at the start and end of runs and jobs.
- Telemetry: none found in the installed package.
