# hydra-zen 0.17.2 (on Hydra 1.3.8), Python 3.13

hydra-zen configures and launches Hydra from Python, so Hydra's features are its own.
Hydra 1.4 is a release candidate and was not used. No telemetry. `S` is `site-packages`.

## Probes

- **fresh**: 12 cells, right dataset. The grid (`multirun`), one directory per job and
  the returned jobs are the tool's. By hand: lines 12-15 (keep the score in the job's
  directory) and 32-33 (jobs to dataset). Recorded per job: `.hydra/config.yaml`,
  `hydra.yaml`, `overrides.yaml`; no git commit and no package versions.
  "Return values of all launched jobs (depends on the Sweeper implementation)."
  <https://mit-ll-responsible-ai.github.io/hydra-zen/generated/hydra_zen.launch.html>
- **again**: 0 cells computed, because of line 13. Hydra launches all 12 jobs and each
  returns its saved score. Left alone, Hydra would compute everything again:
  "Every time you run the app, a new output directory is created."
  <https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/working_directory/>
  Lines 26-27 give a cell the same directory each time, as Hydra documents: "subdir:
  ${hydra.job.override_dirname}" <https://hydra.cc/docs/1.3/configure_hydra/workdir/>
- **killed**: 5 finished, 0 computed again; also line 13. The write is not atomic.
- **failing**: the other 11 cells finish (Hydra keeps the exception and goes on,
  `S/hydra/core/utils.py:192`), then `launch` raises it, exit 1: "access the result to
  trigger an exception in case the job failed" (`S/hydra/_internal/core_plugins/
  basic_sweeper.py:180`). `launch` then returns nothing; the 11 scores are on disk
  because line 14 wrote them. The next run computes 1 cell.
- **extended**: 4 new, 0 old: directories are named by the parameters, not by number.
- **edited**: STALE: 0 computed, the old dataset. Nothing compares code; line 13 only
  looks for a file. The user has to delete `results/` or change its name.
- **parallel**: 2 at a time, by two overrides; the feature of an official Hydra plugin,
  hydra-joblib-launcher. "The Joblib Launcher plugin provides a launcher for parallel
  tasks based on Joblib.Parallel." <https://hydra.cc/docs/1.3/plugins/joblib_launcher/>

Not used: Hydra 1.3's experimental `PickleJobInfoCallback`, off by default and removed in
1.4, "Pickle the job's return value in ${output_dir}/job_return.pickle"
(`S/hydra/experimental/callbacks.py:51`). It saves failed jobs too and nothing in Hydra
reads that file back to skip a job, so the check would still be written by hand.
Hydra's `--experimental-rerun` repeats one job: "Only single run is supported."

Without lines 12-15 and with Hydra's default directories (run too, 19 lines), nothing is
reused: `again` computes 12, `killed` repeats the 5 finished cells, the run after
`failing` computes 12, `extended` repeats the 12 old ones, and `edited` is right.

## Questions

- **SLURM**: through an official Hydra plugin, hydra-submitit-launcher (not run here):
  "The Submitit Launcher plugin provides a SLURM Launcher based on Submitit."
  <https://hydra.cc/docs/1.3/plugins/submitit_launcher/>
- **Labeled arrays or DataFrame**: neither; a list of `JobReturn` (`cfg`, `overrides`,
  `return_value`, `status`). No page of hydra-zen 0.17.2's documentation mentions
  xarray or pandas (all 49 searched). rai-toolbox (`rai_toolbox.mushin`) has that.
- **Statistical tests between methods**: no.
- **Changes to the project's code**: not detected. Hydra's docs only warn: "If you
  change code or configs after launching a job/sweep, the final composed configs might
  be impacted." <https://hydra.cc/docs/1.3/tutorials/basic/running_your_app/multi-run/>
- **What it does that a small sweep library does not**: configs generated from signatures
  and checked (`builds`, `store`), swappable config groups, a command line for the whole
  program (`zen(f).hydra_main`), pydantic and beartype validation, callbacks, search
  through sweeper plugins (Optuna, Ax, Nevergrad), and "the full configuration of your
  software is saved alongside your results" <https://mit-ll-responsible-ai.github.io/hydra-zen/>
