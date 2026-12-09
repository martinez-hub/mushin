Three fixes to SLURM sweeps and the docs that describe them:

- **`mushin.collect` finishes a run with a dead job under `on_error="raise"`.**
  A job that ended without a result (killed out of memory, by `scancel`, on a
  failed node) made every `collect` wait, raise and keep the run's launch
  files, so it never recorded the other cells, nor a later batch's when
  `hydra.sweeper.max_batch_size` split the launch. It now records every cell
  and raises the dead cell's error once, as for a task that raised; the next
  `collect` reloads the sweep.
- **A mapping in `launcher_config` reaches the launcher.**
  `additional_parameters={"requeue": True}`, as `mushin.slurm`,
  `submitit_slurm_config` and the SLURM guide pass it, failed the launch
  (`Key 'requeue' is not in struct`), and nothing was submitted. A mapping is
  now merged into the field; a field the launcher lacks is still refused.
- **Docs.** The SLURM guide says `array_parallelism` caps each job array, so a
  `wait=False` sweep split into batches can run that many jobs per batch, and
  that `clean_env()` hides `SBATCH_*` variables from submitit 1.5.0 (1.4.6
  hides `SLURM_*` only). `run()` names the refusal of a `wait=False` run not
  yet collected, and of jobs sent to other clusters. `load_experiment` says
  what it reads: every `*.pt` file, unpickled (so only from directories you
  trust), and not a sweep's `mushin_metrics.json`. The `HydraDDP` and
  `multirun_task_overrides` examples now run as written.
