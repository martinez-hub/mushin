# Sweep progress in `show`

## Problem

`mushin.show(root)` lists the cells that have started (and, on the submitit
launchers, the queued ones), but cannot say how many of the latest run's grid
remain, or whether that run has ended. The agent guide filled the gap with a
recipe (count `completed` rows against the dry run's `num_cells`, or wait for
`mushin_sweep_manifest.json`) that is wrong in the flows the guide itself
recommends:

- A rerun into a reused `working_dir` without `resume=True`: until it reaches
  a cell, the cell's row is the earlier run's, `completed`. The count of
  `completed` rows can reach `num_cells` while the rerun is still working, and
  the earlier run's manifest is already there. Reproduced: mid-rerun, `show`
  listed 3 of 4 cells `completed` with the old manifest on disk.
- `on_error="raise"` (the default) with a failed cell: the run raises once the
  cells have run, before it writes the manifest, so an earlier run's manifest
  stays and reads as "done".
- `sample=`: the `completed` count never reaches `num_cells`.

## Design

No new file. Each `run()` (a resume too) rewrites `<root>/multirun.yaml` when
it launches, and that file names the run (`hydra.job.mushin_run_id`), its
grid (`hydra.overrides.task`) and, by its mtime, when it started. Every cell
record a run writes carries the run's id: computed, reused by a resume or
`cache_dir=`, left out by `sample=` or a budget, settled in the driver or
recorded for a dead job.

- `SweepProgress` (in `_show.py`): the latest run's id and start, its grid
  size, its rows by status, the rows other runs wrote (`earlier`), and
  `finished`. `ShowResult.progress` holds it; `show` prints `str()` of it, one
  ASCII line, after the table. `.table` and `str(ShowResult)` are unchanged.
- `finished`: the manifest names the latest run. `Manifest` gains a `run_id`,
  which `jobs_post_process` takes from the jobs' own Hydra config, so a run
  `collect` finishes is stamped the same way. A manifest from before has no
  `run_id` and finishes nothing. A finished run's counts and cell count come
  from its manifest, the run's verdict on every cell: a cell whose submitit
  job died before its first record keeps another run's record in its dir,
  which the rows alone would miss.
- Queued rows (from launch files) carry their launch's run, so a killed
  driver's leftover launch counts as earlier.
- The grid size is the product of the swept overrides' lengths, parsed as
  `run()` parses them: `grid_size`, shared with `collect`'s check for a missing
  launch file. Only for Hydra's basic sweeper; another decides its own cells,
  and `cells` is None.
- No progress (None, no line) when `multirun.yaml` is missing, unreadable or
  names no run, or when the cells may nest below the root, which `show` does
  not read: a `hydra.sweep.subdir` of several levels, or one built from
  `override_dirname` over an override holding a path.
- `multirun.yaml` is rewritten only when a run launches. Until then (the
  script importing, `run()` checking its arguments), and for good if the run
  raises before launching, the progress is the previous run's, which may be
  `finished`. The agent guide has the agent note the time it started the
  script and trust the line only once `started` is no earlier.

## Not done

- No ETA: cells a resume, `cache_dir=` or `sample=` settles take no time,
  parallel launchers overlap cells, and a shared filesystem's clock may differ
  from the reader's.
- The MCP server does not report progress yet.
- A writer of a "plan" file through a Hydra callback was rejected: any
  `hydra.callbacks` turns off driver-side settling on mushin's submitit
  launchers.
