# exca 0.6.2 (submitit 1.5.4), Python 3.13
Sources: installed files as `file:line`; HOWTO, TUTORIAL and INTRO are `howto.html`, `tutorials.html`
and `introduction.html` in <https://facebookresearch.github.io/exca/infra/>. "Ran" is measured, the
rest is read. No telemetry found in its source.

`TaskInfra`, not `MapInfra`: TUTORIAL gives it for "computations that are fully defined by the
configuration such as an experiment/a training", and HOWTO's grid is its `job_array`.

## The probes
- **fresh, again, extended**: exca's own (`@infra.apply`, `job_array`). A result is the folder
  `results/<module>.<Class>.<method>,<version>/<uid>` (`base.py:140`), where the uid is the
  parameters that differ from their defaults, and a hash. HOWTO: "previously computed tasks are
  not resubmitted, unless infra.mode is set to "force", or set to "retry" [...]".
- **recorded**: neither. Each cell has `config.yaml`, `uid.yaml`, `full-uid.yaml`: parameters only.
  `workdir={"copied": [...], "log_commit": True}` writes the commit, but only when a `cluster` is set
  (`task.py:270,368`), and as `git rev-parse --short` (`workdir.py:130`), which the probe's search for
  the full hash would miss. Ran with `cluster="local"`: it writes `git-hashes.log`.
- **killed**: exca's own. Without a cluster, `job.pkl` is written once the cell has ended
  (`task.py:364,376`), so a killed cell has no result in any mode. With `cluster="local"` it is
  written at submission and a killed job counts as failed: run again (ran), "retry" ends right and
  repeats no finished cell, and the default "cached" raises `UncompletedJobError`.
- **failing**: exca's own. `job_array` runs the other cells; `cell.accuracy()` then raises, so the
  script exits 1. `mode="retry"` is an option we turn on. TUTORIAL on the default: "cached: cache is
  returned if available (error or not)". Ran with the default: 0 cells computed by the next run, the
  stored error raised again, no dataset.
- **edited**: not noticed; the old dataset is returned. The key has no source code, so an edit to the
  body of `train` and one to `SPLIT` are treated alike. The documented way is to raise `version` by
  hand. HOWTO: "changing this value will change the current class uid and therefore lead to the
  creation of a new cache folder". Ran with `version` set to a hash of `model.py`, a trick of ours
  that exca does not document: 12 computed, right.
- **parallel**: the limit of two is joblib's, by hand (the edit in `tool.json`), over exca's
  `infra.job`. exca's own switch is one field, `cluster="local"`, which submits all twelve at once, a
  process each (ran with our first script: right, 9 computing at one time, which varies with the load).
  `job_array(max_workers=...)` sets only `slurm_array_parallelism` (`task.py:241`).
- **By hand in `sweep.py`**: the product of the lists, the rows, the DataFrame, `to_xarray()`.

## A trap (ran)
If the object `job_array` is called on is also in the array, as in our first script
(`cells[0].infra.job_array()`), "retry" is ignored: for that cell without a cluster, for every cell
with one (`task.py:238,250-255`). The documentation uses a separate object, as `Cell()` is here.
The probes do not see it: the cell they make fail is not the first.

## Questions
- **SLURM**: its own feature, through submitit, a core dependency: `cluster="slurm"` and fields such as
  `gpus_per_node`; `job_array` sends one array. INTRO: "cached results so that only missing elements of
  the array get sent". Not run on SLURM.
- **Labeled arrays or tables**: neither; a call returns what the method returned. **Statistical
  tests**: none.
- **Changes to the project's code**: not detected (`version` by hand). `workdir` copies the code so
  that later edits do not affect a queued job; it is not in the key.
- **What a small sweep library does not do**: typed, nested configurations checked before a job is
  sent; a cache and resources of its own for each stage of a pipeline; `MapInfra`, per-item caching
  with items packed into jobs. No search, no dashboard, no file-level pipelines.

## MapInfra instead (ran in a scratch directory)
The same in fresh, again, killed, extended and edited. A failed cell stops the others: 2 had finished
and the next run computed 10 (the order is shuffled, `map.py:408`, so this varies). With
`cluster="processpool", max_jobs=2` no cell ran. Likely cause (read, not confirmed): the class is in
`__main__`, which "would not work with pickle" (`base.py:531`); one in a module may work.
