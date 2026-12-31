# benchopt 1.11.0 (Python 3.13)

Documented template: method = solver parameter, `n_train` = dataset parameter, seed =
repetition. Docs: https://benchopt.github.io/stable/<page>; source: installed `benchopt/`.

## Probes
All rest on benchopt's own cache and runner; no line of ours caches or resumes.
- **fresh**: 12 cells, each `run` called once (`sampling_strategy = "run_once"`,
  benchmark_workflow/write_benchmark.html). It records "'version-numpy', 'version-scipy',
  'benchmark-git-tag', 'run_date'" (benchmark_workflow/manage_benchmark_results.html):
  the nearest git tag, not the commit (`utils/sys_info.py:88`), and no scikit-learn.
- **again, killed, extended**: only missing cells run. "Each solver/dataset/objective
  combination is cached on disk (via joblib" (benchmark_workflow/run_benchmark.html).
  A cell reaches the cache 10 to 60 ms after `train` returns (measured): a kill in that
  window would lose it.
- **failing**: the error is printed, the other cells run, `run_benchmark` returns
  normally and the script exits 0. Failed runs are not cached (`runner.py:205`), so the
  next run computes that cell only. Until then it has no row: a silent NaN in our
  dataset. Off by default: `BENCHOPT_RAISE_ON_ERROR=1` "re-raise the first error"
  (user_guide/config_benchopt.html) stops there with exit 1 (checked).
- **edited**: 0 cells computed, old scores returned. See the next section.
- **parallel**: `n_jobs=2`: "It relies on joblib" (user_guide/distributed_run.html).

## Code changes
"The cache is invalidated automatically when the source code of the solver, objective,
or dataset changes." (benchmark_workflow/run_benchmark.html). The key holds the MD5 of the
component's *file* (`utils/dynamic_modules.py:228`), not what it imports. By hand:
- a comment added to `solvers/classifier.py` or `objective.py`: all 12 cells run again;
- `model.py` edited: none, also when it is in `benchmark_utils/`, the documented place
  for shared code. The shipped guide says so: "you can silently get old numbers after: -
  editing an **imported helper module**" (`skills/using-benchopt/debug.md:198`);
- `datasets/digits.py` edited so that `get_data` returns something else: **none, and the
  old scores come back**, against the sentence above. A 3-file benchmark with its data in
  the dataset does the same. Cause: the outer cache (`runner.py:307`) has the dataset in
  its key and misses, the inner one (`runner.py:176`) has only its name and parameters
  and hits.
The remedy is by hand: `forced_solvers=["classifier"]` or `-f classifier` (checked: 12
cells, new scores, kept). `--no-cache` computes but leaves the stale entries. In the usual
layout an edit to the fit (solver file) or to a split made in `objective.py` is noticed; a
split in the dataset file, where the docs' ML example has it, is not.

## Where the study fits badly
- The data, split, fit and score are all in `train`: the dataset passes on a number,
  the objective passes on the accuracy, and `time` covers loading and scoring too.
- Seeds. The docs advise `get_seed(use_repetition=True)`, a hash, which cannot give 0, 1,
  2; we use `self.repetition_`: "the index of the repetition" (user_guide/advanced.html).
  Seeds are then 0 to n-1, set by a count.
- Plain `benchopt run .` cannot import `model.py` at the root; `python sweep.py` can.
- The key has the absolute path: a copied folder runs all 12 again (checked).

## Other questions
- SLURM: its own feature, extra `submitit` (also Dask): "Running on SLURM with the
  submitit backend" (user_guide/distributed_run.html). Not run here.
- Result: a pandas DataFrame in parquet, no xarray. By hand in `sweep.py`: `COLUMNS` and
  the `table` and `ds` lines.
- Statistical tests between methods: none in the package's source or the docs pages read.
- No telemetry found.
- More than a small library: HTML reports, convergence curves with stopping rules, conda
  installs, benchmark tests, R and Julia solvers, publishing to GitHub or Hugging Face.
