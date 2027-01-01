# bencher (PyPI `holobench`) 2.5.1, Python 3.13
Sources: the installed files as `file:line`, and its documentation in
<https://github.com/blooop/bencher>: README, CACHING (`docs/caching.md`) and GUIDE (`docs/how_to_use_bencher.md`).
The documentation site that PyPI names answered 404 on 2027-01-01. "Ran" is measured, the rest is read.

## The script
A class declares the grid and the result, `benchmark` calls `train`, and `collect().to_xarray()` runs the sweep and
returns the dataset.
- **`cache_samples=True`**: CACHING: "both are off by default. Turning the right one on is the difference between a sweep that
  resumes after a crash and one that starts from zero every time". It writes one entry "as each sample finishes".
- **`catch=Exception`**: by default the sweep stops at the first failure (ran). The option is described in its
  docstring (`bench_cfg.py:205`) and the changelog, not in the three documents: "Exception types a single sample may raise without aborting the sweep."
- **`sample_values=`** gives an axis its exact values; it is in the docstring of `IntSweep`.
- **`squeeze("repeat")`**: every dataset has an axis for repeats, here of one.
- xarray 2026.9.0, not the 2026.12.0 of the other tools: this version allows no newer one.

## The probes
- **fresh**: 12 cells, right.
- **recorded**: no commit by default. "Option": GUIDE has one set `BENCHER_SOURCE_REVISION=$(git rev-parse HEAD)` or pass
  `source_revision`, which is then saved with the result (ran). `bn.git_time_event()` gives the short commit as a label.
- **again**: 0 computed. **killed**: 0 of 5 finished cells again.
- **failing**: the other 11 finished, exit 0, a warning in the log, NaN in the dataset; "nothing is written to the sample
  cache for it", and the next run computed the one. `fail_on_sample_error` makes such a run fail at its end.
- **extended**: 4 new, 0 old: the cache is by cell, so any axis can grow.
- **edited**, both: 0 computed, old results, exit 0. It says so: "Cache invalidation is your problem" (CACHING); one clears the
  cache or sets `overwrite_sample_cache`.
- **parallel**: 4 at one time with `executor=bn.Executors.MULTIPROCESSING`.

## More than the probes
Plots and reports chosen by the types of the inputs, repeats, results over time, and `bencher ab`, which runs a benchmark on an
earlier commit and on the working tree and compares them.
- **Statistics**: `bn.compare_results(base, candidate)` compares two results, in memory or saved, and gives the
  mean difference with a bootstrapped 95% confidence interval and a verdict (ran). `bencher compare BASE CAND --report DIR`
  tests two saved results: a t-test, or a bootstrap from ten samples a side, with Holm or Benjamini-Hochberg, and
  Mann-Whitney or Wilcoxon as a check (`docs/statistical_evidence.md`). Ran on the two methods, with the seeds as
  repeats (`BenchResult.from_dataframe`); with the seeds as an axis, as in our script, it finds nothing to test.
- **SLURM**: not named in the three documents. There is an executor for SCOOP, a package that can start
  workers on several machines; we did not try it.

## Fairness
Without `catch`, which the three documents do not mention, it would have "no" for going on after a failure.
