# joblib 1.6.0, Python 3.13
Sources: installed files as `file:line`; MEMORY and PARALLEL are `memory.html` and `parallel.html` in
<https://joblib.readthedocs.io/en/stable/user_guide/>. "Ran" is measured, the rest is read.

`joblib.Memory` saves what a function returned, by its arguments; `joblib.Parallel` runs calls in
several processes. Neither knows a grid or a dataset: pandas makes both, by hand.

## The probes
- **again, killed, extended, failing**: `Memory` skips the calls whose results it has. Under
  `Parallel(n_jobs=1)` the first failure stops the others.
- **edited**: `Memory` compares the source of the function itself with the one it saved
  (`memory.py`, `_check_previous_func_code`), and clears that function's results if they differ. It
  does not look at what the function calls or reads: after the edit of `SPLIT` it returned the old
  results.
- **recorded**: nothing but the arguments, the times and the function's source.

## Questions
- **SLURM**: through an extension. PARALLEL: "there are several cluster-specific backends you can use:
  Dask backend for Dask clusters", and dask-jobqueue (<https://jobqueue.dask.org>) starts such a
  cluster on SLURM. Not run.
- **Statistical tests**, search, dashboards: none.
