# SweepExp 1.2.0, Python 3.13
Sources: the installed files as `file:line` (`sweepexp_sequential.py` unless named), and its documentation at
<https://sweepexp.readthedocs.io/en/latest/> (SAVING is `usage/saving.html`, STATUS `usage/status.html`, TYPES
`usage/return_types.html`, MPI `usage/mpi.html`). "Ran" is measured, the rest is read.

## The script
`sweepexp(function, grid, save_path=..., auto_save=True)` and `.run()` do the study. `train` returns one
number, which TYPES allows and which is stored as `result`, so the last line renames it. TYPES recommends a
function that returns a dict: with one around `train` the script has 12 lines and the same results (ran).
- **A file per seed**, by hand ("new cells"): a saved sweep refuses a grid that has grown. With a fourth seed the same file ends in
  `ValueError: operands could not be broadcast together` and with another seed in `Parameter mismatch for seed` (ran; the
  check is at `:683`). The documentation names no way to add a value to a saved sweep.
- **`run(["N", "F"])`**, not `run()`, whose default is `"N"`, the cells not started: it leaves a failed cell NaN at every later
  run (ran). STATUS: "only the experiments with the status N are executed"; `status=` is its way to choose others.
- **Pickle files**: its NetCDF and Zarr files hold this study too (ran), but need the extra `full`.

## The probes
- **fresh**: 12 cells, right; `run` returns the labeled dataset, with a `status` for each cell. `xr.concat` joins the seeds.
- **recorded**: neither the commit nor versions; none is named in the source or the documentation.
- **again**: 0 computed. **killed**: 0 of 5 finished cells again. SAVING: "the data is automatically saved after each completed
  experiment". Every save rewrites the whole file, a new one first and then in the old one's place (`:734`).
- **failing**: the other 11 finished, exit 0, the error kept in the dataset; the next run computed the one.
- **extended**: 4 new, 0 old, thanks to the file per seed.
- **edited**, both: 0 computed, old results. It never looks at the code: no hash or version in the source, no word of it in the
  documentation. `reset_status()` computes everything again.
- **parallel**: 4 at one time with `mode="parallel"` (processes).

## More than the probes
MPI (`mode="mpi"`), a time limit per experiment, priorities, and `SweepGroup`, which runs several sweeps on one pool of workers.
SLURM is not named in its documentation; MPI programs can be started there with `srun`, which the MPI page lists beside `mpiexec`.

## Fairness
With one file for the grid, which is its usual form, the script has 6 lines and does everything but "extended" (ran).
