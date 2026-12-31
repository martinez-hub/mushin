# checkpointer 2.14.12, Python 3.13
Sources: installed files as `file:line`, and the README at <https://pypi.org/project/checkpointer/2.14.12/>.
"Ran" is measured, the rest is read.

A cache like joblib's `Memory`, which also follows the code: README, "Edit a function's logic, or the
logic of anything it depends on, and the stale cache is discarded on the next run". It has no grid, no
dataset and no parallel runs: pandas and joblib make these, by hand.

## The probes
- **edited**: the hash of a function holds its own source and that of the project's functions, methods
  and classes that it uses (`fn_ident.py`). Values of variables are left out unless one marks them or
  passes `capture=True`, as we do: "If `True`, include all referenced globals in call hashes".
- **again, killed, extended, failing**: as for joblib, whose `Parallel` runs the cells.
- **directory**: the default is `~/.cache/checkpoints`, shared by all projects; we give one here.
- **recorded**: nothing but the results.

## Questions
- **SLURM**, statistical tests, search, dashboards: none.
