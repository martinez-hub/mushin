# mushin 0.24.0, Python 3.13

`DOC` is <https://martinez-hub.github.io/mushin>. No telemetry. Nothing in `sweep.py` is
written by hand. `resume=True` is an option that it turns on: without it every cell is
computed again.

## Probes

- **fresh**: 12 cells, right dataset. Each cell's record holds the git commit, a flag for files
  that are not committed, and the versions of a few packages. scikit-learn is not one of
  them: that takes `capture_env=True`, which the study does not need.
- **again**, **killed**, **extended**: no finished cell runs again. A cell is found by its
  parameters, wherever it stands in the grid.
- **failing**: the other 11 finish, then `run` raises and the script exits 1. With
  `on_error="nan"` it would return the dataset with NaN in the failed cell.
- **edited**: 12 computed for either edit. The record holds a digest of each project file that the
  study imports, without comments, docstrings and formatting. That is coarse: an edit to a function
  of `model.py` that the study never calls also computes all 12 again, and so does undoing an
  edit, where checkpointer and mandala find the old results (ran, all three). Renaming the script
  or moving the function to another file computes them once more.
- **parallel**: 2 at a time, by joblib's processes, which need the package `hydra-joblib-launcher`.

## What the probes do not show

- **Not seen by a resume**: a data file, an installed package, a module loaded by a computed
  name, a program that the study starts, and values that are not in the code: an environment
  variable, a command-line option (it warns when it can tell that the study reads one), a setting
  that a later line changes, a notebook's variables.
  `paper/tutorial/claims.py` tests each.
- **Time**: about 100 ms per cell, most of it Hydra's (`paper/experiments/overhead.py`).
- One sweep at a time in a folder: a second run stops with an error.

## Questions

- **SLURM**: its own, with the extra `slurm`, which installs submitit
  (DOC/guides/slurm/). Tested on one and two nodes, without GPUs.
- **Labeled arrays**: the result is an `xarray.Dataset`.
- **Statistical tests between methods**: `compare_methods` (extra `eval`).
- **More than a small sweep library**: training on several GPUs with Lightning, metric sets for
  trained models, comparisons of language models. No search, no dashboard, no pipelines.
