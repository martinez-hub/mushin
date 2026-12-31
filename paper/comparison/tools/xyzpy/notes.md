# xyzpy 1.3.5
DOC = https://xyzpy.readthedocs.io/en/latest/ . It describes the unreleased 1.4.0 (I found no docs of 1.3.5), so each
quote was checked in the installed 1.3.5: F = `xyzpy/gen/farming.py`, C = `xyzpy/gen/cropping.py`. `xyz.sow`,
`xyzpy-auto-grow` and atomic crop writes are in DOC but NOT in 1.3.5. No network calls in its source, so no telemetry.

**Choice.** `xyz.cultivate`, which DOC's quick-start calls "the high level driver": a Harvester (dataset on disk) that
runs its missing cells through a Crop (one file per cell). "parsing combos into missing cases only, then persistently
growing those cases, and finally merging the results into the full dataset" (F:1073). No line is written by hand.
Three options are not defaults: `on_existing`/`on_error` default to `"ask"`, a prompt (EOFError without a terminal);
`raise_errors=False`: "just log them and continue with the next batch" (F:1154).
**Install.** `import xyzpy` 1.3.5 fails without matplotlib (`plot/color.py:8`), which is only in the `plotting` extra,
hence `xyzpy[plotting]` in requirements.txt.

## Probes
- **fresh**: 12 cells, right. No git commit or package version is recorded (`attrs=` could hold them, by hand).
- **again**: 0 computed. `missing_only=True`: "only run cases that are not already present in the on-disk dataset"
  (F:1118). A cell is missing if its value is null (`parse_into_cases`), so one that returns NaN would run again every
  time (read in the source, not run).
- **killed**: 0 of 5 finished cells computed again. Each result is a file in `.xyz-train/results/` (C:1779);
  `on_existing="reap"` merges those into `results.h5`, then the missing cells run (F:981-996).
- **failing**: the other 11 finish, exit 1 (`XYZError ... not ready to reap yet`), the next run computes 1 cell. With
  `on_error="reap"` the same, but the first run exits 0, with NaN for the failed cell. With the default
  `raise_errors=True` it stops at the first failure; the failing cell came first in the shuffled order, so no result
  existed, and the next run computed 0 cells and gave no right dataset (see Limits, first item).
- **extended**: 4 new, 0 old. **parallel**: `num_workers=2` (loky processes); 2 at a time, right.
- **edited**: 0 computed, the dataset is the OLD one. xyzpy looks cells up by their coordinates only: nothing in 1.3.5
  hashes or compares the function, so an edit to `train`'s body and one to a constant such as SPLIT are treated alike,
  both missed (only the SPLIT edit was run). There is no option for it; the user must pass `missing_only=False` ("the
  new results will overwrite any existing results", F:920; checked).

## The other two ways (same probes, scripts of 12 and 15 lines)
- **Harvester.harvest_combos(missing_only=True)**: merges once, after the last cell (F:779-782). killed: 5 of 5
  computed again. failing: exit 1, all 12 computed again. The rest as above. `missing_only` is off by default there.
- **Crop by hand** (sow_combos, grow_missing, reap): killed 0 of 5 again, failing 11 finish and 1 computed next, but a
  reaped crop is deleted and my script sows the full grid: again 12, extended 12 old + 4 new, edited 12 and right only
  for that reason. Filtering the cells already in the dataset is what `cultivate` adds.
- **overwrite** when a merge meets other values: `None` (default) raises `MergeError`; `False` keeps the old; `True`
  takes the new ("overwrite conflicting current data with that from the new dataset", F:624). All three checked.

## Limits the probes do not show
- Killed before ANY cell finished, or every cell failed: each later run raises "To infer an all-nan result requires at
  least one finished result" (C:617) until `.xyz-train/` is deleted by hand (or once with `on_existing="delete"`).
  Reproduced, both cases.
- Result files are not written atomically (C:41), so a kill during that write could leave a truncated one;
  `Crop.check_bad()` deletes bad ones (C:1493). Read in the source, not reproduced.
- `results.h5` is saved by renaming the old one to `.bak` (F:565). I simulated a kill in between (renamed it by hand):
  the next run does not read the `.bak`, and deletes it after saving, so earlier results are lost. Reproduced from
  that simulated state only.

## Questions
- **SLURM**: its own feature. `Crop.grow_cluster(scheduler)`: "submit SGE, PBS, or slurm jobs to grow all missing
  results" (C:2346), as an array job. DOC computing_results.html: "Use Crop.grow_cluster - experimental!". It is a
  separate sow / submit / reap; `cultivate` itself has no cluster option. Not tried: read in the documentation and
  source.
- **Labeled arrays**: yes, `xarray.Dataset` is its native result; `Sampler` gives a pandas DataFrame.
- **Statistical tests between methods**: none. **Code changes**: not detected.
- **More than a small sweep library**: plotting of the dataset (`ds.xyz.plot`), random sampling (`Sampler`), functions
  that return arrays with their own dimensions, GPU and CPU pinning per process (`gpus=`, `affinities=`), any executor
  (dask, ray, mpi4py), `xyzpy-grow` on any machine that shares the disk, timing and memory tools.
