# xsweep 0.5.0 (zarr 3.5.0), Python 3.13
Sources: installed files as `file:line`; STORE, PLAN, WHY and LIMITS are `guide/store.html`,
`guide/plan.html`, `why.html` and `reference/limitations.html` in
<https://walcark.github.io/xsweep/>; I found each quote in the `docs/` of the 0.5.0 sdist too. "Ran" is
measured, the rest is read. Its README says "v0 - experimental". No network calls, so no telemetry.

## The script
`sweep(...)` lifts the function, an `xr.Dataset` holds the grid, a Zarr store holds results and a `status`.
- **A store per seed**, by hand ("new cells"): a store refuses a grid that has grown. STORE: "Extending an
  axis and resuming is refused rather than silently misaligned. There is no store reindexing." Its advice,
  given for clusters, is ours for seeds: "partition the space at submission, one store per task, and merge
  afterwards". Only seeds can be added so: a store refuses a new `method` or `n_train` too (ran).
- **`store_chunks` of 1**, not the default: a chunk is written once all its cells have ended, and by default
  one holds up to 64 MB, here every cell. LIMITS: "only an unrecoverable kill can lose a partial chunk's
  progress". PLAN calls the option "not worth touching unless you have measured a reason": see killed. LIMITS:
  "One point per chunk is still available"; each cell is then written as it ends (`sweeper.py:539`).
- **`--unlock`**, in `rerun`: a store that is being written has a lock file, which SIGKILL leaves. STORE:
  "`force_unlock=True` is the honest override rather than a staleness heuristic". Always on, it would
  let two runs write one store (`lock.py:63`), so our script takes it as a flag.
- **`sweep(...)(train)`**, not `@sweep` on a function of ours, as in its guide, which takes two lines more. The
  shorter form cannot use `executor="process"`, which ends in "is not a sweeper" and a `BrokenProcessPool` (ran;
  `sweeper.py:210`); `"thread"` works.

## The probes
- **fresh**: 12 cells, right. The dataset is what the call returns; `xr.concat` joins the seeds.
- **recorded**: neither. A store has the contract, version, axes and chunks (`store.py:228`).
- **again**: 0 computed, with `--unlock` and without (ran). STORE: "Only points without an `ok` status are
  computed."
- **killed**: 0 of 5 finished cells computed again, but NOT by the same command, which exits 1 with
  "is being written by another run [...] or pass force_unlock=True if that run is dead", 0 computed (ran).
  With the default chunks 1 of 5 is computed again, and 5 of 5 if all seeds share a store (ran). After
  SIGTERM or Ctrl-C the same command goes on, with the default chunks too: what had ended is saved and
  the lock is gone (ran).
- **failing**: the other 11 finish and the next run computes 1, by default. PLAN on `on_error="raise"`:
  "Right during development, wrong for a long unattended run". With it 6 others had finished and the next
  run computed 6 (ran). By default the script exits 0 and prints nothing: the cell is NaN, its `status` is
  2, and the error goes to a debug log only (`sweeper.py:345`), not to the store (ran).
- **extended**: 4 new, 0 old, because of the store per seed. With one store: exit 1, 0 computed, "store was
  written with a different 'seed' axis (3 values, now 4)"; at a fresh path all 16 are computed (ran).
- **edited**: neither edit is noticed: 0 computed, the OLD dataset, exit 0. It is a choice:
  `version` is the user's, "bump it whenever the computation changes for reasons xsweep cannot observe"
  (`sweeper.py:246`), and STORE: "keep one store per version". Raised on the same store, it is refused,
  0 computed; with a new path 12 are (ran). With a hash of `model.py` as version and
  folder, four lines more and not in the documentation, both edits: 12 computed, right (ran).
- **parallel**: 2 at a time by `executor="thread", max_workers=2`; with `@sweep`, `"process"` too (ran). Cells of one seed
  only: the seeds' stores come one after the other. The parent alone writes.

## The other ways (same probes)
- **One store for all**: 15 lines, nothing by hand. As above but for `extended`, which fails.
- **A store per cell**, by `product` and `xr.combine_by_coords(parts, combine_attrs="override")`: 17 lines,
  the same in fresh, killed, failing and extended, and any axis can grow. We did not take it: xsweep then
  sees no grid, and its executors, which run the cells of one store, have one cell each.

## Limits the probes do not show
- Killed while a store is being made (between `store.py:226` and `228`), it leaves a folder that each later
  run refuses, `--unlock` or not: "exists but was not written by xsweep". Ran with an exit put there; the
  folder has to be deleted by hand.
- A cell that returns NaN counts as done (ran). Every result is stored as float64 (`plan.py:83`).
- Zarr replaces files atomically (`zarr/storage/_local.py:108`), values before status (`sweeper.py:541`).
- Overhead (500 cells, one store): 3.1 ms a cell with a chunk for each, 0.16 by default; 11 with a store
  for every four cells, as here (ran). WHY says "about a tenth of a millisecond".

## Questions
- **SLURM**: none. WHY: "It is not a scheduler, not a workflow engine, not a cluster tool." LIMITS: "Dask is
  an executor backend, not implemented in v0", and array tasks that share a store are "out of scope". An
  object with a `map_unordered` method can be the executor (`policy.py:77`): one for SLURM is by hand.
- **Labeled arrays**: its input and output. **Statistical tests**: none. **Code changes**: `version`, by hand.
- **What a small sweep library does not do**: a plan before the run (`explain`), equal points computed once
  (`dedup`), functions that take a whole axis or a batch of points, outputs with dimensions of their own.
