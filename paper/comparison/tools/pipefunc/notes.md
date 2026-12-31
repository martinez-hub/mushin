# pipefunc 0.94.0, Python 3.13

`D` is <https://pipefunc.readthedocs.io/en/latest>, `S` the installed `pipefunc/`.
No telemetry found in the source. Nothing in `sweep.py` is a hand-written workaround.
pipefunc keeps results in two ways. `run_folder=..., resume=True` finishes one fixed
grid. The disk cache (lines 9 and 13) is keyed by a function's source and each cell's
arguments: "Cache survives across pipeline runs and process terminations."
<D/concepts/caching/> We use the cache, because `resume=True` refuses a larger grid.
RESUME is the same script with `resume=True` in place of the cache (11 lines, not 12).

## Probes (two full runs agree)

- **fresh**: 12 cells, right dataset. The axis names in `mapspec` (line 8) become the
  dimensions and the inputs their coordinates; "Use Descriptive Indices"
  <D/concepts/mapspec/>. `accuracy` has dtype object: `to_xarray` casts by the return
  annotation, which `train` lacks (`S/map/_result.py`). No commit or library version is
  recorded; a run folder's `run_info.json` would hold pipefunc's own version only.
- **again**: 0 computed, all from the cache.
- **killed**: 5 finished, 0 computed again; RESUME and `parallel=False` the same. A
  worker writes its cell as it ends (`S/map/_run.py:1009`), not atomically
  (`S/cache.py:627`): after I emptied one cache file by hand, `map` raised `EOFError`.
- **failing**: the other 11 finish, `map` raises, exit 1; the next run computes 1.
  RESUME the same. This is the default process pool emptying its queue before the error
  is raised: with `parallel=False` it stops at the failure (7 finish, then 5 computed).
  The documented way to go on is `error_handling="continue"`: "so the run can continue"
  <D/concepts/error-handling/>. We leave it off, since the `ErrorSnapshot` is then kept
  as the cell's result, in the cache and in a run folder alike: 11 finish, the next run
  computes 0, and the cell stays an error (`S/map/_run.py:996-1009`;
  `S/map/_storage_array/_file.py:248` only looks for a file). `map` itself then returns
  normally; the probe shows exit 1 because `probe.report` cannot make it a float.
- **extended**: 4 new, 0 old. RESUME fails, 0 computed: "Shapes do not match previous
  run, cannot use `resume=True`" (`S/map/_run_info.py:634`). By design: "Shapes and
  MapSpecs are always validated regardless of this setting." <D/reference/pipefunc/>
  I found no documented way to extend a run folder.
- **edited**: STALE: 0 computed, the old dataset, no warning; RESUME the same. The key
  holds the source of `train` alone, and the edit is to a constant beside it: "The
  fingerprint covers the function's own source only." <D/concepts/caching/> An edit in
  the body of `train` changes the key, because lines 5-6 wrap `train` itself; on a toy
  function the cache then computed every cell again and RESUME none.
  Optional, documented, by hand: "define a custom `__pipefunc_hash__` method if you need
  to include more context". With `model.train.__pipefunc_hash__ = lambda:
  inspect.getsource(model)` (2 more lines): 12 computed, right dataset; `again` still 0.
  That covers `model.py` only, not what it imports.
- **parallel**: 2 at a time with `executor=ProcessPoolExecutor(2)`. Without it `map` uses
  one process per core, so the other probes ran in parallel too: "A
  `concurrent.futures.ProcessPoolExecutor` is used (only if `parallel=True`)."
  <D/reference/pipefunc/>

## Questions

- **SLURM**: yes, by the `adaptive-scheduler` package (extra `adaptive`) and `map_async`;
  not run here. "Submit jobs using SlurmExecutor." <D/concepts/slurm/>
- **Arrays**: `to_xarray()` and `to_dataframe()`. <D/examples/physics-simulation/>
- **Statistical tests between methods**: none in `S` or the docs.
- **Code changes**: a hash of each cached function's own source (since 0.93.1).
- **What a small sweep library does not do**: pipelines of many functions with map-reduce
  between them, type checks between functions, graph drawings, profiling, SLURM resources
  per function, Zarr storage, adaptive sampling, a CLI or MCP server for a pipeline.
