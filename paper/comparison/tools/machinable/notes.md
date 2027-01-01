# machinable 5.2.0, Python 3.13 (it needs 3.11 or later)

Every quote is in the released docs (the sdist) and on <https://machinable.org>, which
also describes unreleased features. `S` is `site-packages/machinable`. No telemetry.

## Probes

- **fresh**: 12 cells, right dataset. One record per configuration and `save_result` are the
  tool's. The grid is a loop, as in the quickstart ("a sweep is just a loop"), and the table
  of scores and its conversion to xarray are by hand. The tool has a grid (`axis_grid`,
  `~~grid`) and a table (`as_dataframe`), which take four lines more here: the table holds the
  configurations, not the results. The git commit is recorded only inside
  `with Project("."):` (ran; one more line), which the study does not need: the docs say "For every run, three kinds of provenance are recorded automatically"
  <https://machinable.org/guide/provenance>, but `S/execution.py:427` returns if no
  `Project` is entered: the quickstart's script and command line record no commit. No
  scikit-learn version either way.
- **again**: 0 cells: "`get(...).launch()` for an existing one is a cached no-op."
  <https://machinable.org/guide/identity>
- **killed**: no finished cell runs again. The dead run still holds its claim, so the
  next run waits until its heartbeat is stale: "The default window is 90 s"
  <https://machinable.org/design/format>. With a stub the rerun took 95 s, or 17 s with
  `MACHINABLE_HEARTBEAT_WINDOW=12`. A cell that raises releases its claim: no wait.
- **failing**: the loop is ours, so "n/a" in the table: `launch` raises at the first failure and exits 1, so the 4 cells after it
  do not start (7 others finished); the next run computes those and the failed one, 5.
  The docs name no option to go on. With `multiprocess.py` (tried with a stub `train`) the
  11 others finish, as `Pool.map` runs every task before it raises; the next run does 1.
- **extended**: 4 new, 0 old.
- **edited**: STALE by design: "changing code does not silently invalidate results; you
  decide when a result is stale and clear it explicitly (`cached(False)`)"
  <https://machinable.org/comparison>. Any edit is alike: `train`'s body, SPLIT, `Digits`
  itself. Two ways round it gave the right scores with a stub: `cached(False)` on each run,
  or 3 lines by hand, an `on_compute_predicate` that returns `file_hash("model.py")`.
- **parallel**: 2 at a time, by a hand-written `Execution` (`multiprocess.py`, 11 lines,
  NOT counted in `glue`; the serial study does not use it). The docs' own `Multiprocess`
  <https://machinable.org/guide/execution> maps `self.dispatch_interface` over
  `self.interfaces`; run as printed it raises `PicklingError` in 5.2.0, because each
  `get` executes the module again (`S/utils.py:448`) and leaves stale classes. Ours
  passes ids instead. It relies on fork, Linux's default before Python 3.14.

We keep the runs that `launch` returns. The quickstart's `get("digits").all()` matches only
the default configuration in 5.2.0 (1 of the quickstart's 3 runs) and raises here, without
defaults.

## Questions

- **SLURM**: a community integration, a module fetched by URL into the project: "Submit
  runs to the Slurm scheduler." <https://machinable.org/integrations/slurm>; "not part of
  machinable core". One `sbatch` per run. Not run here.
- **Labeled arrays or DataFrame**: a pandas DataFrame of configurations; no xarray.
- **Statistical tests between methods**: yes, stored as records themselves: Welch, Student
  or Mann-Whitney (`outperforms`), one-sample t, Friedman with ranks
  <https://machinable.org/mcp/reference-inferences>. `outperforms` was run on a stub. They
  need scipy and a method that returns the score; no paired two-method test, and "it never
  corrects silently" for multiple comparisons.
- **Changes to the project's code**: recorded, not acted on: the commit, a dirty flag and a
  hash of the uncommitted diff. `verify()` compares them on request, but a run made on a
  clean tree still verifies after an uncommitted edit (`S/manifest.py:190`). Unless
  `storage/` is git-ignored, every cell's hash differs, as the results themselves count.
- **What it does that a small sweep library does not**: objects reloaded with their
  methods, a provenance graph, dispatch from several machines that runs a cell once, S3
  storage, resuming inside a cell, an HTTP API, web and terminal clients, an MCP server.
