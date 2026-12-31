# Krum 0.10.1 (orchestration layer only), Python 3.13

Sources: `O`, `E`, `H`, `S`, `T` are `__init__.py`, `execution.py`, `hashing.py`, `storage.py`, `tracing.py` of the
installed `krum/orchestration/`; TUTORIAL is <https://calicarpa.github.io/krum/tutorials/structured_experiments.html>;
PAPER is <https://arxiv.org/abs/2612.08270>; ADR is the repository's
`notes/adr-2026-10-02-orchestrator-v2-a-design.md`. "Ran" is measured, "stub" is measured with a `train` that does not
train, the rest is read. No network call in the package, so no telemetry.

Krum is a library for Byzantine-resilient learning. Its orchestrator is general: it runs any Python function. It is in
every PyPI release, from 0.9.0 (2026-10-04) on; the seven files of 0.10.1 are those of `main` on 2026-12-31.
**Install.** `requirements.txt` takes torch and torchvision from PyTorch's CPU pages by `--find-links`. With
`--extra-index-url` uv finds no solution: that index also has an old `packaging`, and uv looks no further. The
orchestrator imports neither: `uv pip install --no-deps krum`, pandas and xarray were enough (stub).
**Script.** TUTORIAL's grid: loops that call `orch.run` in a `with Orchestrator(...)` block, then
`get(...).to_pandas()`. A function's return value is dropped (`E:173`), so `accuracy` pushes it to a `Metric`. By
hand: the axes and `to_xarray`.

## Probes
- **fresh**: 12 cells, right. A cell is a folder, `results/<key>/`: `manifest.json`, `deps.json`,
  `metrics/accuracy.csv`, `DONE`. The manifest has the parameters, commit, branch, whether the tree was dirty, and the
  version of every installed package. Its own results make the tree dirty: the first cell has `dirty: false`, the
  other eleven `true`, and it warns "the stored commit will not reproduce them" (`O:726`). With `results/` in
  `.gitignore`: `false` for all, no warning (stub).
- **again, extended**: 0, and 4 new with 0 old. "A run already recorded there is skipped" (TUTORIAL; `O:617`).
- **killed**: 0 of 5 again. A cell is built in `.staging` and "renamed into place only once its marker is written"
  (`S:12`). The killed cell's staging folder stays until `orch.store.prune_staging()` (stub).
- **failing**: 7 others finish, exit 1, the next run computes 5 (the failed one and the 4 not started). By design: "A
  drain is fail-fast, so the job that raises stops it" (TUTORIAL; `O:17`); no option changes it. By hand,
  `orch.drain()` after each `orch.run`, in `with suppress(RunFailed):` (3 more lines): 11 finish, 1 next, but the
  first run exits 0 with NaN for the failed cell (ran). We left it out, as for the other tools that stop.
- **edited**: both edits: 12 computed, right. Nothing is listed. The key of a cell hashes the function's bytecode and
  what it names, "bytecode, closures, referenced globals, class bodies" (`H:143`), through every module "loaded from a
  file outside the standard library and outside every site-packages directory" (`H:154`). "Only the jobs enqueued here
  are read" by `get` (`O:740`), so old and new do not mix.
- **parallel**: Krum has none: "Jobs still run one at a time" (`E:194`), "planned" (PAPER, p. 8, Table 4). A subclass
  that gives `SubprocessRunner(workers=2)` still ran one at a time (ran). The edit in `tool.json` is by hand: joblib
  runs one orchestrator per cell in two processes on the same folder, then the script's own finds all twelve done.

## What counts as a change (stub)
| change | cells computed |
| --- | --- |
| a comment above or inside `train` | 0 |
| its docstring | 12 |
| an edit undone | 0: the old folders are still there |
| a helper that `train` calls, in a folder outside the project | 12 |
| a helper in a module imported inside `train` | 12, `plan()`: "extra:bump changed" |
| the contents of a file that `train` reads | **0, stale**, no warning |
| `pip install` of a package that nothing here uses | 12 |

The fifth is tracing: "a job records which owned functions it actually entered" (`T:11`), on by default. In the last,
all installed packages are compared as one hash (`S:211`), so a new version of scikit-learn is noticed, and so is what
has nothing to do with the study. `Orchestrator.plan` tells, before anything runs, what would run and why;
`force=True` runs all.

## Questions
- **SLURM**: none. "the whole orchestration still runs on a single machine" (ADR:21); "single host" (PAPER, p. 8).
- **Labeled arrays or tables**: a table of its own, `MetricTable`, with `to_pandas`, `to_dict`, `to_csv`.
  **Statistical tests** between methods: none in the orchestrator.
- **`isolate=True`**, a new interpreter for each cell: failing and the edited constant came out the same (ran); each
  cell took about 5 s, against 1.5 s, on a busy machine. Off by default; we left it off.
- **Docs against code**: "the remaining jobs stay queued" after a failure (`O:18`), but the queue is cleared
  (`O:694`).
- **Beyond a small sweep library**: metrics by step, plans with reasons, a live progress line; and the aggregation
  rules, attacks and simulations that the library is for.
