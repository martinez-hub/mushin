# Using mushin: a guide for AI coding agents

This guide is for a coding agent setting up an experiment for a scientist or
engineer. The copy that `python -m mushin guide` prints matches the installed
mushin, whose version is its first line. A copy read from the web describes the
newest mushin; most of it applies from 0.10 on. For exact signatures, use
`help(obj)`.

## What mushin is

mushin runs a Python function over a grid of parameters and seeds, and returns
the results as a labeled `xarray.Dataset` (or a pandas table), with each run's
provenance and paired statistics across seeds. The function can use any
framework: scikit-learn, XGBoost, plain NumPy or PyTorch. mushin installs no
framework itself: torch and pytorch-lightning come with the `lightning` extra
(before 0.23, with mushin), and the optional evaluation layer (metric
batteries, `compare`) brings torch too.

## Install

The PyPI name is `mushin-py`, and the import is `import mushin`. The PyPI
package named `mushin` is not this project.

| Install | Adds |
|---|---|
| `pip install mushin-py` | sweeps to datasets, provenance, resume |
| `pip install "mushin-py[eval]"` | `compare_methods` (needs scipy), `compare`, metric batteries, `mushin.llm` |
| `pip install "mushin-py[viz]"` | matplotlib, for plots |
| `pip install "mushin-py[netcdf]"` | saving datasets as `.nc` files |
| `pip install "mushin-py[slurm]"` | `launcher="submitit_slurm"`, to submit cells to a SLURM cluster (adds hydra-submitit-launcher) |
| `pip install "mushin-py[zen]"` | hydra-zen, for configs built with `builds` or `make_config`. mushin itself does not import it, and since 0.23 does not install it |
| `pip install "mushin-py[lightning]"` | torch and PyTorch Lightning, for `HydraDDP`, `HydraFSDP`, `MetricsCallback` and torch-format (`.pt`) files; without it each of these raises an ImportError naming it. Needed since 0.23 by any task that imports torch or Lightning, unless the project installs them itself |
| `pip install hydra-joblib-launcher` | `launcher="joblib"`, to run cells in parallel (a Hydra plugin, not an extra) |
| `pip install hydra-ray-launcher` | the Ray launcher, to pack several jobs onto each GPU (a Hydra plugin, not an extra) |

Python 3.11 to 3.15 is supported. Intel macOS is not.

## Choosing an entry point

| Job | Use |
|---|---|
| Run a function over a grid of parameters and seeds | `@mushin.sweep` |
| Collect results yourself, or train with Lightning | `mushin.MultiRunMetricsWorkflow` |
| Compare methods across seeds, with significance | `mushin.benchmark.compare_methods` |
| Score torch models on a metric battery | `mushin.compare` |
| Train several methods, then compare them | a sweep whose task trains and saves one model, then `mushin.compare` on the saved models; see Train, then compare (Going further) |
| Compare LLM systems | score each item yourself, then `mushin.llm.compare_scores`; see LLM evaluation (Going further) |
| Inspect finished runs | `mushin.show`, `mushin.best`, `mushin.diff` |
| Run cells in parallel on one machine | `launcher="joblib"` |
| Run several jobs on each GPU | Ray; see the GPU packing guide (Going further). `pin_gpu_round_robin` needs a fresh process per job, which joblib does not promise: a worker runs a later job once its own has ended, and later sweeps in the same Python process; the pin raises then rather than mispin |
| Run each cell as a SLURM job | `launcher="submitit_slurm"` with `launcher_config=mushin.slurm(...)`; for many short cells, `mushin.slurm(..., cells_per_job=20)` runs 20 cells per job; add `wait=False` to submit and return at once, then `mushin.collect(working_dir)` once the jobs have ended. See the SLURM guide (Going further) |
| Train one cell across several GPUs or nodes | the multi-node guide (see Going further) |

## A template experiment

Write the experiment as one script in the scientist's project. Leave their code
where it is: the sweep task is a new module-level function that calls it and
returns a dict of numbers. Do not put `@mushin.sweep` on their function. It
replaces the function with a sweep handle, which cannot be called, so their
other call sites break. The template's statistics need the `eval` extra:
`pip install "mushin-py[eval]"`.

```python
import random

import mushin
from mushin.benchmark import compare_methods


# The scientist's code. Import theirs; this stub stands in for it.
def train_and_evaluate(method: str, lr: float, seed: int) -> float:
    rng = random.Random(seed)
    base = {"baseline": 0.70, "new": 0.75}[method]
    return base - abs(lr - 0.01) + rng.gauss(0, 0.005)


# The sweep task: a new module-level function that calls their code and
# returns a dict of numbers. Never decorate their function itself.
@mushin.sweep
def experiment(method: str, lr: float, seed: int):
    return {"score": float(train_and_evaluate(method, lr, seed))}


GRID = dict(
    method=mushin.multirun(["baseline", "new"]),
    lr=mushin.multirun([0.001, 0.01]),
    seed=mushin.multirun(list(range(6))),  # 6 seeds: the floor for 2 methods
)
RUN_DIR = "runs/compare-v1"  # under a gitignored runs/; one per sweep

if __name__ == "__main__":
    plan = experiment.run(**GRID, working_dir=RUN_DIR, dry_run=True)
    assert plan["num_cells"] == 24, plan

    ds = experiment.run(**GRID, working_dir=RUN_DIR, on_error="nan")
    print(experiment.workflow.to_dataframe().head())

    # compare_methods needs exactly the dims (method, seed): select lr away.
    table = compare_methods(ds.sel(lr=0.01))
    print(table)  # mean_diff = method_a - method_b
    print("results in", experiment.workflow.working_dir)
```

What it does:

- `dry_run=True` prints the grid and returns
  `{"num_cells", "axes", "fixed", "working_dir"}` without running anything.
  Check `num_cells` before every expensive run.
- Each `mushin.multirun([...])` argument becomes a dimension of `ds`, here
  `(method, lr, seed)`. A plain value, such as `lr=0.01`, is fixed for every
  cell.
- `experiment.workflow` is the `MultiRunMetricsWorkflow` of the latest `run()`
  call, a dry run included: read its `failures`, `skipped`, `working_dir` and
  `to_dataframe()` right after the run you care about.
- `compare_methods` takes one score per method and seed: every data variable
  must have exactly the dims `method` and `seed`. Any other swept dimension,
  `lr` here, must be selected away first (`ds.sel(lr=0.01)`, or a loop over
  its values) or averaged over (`ds.mean("lr")`); a dataset with another
  dim, even one of size 1, raises a `ValueError` that names it. It runs a
  paired test (Wilcoxon by default) for each pair of methods across seeds,
  and corrects the p-values for the number of pairs (Holm). Its table has
  `mean_diff` and `effect_size`, the raw and corrected p-values, and
  `significant`. `mean_diff` is `method_a - method_b`, so a negative value
  means `method_b` scored higher. A NaN score the sweep did not record as a
  failure (a metric that a seed's predictions leave undefined, such as a
  correlation over constant predictions) leaves that seed out of the pairs
  it belongs to, with a warning; failed cells are refused (see Failures).

## Rules that prevent wrong results and wasted compute

Sweep a value with `mushin.multirun([...])`. A bare list raises:

```python
try:
    experiment.run(method=["baseline", "new"], lr=0.01, seed=0, dry_run=True)
except TypeError as e:
    print(e)  # ... wrap them: `method=mushin.multirun(['baseline', 'new'])` ...
```

To pass a list as one value instead, use `mushin.hydra_list([...])`. The other
rules:

- **Return a dict of numbers.** The values are converted to JSON into each
  cell's `mushin_metrics.json`. Any other result (a bare number, a list, a
  pandas Series) fails its cell with a `TypeError`; return one number as
  `{"score": value}`, or `None` when the cell records no metric.
- **Pass plain values.** `run()` writes a value that is not None, a bool, an
  int, a float or a str (a `Path`, an `Enum`) into Hydra's override as its
  text, and refuses it before launch unless the field is typed to read it
  back (`data: Path` in a dataclass config). A `@mushin.sweep` function's
  config is untyped: pass `str(path)` or `member.name` and make the value in
  the task.
- **Sweep with Hydra's basic sweeper** (the default). `run()` refuses the
  Optuna, Nevergrad and Ax sweepers before any job runs: they pick each trial
  from the last one's result, and their trials form no grid. Run such a
  search as its own step, then sweep the points it finds (the workflows
  guide's "Hyperparameter search"). Give every axis to `run()`, as a keyword
  or in `overrides=`: it also refuses a sweep written into the config's own
  `hydra.sweeper.params`, whose axes its dataset cannot see.
- **Each cell runs in its own directory**, so a relative path in the task
  resolves there, not in the project. Build input paths from
  `mushin.original_cwd()`, for example
  `mushin.original_cwd() / "data" / "train.csv"`.
- **Check the size first.** Run with `dry_run=True` before anything expensive.
  `confirm_above=N`, or the `MUSHIN_MAX_CELLS` environment variable, refuses a
  grid of more than `N` cells. A `MUSHIN_MAX_CELLS` that is not a whole number
  (`1e4`, `10,000`) raises a `ValueError`; empty means unset.
  `max_total_seconds=T` stops starting cells `T` seconds after the first cell
  that computes, and records the rest as skipped.
  A later `resume=True` runs them, with no time limit unless it passes
  `max_total_seconds` again, which starts a new clock. Under
  `launcher="joblib"` every worker honors the same deadline, so `T` bounds the
  elapsed time, not the compute summed over the workers, and each worker can
  finish a cell it started just before the deadline: the sweep can run past
  `T` by up to one cell per worker.
- **Failures.** With `on_error="nan"`, the sweep goes on when a cell raises:
  the cell becomes NaN, `experiment.workflow.failures` lists it, and its
  traceback is in `mushin_error.txt` in the cell's directory, after a first
  line naming the run (`mushin run: <id>`; for a SLURM job that ended without
  returning, killed or unable to import the task, a summary line naming the
  job's log, then submitit's message). `compare_methods`
  then refuses the incomplete grid with `IncompleteSweepError`, unless you pass
  `allow_incomplete=True`. Fix the cause, then rerun the same script with
  `resume=True`.
- **Explore with `sample=N`.** It runs N cells of the grid and records the
  rest as skipped; a later run with `resume=True` and no `sample` fills them
  in.
- **Resume.** `resume=True` with the same `working_dir` reruns the cells that
  are incomplete or whose config, task function or project code changed:
  every project file the task's module (and `pre_task`'s) imports, directly
  or through other project files, and the modules of the classes the config
  names as `_target_`, each with its packages' `__init__.py`. An edit anywhere
  in such a file re-runs the cells; a comment, a docstring or formatting
  does not (any edit to the task function's own source does, a comment
  included, and so does a change to the arguments a `functools.partial`
  task binds, or to the values a task closes over or the defaults its
  source does not write as literals, as one a factory makes does
  (`def task(x, factor=scale)`), a function among them by its own code,
  defaults and closure, or to the attributes of an object that is the task or
  whose method is (`Trainer(lr=0.1).fit`); the same goes for a `pre_task`). In
  the driver
  script, only what the task's definition can
  reach by name counts, and a project module the script imports and never
  names (it registers the models, say), not the `run(...)` call, top-level
  calls, `print` calls or what only they read, so extending the grid is not
  an edit. Renaming the script or module that defines the task is one, and so
  is moving the task to another file, or starting that file another way (an
  import of what was a script, `python -m pkg.study` for `python study.py`):
  the cells run again once. Do that between sweeps, not during one. A sweep or
  a `cache_dir` of mushin 0.23.4 or earlier does not show every such move:
  resume the sweep once before moving its code, and start a new cache after. In
  a notebook, the
  functions and classes its cells define that
  the task reaches by name, or that an annotation of that code names (a
  string one too; not through a type alias such as `Opt = Optional[Helper]`),
  count, by their definitions, as the kernel holds
  them when the run starts; no value the notebook holds does (a number, a
  model name, a dict config), so pass values as swept parameters.
  On Python 3.13 and earlier,
  after editing a class an annotation that is not a string names, re-run the
  cell that annotates with it too. For such a task, every
  project module a cell imports counts too, so with `cache_dir=`, importing
  another one in a cell can make the cells compute again. Re-running a
  class's cell when mushin cannot tell its version apart from another kept
  one (a class a function makes, or on 3.11/3.12 a cell stating it twice)
  can make a resume re-run the cells too. A class that a cell run after
  `import mushin` makes without stating it (in a `%%time` cell, by `exec`,
  `%run` or a `global` factory, or a copy such as
  `dataclass(slots=True)(C)`) is not read, but re-runs the cells whenever
  that cell runs again and after a restart. A resume on another Python
  version can also re-run the cells of a class stated more than once in its
  cell. A module loaded other than by a cell's `import` statement
  (`importlib.import_module`, a plugin loader, an import in a `%%time` cell)
  may not be compared, nor may a module named only in a string annotation
  (`"pkg.sub.Model"`), nor may a class no `class` statement makes
  (`type(...)`, `make_dataclass`), or a class of which one cell holds more
  than one version (two `class` statements run, or a statement and a class
  bound from elsewhere), nor what an IPython input transformer changes in a
  cell, nor a cell holding a form feed, a vertical tab or another character
  that ends a line for `str.splitlines` (not a newline or a carriage return)
  that the shell's history does not hold and mushin did not see run (such
  as one `%run` runs from a notebook or an `.ipy` file, a silent one, or one
  run inside another cell before `import mushin`; a cell holding one can
  also re-run the cells), and a class a background thread
  or a callback makes while a cell runs may be taken for that cell's: after
  editing one, use a new `working_dir`. `run()` can import an
  `importlib.util.LazyLoader` module that has not run yet, even one the task
  does not use: import such modules before `run()`. Resume does not see an installed
  package, data files, code reached only through some other string, or a new
  value of a command-line option or environment variable the task reads through
  a global (`ARGS = parser.parse_args()`): pass such a value to `run()` as an
  argument of the task (`lr=args.lr`), which is compared. A run that resumes or
  uses `cache_dir=` warns where it can tell from the source that the task reads
  an option; no warning does not mean that it reads none, and it can name one
  that only an unused method of the task's classes reads. After any other such
  change, use a new `working_dir`. A task whose source no file holds (piped
  to `python`, `python -c`, made by `exec`) has no code fingerprint: a
  resume does not see edits to it and `cache_dir=` is not used (a run with
  either says so), so define the task in a file. `cache_dir=` keys on the same fingerprints. Hydra still
  lists every cell when a resume launches; the completed ones return their
  saved metrics without running, wherever the new grid puts them. A resume
  whose config cannot be resolved (an unset `${oc.env:...}`) reuses no cell
  it cannot check: each runs again, and fails, with a warning; a later resume
  under the config that computed a cell's earlier result still reuses it.
- **One run at a time per `working_dir`.** While a `run()` or
  `mushin.collect` runs there, a `run()` started there from any process
  raises a `ValueError` naming the one running (its process and host): two
  runs would write the same cells. Wait for it, or stop it; a killed run
  holds nothing, and `resume=True` then reuses what it completed. A submitit
  run killed while it sent its jobs leaves a `mushin_jobs/*.sending` file,
  and `run()` raises a `RuntimeError` naming it and where to look for the
  jobs; delete it once they are over, or were never sent.
- **`compare_methods` needs exactly two dims, `method` and `seed`,** and
  `method` labels that stay distinct as text (it names them by `str()`, so an
  integer id is fine). Select or average away other dims on the Dataset first:
  `ds.sel(lr=0.01)`, or `ds.mean("lr", keep_attrs=True)` (older xarray drops
  attrs in a reduction unless asked). The record of failed cells lives in
  `ds.attrs`, and `compare_methods` checks it there: `ds["score"]`, and
  anything built from it, has lost it, so an incomplete sweep would be
  compared without a word. Check `wf.is_complete` before comparing. Rename
  yours if needed (`ds.rename({"model": "method"})`). To pick one method, use
  `ds.sel({"method": "new"})`: `ds.sel(method="new")` does not select, since
  `method` is also a keyword of `sel`. Two methods whose scores are each the
  same for every seed in a metric get NaN for their pair in that metric, and
  `significant` False: untested, not a tie. Against a method that varies, one
  that does not is tested, on the other's seed variance alone.
  `compare_methods` warns of such a method only when it holds in every
  metric, so check the NaN p-values.
- **Seeds.** With `k` methods there are `m = k * (k - 1) / 2` pairs, and with
  Wilcoxon a pair can only be significant at 0.05 if
  `m * 2 ** (1 - n) < 0.05` for `n` seeds. So use at least 6 seeds for 2
  methods, 7 for 3 and 8 for 4; `compare_methods` warns when the seed count
  cannot reach significance for the pairs it corrects over. These are floors,
  not enough power: a real but small difference needs more seeds.
- **Make each seed an independent repeat.** The statistics treat seeds as
  independent. If each seed only re-splits one small dataset into train and
  validation, the runs share most of their data and the p-values come out too
  small. Prefer a fixed held-out test set, with the seed varying only the
  model's own randomness (initialization, data order, subsampling). Otherwise
  say so in the report: `compare_methods` has no correction for overlapping
  splits.
- **Choose on some seeds, test on others.** Pick settings (a learning rate, a
  regularization strength) on exploration seeds, then run the comparison on
  fresh seeds: choosing and testing on the same seeds overstates the winner.
  If a knob means something different for each method, sweep a level
  (`level=mushin.multirun(["low", "high"])`) and map it to each method's value
  inside the task. Then select each method at its own level on the Dataset,
  for example `ds.sel(level=xr.DataArray(["high", "low"], dims="method"))`
  (in the order of `ds["method"]`), which keeps the record of failed cells.
- **Commit before the final runs.** Each cell's `mushin_provenance.json`
  records the git commit and whether the tree was dirty, and untracked files
  count, as do a task file `.gitignore` names and an edit hidden by
  `git update-index --assume-unchanged`. The tree is the one holding the
  task's source (`git.root`), else the one you launched from, and then
  `dirty` is null: that commit does not hold the task. Add `runs/`,
  `__pycache__/` and any logs to `.gitignore`, commit, and check that
  `git status --porcelain` prints nothing before the final run.
- **Record the environment of the final run** with `capture_env=True`: it
  writes the full package list to `mushin_env.txt` in the sweep directory.
  Each cell's provenance lists only mushin's own stack (mushin, torch, numpy,
  Lightning, Hydra, hydra-zen, OmegaConf), not, for example, scikit-learn.
- **`best()` is per cell unless you pass `over=`.** `mushin.best(root, "score")` returns the single
  best cell, which is one seed. To pick a configuration, average over seeds:
  `mushin.best(root, "score", over="seed")` returns the configuration with
  the best mean, counting only configurations with a result at every seed
  another has (older versions: `ds["score"].mean("seed")`).
- **An LLM judge's reply must be one `llm_judge` reads.** Its default
  `parse` reads a reply by a fixed grammar (a JSON object with a `score`
  key, `score: X` labels, a leading `yes` or `no`, a leading number) and
  raises `ValueError` on any reply it cannot read as one score, rather than
  guess. A reply read by its verdict or leading number is refused if it
  mentions a score in any other form. One read by its labels is refused
  unless every mention states the score read. Pass `parse=` if your judge
  replies in another format or on another scale.
- **On Windows, set `PYTHONUTF8=1`** (or run `python -X utf8`) when output is
  captured: a pipe then writes in the ANSI code page (cp1252 on Western
  systems), and printing a character it lacks fails. mushin's own console
  output does not fail there (except `python -m mushin guide --path`, which
  exits with an error rather than print a path the code page cannot show),
  but the rest of a run (your code, the libraries it calls, their logs)
  still can, so set it anyway.

## Running long sweeps from an agent

An agent's shell commands time out, and a sweep can take hours. Put the sweep
in a script, like the template, with a fixed `working_dir` under the gitignored
`runs/`, and start it in the background, with its log under `runs/` too:

```bash
mkdir -p runs
date -u "+%Y-%m-%d %H:%M"  # note when it started, in UTC
nohup python experiment.py > runs/compare-v1.log 2>&1 &
```

Then poll it:

```bash
python -c "import mushin; mushin.show('runs/compare-v1')"
```

`show` prints one row per cell that has started, with its status (`running`,
`completed`, `failed` or `skipped`) and metrics; on the submitit launchers, a
cell whose job is submitted but has not started is `queued`. After the rows
it prints the latest run's progress, for example `run 3f2a9c1e, started
2026-11-29 10:02 UTC: 12 of 24 cells done (11 completed, 1 failed), 2
running, 10 not started; not finished`, and returns it as `.progress`. Go by
that line, not by counting rows: only the cells this run has reached have
rows (in a reused `working_dir`, an earlier run's cells are not listed until
this run reaches each one), and the line counts the cells not started too.
A row of another run (a record a late job of an earlier run wrote in a dir
of this run, or a queued cell of an earlier run's launch) comes with a `run`
column, which names each row's run by the first 8 characters of its id; the
line counts such rows as from earlier runs, and `best`, `diff`, the export
and a reload leave a late record out. A cell whose record is missing (its
job died before recording anything, or a late record took its dir) is still
a `failed` row when the run's manifest says it failed; so is a cell that
failed because another cell of the run held its directory (a subdir that
gives two cells one directory, which `run()` could not check before the
launch).
A last line, when there is one, counts the completed results a resume set
aside under `.mushin/` that no cell directory records: a later resume
reuses them, so a cell listed `failed` may still have its result there. A
cell whose `mushin_metrics.json` is not the file its record wrote (a write
cut short) is listed `failed`, with a warning; a resume does not reuse that
file. One beside a record that says its task returned None is ignored.

The line describes the run your script started only once its `started` time
is no earlier than the time you noted. Before the script launches its cells
(while it imports and checks its arguments), the line is still the previous
run's, which may read `finished`. A fresh `working_dir` does not exist
until the run launches its cells, and `mushin.show` raises
`FileNotFoundError` for a directory that does not exist, so check for it
first; until the run's line is written there, `.progress` is `None`. If the
script exits before its run appears, it failed before launching: its log
says why. The run has finished once it has written its manifest:

```bash
python -c "import os, mushin; d = 'runs/compare-v1'; p = os.path.isdir(d) and mushin.show(d).progress; print(p and (p.started.isoformat(), p.finished))"
```

If the process has exited and `finished` is `False`, the run stopped early:
it raised (under the default `on_error="raise"`, a failed cell makes the run
raise, and the log ends with the traceback) or it was killed. Fix the cause,
then rerun with `resume=True`. In mushin 0.20 and earlier, `show` prints no
progress line: there, count the `completed` rows against the dry run's
`num_cells`, in a `working_dir` no earlier run used.

Use the default launcher for a sweep you run this way. If the process died
with cells still `running`, check that nothing from that run is still alive
before you relaunch the same script with `resume=True`: with
`launcher="joblib"`, the worker processes outlive the main one and keep
computing cells. On SLURM the jobs keep running too, and a `run()` on that
`working_dir` refuses to start while it finds them queued or running;
`mushin.cancel(working_dir)` cancels them and returns their ids (with
`dry_run=True` it only lists them).

To leave a SLURM sweep running without a live process, pass `wait=False`:
`run()` submits the jobs and returns a dict (`working_dir`, `run_id`,
`submitted`, `job_ids`) instead of the result. Once the jobs have ended,
`mushin.collect(working_dir)` returns the dataset, from any session (for a
relative `working_dir`, one in the directory `run()` was called in); it
raises, writing nothing, while any job is queued or running. A `run()` on that
`working_dir` is refused until the run is collected or its jobs have ended.

## Where results go, and how to reload them

A sweep writes to its `working_dir`, or by default to `multirun/<date>/<time>/`
under the directory it was launched from:

```text
runs/compare-v1/
  multirun.yaml                the sweep's overrides
  mushin_sweep_manifest.json   every cell's status, written when the run ends
  mushin_jobs/                 submitit launchers: the jobs a run has not waited on or collected
  .mushin/                     completed results a resume set aside, kept while no cell
                               directory records them (safe to delete while no run is
                               under way: a later resume then computes those cells again)
  0/, 1/, ...                  one directory per cell, holding:
    mushin_cell_status.json    completed, failed, skipped or running
    mushin_metrics.json        the dict the task returned (none if it returned None)
    mushin_error.txt           "mushin run: <id>", then the traceback or job log path
                               (failed cells, on_error="nan")
    mushin_provenance.json     git commit, package versions, hardware if torch ran
                               (cells that ran; a reused cell holds its result's)
    mushin_workflow.log, .hydra/
```

Reload a finished sweep, for example in a new process:

```python
from mushin.workflows import MultiRunMetricsWorkflow

wf = MultiRunMetricsWorkflow().load_from_dir("runs/compare-v1", "mushin_metrics.json")
assert wf.is_complete, wf.failures + wf.skipped  # every cell has a result
ds = wf.to_xarray()  # the same (method, lr, seed) dataset as above
```

A reloaded sweep with failed, skipped or unfinished cells is not complete, and
`compare_methods` refuses it. In mushin 0.15.1 and earlier (the first line of
`python -m mushin guide` is the installed version), a reload lost that record,
and `is_complete` was always true for a reloaded sweep. There, check that
`mushin.show(root)` lists a `completed` row for every cell of the grid before
comparing.

`mushin.show(root)`, `mushin.best(root, metric)` and `mushin.diff(root_a,
root_b)` read a sweep directory directly; `show` prints its table and the
progress line, and also returns them. Use them to inspect runs from an agent.

## Before reporting to the scientist

Check each of these:

- Every cell of the grid completed: the progress line of
  `mushin.show(root)` reads `N of N cells done (N completed)` and
  `finished`, with `N` the dry run's `num_cells`. (`wf.is_complete` on a
  reloaded sweep says the same.) If not, report the failed or missing
  cells.
- There are enough seeds for the number of methods compared (see Rules).
- The report gives corrected p-values (`p_corrected`) and effect sizes
  (`mean_diff`, `effect_size`), with the direction stated, not raw means alone.
- The provenance is clean: `"dirty": false` in `mushin_provenance.json`, and
  the final run used `capture_env=True`.
- The seeds were independent repeats, or the report says they were not; and
  the settings compared were chosen on other seeds.
- The report names the sweep's directory, so the run can be found and
  reloaded.

## Going further

- [Understanding the statistics](https://martinez-hub.github.io/mushin/guides/statistics/)
- [Resilient and resumable sweeps](https://martinez-hub.github.io/mushin/guides/resilience/)
- [From exploration to a paper](https://martinez-hub.github.io/mushin/guides/exploration-to-paper/)
- [Workflows, launchers, and using W&B or TensorBoard alongside](https://martinez-hub.github.io/mushin/guides/workflows/)
- [Comparing methods](https://martinez-hub.github.io/mushin/guides/compare/) and [the metric batteries](https://martinez-hub.github.io/mushin/guides/batteries/)
- [Train, then compare](https://martinez-hub.github.io/mushin/guides/study/)
- [LLM evaluation](https://martinez-hub.github.io/mushin/guides/llm/)
- [Running a sweep on SLURM](https://martinez-hub.github.io/mushin/guides/slurm/)
- [Packing small jobs onto GPUs](https://martinez-hub.github.io/mushin/guides/packing/)
- [Multi-node](https://martinez-hub.github.io/mushin/guides/multinode/) and [sharded](https://martinez-hub.github.io/mushin/guides/sharding/) training

For exact signatures: `help(mushin.MultiRunMetricsWorkflow.run)` (every
keyword `run()` takes; `help(mushin.workflows.BaseWorkflow.run)` adds detail on
the launcher ones) and `help(compare_methods)`.
