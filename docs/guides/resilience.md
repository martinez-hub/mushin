# Resilient & resumable sweeps

A long method x seed sweep is only as reliable as its flakiest cell. One OOM, a
corrupt data shard, or a transient cluster hiccup should not throw away the hours
already spent on the runs that *did* succeed, and it must never let you quietly
compute statistics on a half-finished grid. mushin gives you three tools for
this: **fail-soft** runs, **resume**, and **provenance**.

> **Prefer to follow along?** [Notebook 04: Resilient sweeps](../notebooks/04_resilience.ipynb)
> runs this whole fail-soft → resume loop end to end with live output.

## Fail-soft: `on_error="nan"`

By default (`on_error="raise"`) a failing job does not stop the others in its
batch: Hydra's launchers run every job of a batch to its end, and `run()` then
re-raises the first failed cell's exception instead of returning results (the
cells that completed are recorded, and a rerun with `resume=True` reuses them).
A sweep is one batch unless you set `hydra.sweeper.max_batch_size`; then
Hydra's sweeper raises once the batch holding the failure has run, and the
batches after it do not run (a rerun with `resume=True` runs them). Pass
`on_error="nan"` instead and mushin returns the results: the failing cell is recorded, its grid
position becomes `NaN`, a `UserWarning` is emitted, and every other cell
completes normally. A metric's variable exists once some cell reports it: if
every cell fails, the dataset keeps the grid's coordinates but has no data
variables, and the warning says so instead of "grid cells set to NaN".

```python
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

wf = MyWorkflow()
wf.run(
    method=multirun(["cnn", "mlp"]),
    seed=multirun([0, 1, 2, 3, 4]),
    working_dir="runs/experiment",
    on_error="nan",
)
```

After the run you can inspect what happened:

```python
wf.is_complete  # False — at least one cell failed
wf.failures  # [{"combo": "method=mlp,seed=3", "exception": "...", "working_dir": "..."}]
ds = wf.to_xarray()
ds["accuracy"].sel({"method": "mlp", "seed": 3})  # nan
ds.attrs["mushin_failures"]  # JSON list: ["method=mlp,seed=3"]
```

`wf.failures`, `wf.skipped` and the attrs list the cells in the grid's
order, as a reload of the sweep lists them, whatever order the jobs ran in
(a `shuffle()` sweep's). Each failure's `working_dir` is the cell's
directory as `wf.working_dir` names the sweep's, with every symlink on the
way resolved, as a reload names it too.

To debug a failed cell, look inside its `working_dir`: mushin writes the full
stack trace to `mushin_error.txt` there (the one-line `exception` above is just
the repr), alongside Hydra's own `.hydra/` config snapshot and job log for that
cell. The file's first line names the run that wrote it (`mushin run: <id>`),
so you can tell it from one a late job of another run wrote there: the
sweep's manifest names its own run as `run_id`. A file written by mushin
0.21.0 or earlier has no such line. After that line comes the traceback; or, when the cell's submitit job (`submitit_slurm`
or `submitit_local`) ended without returning, a one-line summary naming the
job's log (the file's second line), then submitit's message: for a job
killed out of memory, say, the job's error output (its start and end, when
it is long); for one that could not import the task, its traceback.

The failed cells are also written to a **sweep manifest**,
`<working_dir>/mushin_sweep_manifest.json`, which records every requested cell's
status (`completed` / `failed`) and the job directory it ran in. This manifest is
what makes a resume possible.

## Statistics refuse an incomplete sweep

You cannot compare methods on a grid that has holes in it: the missing cells are
*missing data*, not measurements. `compare_methods` detects the completeness
signal and refuses:

```python
from mushin.benchmark import compare_methods, IncompleteSweepError

try:
    compare_methods(ds)
except IncompleteSweepError as e:
    print(e)  # "1 run(s) failed (method=mlp,seed=3); fix the cause and re-run
    #  with resume=True to complete the sweep before comparing."
```

This is keyed purely on `ds.attrs["mushin_failures"]`: a plain user dataset, or
a metric that is legitimately `NaN` for some other reason, is unaffected. Only a
sweep that actually recorded failures triggers the guard.

A sweep reloaded from disk carries the same signal.
`MultiRunMetricsWorkflow().load_from_dir(working_dir, "mushin_metrics.json")`
records every cell of the sweep's grid that has no result: as failed if its
status says so, otherwise as skipped (not run), which covers a cell still
`running` and one a killed sweep never started. A completed cell whose task
returned None has a result with no metrics (NaN), as it does in the run. Its `to_xarray()` then has the
same attrs, `is_complete` is `False`, and `compare_methods` refuses it too.
In a reused `working_dir`, a reload reads only the job dirs of the latest run,
the one the sweep's `multirun.yaml` names (as `mushin.show` does): an earlier
run's dirs, even ones holding a cell of the latest grid, are not its cells. A
sweep from before runs were named (mushin 0.20.0 and earlier) is scoped by its
manifest instead, and where an earlier sweep's job dirs can then stand in for
cells the new sweep has not run yet; give each sweep its own `working_dir`
(resuming it is fine). A cell two dirs hold (a copy of a cell dir) is read
once, by every reader alike: from the dir the sweep's manifest lists for it,
else the one with the newest record, with a warning naming the others. A
record an earlier run wrote in a dir of the latest run after that run's job
started there (a late job of the earlier run, or a copy of the sweep that
did not keep its files' times) is no result of the latest run: a reload,
`collect`, `best`, `diff` and the export give that dir none, and `mushin.show`
lists the record as the earlier run's row, in a `run` column it adds to name
each row's run. When the latest run's manifest says that dir's cell failed,
every reader lists the cell failed: the reload, with the manifest's error,
`show`, `diff` and the export. So too for a cell whose job died after Hydra
wrote its snapshot and before the cell recorded anything, whether its dir kept
an earlier run's record or holds none (a SLURM job killed before mushin's
runner started); when the manifest says nothing of it (the run was killed
too), every reader counts it not run. A manifest is the run's word when it
names the run the dir's snapshot names; only one or the other from before runs
were named is dated by its time, which a copy that lost its files' times
(`cp -r`) or a coarse clock can blur. Such a row's swept values come from the
cell's Hydra snapshot, as a reload reads
them there (a swept dict merged into its key's default, the value its job
received, with a `${hydra:...}` in that default read from the job's own
`hydra.yaml`, as the job resolved it), or are text when the snapshot does
not give them as the manifest names the cell (a swept value written as an
interpolation). Which cell such a dir held is what its
job's own overrides in its snapshot say (`overrides.yaml`, or
`hydra.overrides.task` in `hydra.yaml`), matched as text to the override
Hydra's sweeper wrote for each swept value, never its job number, which a
`shuffle()` sweep does not give in the grid's order, nor the type its job
read a value back as (a swept string `'2017'` on a `str` field reads back
as the number 2017, which the field takes back). A dir whose snapshot
cannot say names no cell in any reader: its cell counts as not run, and the
reload and `mushin.show` each warn, naming the dir.

The other way round, a cell whose Hydra snapshot is lost (its `.hydra/`, or
the `config.yaml` there) while its status record stands is read by that
record, by every reader alike, with its result; so is every cell of a sweep
run with `hydra.output_subdir=null`, whose jobs write no snapshot. The
record holds the job's own overrides, which say which cell of the grid it
ran. A record from mushin 0.21.0 or earlier holds none: where its value
names its cell (a scalar swept value) it is read the same, and where it
does not (a dict merged into its key's default) the reload refuses the
sweep, naming the dir, rather than count a cell that ran as not run.

A completed cell whose status record is lost after its run (removed by
hand, or left out of a copy or a sync), cut short or emptied (a disk that
filled, a sync stopped part way), or whose whole dir is, has no
result: no reader takes a metrics file that no record vouches for. The
reload counts the cell not run (in `skipped`), `mushin.show` lists no row
of it and counts it not started in its progress line, and a resume runs it
again. When the run's manifest lists the cell completed, each of them (the
reload, `show`, `best`, `diff`, the export and the resume) warns, naming
the cell and its dir. A sweep from before records,
whose manifest names no run, is read by its manifest, as before.

Every reader also reads the sweep's `multirun.yaml`, which Hydra writes at
its root when the run starts: the run that launched the jobs, the grid, and
the folder of each job's Hydra snapshot (`hydra.output_subdir`). A reload
of a sweep whose `multirun.yaml` does not say them (no `hydra` node, no
grid, overrides Hydra's parser does not take, or only part of what Hydra
writes, as a reader sees it while Hydra writes it in place, a resume's
over the finished run's) raises a `ValueError` that names the file and
what it lacks; read it again once the run has started. `mushin.show`,
`best`, `diff` and the export list the cells by their records instead,
with no progress line, and warn of a file they cannot read.

## Resume: fill only the failed cells

Fix the underlying cause, then re-run against the **same `working_dir`** with
`resume=True`. mushin reads each cell's own record (`mushin_cell_status.json`,
written from inside its job, so a run killed before it saved its manifest still
resumes) and short-circuits every cell that already `completed` (reusing its
cached metrics from disk); only the failed and missing cells actually
re-execute:

```python
wf = MyWorkflow()
wf.run(
    method=multirun(["cnn", "mlp"]),
    seed=multirun([0, 1, 2, 3, 4]),
    working_dir="runs/experiment",  # same directory as before
    resume=True,
)

wf.is_complete  # True — every cell now present
compare_methods(wf.to_xarray())  # no longer raises
```

`resume=True` requires `working_dir` to be set (there is nothing to resume from
without a stable location). One holding an interpolation
(`${oc.env:SWEEP_ROOT}/exp`) is resolved once, against the sweep's config,
and the resume reads the cells of the directory it names, which is the one
the sweep then runs in (see
[Where a sweep runs](workflows.md#where-a-sweep-runs)). The completed cells
are not recomputed, so a resume of a mostly-successful sweep is cheap. That
holds wherever the new grid puts them: values added in front of an axis, or
its values reordered, give each completed cell another job dir, so before it
launches a resume sets every completed cell aside under `working_dir/.mushin/`
and reuses each from there.
Once the run has saved its manifest, what it set aside goes for every cell a
dir records completed again; the rest stays, as it may be the only copy of a
result: a cell whose job ended before it started (under `on_error="nan"`) is
recorded failed in its dir over its earlier result, and a cell a resume leaves
out of its grid may have its dir taken by another cell. A later resume reuses
those results from there, and what a killed or failed resume leaves is read by
the next.

`working_dir/.mushin/` holds nothing else: for each result set aside, the
cell's record and metrics file, as hard links where the filesystem has them
(so they take no space of their own while the dir keeps the same files), else
copies. `mushin.show` counts the results kept there that no cell dir records
completed, in a line after its progress line, since a cell it lists as failed
may still have its earlier result there. Deleting the folder while no run is
under way is safe: only those results go, and a later resume computes their
cells again.

A completed cell's result is the metrics file its record wrote: the record
holds that file's digest. A different file beside it (a write cut short, or
one written over it since) is not the cell's result, whoever reads it:
`load_from_dir` gives the cell NaN and lists it in `failures` with the reason,
`show`, `best`, `diff` and the export list it as failed with no metrics, and a
resume runs the cell again, unless it reuses an earlier result set aside for
it. A record from a mushin before 0.20 (or of a result with a value written as
its text) names no digest, and its file is read as before. A record now also says its format
(`"format": 1`: one task writes each cell's record and metrics file), so
when it says its task returned None, a `mushin_metrics.json` beside it is
no task's of that attempt: every reader ignores the file, with a warning,
and the cell stays completed with no metrics. A record with no format
(0.21.0 and earlier) is read as before, since there every task of a job of
several wrote its own record, and one whose task returned None can stand
beside the metrics file the first task wrote. Only `mushin_metrics.json` is
judged: a file a task writes itself (a `metrics.pt`, say) loads as before.

That holds when the cause was outside your code: a full disk, a lost node, a
flaky download. If the fix is an edit to the task or to a project file its
module imports (a helper, a constant), the completed cells were computed by
the old code, so the resume re-runs them as well, with a warning naming the
file. An edit anywhere in such a file counts; a comment, a docstring or
formatting does not. In the driver script (any program you run: `study.py`, a
`study` with no ending, one that `runpy.run_path` runs), only what the task's
definition can reach by name counts (its helpers and constants), not the
`run(...)` call, other top-level calls, `print` calls or what only they read,
so extending the grid and resuming reuses the completed cells. A project module
that the driver script imports and never names again counts too, whether the
script defines the task or imports it: such an import is there for what it
does (`import my_models`, which registers the models). The task
function's own source is compared as text, so a comment inside its body is an
edit. So are the arguments a `functools.partial` task binds: change one and
its cells run again (a value mushin cannot compare faithfully, such as an
object of a class of yours, is not compared: it keeps the task out of
`cache_dir=`, and a run that resumes or uses `cache_dir=` names it in a
warning). So are the values a task closes over, as one a factory makes
does (`make_task(1000)` and `make_task(1)` share their source), and the
defaults of its parameters, but for one written as a literal (`lr=0.1`,
`name="x"`), which its source already fixes: a factory's
`def task(x, factor=scale)` counts by `scale`. Each is compared as a
`partial`'s arguments are, as it is when the run starts, a module by its
name. A function, wherever it is found (closed over, a default, in a list
or dict closed over, or bound by a `partial`), counts by its own code, its
defaults and the values it closes over in turn. A task that is an object of a
class of yours, or a method of one (`Trainer(lr=0.1).fit`), counts by the
object's attributes too. All of this holds for a `pre_task` as well
(`functools.partial(seed_all, 0)`). A task whose source no file holds
(a script piped to `python`, `python -c`, a function `exec` made) has no
code fingerprint: a resume does not see an edit to it and reuses the cells
a run of it computed, cells a run of a task with source recorded run again
instead (as do its own cells once the task is in a file), and `cache_dir=`
is not used; a run that resumes or uses `cache_dir=` says so. Define the
task in a file to have its edits seen. If you edit a
module and resume in the same Python process without reloading it, the old
code still runs: reload it (or restart) first. The
script rule follows names, so a statement that changes an object in place
(`CFG["lr"] = 0.1`), a function that rebinds a global when called, a
definition registered inside a block, or a registry filled by
`__init_subclass__` can hide an edit there; helpers kept in an imported module
are compared as a whole file.

Code that has **moved** counts as edited. Once the script or module that
defines the task has another name, the task is in another file, or that file is
started another way (a program imports what was a script, or `python study.py`
becomes `python -m package.study`), every cell runs again once, whatever the
files hold, and is compared under the new name from then on. What runs with the
task can differ there: an import runs the whole file, in each worker process
too, where a script's own lines run in the driver alone, and `-m` runs the
package's `__init__.py` first (so a package that gains or loses an
`__init__.py` with code in it counts too). The same goes for a `pre_task`, also
one dropped or replaced by a function of another name, for a function that a
`functools.partial` task binds, and for a class of the script that the config
names as `_target_`. A checkpoint that an interrupted cell left is not resumed
from either, and `cache_dir=` computes the cells again. To keep a sweep's
cells, rename or move its code once the sweep is done. Only the names count,
not the folders they are in: a copy of the project on another machine, or under
another path, reuses the cells while its code is the same. (From a project that
is installed, only the names are recorded: its cells run again once from a
checkout.)

mushin 0.23.4 and earlier recorded which files the cells used, not which of
them the task was in, so a resume of their cells misses some moves, such as a
task that went to a file its cells already used, a `pre_task` dropped or
replaced by another function of its file, or a package that gained an
`__init__.py`. Resume such a sweep once before moving its code: that records
where the code is. What those versions left in a `cache_dir` stays as it is:
after such a move, use a new one.

Some code runs for a task without the comparison following it, so an edit to it
goes unnoticed in a script and in a module alike: a file that only the program
uses (`from seeds import seed_all`, then `seed_all()`), what a function that a
factory was given calls in its own file, a submodule that
`from package import *` takes from the package's `__all__`, and a module that a
`try: import` found only after the cells ran, or finds no more (one that takes
another's place is seen where the script defines the task). Where the task is
in another file than the program, two more go unnoticed: an import that only
the program makes (`import my_models`), once it is added, removed or replaced
by another, and the package `__init__.py` that runs once the program is started
with `-m`. Use a fresh `working_dir` after such an edit.

What is compared is code, not the values a script or module holds once it has
run. A **command-line option or environment variable** the task reads through a
global (`ARGS = parser.parse_args()`, `SCALE = float(os.environ["SCALE"])`) is
therefore not seen: with `python study.py --lr 0.5`, a resume reuses the cells
that `--lr 0.1` computed. Pass such a value to `run(...)` as an argument of the
task, `lr=args.lr`: it is then part of each cell's config, which is compared, and
of its record. A run that resumes or uses `cache_dir=` warns about the options it
can tell the task reads, with the line that parses them: an `argparse` parse,
`sys.argv`, `OmegaConf.from_cli()` and a few parsers like them, in the script or
in a module of the project, that the task's code names, directly or through the
functions and globals it uses (`CFG["lr"] = args.lr` puts one in `CFG`). It
reads the source for that, so no warning does not mean that there is none: it
does not see one in code reached without its name (`globals()["scaled"]`,
`Base.__subclasses__()`), one that another module's function is given and puts in
a global there, one that a program puts in `config.lr` for a task in another
file, another library's parser, one in a notebook, or an environment variable.
It can also name one that the run does not use: a global counts when any method
of a class the task uses reads it, called or not, because a library calls some
methods (Lightning calls `configure_optimizers`). If the option does not change
the results, turn the warning off before `run()`:
`warnings.filterwarnings("ignore", message="resume/cache_dir: the task reads the command line")`.

The config's fingerprint tells apart values that read alike as text: an
int key from a string one (`{0: ...}` and `{"0": ...}`), `True` from
`"true"`, a path, an enum member or bytes from a string, two paths from one
whose name holds a comma, and a numpy scalar from a 0-d array. A
config value mushin cannot compare faithfully (an object of a class of
yours, a masked numpy array) leaves the config with no fingerprint, and its
cells run again as below. So do they at a later resume under a config that
has one: their records hold no fingerprint to check them by.
If the resume's config cannot be resolved (an `${oc.env:...}` whose variable
is unset, say), no completed cell can be checked against it, so each runs
again, with a warning saying so, rather than return a result its config cannot
be compared with; its task, which cannot resolve that config either, then
fails. Its earlier result stays set aside, so a resume under a config that
resolves to the one that computed it reuses it.

A record written before mushin recorded one of these fingerprints (the
config's, the task code's or the project code's) has nothing to compare that
one with, so a resume reuses its result unchecked against it, with a warning
naming what the record lacked. The record then carries this run's
fingerprints: a later resume under the same config and code reuses the cell
without a word, and one under another runs it. A record mushin 0.22.0 or
later wrote lacks the config's or the task code's only where its run had
none (a config it could not compare, a task with no source), so a resume
that has one runs the cell again, with a warning saying why, and hands it
no checkpoint. A record mushin 0.22.1 or
earlier wrote runs its cell again, once, where that mushin's fingerprint
could not tell this cell's computation from another: a config with a key or
value of a type JSON lacks (an int or enum key, a path, bytes; a warning
says so), a task that closes over values or has a default its source does
not fix, a `partial` that binds a path holding a comma, a colon, a quote
or a backslash (any Windows path), or a 0-d numpy array (each as an edit
to the task), and, for a run on Python 3.12.0 to 3.12.4, a project file
holding an f-string with a nested format spec (`f"{x:>{width}}"`, as an
edit to that file).

In a notebook, what counts is the definitions the task's code reaches by name
in the kernel when the run starts: each function and class defined in a cell,
through decorators, a `partial`, a bound method or an instance. A function or
class named in an annotation of that code counts as well (a parameter's, a
return's, a class attribute's or a type parameter's, a string one too), since
a reader of the hints (`typing.get_type_hints`, pydantic) resolves it. On
Python 3.13 and earlier, an annotation that is not a string holds the class
its name meant when its cell ran, so after editing such a class, re-run the
cell that annotates with it too (the task's, or the dataclass's). Re-run
the edited cell, then resume, and the cells re-run with a warning naming it
(`helper (notebook)`). No value the notebook holds is compared: not a
number, a string or a dict config. A value is only safe to compare
when every writer of it is known, and in a notebook a writer can sit anywhere
a value can. So pass a value the results depend on (a model name, a scale) to
the task as a swept parameter, or use a new `working_dir` after editing one. A
function reached only through a container (a registry), a closure or a
default, a class an annotation reaches only through a value such as a type
alias (`Opt = Optional[Helper]`), a definition only a class body's value names
(`field(default_factory=make)`), a name one of the notebook's functions
rebinds (`global helper`), a
`_target_` defined in the notebook, and code whose text the kernel does not
keep (a `%%time` cell, `exec`, a `%run` file) are not compared either, and a
class no `class` statement makes (`type(...)`, `namedtuple(...)`,
`make_dataclass`) may not be. For
such a task, every project module that a cell whose text the kernel keeps
imports counts too, whether or not the task names it, so an edit to it
re-runs the cells.
`cache_dir=` keys on the same record, so importing another project module in
a cell, or a restart after removing one's import, can make the cells compute
again. A class whose `class` statement cannot be told from another kept
version of its cell (one a function makes, or one edited before `import
mushin`), or on Python 3.11 and 3.12 from another statement of it that its
cell runs too, can also make a resume re-run the cells, and `cache_dir=`
compute them again, when its cell runs again or after a restart. A class
that a cell run after `import mushin` makes without stating it (in a
`%%time` cell, by `exec`, `%run` or a `global` factory, or a copy such as
`dataclass(slots=True)(C)`) is not read either, but it makes a resume re-run
the cells, and `cache_dir=` compute them again, whenever that cell runs again
and after a restart. A resume on another Python version can also re-run the
cells of a class stated more than once in its cell. A module loaded other
than by an `import` statement of such a cell (`importlib.import_module`, a
plugin loader that fills a registry, an import in a `%%time` cell) may not be
compared, as in a script, nor may one named only in a string annotation
(`x: "pkg.sub.Model"`); nor may a class be told apart by its statement when
one cell holds more than one version of it (two `class` statements of it run,
or a statement and a class bound from elsewhere). Nor may what an IPython input
transformer changes in a cell be compared, nor a cell holding a form feed, a
vertical tab or another character that ends a line for Python's
`str.splitlines` (not a newline or a carriage return) that the shell's
history does not hold and mushin did not see run, such as one that `%run`
runs from a notebook or an `.ipy` file, one run silently, or one run inside
another cell (`%%capture`) before `import mushin`. A cell holding one can
also make a resume re-run the cells, and `cache_dir=` compute them again. A
class a background thread or a callback makes while a cell runs may be taken
for one that cell made. After editing such a module, class or cell, use a
new `working_dir`.

mushin finds those functions by looking through the notebook's names: the
functions they hold, and what those reach through decorators, `partial`s,
bound methods, classes, closures, defaults and small lists, tuples, sets and
dicts. A name rebound some other way is still compared, so once a run
rebinds it in the kernel, the next resume re-runs the cells. That covers
`globals()` and `exec`, and a `global` statement in a function kept only
somewhere that look-through does not go: an object's attributes, a dict's
keys, a container of more than 256 items, more than three steps from a name
(each container, class, base class, instance, closure, default, decorator,
`partial` and bound method is a step), a subclass of a container, a
metaclass, or a class from outside the notebook.

`run()` can import a module loaded through `importlib.util.LazyLoader` (as
`lazy_loader.load` does) that has not run yet, even one the task does not
use, and one that fails to import can make `run()` raise its error. If such
a module has side effects or can fail to import, import it yourself before
calling `run()`.

### One run at a time per `working_dir`

While a `run()` or `mushin.collect` is running in a `working_dir`, a
`run()` started there, from any process, raises a `ValueError` that names the
one running (its process and host). Two runs on one sweep would each run the
cells they find unfinished, and write the same cells. Wait for it to return,
or stop it, then run again: `resume=True` reuses the cells it completed.

The running one holds a lock on `<working_dir>/mushin_jobs/driver.lock` from
before it first reads the directory until it returns, and removes the file as
it does. The system releases the lock when its process ends, however it ends,
so a killed run never blocks the next. Its jobs may still run, though; on
SLURM or `submitit_local`, `run()` checks them as well, even those of a run
stopped while it sent them
([Resume, and cancel](slurm.md#resume-and-cancel)). Where the filesystem
cannot lock the file (an NFS mount with no lock service, or one whose lock
server does not answer), or the file is there and cannot even be read,
`run()` warns and goes ahead without the lock.

In a directory that several users share, a run locks the file another
user's run made. Under a umask that lets the group write it (`002`), that
works on any filesystem that locks. Under one that does not (`022`), the run
opens the file to read and locks that, which works where `flock` locks a
file opened to read, but not on NFS, where `run()` then warns as above.

### The full loop

```
run(on_error="nan")  ──►  inspect wf.failures  ──►  fix the cause
        ▲                                                │
        │                                                ▼
      compare       ◄── run(working_dir=…, resume=True) ◄┘
   (once is_complete)
```

## Surviving a hard kill & resuming mid-training

`resume=True` is durable across a **hard process kill** (OOM, SLURM preemption,
node death), not just handled Python exceptions. Each cell records its status
(`running` → `completed`/`failed`) from inside its own job, so a mid-sweep kill
never loses the cells that already finished; resuming re-runs only the unfinished
ones.

A long-running cell can also resume its **own** training. Declare a
`mushin_resume` parameter on your `task`; mushin injects a `ResumeContext`:

```python
from mushin.workflows import MultiRunMetricsWorkflow


class Train(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, seed, mushin_resume=None):
        # mushin_resume.dir       -> this cell's directory (write your checkpoint here)
        # mushin_resume.is_resume -> True when a prior attempt of THIS cell ran here
        # mushin_resume.last_ckpt -> newest checkpoint in dir written under this
        #                            config and code, or None
        ckpt = mushin_resume.last_ckpt  # None on a first attempt, or a changed config
        # Lightning: save last.ckpt at the top of the cell's directory
        trainer = Trainer(
            callbacks=[ModelCheckpoint(dirpath=mushin_resume.dir, save_last=True)]
        )
        trainer.fit(model, ckpt_path=ckpt)
        return dict(accuracy=...)
```

Write your checkpoint at the top of `mushin_resume.dir`, where `last_ckpt`
looks (Lightning: `ModelCheckpoint(dirpath=mushin_resume.dir, save_last=True)`).
With only `default_root_dir` set, Lightning writes it under
`lightning_logs/version_<n>/checkpoints/`, which `last_ckpt` does not search.
Re-running the **same** sweep (same grid) reuses each cell's directory, so a
resumed cell finds its own checkpoint. The directories are named by job number,
so a sweep over another grid in the same `working_dir` runs its cells in
directories earlier cells used, and a cell there can be handed an earlier
cell's checkpoint: run another grid in a new `working_dir`. Tasks that don't
declare `mushin_resume` are unaffected.

A checkpoint goes only to an attempt under the config, the task code and the
project code (the modules the task imports, as for a reused result) that wrote
it. When one of them has changed since, `last_ckpt` is None and the cell trains
from scratch, though `is_resume` is still True (when it is only a module the
task imports, a warning names it). The same goes for a later run that cannot show
they are the same: one whose config has no fingerprint (it holds a value mushin
cannot compare, or cannot be resolved) or whose task has no source where the
earlier run's had, and one after a run that had no such fingerprint where it
has one, with a warning saying why. A requeued attempt of the same
run is still handed its checkpoint. A task with no source in either run is
handed it, as its completed cells are reused: a resume does not see an edit to
such a task. An attempt that did not complete under mushin 0.23.1 or earlier
recorded no project code, so its checkpoint is handed on without that check.

To continue from the old checkpoint on purpose (a raised `max_epochs`, or a fix
to an imported module that leaves the training as it was), load it from
`mushin_resume.dir` yourself before the task writes its own there.

## Provenance

Every run (fail-soft or not) writes a per-job provenance record,
`mushin_provenance.json`, into each job directory *before* the task executes
(and before `pre_task`), so even a failing cell leaves its lineage behind. It
captures the git state of the work tree that holds the task's source (else of
the directory you launched from): its `root`, the SHA, and whether it was
dirty, that is whether the code that ran differs from that commit. Untracked
files count, whatever your git config hides, and so do an edit `git status` is
told to skip (`git update-index --assume-unchanged` or `--skip-worktree`) and a
file of the sweep's own code (the task's, the workflow class's) that is not
committed, even one `.gitignore` names. `dirty` is `null` (unknown) when such a
file is in no part of that tree (a script in a scratch directory, launched from
a repository), since that commit cannot hold it. It also records key package
versions (mushin's as the version of the code that ran, whatever is installed,
then torch, numpy, Lightning, Hydra, hydra-zen and OmegaConf), the interpreter
and platform of the process that ran the cell, the config as written (an
interpolation such as `${oc.env:DB_URL}` is kept as its text, so the value it
reads never reaches the file, and a secret-looking value is redacted) and, once
the task has returned,
the accelerator as the cell's process saw it (the CUDA build, the cuDNN version
and the device once the task initialized CUDA, or the device when MPS is
available). It is `null` when that process never imported torch. With torch
loaded, `cuda` is the wheel's build (`null` on a CPU-only build), and `cudnn`
and `device` are `null` until the task initializes CUDA. Provenance makes no
CUDA call before then, since one would fix the process's visible devices
before `pin_gpu_round_robin` could choose them, and a recent torch reads
cuDNN's version only after asking every device for its compute capability. A
query that fails (a cuDNN that does not match the one torch was built with,
say) leaves its field `null` and adds an `error` naming the field and why, so
it does not read as a CPU-only build. Records from before 0.17 named a present
GPU, and records from 0.21 and earlier the cuDNN version, even for a task that
stayed on the CPU, so `diff` against such a sweep reports that change once. A
cell killed during its task keeps the view its process had
before the task, and one whose record cannot be rewritten after its task keeps
it too, with a warning naming the file. A value is secret-looking when a whole
word of its key names a credential, or when the value is shaped like one. The
words `password`, `passwd`, `pwd`, `passphrase`, `credential` and `apikey`,
and the pairs `api_key`, `access_key`, `secret_key` and `private_key`, singular
or plural and in any case, redact whatever value their key holds
(`db_password`, `aws_secret_access_key`). The words `token`, `secret`,
`secrets`, `auth`, `oauth`, `authorization` and `authentication` (`hf_token`,
`access_token_value`, `client_secret`, `Authorization`) redact any value but
a number or a boolean, since hyperparameters are named after them too
(`token_budget: 4096`, `auth_level: 2` and `use_auth_token: true` are kept).
Whole words only, so `max_tokens`, `tokenizer`, `author` and a tokenizer's
`eos_token` are kept.
Under any key, a provider token at the start of a word (`sk-...`, `hf_...`,
`ghp_...`, `github_pat_...`, `glpat-...`, `sk_live_...`, `AKIA...`, `AIza...`)
or a private key block is redacted, and so are the user and password of a
URL (`postgresql://user:password@host/db` is recorded as
`postgresql://***REDACTED***@host/db`), but for the bare user of an ssh URL
(`git+ssh://git@github.com/...`), which names an account. A config that cannot
be read as one is recorded as `null`, and the record's own `error` says why. A record that
cannot be written at all does not stop the cell: the cell runs without it,
and its process warns once for each distinct failure, naming it, so a dataset
missing its `provenance` attr says why; a record an earlier run left in the
directory is removed, not kept as the cell's.

A cell whose result is reused rather than computed (a completed cell a resume
keeps, a `cache_dir` hit) holds the record of the run that computed that
result, copied into its directory: a `cache_dir` entry keeps the record of the
cell that made it. An entry made by a mushin from before entries kept one has
none, so a hit on it leaves the cell no record rather than another
computation's. The cell's status record (`reused`) tells a reused cell from one
that ran. A cell that computes nothing and reuses nothing (left out by
`sample=`, skipped once `max_total_seconds` ran out, or one whose job died
before it started) holds no record: one an earlier run left in a reused
directory is removed, so `wf.provenance` and the dataset's `provenance` attr
describe this run's cells.

```python
wf.provenance  # dict: {"git": {"sha": ...}, "packages": {...}, "config": {...}, ...}
ds.attrs[
    "provenance"
]  # the same record, JSON-encoded, so a saved dataset carries its lineage
```

For a fuller record, pass `capture_env=True` to write a complete dependency
snapshot alongside the sweep: `mushin_env.txt`, the packages installed in the
environment of the Python running the sweep (`uv pip freeze` asked about that
interpreter, else its own `pip freeze`, else an `importlib.metadata` dump),
under a comment line naming the interpreter, its Python version and the tool.
The user and password of any URL in the list are removed, as in the record's
config: `pip freeze` lists a package installed editable from a clone by its
remote's URL, which holds the token of a clone made with one
(`-e git+https://user:token@github.com/...`). A snapshot that cannot be
written is warned of, with the reason, and the sweep's results stand:

```python
wf.run(..., working_dir="runs/experiment", capture_env=True)
```

## Training runs, then compare

A sweep that trains each method for each seed and saves its models takes the
same options, so you get fail-soft, resumable *training* runs with the same
guarantees. Check `is_complete` before comparing the saved models, so an
incomplete training sweep stops there rather than compare the methods on the
seeds that trained. With `train` the sweep from
[Train, then compare](study.md), whose task trains one model and saves it:

```python
import mushin
from mushin.benchmark import IncompleteSweepError

train.run(
    method=mushin.multirun(["linear", "mlp"]),  # the example's methods
    seed=mushin.multirun([0, 1, 2]),
    checkpoints="/abs/path/to/checkpoints",  # absolute: each cell has its own dir
    working_dir="runs/train",
    on_error="nan",  # fail-soft training
    capture_env=True,  # snapshot the environment
)
if not train.workflow.is_complete:
    # Fix the cause, then make the same call again with resume=True: it trains
    # only the (method, seed) runs that failed.
    raise IncompleteSweepError(f"training failed: {train.workflow.failures}")
```

Then pass the saved models to `mushin.compare`. The `run` of
[`examples/train_then_compare.py`](https://github.com/martinez-hub/mushin/blob/main/examples/train_then_compare.py)
does both steps and passes these options to the sweep.

## See also

- [Workflows & sweeps](workflows.md): the multirun API
- [Comparing methods](compare.md): the `compare` API
- [Train, then compare](study.md): train in a sweep, then compare the saved models
