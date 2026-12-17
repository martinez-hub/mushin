# Workflows & sweeps

mushin workflows are declarative wrappers around Hydra multirun jobs. You
define your experiment as a method, run it once with swept parameters, and
mushin handles config logging, output directories, and assembling results into
a labeled `xarray.Dataset`.

> **Prefer to follow along?** [Notebook 01: Sweeps → datasets](../notebooks/01_sweep_to_dataset.ipynb)
> builds a sweep end to end and plots the result.

## The quick path: `@mushin.sweep`

For most sweeps, skip the subclass entirely: decorate a `task`-style function and
call `.run(...)`, which returns the labeled dataset in one step:

```python
import mushin


@mushin.sweep
def experiment(lr, seed):
    ...
    return dict(accuracy=acc)


ds = experiment.run(lr=mushin.multirun([0.01, 0.1]), seed=mushin.multirun([0, 1]))
```

`@mushin.sweep` synthesizes the `MultiRunMetricsWorkflow` subclass below for you.
Reach the full workflow via `experiment.workflow` (last-run instance) or
`experiment.workflow_cls`, or subclass directly when you need `pre_task` /
`jobs_post_process` / a custom `to_xarray`. The rest of this guide uses the class
form to show what is happening under the hood.

## The mental model

A mushin workflow has three steps:

1. **Define**: subclass `MultiRunMetricsWorkflow` and implement a `task(...)` method that returns a dict of metrics (or decorate a function with `@mushin.sweep`).
2. **Run**: call `.run(...)` with `multirun(...)` wrapped arguments to launch a Hydra sweep.
3. **Collect**: call `.to_xarray()` to get a labeled dataset keyed by swept dimensions.

## Runnable example

The following example sweeps learning rates and seeds on a synthetic 2-class
dataset:

```python
--8<--
examples/sweep_to_dataset.py:workflow
--8<--
```

The dict returned from `task` becomes the data variables in the output dataset.
A task may return any mapping of metric names to values, or `None` to record no
metric. Any other result (a bare number, a list, a pandas Series) fails its
cell with a `TypeError` that says so: return one number as `{"score": value}`,
and convert a Series with `.to_dict()`. A metric's name is its variable's in
the dataset, so it cannot be the name of a swept parameter, which labels a
coordinate: `to_xarray` refuses that, naming the metric (return it as
`lr_out`, say), and keeps the cells' records for `mushin.show`.
Any kwargs passed to `.run(...)` that are **not** wrapped in `multirun(...)` are
treated as fixed overrides for every run.

The default wrapper (mushin's `zen`) calls the task with the config fields its
signature names. A `**kwargs` parameter receives none of them, and a
positional-only parameter (one before a `/`) is filled only from the config's
`_args_`, never from a field of its name. So `run()` refuses, before launch and
in a dry run too, an override that names a positional-only parameter, and a
required one with no `_args_`; and an override whose name is a near miss of a
parameter's (`lrate=` for `lr`) is refused as a typo whether or not the task has
`**kwargs`. The positional-only checks hold under hydra-zen's `zen` too, which
fills such a parameter the same way. An override named like a positional-only
parameter is not refused where that function, or the other of the task and
`pre_task`, takes the whole config (`zen_cfg`), as that one reads the override
there (`zen_cfg.x`); a required one with no `_args_` still is. Neither check
applies under a `zen` given a `pre_call`, which runs before `_args_` is read and
may write it from a field,
after a `pre_task` that takes the whole config (`zen_cfg`) or has a `pre_call`,
which runs on the same config before the task, nor where `_args_` reads the
config (`_args_=["${x}"]`), which hands the parameter the value of an `x=`
override. Nor is an override of the name refused where another field may read
it: one that interpolates it (`y: ${x}` hands a task's `y` the value of `x=`),
or a field of a config group's option the run chooses, which is read only as
each job composes. A required one is not refused for want of `_args_` where a
config group may give it: an option the run chooses that stores `_args_`, or
any option of the base config's defaults list. A `**kwargs` stays open to any
name where the task can read any field another way: when it takes `zen_cfg`,
under a `zen` given a `pre_call` (`cfg.lr = cfg.lrate`), after such a
`pre_task` or one with `**kwargs` under hydra-zen's `zen`, under hydra-zen's
`zen` (its `unpack_kwargs=True` fills it), and under any other
`task_fn_wrapper`, which calls the task as it decides. A field of the base
config is never a typo, whether the config is a dict or a
dataclass (`make_config`'s), nor is a name another field interpolates
(`lr: ${lrate}`, from the base config, a keyword or a raw override, or in the
config group option the run chooses), which reaches the task through it.
A task with no `**kwargs` gets no such leave: a near miss of one of its
parameters is refused even after a function that can read any field, since a
typo would run every cell at that parameter's default. To keep a name such a
function reads (`cfg.lr = cfg.lrate`), declare it in `eval_task_cfg`, or read
it into the parameter (`run(lrate=..., lr="${lrate}")`).

`run()` also refuses, before launch and in a dry run, a required parameter of
the task or `pre_task` that no field of the base config, no override and no
config group's option provides. Options provide it where every job's config,
composed as Hydra composes it, holds it at the top: one the base config's
defaults list chooses (`{"defaults": ["_self_", {"model": "small"}]}` provides
`model`), or an `@package _global_` experiment chosen there or by an override
(`+experiment=e1`, fixed or swept). `run()` composes the config once for each
combination of the swept config groups' options, up to 256 of them; where a
sweep has more, it refuses the parameter, saying so (give it a default in the
task's signature, which each job's config overrides where it holds it). Where
a swept group's options give it in some cells only, the refusal names a cell
without it. A dataclass config's
defaults list adds no field the dataclass does not declare, so it provides
none: declare the field (`make_config(model=None, ...)`), or run with
`to_dictconfig=True`, which makes the config a dict. Not a task's parameter,
though, where a `pre_task` or a `pre_call` that can
write any field runs before it (one that takes `zen_cfg`, one run with no
wrapper, or a `zen`'s `pre_call`), as it may write it there
(`cfg.x = ...` under `open_dict(cfg)`). A dry run cannot tell whether it does;
a cell where none did fails with an error that names the parameter.

## Getting results

> **Prefer to follow along?** [Notebook 07: Analyzing your results](../notebooks/07_analyzing_results.ipynb)
> walks the moves you repeat on every sweep: reduce over seeds, pick the best
> config, slice, `groupby`, tabulate, plot, and save/reload.

```python
ds = wf.to_xarray()
# <xarray.Dataset> Dimensions: (lr: 3, seed: 3)
#   Data variables: accuracy (lr, seed)

ds["accuracy"].mean("seed")  # average over seeds, per learning rate
ds.sel(lr=0.1)  # slice to a single lr
```

You can also save and reload the dataset as NetCDF (requires the `netcdf` extra):

```python
ds.to_netcdf("results.nc")

import xarray as xr

ds = xr.open_dataset("results.nc")
```

## BaseWorkflow

`BaseWorkflow` is the base class for all mushin workflows. It orchestrates
Hydra jobs and exposes the raw results via `.cfgs`, `.metrics`, and `.jobs`
attributes after `.run(...)` completes.

You rarely subclass `BaseWorkflow` directly; use `MultiRunMetricsWorkflow`
instead, which adds the `to_xarray()` result aggregation layer.

## RobustnessCurve

`RobustnessCurve` is a variant workflow for evaluating model robustness across
perturbation strengths (e.g. noise levels, attack epsilons). It shares the same
sweep-and-aggregate interface as `MultiRunMetricsWorkflow`.

!!! warning "Deprecated"
    `RobustnessCurve` is deprecated in 0.22 and removed in 0.23; making an
    instance warns. A `MultiRunMetricsWorkflow` does the same: sweep `epsilon`
    as any other parameter, then plot the dataset `to_xarray()` returns
    (`run()` itself returns `None`; plotting needs the `viz` extra):

    ```python
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow


    class Robustness(MultiRunMetricsWorkflow):
        @staticmethod
        def task(epsilon: float) -> dict:
            # Evaluate your model on inputs perturbed by `epsilon` here.
            return {"accuracy": 1.0 - epsilon}


    wf = Robustness()
    wf.run(epsilon=multirun([0.0, 0.1, 0.2]))
    ds = wf.to_xarray()
    ds["accuracy"].sortby("epsilon").plot()
    ```

See the [API Reference: workflows](../reference/workflows.md) for full
parameter documentation.

!!! note "Import path"
    `MultiRunMetricsWorkflow` is the class most experiments use, and it is a
    top-level import (`from mushin import MultiRunMetricsWorkflow`). Its base
    `BaseWorkflow` and the (deprecated) `RobustnessCurve` variant live in
    `mushin.workflows`: `from mushin.workflows import BaseWorkflow, RobustnessCurve`.

## hydra_list and multirun

```python
from mushin import multirun, hydra_list
```

- `multirun(values)`: wraps a list as a Hydra multirun override; Hydra creates
  one job per value.
- `hydra_list(values)`: wraps a list as a single Hydra list override; all
  values are passed as a list to one job.
- A NumPy or torch scalar (`np.int64(3)`, a 0-d tensor), fixed or swept,
  reaches the task as the Python number it holds. An OmegaConf `ListConfig`
  or `DictConfig` is written as the list or dict it holds, and each
  interpolation in it (`${lr}`) is resolved by its job, against the job's
  config, as one in a plain list or dict is.

!!! tip "Pitfalls"
    - **task returns a dict of numbers:** `MultiRunMetricsWorkflow` collects
      the returned dict as metrics. Any other result (a bare number, a list)
      fails its cell with a `TypeError`; return one number as
      `{"score": value}`. A task that returns `None` records no metric, and a
      sweep of such cells has a dataset with no data variables. The dataset
      holds each value as the cell's `mushin_metrics.json` does (an array or
      tensor as a list of floats), in the run as in a reload. A list whose
      length differs between cells (a per-epoch series under early stopping)
      is padded with NaN to the longest; a cell without a value holds NaN,
      in an object variable for text, bools and ints past 2**53, so the other
      cells keep theirs.
    - **Fixed vs swept args:** Only `multirun(...)`-wrapped args become dataset
      dimensions; fixed args are recorded in the Hydra config but not in the
      xarray dims.
    - **Output directories:** Hydra writes each job's output to a timestamped
      subdirectory. Pass `working_dir=...` to control the root.

## Where a sweep runs

`working_dir=` names the directory every cell of a sweep runs under (Hydra's
`hydra.sweep.dir`; each cell gets a numbered subdirectory). Without it,
Hydra's default holds a time stamp, so a resume or `mushin.collect` needs one.

It may hold an interpolation: `${oc.env:SWEEP_ROOT}/exp`,
`${hydra:job.name}/sweep`, `${now:%Y-%m-%d}`, a resolver of your own.
`run()` resolves it once, before the launch, against the sweep's own config
(whatever `HydraConfig` your process holds, inside a Hydra app too), and the
sweep runs in the directory it names. A resume, the check for a second
driver on a running sweep, a dry run's summary and the dict `wait=False`
returns all read that same directory, so a resume through
`${oc.env:SWEEP_ROOT}/exp` reuses its cells, and a `${now:...}` names one
directory for the whole sweep.

Every cell runs under the one directory, so a `working_dir` that writes out
as it is what only each job's config holds is refused before anything is
written: `out/lr_${lr}` with `lr` swept, `${hydra:runtime.output_dir}`,
`${hydra:job.num}`, the job's overrides (`${hydra:overrides.task}`,
`${hydra_override_dirname:}`, `${hydra:job.override_dirname}`), a swept
parameter or a field its default in the config declares (`${opt.lr}`,
`${oc.select:opt.lr,0}`), or a swept config group's choice
(`${hydra:runtime.choices.model}`; a dict chooses no option, so a sweep of
dicts alone leaves it as it is) or a field of the option it fills. In the
sweep's own config, where `run()` resolves the directory, each of these is a
fixed placeholder, so one written out changed (hashed or cut short to keep a
long name short, upper-cased) names one directory for the whole sweep, the
same on every call, by that placeholder, as Hydra names `hydra.sweep.dir` for
a sweep, and a resume finds it again. A swept dict's placeholder is a
plain dict holding one in each field its default declares (through a list,
or a field interpolating another dict, too), whether that default is a
dataclass's or an empty dict (whose placeholder holds one key), so a
resolver that hashes the dict as a dict gets a dict and names one
directory. An entry of a container that types its entries (`opts:
Dict[str, Opt]` swept as `opts.a=...`, or `opts: List[Opt]` swept as
`opts.0=...`) keeps its type there, each of its fields holding its
placeholder as an interpolation, so a hash of it as a dict fails on a
field that takes no text (`lr: float`) and the sweep is refused; a text
hash of it names one directory. Where its type takes no placeholder in
all its fields (it holds a frozen dataclass, or an empty dict keyed by int
or an Enum, for instance), such an entry takes none, and while it is
swept a working_dir that reads the sweep's config in any way (any `${...}`
of a key, absolute or relative, or any resolver but `oc.env`, `now` and
`hydra`, in an argument of one too) is refused, naming the entry: sweep
its fields instead (`opts.a.name=a,b`), or read only those three. A
field the default does not declare (one a swept dict adds), and every
field of a swept dict the config holds no default for (a `+opt=...`
sweep), is absent there, as it is where Hydra resolves `hydra.sweep.dir`
itself: `${oc.select:opt.lr,0}` then takes its fallback and names one
directory, `0`, for the whole sweep.
The placeholder of a swept dict with no default is one text, there being
no default to shape it, so a resolver that takes it as a dict fails there
and the sweep is refused: give the config a default for it (a text hash
also works where the field is untyped; on Hydra 1.4 a field a dataclass
types, left `???` or None, takes no text).
A `working_dir` that cannot be resolved otherwise (an unset environment
variable) is refused too, before anything is written, naming why and the
swept parameters it reads by a path: `${opt.lr}`, one given to `oc.select`
or to a resolver of your own, or a swept group's choice that Hydra's
`hydra` resolver reads (`${hydra:runtime.choices.model}`, a path under
`hydra`). In a `working_dir`, `${hydra:runtime.cwd}` is the directory
`run()` is called in, and a resolver of your own (a clock, one that makes
the directory it names) is called once.

To name each cell's directory after its own values, set `hydra.sweep.subdir` (`overrides=["hydra.sweep.subdir=${hydra:job.override_dirname}"]`):
it is resolved in each job's config, as Hydra resolves it. Each cell needs
a directory of its own, strictly below `working_dir`: its job writes
Hydra's snapshot, its records and its result there, and every reader of
the sweep finds the cell there. So, under Hydra's basic sweeper, `run()`
resolves the subdir for every job before any job runs, and refuses one
that gives two cells one directory (a swept key left out, as
`hydra.job.config.override_dirname.exclude_keys=[seed]` leaves `seed` out;
two values naming one path, as `data` and `data/`, `a` and `a/b/..`, or
`A` and `a` on a file system that ignores case; a value whose `..` climbs
out of each cell's own directory) or that puts a cell in `working_dir`
itself or outside it. Under a launcher that runs each job in a process of
its own (`submitit_slurm`, `submitit_local`, joblib), a subdir that may
read that process is left to the jobs: one naming the scheduler's job id
(`${hydra.job.id}`, which the cells of one job share under
`cells_per_job`), an environment variable (`${oc.env:SLURM_ARRAY_TASK_ID}`)
or a resolver of your own, which `run()` cannot resolve as the job will.
There, and under another sweeper, the second cell of a run to reach a
directory fails, naming the cell that holds it, and leaves that cell's
records, result and snapshot as they are. Only the run's manifest records
that failure, and every reader lists the cell failed from it, with its
error, in the directory the other cell holds: a reload, `mushin.show`,
`best`, `diff` and the export. A subdir that cannot be resolved
(an unset environment variable) fails the launch, whatever `on_error`
says, with OmegaConf's error, which names `hydra.sweep.subdir` and why:
under Hydra's basic launcher before any job runs, under another in the
job.

Each job writes its Hydra snapshot in a folder of its directory,
`hydra.output_subdir` (`.hydra` by default; `null` keeps none). Every
reader of the sweep finds each job's snapshot by the one name the sweep's
`multirun.yaml` gives it, so `run()` refuses an interpolation there
(`.cfg_${hydra.job.num}`, `${now:%H%M%S}`), which each job resolves for
itself, before any job runs: give the folder's name as it is.

A subdir may put the cells more than one directory below `working_dir`
(`hydra.sweep.subdir=a_${a}/b_${b}`, or a swept value holding `/` under
`${hydra:job.override_dirname}`, which Hydra splits into a directory per
part): the run, `load_from_dir`, a resume, `show` and the MCP server find
each cell at any depth, and name its directory by its path below
`working_dir` (`a_1/b_2`). They never look inside a cell's own directory
(its job's outputs live there), so a cell whose directory lies inside
another's, as one swept value that is a path prefix of another gives
(`data=/x` and `data=/x/y`), is in the run's results but read by none of
them; `run()` warns when a sweep lays its cells out so.

Hydra's idiom for one directory per sweep, its overrides with every swept
key left out, is the same in every job, and runs:
`${hydra_override_dirname:{exclude_keys:[seed]}}` on Hydra 1.4, or
`${hydra:job.override_dirname}` with
`hydra.job.config.override_dirname.exclude_keys` naming every swept key
(`overrides=["hydra.job.config.override_dirname.exclude_keys=[seed]"]`),
as does a resolver of your own that leaves the swept overrides out. For
`seed=multirun([0, 1, 2]), lr=0.5` it names `+lr=0.5`: mushin writes a key
the task config does not declare as `+lr=0.5`, which adds it, and the
config `@mushin.sweep` builds declares none. A task config that declares
`lr` (`MultiRunMetricsWorkflow(make_config(lr=0.1))`) gets `lr=0.5`.
Leaving out only some of the swept keys is refused.

## Sweep-axis support and limits

`to_xarray` assembles a **Cartesian grid**: every sweep axis must be a discrete
list of values, and every combination is one cell.

- **Nested (dotted) params** work as axes: `wf.run(**{"model.width":
  multirun([4, 8])})` sweeps a nested config path and becomes a normal
  dimension (select it with `ds.sel({"model.width": 8})`).
- **Config groups** work as axes when the config declares the target field:
  register your options (e.g. `cs.store(group="model", name="small", ...)`),
  give the workflow `eval_task_cfg=make_config(model=None)`, and sweep
  `model=multirun(["small", "big"])`. The dataset coordinate is the chosen
  option *name*. mushin writes the override as `+model=small`, which adds
  the group to the defaults list, whatever the field's default (none, a
  dict, None); when the config's own defaults list names the group
  (`make_config(model=None, hydra_defaults=["_self_", {"model": "small"}])`),
  it writes `model=small`, which replaces that entry. A group chosen at a
  package (`**{"model@foo": "big"}`, Hydra's `model@foo=big`) is written
  by the entry at that package alone: `model@foo=big` replaces the list's
  `{"model@foo": "small"}`, and `+model@foo=big` adds the group beside an
  entry at another package, or where the list has none. A key under the
  group (`**{"model.width": 3}`, fixed or swept) is set in each job whether
  or not the chosen option holds it, as is a key of an option stored at
  another package (`foo.width` beside `model@foo`) or one an `_global_`
  option or experiment config sets: wherever an override chooses a group or
  the config's defaults list names one, mushin writes a key the config
  itself does not hold as `++model.width=3`, which adds it or overrides the
  option's. A key given both as a keyword and in `overrides` is refused,
  since Hydra would apply one and drop the other; so is a group chosen
  both ways (`model=` beside `overrides=["model=big"]`). A raw
  `++model={width: 8}` beside the `model` keyword is not refused: it sets
  a value in the option each job chooses, and Hydra applies both. A group
  whose options are YAML files in a config directory on Hydra's search path
  (`overrides=["hydra.searchpath=[file:///abs/conf]"]`, `hydra.searchpath`
  in the task config, or a path an installed Hydra `SearchPathPlugin` adds)
  is known as a group too, as one in the ConfigStore is. So is a group
  whose options are stored in another package (`package="_global_"` in
  `cs.store`, or `# @package _global_` atop an option's YAML): the
  coordinate is still the option's name, whatever the config holds at the
  group's key, and the group's name is never refused as a misspelling of a
  task parameter's (`speed` beside `seed`).
  On Hydra 1.4, an option chosen through
  a resolver (`model="${oc.env:MODEL}"`) is refused before launch, fixed or
  swept: 1.4 resolves only another group's choice there, so the job would
  fail to compose. Pass the option's name, read in Python (`os.environ`).
  Another group's choice (`model="${data}"`) resolves, on 1.3 and 1.4,
  only when the config's defaults list chooses that group
  (`hydra_defaults=["_self_", {"data": "small"}]`): one added by its
  override (`+data=small`, for `make_config(model=None, data=None)`) is
  not there to read, and Hydra fails the run before any cell starts. A
  raw `overrides=[...]` entry is your own Hydra syntax and is left to Hydra,
  which then fails the whole run before any cell starts (its sweeper composes
  every job's config first), so `on_error` does not apply. A dict swept onto
  a group's key (`model=multirun([{"width": 8}, {"width": 16}])`, or
  `overrides=["model=small,{width:8}"]`) is refused before launch, in a dry
  run too, where its job chooses an option of the group: by the defaults
  list, by another option's defaults (an `experiment` option whose defaults
  choose `/model`), or by another override, fixed or swept (`+model=small`,
  `+experiment=e1`). The dict merges into that option, and every reader
  gives the cell that option's name, so two such dicts, or one beside that
  option, would be one cell. `run()` composes each dict's job's config to
  see whether an option is chosen, and the error names it. Sweep the
  option's fields instead (`model.width=multirun([8, 16])`), store each dict
  as an option of the group and sweep their names, or choose no option of
  the group: where none is chosen (`make_config(model=None)`), the sweep
  runs, and each dict's cell is named by its dict, as on any other key. A
  fixed dict is not refused: `overrides=["++model={width:8}"]` beside
  `model=multirun(["small", "big"])` merges into each job's option, and the
  cells are `small` and `big`.
- **`range(1,5)`-style overrides** (e.g. in a sweep dir you re-load) expand to
  their discrete values.
- **A swept string reaches the task as written.** `multirun` sweeps through
  Hydra's `choice()`, which writes each job's value without its quotes, so
  `"true"`, `"null"` or `"1"` would reach the task as `True`, `None` or `1`,
  and `"it's"` or a non-ASCII string would not parse in its job. A field the
  composed config types `str` turns some back (`"1"` arrives as `"1"`), and
  a field that does not take the string itself gets what `choice()` writes
  (an `Optional[int]` field's `"null"` arrives as `None`, as it always
  did); `to_dictconfig=True` drops those types. Where a string would not
  reach the task as written, an axis of two or more values is written as a
  Hydra comma sweep instead, which keeps that string's quotes in its job's
  override (`flag='true'`, its `override_dirname` among them), and its other
  values as `choice()` writes them, so the string reaches the task as
  itself. An axis holding `None`, which `choice()` does not take, is a comma
  sweep too, and its jobs get `None` as `None`. Every other sweep is written
  as before. A string that does not parse unquoted, which its field does not
  take as a string either (`"it's"` on an `int` field), would fail in its
  job however it is swept, so it is still refused before launch. An axis of
  one value (a comma sweep of one is a fixed value) or
  one holding `${` can only be swept through `choice()`: there such a string
  is refused before launch, and the error gives the way out: pass a
  one-value sweep's string as a fixed value (`flag="true"`) or sweep it with
  a second value, sweep the other strings of a `${` axis on an axis of their
  own, or sweep the values as the type they read as
  (`multirun([True, False])`). `None` on such an axis is refused too; the
  error names a raw override that takes it, such as `overrides=["+x=null"]`.
  A raw `overrides=[...]` sweep is your own Hydra syntax: a raw comma sweep
  keeps its quotes, and a raw `choice(...)` drops them. Under a sweeper
  other than Hydra's basic one, chosen with `sweeper=` or in the config's
  defaults list, no axis is rewritten: that sweeper writes its jobs its own
  way from the `choice()` it is handed (a comma sweep for an axis holding
  `None`), and Hydra's own sweeper plugins write each value without its
  quotes, from either. So there a string that would not reach the task as
  written without its quotes is refused before launch, on an axis of any
  size, and the error names the sweeper: sweep it under the basic sweeper,
  or sweep values that reach the task as written and map them in the task.
  The string `"???"` is refused under any sweeper, swept or fixed, and
  anywhere in a list or dict value: OmegaConf reads it as a missing value
  wherever a config holds it, so its cell would run with that entry unset.
  So is a string the sweep's YAML files would not give back as itself on
  the installed OmegaConf: 2.3 writes U+0085 (NEXT LINE) as a line break,
  which reads back as a space, so the run's dataset, a reload and
  `mushin.show` would hold another string than the one its cell ran with
  (2.4.1 keeps it). `None` inside a swept list or dict runs.
- **A cell is named by the value its job received.** A typed field converts
  what it is given (a `float` field takes `multirun([1, 2])` as `1.0` and
  `2.0`), and a raw `overrides=[...]` sweep, your own Hydra syntax, can reach
  the task as other values still: a raw `choice(...)` or `shuffle(...)`
  writes each job's value without its quotes (`'1e3'` reaches a `str` field
  as `"1000.0"`, `'1.50'` as `"1.5"`, `'null'` an `Optional[str]` field as
  `None`), and a quoted `'1'` reaches a `float` field as `1.0`, a quoted
  `' 1'` an `int` field as `1`. An Enum field takes a member's name as the
  member. Every reader names such a cell by the value its job received, as
  its record holds it, whatever its type (an Enum's member as its text,
  `"Color.RED"`): `to_xarray`'s coordinate, in the run and on its reload,
  `show`, the export, `diff` and the MCP server. A value whose cell has not
  run keeps its written text as its coordinate until it runs. Two values that would reach the task as one
  cell's value, as each job takes it (`'1.5'` and `'1.50'` on a `str` field,
  `1` and `1.0` on a `float` field, `'true'` and `'yes'` on a `bool` field,
  and `None` and `'None'`, which every reader keys as one cell), are refused
  before launch, under any sweeper, as a repeated value is, unless one is
  written with `${...}`:
  each job resolves an interpolation for itself, so
  `lr=multirun(["${base_lr}", 0.1])` runs. Lists and dicts are compared as
  written, a dict's keys in any order (a dict written twice, in two key
  orders, is a repeated value): each job merges a swept dict into what the
  key holds, so two that their jobs merge into one value
  (`optim=multirun([{"momentum": 0.5}, {"momentum": 0.5, "lr": 0.1}])` onto
  a default `lr` of `0.1`) both run. Such a sweep, or one that ran with two
  values that reach the task as one (from an earlier mushin), reads as that
  one cell, with one row, in every reader of cells (the dataset, `show`, the
  export, `diff`, the MCP server's failures): the cell is the last of its
  jobs, as the sweep's manifest lists it. The MCP server's `get_metrics`,
  which lists runs rather than cells, lists both jobs. An axis written with
  `${...}` in any of its values is the exception: each of its values stays
  a cell of its own in the dataset, so two that reach the task as one are
  two cells there, and `show` and the export list both. This is about a
  field converting the values given to it; the next item is about an axis
  whose values are of different types.
- **An axis mixing strings with numbers or bools has a text coordinate.** A
  coordinate holds one type, so `batch_size=multirun([32, "auto"])` gives the
  labels `"32"` and `"auto"`: select with the text
  (`ds.sel(batch_size="32")`). `show`, the export and the cells' records keep
  each value's own type, and the text coordinate saves to netCDF. An axis that
  holds `None` as well is an object coordinate instead, keeping each value as
  itself (`[3, "b", None]`, `[None, float("nan"), "auto"]`), and `to_netcdf`
  cannot write a coordinate of mixed types. A swept string that ends in a NUL
  character (`"a\x00"`) is refused before launch: numpy, which xarray reads
  labels through, drops trailing NUL characters, so no label can hold it.
  Values that reach the task equal in Python though written differently
  (`True` and `1`, `1` and `1.0`, `0` and `-0.0`) are refused before launch,
  as a repeated value is: each would run as a cell of its own, but a numeric or
  object coordinate holds them as one label. They are judged as the task
  receives them, so a `str` field, which takes `1` and `1.0` as `'1'` and
  `'1.0'`, sweeps both, and so does an axis with a string among them
  (`[True, 1, "auto"]`), whose text coordinate labels them `"True"` and `"1"`.
- **A value of another type than `None`, a bool, an int, a float or a str is
  written as its text.** A Hydra override is text, so `run()` writes a
  `Path`, an `Enum` or any other object as its `str()`, fixed, swept or
  inside a list or dict, and its job reads that text back. A field typed as
  it (`data: Path`, `color: Color` in a dataclass config) makes the value
  again: the task receives the `Path` or the member, and the dataset labels
  the cell by its text (`"a"`, `"Color.RED"`). A field of another type
  converts it as it would the value itself (a `str` field receives a `Path`
  as its text, as it does an int). An untyped key, which every
  `@mushin.sweep` config's is, would hand the task the text instead, so
  `run()` refuses such a value before launch, in a dry run too, as it does
  one whose text its field does not take (a `StrEnum`, written as its value,
  on an Enum field of OmegaConf 2.3, which reads a member by its name only;
  OmegaConf 2.4, which Hydra 1.4 requires, reads it by its value too). Pass
  the text (`str(path)`, `member.name`) and make the value in the task, or
  type the field. A config group's key takes an option's name, as a str.
- **A string holding `${...}` is an interpolation**, resolved in each job,
  whether it is fixed or swept: `lr="${base_lr}"` reads `base_lr`. A backslash
  right before the `${` reaches the task as a backslash, so a Windows path such
  as `outputs\${now:%Y}` resolves as written, and an escaped `\${...}` cannot
  be passed this way. The config can hold such text: a value written
  `\${name}` in it (OmegaConf's escape) reaches the task as `${name}`. To
  hand a task such text from `run()`, put it in the config so, or pass it
  without the `$` and add the `$` in the task. A `${` that OmegaConf cannot read as an
  interpolation, as `run()` writes the value for Hydra (an unclosed `"${"`,
  `"${}"`, a backslash right before an unclosed `${`), is refused before
  launch, in a dry run too, naming the key and the value: Hydra keeps each
  job's override in its config, which reads it so, and would fail the whole
  sweep before any cell runs, with an empty error message.
- **Not supported:** continuous `interval(...)` syntax and adaptive sweeper
  plugins (Optuna/Nevergrad/Ax). Those sample points instead of forming a
  grid, which `to_xarray` cannot assemble; mushin raises a clear error rather
  than producing an all-NaN dataset. It refuses those sweepers before any job
  runs, whether `sweeper=`, a `hydra/sweeper=` override or the config's
  defaults list chooses one: each reads one number back from each job, where
  a task returns a dict of metrics. (A `dry_run=True` preview composes no
  sweeper, so it previews such a sweep, and its run is refused; a preview
  that sweeps a string such a sweeper would not hand over as written is
  refused too.) To use a
  searcher, run it as a separate step and feed the winners to a mushin grid;
  see [Hyperparameter search](#hyperparameter-search). A `glob(...)` sweep of
  config-group options is not supported either; list the options instead.
  Nor is a sweep written into the sweeper's own `params`, Hydra's
  `hydra: sweeper: params:` block (in the config `run()` is given, or in a
  `hydra/sweeper` option): `run()` reads a sweep's grid from its overrides,
  which do not hold such an axis, so it refuses one before any job runs,
  naming the key. Sweep it as a keyword (`a=multirun([3, 4])`) or in
  `overrides=` instead; a key set there to one value is a fixed value, and
  runs, as does a key that a keyword or `overrides=` sets too: Hydra's
  basic sweeper launches their values in its place. (As with the sweepers
  above, a `dry_run=True` preview composes no sweeper, so it previews the
  sweep without that axis; its run is refused.)

## Using mushin alongside your experiment tracker

mushin is *not* a tracker and does not replace one: it owns the sidecar
metrics and the final dataset; W&B/TensorBoard/MLflow own live curves,
system metrics, and collaboration. They compose cleanly; mushin never
touches your `Trainer`'s logger, so attach one inside `task()` as usual:

```python
class Experiment(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr: float, seed: int):
        import wandb
        from pytorch_lightning.loggers import WandbLogger

        logger = WandbLogger(project="my-sweep", name=f"lr={lr}-seed={seed}")
        trainer = pl.Trainer(logger=logger, ...)
        trainer.fit(model, datamodule=dm)
        wandb.finish()  # one run per sweep cell
        # Return the tracker's run id alongside your metrics: it becomes a
        # data variable, so every dataset cell links back to its W&B run.
        return dict(accuracy=float(acc), wandb_run_id=logger.experiment.id)
```

Each sweep cell runs in its own Hydra job directory (Hydra `chdir`s into it),
so file-based loggers like TensorBoard write per-cell logs there; point
`TensorBoardLogger(save_dir=...)` at a fixed path if you want one aggregate
log dir instead.

## Hyperparameter search

mushin *does* hyperparameter search: **grid search** (a `multirun` per axis)
or **random search** (`sample=K` over the grid). For a small, discrete space that
is often the whole job, and you get more than the winning config: the full
labeled `xarray` dataset over every cell, `compare_methods` statistics, and
per-cell provenance, all reproducibly.

What mushin does *not* do is **adaptive / Bayesian** search: TPE, CMA-ES,
pruning of unpromising trials, or continuous/conditional spaces. Those steer the
next trial from past ones over a continuous domain, which a fixed grid cannot
express (mushin rejects continuous `interval(...)` syntax; see
[Sweep-axis support](#sweep-axis-support-and-limits) above). That is exactly
where a dedicated optimizer like **Optuna** (or Ax, Nevergrad) wins: a large or
continuous space where you want a good config in far fewer trials than an
exhaustive grid.

So the two are complementary, not exclusive. Reach for mushin's grid/random
search when the space is small and discrete; reach for Optuna when it is large or
continuous. And the strongest combination is a **two-phase workflow**: let the
optimizer *search*, then let mushin run the reproducible *final grid* you report:

**1. Search.** The optimizer owns the adaptive part. Give it a cheap objective
(often a single seed) and let it sample the space:

```python
import optuna


def objective(trial):
    lr = trial.suggest_float("lr", 1e-5, 1e-1, log=True)
    wd = trial.suggest_float("weight_decay", 0.0, 1e-2)
    return train_once(lr=lr, weight_decay=wd, seed=0)  # your training function


study = optuna.create_study(direction="maximize")
study.optimize(objective, n_trials=50)
best = study.best_params  # e.g. {"lr": 3.1e-4, "weight_decay": 4e-3}
```

**2. Final grid.** Hand the winning config (and a baseline) to mushin and sweep
them over *seeds* for the reproducible, labeled dataset and the statistics you
report. Because each candidate couples several values (`lr` + `weight_decay`),
express the candidates as a [config group](#sweep-axis-support-and-limits) so one
axis selects a whole config:

```python
from hydra.core.config_store import ConfigStore
from hydra_zen import make_config
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

cs = ConfigStore.instance()
cs.store(group="hp", name="baseline", node=make_config(lr=1e-3, weight_decay=0.0))
cs.store(group="hp", name="tuned", node=make_config(**best))


class Final(MultiRunMetricsWorkflow):
    @staticmethod
    def task(hp, seed):
        acc = train_once(lr=hp.lr, weight_decay=hp.weight_decay, seed=seed)
        return dict(accuracy=float(acc))


wf = Final(make_config(hp=None))
wf.run(
    hp=multirun(["baseline", "tuned"]),
    seed=multirun(range(10)),
    working_dir="runs/paper/tuned-vs-baseline",
)
```

`wf.to_xarray()` now has an `hp` dimension and a `seed` dimension, so
`compare_methods(wf.to_xarray().rename(hp="method"))` gives the baseline-vs-tuned
test: a defensible claim over fresh seeds, not the optimizer's optimistic
best-trial number (which suffers the winner's curse; see
[From exploration to a paper](exploration-to-paper.md)).

The same shape works for any searcher (Ax, Nevergrad, a hand-rolled random
search), and adds **no dependency to mushin**: the search lives entirely in your
code, and mushin only ever sees the discrete configs you chose to report.

## Parallel & out-of-process launchers

By default a sweep runs its cells in-process, sequentially (Hydra's `basic`
launcher). Install a Hydra launcher plugin and pass `launcher=` to run the cells
across worker processes: locally with joblib, or on a scheduler with submitit:

```bash
pip install hydra-joblib-launcher     # local multiprocessing (loky backend)
```

```python
--8<--
examples/parallel_sweep.py:parallel
--8<--
```

Run it end to end with
[`examples/parallel_sweep.py`](https://github.com/martinez-hub/mushin/blob/main/examples/parallel_sweep.py)
(`python examples/parallel_sweep.py`); the `run_parallel` docstring shows the
`submitit_slurm` variant for a SLURM cluster.

Out-of-process launchers serialize each cell's task to ship it to a worker. The
default joblib (loky) and submitit backends use `cloudpickle`, which handles most
tasks, including lambdas and nested functions. Some backends (joblib's
`multiprocessing` backend, or a pickle-based submitit setup) use the standard
library's `pickle`, which requires your `task` (and any custom `pre_task`) to be
importable (module-level). Keeping tasks module-level is the portable choice.
Resilience (`on_error="nan"`, `resume=True`) and provenance behave identically
out-of-process. So does `max_total_seconds`: every worker honors the sweep's one
deadline, so it bounds the sweep's elapsed time, not the compute summed over the
workers.

### Two axes of parallelism: launchers vs. `HydraDDP`

A launcher and [`HydraDDP`](../reference/lightning.md) parallelize different
things:

| | Parallelizes | What it is | Where it goes |
|---|---|---|---|
| `launcher="joblib"` / `submitit` | the sweep's **cells**: each `(lr, seed)` combo runs in its own worker process / node | a Hydra **launcher** | passed to `run(...)` |
| `HydraDDP` / `HydraFSDP` | **one training run**: a single model trained data-parallel (DDP) or sharded (FSDP) across multiple GPUs | a Lightning **`DDPStrategy`** | passed to a `Trainer` **inside your `task`** |

`launcher=` distributes the *grid* (the `parallel_sweep.py` example above shows
only this axis; its toy task does no training). `HydraDDP` / `HydraFSDP` train a
*single* model across GPUs.

!!! warning "`HydraDDP` needs the launcher to provide its ranks"
    `HydraDDP` / `HydraFSDP` do **not** spawn extra GPU workers by themselves from
    an imperative `@mushin.sweep` task. Writing
    `pl.Trainer(strategy=HydraDDP(), devices=2)` and running with the default
    (local) launcher **silently trains on a single GPU**; Lightning reports a
    `1/1` world. The strategy's self-launch path rebuilds each extra rank from a
    Hydra `config.yaml` that must contain declarative `trainer` and `module` keys,
    which an imperative task never writes.

    To actually train across GPUs, launch with **submitit** so the scheduler
    starts one process per GPU. Set the launcher's `tasks_per_node` equal to
    `Trainer(devices=...)` (both equal the GPUs per node) and set `num_nodes`; the
    world size is `nodes × gpus_per_node`. Each SLURM task then becomes one DDP /
    FSDP rank:

    ```python
    import pytorch_lightning as pl
    from mushin import HydraDDP


    @mushin.sweep
    def experiment(seed):
        trainer = pl.Trainer(
            strategy=HydraDDP(),
            devices=1,  # GPUs per node (== launcher tasks_per_node)
            num_nodes=2,
            accelerator="gpu",
            max_epochs=1,
        )
        trainer.fit(model, ...)
        return dict(accuracy=...)


    experiment.run(
        seed=mushin.multirun([0]),
        launcher="submitit_slurm",
        launcher_config=mushin.submitit_slurm_config(nodes=2, gpus_per_node=1),
    )
    ```

    If the launcher's process count doesn't match `num_nodes × devices`, the run
    fails fast with a clear `DDP world size mismatch` error rather than hanging.

Because these strategies need real multi-GPU / multi-node hardware, they aren't
exercised by the CPU-only examples or CI. See the
[lightning reference](../reference/lightning.md) for the fully declarative
`builds(Trainer, module)` form.

## Fixed upstream: `zen_partial` + `zen_wrappers` on hydra-core 1.3.6+

Building a config with **both** hydra-zen options at once:

```python
builds(my_target, zen_partial=True, zen_wrappers=my_wrapper)  # both set
```

used to raise `InstantiationException: Callable targets cannot return partial
subclasses ...` on `hydra-core >= 1.3.6`, which hardened `instantiate` so a
callable target may no longer return a subclass of `functools.partial`.
hydra-zen returned one exactly when those two options were combined.

**Resolved in hydra-zen 0.17.0.** mushin requires 0.17.1 or later, with
`hydra-core >= 1.3.7`, so a supported install cannot hit it. Nothing in mushin
uses `zen_wrappers` either way. If you see that error, check whether something
else in your environment pins hydra-zen below 0.17. A hydra-core pinned to
1.3.6 exactly is its own trap: hydra-zen 0.17.0 cannot instantiate a config
carrying a callable there, which is why the floor is 1.3.7.

!!! warning "Do not pin around hardening"
    An earlier version of this page suggested `hydra-core != 1.3.6`. That advice
    was wrong. The rejection was **deliberate security hardening that carries
    forward**, so excluding one version did not avoid it, and every version you
    would pin back to carries a high-severity advisory the newer release fixes
    (1.3.6 fixes GHSA-rqx7-p7vv-w7hr and GHSA-c3wx-c55w-pxjq; 1.3.7 fixes
    GHSA-mwj6-rfh8-7qf4). A version exclusion cannot undo intentional
    hardening; only a code change can, which is what hydra-zen 0.17.0 is.

!!! note "Not to be confused with `zen()`"
    `zen(fn)`, the wrapper `run()` applies to a task so that it takes a
    config (mushin's own now, hydra-zen's before), is a different feature
    and was never affected. Only the `builds(..., zen_wrappers=...)`
    argument was.

## hydra-zen

mushin no longer imports hydra-zen. `run()` launches each sweep through
Hydra itself, and the pieces it took from hydra-zen are mushin's own, each
behaving as hydra-zen's did: the wrapper `run()` applies to `task` and
`pre_task` by default (`zen`), the `multirun` and `hydra_list` markers, and
the error `validate()` raises (`mushin.workflows.ConfigValidationError`).
Two differences. An escaped interpolation in a config value (`\${x}`)
reaches the task as the text `${x}`, as OmegaConf documents it, where
hydra-zen's `zen` gave the value of `x`. So does any value that resolves to
text holding `${`, such as a string that writes out a dict holding an
interpolation (`x${c}y`): the task gets that text, where hydra-zen's `zen`
read it again as an interpolation, or raised "Recursive interpolation
detected" where the text named the node it was read from. Inside a field
that is itself a config, Hydra's `instantiate` decides: in a node with
`_target_`, Hydra 1.4's keeps the text (except under `_isolate_: true`),
where Hydra 1.3's gives the value (an upstream bug), and a dict or list
without `_target_` gets the value on both, since `instantiate` rebuilds it
from what it reads. And a task parameter named like one of
the methods of OmegaConf's `DictConfig` (`items`, `keys`, `values`, `get`,
`pop`, `copy`, `update`, and the rest) receives the config's value: mushin's
`zen` reads each field by key, where hydra-zen's reads it by attribute,
which finds the method first and hands the task that method.

hydra-zen is still installed with mushin in this release, for the configs
you build with it (`builds`, `make_config`, as this site's examples do). The
next release makes it the `zen` extra. If your code imports hydra-zen,
prepare by depending on it yourself, or on the extra:

```bash
pip install "mushin-py[zen]"
```

Code written against hydra-zen's pieces keeps working in this release:

- `run()` takes hydra-zen's `multirun` and `hydra_list` as mushin's, with a
  `DeprecationWarning`. Pass `mushin.multirun` and `mushin.hydra_list`.
- hydra-zen's `zen` can still be passed as `task_fn_wrapper` or
  `pre_task_fn_wrapper`, with its options (`resolve_pre_call=False`).
- While hydra-zen is imported, the error `validate()` raises is also
  hydra-zen's `HydraZenValidationError`, so an `except` for that one still
  catches it. Catch `ConfigValidationError`, a `ValueError`.

## Your own logging

Hydra configures logging for each sweep and its jobs: its `[HYDRA]` lines on
the console, and a log file in each job's directory (`hydra.job_logging`;
`run(with_log_configuration=False)` leaves logging alone). That file,
`<job_name>.log`, is opened as Python opens a file: on Windows before
Python 3.15, in the locale's encoding (its code page), so a line holding a
character the code page lacks (an emoji, as Lightning's tips print, or most
non-Latin text) is dropped with a `--- Logging error ---` message. To write
it in UTF-8, run Python in UTF-8 mode (`PYTHONUTF8=1`, or `python -X utf8`),
or give the handler its encoding:
`overrides=["+hydra.job_logging.handlers.file.encoding=utf-8"]`. Under
`HydraDDP` or `HydraFSDP`, that override reaches rank 0's handler only, and
the ranks rank 0 starts write the same file with Hydra's default one: run
Python in UTF-8 mode there, which those ranks take from rank 0
([Sharded training](sharding.md#how-the-other-ranks-start)). Once `run()`
returns, your process's logging is as you set it, in a script or in a Hydra
app, and your handlers stay open through the sweep, so a log file opened in
mode `"w"` (`logging.basicConfig(filename=..., filemode="w")`) keeps getting
its lines. Hydra's logging configures the root logger and the loggers its
config names (`hydra.job_logging.loggers`, `hydra.hydra_logging.loggers`,
`hydra.verbose`): each gets back the handlers, filters and level it had, and
no handler Hydra made (its console handler, a job's log file) is left on
one, so a script that configures no logging of its own does not print its
`logging.info(...)` lines after `run()`; call
`logging.basicConfig(level=logging.INFO)` for them. One you had not made
yourself, such as `my_project` while your code logs through `my_project.sub`,
is left as a new logger is: level `NOTSET`, propagating, with no filters, so
`my_project.sub` logs at your level and to your handlers again. Any other
logger is left alone (a logging config that disables every logger that
exists, as Hydra's `disabled` does, disables them all, and they are enabled
again, one first made during the sweep too): a handler you put on one of
your own, and one the task or a library it imports gives its own logger (a
`NullHandler`, a `dictConfig` of that logger alone), stays.

## Inside a Hydra app

`run()` can be called from the body of a `@hydra.main` app, as often as you
like. Each sweep is launched with Hydra's global state set aside, and the
app's is put back afterwards, an error included: its `HydraConfig`, its
initialized Hydra (with its config search path), its version base and job
name (which a later `compose`, and the app's next job in a multirun, read),
its `ConfigStore` (a config the app stored under `run()`'s `config_name`
included) and the logging it configured. The app's log handlers are kept
open through the sweep rather than closed by it, so its own log keeps
getting its lines, a file opened in mode `"w"` and a buffering handler
included. Each sweep logs to its jobs' logs as it would outside an app.
Where `run()`, or a reload in the app, reads a cell's config back, the
app's `HydraConfig` is not read: a swept dict merged into a default that
reads Hydra's own resolver (`root_dir: ${hydra:runtime.output_dir}`) names
its cell by the value its job received, as outside an app, never by the
app's output directory. Nor is it set aside for that read, so a job running
in another thread meanwhile (a sweep in one thread, `show` or a reload
polling it from another) still reads its own.

## Hydra 1.4

mushin runs on hydra-core 1.3 and 1.4. `run()` launches each sweep through
Hydra's own multirun, as `--multirun` on the command line does. On 1.4, five
things differ:

- **`version_base`.** Hydra 1.4 deprecates the parameter and warns whenever
  it is given. `run()`'s default (`"1.3"`) is then not passed at all, since
  1.4 has only its own defaults left, and each job's `hydra.yaml` records
  `version_base: '1.4'`. A version you pass yourself still reaches Hydra,
  which warns, and raises for one it no longer supports, such as `"1.1"`.
- **A config-group option chosen through a resolver** is refused before
  launch (see [Sweep-axis support and limits](#sweep-axis-support-and-limits)).
- **Hydra callbacks end cleanly.** `run()` launches through Hydra's own
  multirun, which on 1.4 calls a callback's `on_multirun_end` even when a
  cell raises, where 1.3 calls it only when the sweep returns. A
  `working_dir` that names `${hydra:...}` resolves the same on both: `run()`
  resolves it against the sweep's own config before the launch (see
  [Where a sweep runs](#where-a-sweep-runs)).
- **Reading a sweep back.** OmegaConf 2.4.1, which Hydra 1.4 requires, by
  default refuses a YAML file of more than 10,000 nodes, which a config
  holding one long fixed list passes. mushin reads its own sweep files with a
  limit of 10,000,000 nodes instead, unless you set
  `OMEGACONF_MAX_YAML_EXPANDED_NODES`, which then decides. On OmegaConf 2.3,
  which bounds no YAML alias, mushin applies 2.4.1's bound itself: a file
  whose aliases expand it past 1,000 nodes and to more than 100 times the
  nodes it holds, or past 10,000,000 nodes, is refused, so a crafted file in
  a sweep dir from elsewhere cannot take time out of all proportion to its
  size. A file nested more than 500 levels deep is refused: OmegaConf raises
  a `RecursionError` past about 80 levels of mappings anyway, but 2.4.1
  crashes the process on a file nested some 30,000 levels deep. A file
  mushin cannot build a config from (either of these, YAML that does not
  parse, a value its tag cannot construct, a bare scalar at the top, an
  empty file) raises a `ValueError`
  naming the file, chained from the parser's own error, and a file that
  cannot be read raises its `OSError`, from `load_from_dir` and from
  `mushin.collect`'s reload of the cells. A `multirun.yaml` that
  `mushin.collect` cannot read leaves the run to collect unknown: it raises
  a `RuntimeError` chained from either, writing nothing. `mushin.show` warns
  of a `multirun.yaml` it cannot read, and of a cell's snapshot it cannot
  read when the snapshot alone says which cell the dir ran.
- **Hydra callbacks and other config targets.** Hydra 1.4 warns when it
  instantiates a `_target_` that no execution whitelist allows (Hydra 1.5
  refuses it), and it instantiates each `hydra.callbacks` entry that way.
  Allow your targets around the call; the launch carries the whitelist into
  each job:

  ```python
  from hydra.utils import execution_whitelist  # Hydra 1.4 and later

  with execution_whitelist(["my_project.callbacks.*"]):
      wf.run(overrides=["+hydra.callbacks.log._target_=my_project.callbacks.Log"])
  ```

## See also

- [Tutorial](../tutorial.md): end-to-end: sweep → dataset → compare
- [API Reference: workflows](../reference/workflows.md)
