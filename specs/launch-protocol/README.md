# The launch protocol, model-checked

`MushinLaunch.tla` is a [TLA+](https://lamport.azurewebsites.net/tla/tla.html)
model of how mushin keeps two `run()` calls on one `working_dir` from writing
one cell. It models the `submitit_local` launcher. TLC, the TLA+ model checker,
explores every interleaving of two runs, the jobs they send, the cells those
jobs write and the deaths of drivers and jobs. It then checks each state it
reaches against the properties below.

`scripts/check_launch_model.py` runs TLC on every configuration and checks
that each finds what it expects. CI's `launch-model` job runs it whenever this
directory, the script or `.github/workflows/ci.yml` changes:

```bash
curl -LO https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
python scripts/check_launch_model.py --jar tla2tools.jar           # every configuration
python scripts/check_launch_model.py --jar tla2tools.jar bug-547   # one
```

It needs Java 11 or later. The checks take under a minute on four cores.

## What it models

The model has two runs, two cells and two jobs at most per launch. Each part
of the model stands for one piece of the code:

| In the model | In the code |
| --- | --- |
| `dlock`, `Begin` | the working dir's driver lock (`mushin._jobs.driving`), taken by `run()` and `mushin.collect` |
| `launch[l] = "pending"`, `Next1` | the record of a launch that is sending its jobs (`record_sending`) |
| `launch[l] = "file"`, `Record`, `Forget` | the launch file under `mushin_jobs/` (`record_launch`, `forget_launch`) |
| `Check`, `Blocks` | the check `run()` makes before it launches (`refuse_live_launches`) |
| `wmarker`, `Lock` | the marker a waiting driver holds locked (`waiting_on`) |
| `EndedLocally`, `ShowOf` | what `show` lists as queued (`ended_locally`, `mushin._show._queued`) |
| `Dead` | the driver's record of the cells of a job that ended without one (`record_dead_cell` in `mushin.workflows`) |
| `StartCell`, `EndCell`, `Die` | a job writing each of its cells' records in turn, and dying anywhere |
| `Kill` | the driver killed (SIGKILL, a lost node): the system lets go of its locks; its files stay |
| `SubmitFails` | a submission that raises after starting some of its jobs |

Each `Fix` constant is `TRUE` where mushin has the fix. Setting one to `FALSE`
puts back the bug it fixed.

## What must hold

- `OneJobPerCell`: no two jobs are inside one cell at once.
- `ShowListsWaitedCells`: while a driver waits on a launch, `show` lists each
  of its cells that holds no record of the driver's run as queued, not missing
  and not as an earlier run's record.
- `DoneRunsRecorded`: a run that returned has recorded an end for each cell it
  ran, unless a later run has written the cell since.
- `RecordsMoveForward`: no run writes a cell after a later run has written it.
- `TypeOK`: the variables keep their types.

## The configurations

| Name | What it checks | Expected |
| --- | --- | --- |
| `design` | the design, one launch per run | every property holds |
| `design-packed` | the design, two cells per job | every property holds |
| `design-batches` | the design, a launch per cell | every property holds |
| `design-nfs` | the design, `flock` emulated | every property holds |
| `bug-504` | #504: `show` dropped the cells of a launch whose driver still waited | breaks `ShowListsWaitedCells` |
| `bug-547` | #547: a controller still starting read as ended | breaks `OneJobPerCell`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `bug-556` | #556: a job of several cells read as ended by its first cell's record | breaks `OneJobPerCell`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `bug-569` | #569: a driver's own `show` let go of its marker where `flock` is emulated | breaks `ShowListsWaitedCells` |
| `gap-driver-lock` | G1: a run started while another driver ran with no launch file | breaks every property |
| `gap-driver-lock-batches` | G2: a run started between another run's two launches | breaks every property |
| `gap-sending` | G3: a driver killed between sending its jobs and naming them | breaks every property |

The four `bug-` configurations put back bugs that mushin fixed before this
model existed. With its fix off, TLC finds each one, as a model of the design
as it then stood could have shown before the bug shipped.

The three `gap-` configurations are bugs the model found, each fixed since:

- G1: `run()` checked for launch files, but a driver with none yet could not
  be seen.
- G2: a driver between two launches had none either.
- G3: a driver killed after it sent its jobs and before it wrote their launch
  file left jobs that nothing named.

The driver lock (`FixDriverLock`) fixes G1 and G2. The sending record
(`FixPendingLaunch`) fixes G3.

## What it leaves out

- It checks the design, not the code. Each action stands for the code named
  above, and that mapping is kept by hand: a change to the protocol in the
  code needs a change here, or the model checks a design mushin no longer has.
  `tests/test_launch_model.py` only pins that the names the model cites still
  exist.
- It models the `submitit_local` launcher. A SLURM launch goes through the
  same files and checks, but its jobs' liveness comes from the scheduler, and
  a timed-out `sbatch` that may have queued its job is modelled only as a
  submission whose outcome is unknown.
- Its bounds are small: two runs, two cells, one or two launches per run.
  TLC checks every state within them, but a bug that needs three runs or
  three cells is out of its reach.
- `cancel`, `collect` with `wait=False`, `sample=` and `cache_dir` are left out.
- Its driver lock is always taken. Where mushin cannot take it (a filesystem
  that refuses `flock` or whose lock server does not answer, a lock file that
  cannot be opened), `run()` warns and goes ahead without it: that run is the
  design without `FixDriverLock`, whose gaps the `gap-driver-lock`
  configurations show.
