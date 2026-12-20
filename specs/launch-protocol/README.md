# The launch protocol, model-checked

`MushinLaunch.tla` is a [TLA+](https://lamport.azurewebsites.net/tla/tla.html)
model of how mushin keeps two `run()` calls on one `working_dir` from writing
one cell. It models the `submitit_local` launcher and, with `Slurm`, the
`submitit_slurm` one, whose jobs SLURM may requeue and run again. TLC, the
TLA+ model checker, explores every interleaving of two runs, the jobs they
send, the cells those jobs write, SLURM's requeues and the deaths of drivers
and jobs. It then checks each state it reaches against the properties below.

`scripts/check_launch_model.py` runs TLC on every configuration and checks
that each finds what it expects. CI's `launch-model` job runs it whenever this
directory, the script or `.github/workflows/ci.yml` changes:

```bash
curl -LO https://github.com/tlaplus/tlaplus/releases/download/v1.7.4/tla2tools.jar
python scripts/check_launch_model.py --jar tla2tools.jar           # every configuration
python scripts/check_launch_model.py --jar tla2tools.jar bug-547   # one
```

It needs Java 11 or later. The checks take about two minutes on four cores.

## What it models

The model has two runs, two cells and two jobs at most per launch; with
`Slurm`, SLURM requeues each job once at most. Each part of the model stands
for one piece of the code:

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
| `Exec` with `Slurm` | a SLURM job's run beginning: it removes the result an earlier run left and records which run it is (`_begin_run`) |
| `jsaved`, `Todo`, `EndCell` | a job of several cells saving each cell it completes, and a run of it again skipping those (`_CellGroup`, `_saved_cells`) |
| `WriteResult`, `Exit` | a SLURM job writing its result, and its process exiting after |
| `Requeue`, `FailCell`, `Killed` | SLURM requeuing a job (`scontrol requeue`, a preemption, a node failure): the controller counts the requeue at once, and the run goes on until `KillWait` has passed, its `SIGTERM` failing the cell it is in |
| `ResultStands`, `Over` | whether a waiting driver takes a SLURM job's result for the job's end (`_rerun_of`, `mushin._jobs.slurm_reruns`, `_await_run`) |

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
- `NoJobRunsAfterItsWait`: once a driver has taken a launch's jobs for ended
  and recorded their cells, none of those jobs runs again.
- `RequeuedCellsRunAgain`: a job whose run went to its end leaves no cell
  failed of a requeue's `SIGTERM`: the run after the requeue ran it again.
- `CompletedCellsStay`: a job of several cells never runs a cell it completed
  again.
- `TypeOK`: the variables keep their types.

## The configurations

| Name | What it checks | Expected |
| --- | --- | --- |
| `design` | the design, one launch per run | every property holds |
| `design-packed` | the design, two cells per job | every property holds |
| `design-batches` | the design, a launch per cell | every property holds |
| `design-nfs` | the design, `flock` emulated | every property holds |
| `design-slurm` | the design on SLURM, which may requeue a job | every property holds |
| `design-slurm-packed` | the design on SLURM, two cells per job | every property holds |
| `bug-504` | #504: `show` dropped the cells of a launch whose driver still waited | breaks `ShowListsWaitedCells` |
| `bug-547` | #547: a controller still starting read as ended | breaks `OneJobPerCell`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `bug-556` | #556: a job of several cells read as ended by its first cell's record | breaks `OneJobPerCell`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `bug-569` | #569: a driver's own `show` let go of its marker where `flock` is emulated | breaks `ShowListsWaitedCells` |
| `bug-590` | #590: a job SLURM ran again ran the cells it had completed again | breaks `CompletedCellsStay` |
| `bug-590-failed` | #590 as first written: a cell a requeue's SIGTERM failed stayed failed | breaks `RequeuedCellsRunAgain` |
| `bug-591` | #591: a result written after a requeue read as the job's end | breaks `OneJobPerCell`, `DoneRunsRecorded`, `NoJobRunsAfterItsWait`, `RecordsMoveForward` |
| `bug-594` | #594: a result read as the job's end while the run that wrote it went on | breaks `OneJobPerCell`, `DoneRunsRecorded`, `NoJobRunsAfterItsWait`, `RecordsMoveForward` |
| `gap-driver-lock` | G1: a run started while another driver ran with no launch file | breaks `OneJobPerCell`, `ShowListsWaitedCells`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `gap-driver-lock-batches` | G2: a run started between another run's two launches | breaks `OneJobPerCell`, `ShowListsWaitedCells`, `DoneRunsRecorded`, `RecordsMoveForward` |
| `gap-sending` | G3: a driver killed between sending its jobs and naming them | breaks `OneJobPerCell`, `ShowListsWaitedCells`, `DoneRunsRecorded`, `RecordsMoveForward` |

The `bug-` configurations put back bugs that mushin has fixed. With its fix
off, TLC finds each one, as a model of the design as it then stood could have
shown before the bug shipped:

- `bug-504` to `bug-569`: bugs fixed before this model existed.
- `bug-590` to `bug-591`: SLURM bugs that #419's checks found on a
  single-node SLURM before the model covered SLURM. `bug-590-failed` is #590's
  first version, which its review caught.
- `bug-594`: a bug that modelling SLURM found. A job's process outlives its
  result file, and SLURM shows the run that wrote it going until the process
  exits. A requeue in that window (a preemption, say) runs the job again
  after the driver has taken the result and returned. The same single-node SLURM then showed
  it. The driver now takes a result only once the controller shows that run
  ended.

The three `gap-` configurations are bugs the model found, each fixed since:

- G1: `run()` checked for launch files, but a driver with none yet could not
  be seen.
- G2: a driver between two launches had none either.
- G3: a driver killed after it sent its jobs and before it wrote their launch
  file left jobs that nothing named.

The driver lock (`FixDriverLock`) fixes G1 and G2. The sending record
(`FixPendingLaunch`) fixes G3. The properties about a job SLURM runs again
hold in every local configuration: a local job runs once, and its driver waits
for its process to end. So the `gap-` configurations, which are local, break
the other four.

## What it leaves out

- It checks the design, not the code. Each action stands for the code named
  above, and that mapping is kept by hand: a change to the protocol in the
  code needs a change here, or the model checks a design mushin no longer has.
  `tests/test_launch_model.py` only pins that the names the model cites still
  exist.
- Its SLURM is SLURM as one node showed it (#419's checks, on SLURM 23.11):
  a requeue that the controller counts at once, and a run that goes on until
  `KillWait` has passed. The controller always answers: where neither
  `scontrol` nor `sacct` can tell, mushin takes a result for the job's end,
  as it did before #591, which the model does not cover. A job requeued by
  hand once it ended is left out, and a timed-out `sbatch` that may have
  queued its job is modelled only as a submission whose outcome is unknown.
- A job of several cells saves a cell just after it records the cell
  completed; the model takes the two as one step. A job stopped between them
  runs that one cell again.
- Its bounds are small: two runs, two cells, one or two launches per run,
  and one requeue per job. TLC checks every state within them, but a bug that
  needs three runs, three cells or two requeues is out of its reach.
- `cancel`, `collect` with `wait=False` (which judges a SLURM job by the same
  `_rerun_of`), `sample=` and `cache_dir` are left out.
- Its driver lock is always taken. Where mushin cannot take it (a filesystem
  that refuses `flock` or whose lock server does not answer, a lock file that
  cannot be opened), `run()` warns and goes ahead without it: that run is the
  design without `FixDriverLock`, whose gaps the `gap-driver-lock`
  configurations show.
