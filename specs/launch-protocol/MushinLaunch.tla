---------------------------- MODULE MushinLaunch ----------------------------
(***************************************************************************)
(* How mushin keeps two run() calls on one working_dir from writing one    *)
(* cell, for its submitit_local launcher (src/mushin/_jobs.py and          *)
(* src/hydra_plugins/mushin_submitit/launcher.py): the lock a run() holds  *)
(* on the dir (driving), the record a launch writes before it sends its    *)
(* jobs (record_sending), the launch files under mushin_jobs/              *)
(* (record_launch, forget_launch), the check run() makes before it         *)
(* launches (refuse_live_launches), the marker a waiting driver holds      *)
(* locked (waiting_on), the jobs that write the cells' records, the        *)
(* driver's record of a dead job's cells (record_dead_cell), and what      *)
(* `show` lists (ended_locally, _show._queued).                            *)
(*                                                                         *)
(* With Slurm, for its submitit_slurm launcher: SLURM may requeue a job    *)
(* (scontrol requeue, a preemption, a node failure) and run it again.      *)
(* Each run removes the result an earlier one left and records which run   *)
(* it is (_begin_run), a job of several cells skips the cells it saved     *)
(* (_CellGroup, _saved_cells), and a waiting driver takes a job's result   *)
(* for its end only as the controller allows (_rerun_of, slurm_reruns,     *)
(* _await_run).                                                            *)
(*                                                                         *)
(* Each Fix constant is TRUE where mushin has the fix; FALSE puts back the *)
(* bug it fixed, and TLC then finds a run that breaks a property.          *)
(* README.md says what each configuration checks, and what the model       *)
(* leaves out.                                                             *)
(***************************************************************************)
EXTENDS Naturals, FiniteSets, Sequences, TLC

CONSTANTS
    Runs,           \* the run() calls on one working_dir, numbered as they start
    Cells,          \* the sweep's cells, by Hydra job number
    Batches,        \* each run's launches, in order: a sequence of sets of cells
    CellsPerJob,    \* run(cells_per_job=...)
    EmulatedFlock,  \* flock is emulated with per-process POSIX locks (NFS, CIFS)
    Slurm,          \* the jobs are SLURM's, which SLURM may requeue
    Requeues,       \* how often SLURM requeues a job, at most
    Fix504,         \* #504: a waiting driver holds a marker that `show` reads
    Fix547,         \* #547: a job's process is judged by its recorded start
    Fix556,         \* #556: a job of several cells ends with its last cell's record
    Fix569,         \* #569: a driver answers its own marker checks from memory
    FixDriverLock,  \* a run() holds the working dir's lock for as long as it runs
    FixPendingLaunch, \* a launch is recorded as sending before its jobs are sent
    Fix590,         \* #590: a rerun of a job of several cells skips the cells it saved
    Fix590Failed,   \* #590: a cell that failed is not saved, so a rerun runs it again
    Fix591,         \* #591: a result stands only while no requeue followed the run that wrote it
    FixRunEnded     \* #594: ... and once the controller shows that run ended

ASSUME /\ Runs \subseteq Nat \ {0} /\ Cells \subseteq Nat /\ CellsPerJob \in Nat \ {0}
       /\ Slurm \in BOOLEAN /\ Requeues \in Nat /\ (~Slurm => Requeues = 0)

NB == Len(Batches)
BatchIds == 1..NB
JobIds == Runs \X BatchIds \X (1..Cardinality(Cells))
NoJob == <<0, 0, 0>>
\* A cell's ends. "sigfail" is a failure the SIGTERM of a requeue caused
\* (the task's worker processes die of it): the job records it as any
\* failure; the model tells it apart to check that it is not the cell's last.
Ended == {"completed", "failed", "sigfail"}
\* A job of several cells saves each cell it completes, for a run of it
\* again to skip: SLURM's, the only jobs run again.
Saves == Slurm /\ CellsPerJob > 1

RECURSIVE SortedSeq(_)
SortedSeq(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
         IN <<m>> \o SortedSeq(S \ {m})

Min(a, b) == IF a < b THEN a ELSE b
SetMin(S) == CHOOSE x \in S : \A y \in S : x <= y

\* The cells of the k-th job of a launch of the cells in seq s.
NumJobs(s) == (Len(s) + CellsPerJob - 1) \div CellsPerJob
Chunk(s, k) == SubSeq(s, (k - 1) * CellsPerJob + 1, Min(k * CellsPerJob, Len(s)))

VARIABLES
    phase,    \* each run()'s driver: where it is (see Driver below)
    batch,    \* the launch it is at
    todo,     \* the cells it runs: those with no completed record when it checked
    over,     \* the launch files it found over, removed once it has launched
    jstate,   \* each job: "none" (not sent), "starting" (queued), "running",
              \* "exiting" (its result written, its process not yet exited),
              \* "exited", or "dead" (a SLURM job that ended without a result)
    jcells,   \* the cells it runs in turn
    jpos,     \* the cell it is at
    jin,      \* whether it is inside that cell (has recorded it running)
    jreq,     \* how often SLURM has requeued it: the controller's Restarts=
    jrunat,   \* which run of it runs (or ran last): its SLURM_RESTART_COUNT,
              \* which its run file names once the run began
    jresult,  \* whether its result file is there
    jsaved,   \* the cells it saved as completed, for a run of it again to skip
    launch,   \* each launch's file: "none", "pending", "file"
    wmarker,  \* each launch's waiting marker: "none", "locked", "unlocked"
    dlock,    \* the run that holds the working dir's lock, or 0
    rec       \* each cell dir's record: the run and job that wrote it, its status

jobvars == <<jstate, jcells, jpos, jin, jreq, jrunat, jresult, jsaved>>
vars == <<phase, batch, todo, over, jobvars, launch, wmarker, dlock, rec>>

Phases == {"idle", "begun", "refused", "next", "pending", "submitted",
           "recorded", "waiting", "forget", "finish", "done", "killed", "raised"}

TypeOK ==
    /\ phase \in [Runs -> Phases]
    /\ batch \in [Runs -> 1..(NB + 1)]
    /\ todo \in [Runs -> SUBSET Cells]
    /\ over \in [Runs -> SUBSET (Runs \X BatchIds)]
    /\ jstate \in [JobIds -> {"none", "starting", "running", "exiting", "exited", "dead"}]
    /\ jcells \in [JobIds -> Seq(Cells)]
    /\ jpos \in [JobIds -> Nat]
    /\ jin \in [JobIds -> BOOLEAN]
    /\ jreq \in [JobIds -> 0..Requeues]
    /\ jrunat \in [JobIds -> 0..Requeues]
    /\ jresult \in [JobIds -> BOOLEAN]
    /\ jsaved \in [JobIds -> SUBSET Cells]
    /\ launch \in [Runs \X BatchIds -> {"none", "pending", "file"}]
    /\ wmarker \in [Runs \X BatchIds -> {"none", "locked", "unlocked"}]
    /\ dlock \in Runs \cup {0}
    /\ rec \in [Cells -> [run : Runs \cup {0}, job : JobIds \cup {NoJob},
                         st : {"none", "running"} \cup Ended]]

\* An earlier run, 0, that has ended may have left a record in any cell.
Init ==
    /\ phase = [r \in Runs |-> "idle"]
    /\ batch = [r \in Runs |-> 1]
    /\ todo = [r \in Runs |-> {}]
    /\ over = [r \in Runs |-> {}]
    /\ jstate = [j \in JobIds |-> "none"]
    /\ jcells = [j \in JobIds |-> <<>>]
    /\ jpos = [j \in JobIds |-> 1]
    /\ jin = [j \in JobIds |-> FALSE]
    /\ jreq = [j \in JobIds |-> 0]
    /\ jrunat = [j \in JobIds |-> 0]
    /\ jresult = [j \in JobIds |-> FALSE]
    /\ jsaved = [j \in JobIds |-> {}]
    /\ launch = [l \in Runs \X BatchIds |-> "none"]
    /\ wmarker = [l \in Runs \X BatchIds |-> "none"]
    /\ dlock = 0
    /\ rec \in [Cells -> {[run |-> 0, job |-> NoJob, st |-> s] :
                          s \in {"none", "completed", "failed"}}]

-----------------------------------------------------------------------------
(* What the readers see.                                                   *)

JobsOf(r, b) == {j \in JobIds : j[1] = r /\ j[2] = b /\ jstate[j] # "none"}
LaunchCells(r, b) == UNION {{jcells[j][i] : i \in 1..Len(jcells[j])} : j \in JobsOf(r, b)}
JobOf(r, b, c) == CHOOSE j \in JobsOf(r, b) : \E i \in 1..Len(jcells[j]) : jcells[j][i] = c

\* A job that is queued or runs: for SLURM, as the controller shows it.
Live(j) == jstate[j] \in {"starting", "running", "exiting"}

\* `_any_alive` as `show` asks it, and as run() and collect ask it
\* (own_command): before #547 a controller still starting read its parent's
\* command line, which is not a controller's, and so as ended.
AliveToShow(j) == Live(j)
AliveToRefuse(j) ==
    IF Fix547 THEN Live(j) ELSE jstate[j] \in {"running", "exiting"}

\* refuse_live_launches: a cell's job ended once a record of the launch's run
\* says so, by the cell's number, or by the job's id when the job runs that
\* cell alone (#556: before, by its id whatever it ran).
Shared(j) == Len(jcells[j]) > 1
EndedByRecords(r, c, j) ==
    LET byNum == rec[c].run = r /\ rec[c].st \in Ended
        byJob == \E d \in Cells : rec[d].run = r /\ rec[d].job = j /\ rec[d].st \in Ended
    IN IF Fix556 THEN byNum \/ (~Shared(j) /\ byJob) ELSE byNum \/ byJob

\* SLURM is asked about every job, its cells' records or not (#410): one
\* SLURM requeues can run its cells again.
LiveByJobs(r, b) ==
    IF Slurm
    THEN \E j \in JobsOf(r, b) : Live(j)
    ELSE \E c \in LaunchCells(r, b) :
            /\ ~EndedByRecords(r, c, JobOf(r, b, c))
            /\ AliveToRefuse(JobOf(r, b, c))

\* What blocks a run from starting: another run's driver still running, a
\* launch whose jobs may still run, or a launch whose jobs are not known.
Blocks(r) ==
    \E r2 \in Runs \ {r}, b \in BatchIds :
        \/ launch[<<r2, b>>] = "pending"
        \/ launch[<<r2, b>>] = "file" /\ LiveByJobs(r2, b)

\* `ended_locally`: a local launch none of whose jobs runs and on which no
\* driver still waits. A SLURM launch never has.
EndedLocally(r, b) ==
    /\ ~Slurm
    /\ \A j \in JobsOf(r, b) : ~AliveToShow(j)
    /\ ~(Fix504 /\ wmarker[<<r, b>>] = "locked")

\* `show`: the newest launch it reads that names the cell lists it queued,
\* unless the cell holds a record of that launch's run (rule 1) or of a later
\* one (rule 2).
Read(r, b) == launch[<<r, b>>] = "file" /\ ~EndedLocally(r, b)
ShowOf(c) ==
    LET ls == {l \in Runs \X BatchIds : Read(l[1], l[2]) /\ c \in LaunchCells(l[1], l[2])}
        newest == CHOOSE l \in ls : \A m \in ls : m[1] < l[1] \/ (m[1] = l[1] /\ m[2] <= l[2])
    IN IF ls = {} THEN "record"
       ELSE IF rec[c].run >= newest[1] THEN "record" ELSE "queued"

\* SLURM has requeued the job since the run that runs (or ran last) began:
\* that run got SIGTERM, and SLURM runs the job again once it is gone.
Requeued(j) == jreq[j] > jrunat[j]

\* Whether a waiting driver takes a SLURM job's result file for its end
\* (`_await_run`, and collect's `slurm_states`, by `_rerun_of`). The file was
\* written by the run its run file names (`_begin_run` removes the one an
\* earlier run left before it names itself). Before #591, the file alone;
\* with it, while the controller shows no requeue after that run; with
\* #594, only once the controller shows that run ended too, which is
\* `exited` below.
ResultStands(j) ==
    IF ~Fix591 THEN TRUE
    ELSE IF ~FixRunEnded THEN ~Requeued(j)
    ELSE FALSE

\* A job a waiting driver takes for ended: a local one whose process has
\* exited; a SLURM one the controller shows ended, or whose result stands.
Over(j) ==
    IF ~Slurm THEN jstate[j] = "exited"
    ELSE jstate[j] \in {"exited", "dead"} \/ (jresult[j] /\ ResultStands(j))

-----------------------------------------------------------------------------
(* A run() driver.                                                         *)

Alive == {"begun", "next", "pending", "submitted", "recorded", "waiting", "forget", "finish"}
Cur(r) == <<r, batch[r]>>

\* run() starts, in the order of the runs' numbers: it takes the working dir's
\* lock, or another driver holds it.
Begin(r) ==
    /\ phase[r] = "idle"
    /\ \A r2 \in Runs : r2 < r => phase[r2] # "idle"
    /\ IF ~FixDriverLock
       THEN /\ phase' = [phase EXCEPT ![r] = "begun"]
            /\ UNCHANGED dlock
       ELSE IF dlock = 0
       THEN /\ phase' = [phase EXCEPT ![r] = "begun"]
            /\ dlock' = r
       ELSE /\ phase' = [phase EXCEPT ![r] = "refused"]
            /\ UNCHANGED dlock
    /\ UNCHANGED <<batch, todo, over, jobvars, launch, wmarker, rec>>

\* refuse_live_launches, then the resume's choice of the cells to run.
Check(r) ==
    /\ phase[r] = "begun"
    /\ IF Blocks(r)
       THEN /\ phase' = [phase EXCEPT ![r] = "refused"]
            /\ dlock' = IF dlock = r THEN 0 ELSE dlock
            /\ UNCHANGED <<todo, over>>
       ELSE /\ phase' = [phase EXCEPT ![r] = "next"]
            /\ todo' = [todo EXCEPT ![r] = {c \in Cells : rec[c].st # "completed"}]
            /\ over' = [over EXCEPT ![r] =
                          {l \in (Runs \ {r}) \X BatchIds : launch[l] = "file"}]
            /\ UNCHANGED dlock
    /\ UNCHANGED <<batch, jobvars, launch, wmarker, rec>>

ToSend(r) == todo[r] \cap Batches[batch[r]]

\* The next launch: skipped when none of its cells is to run. With the
\* launch recorded before its jobs are sent, its marker is locked first.
Next1(r) ==
    /\ phase[r] = "next"
    /\ IF batch[r] > NB
       THEN /\ phase' = [phase EXCEPT ![r] = "finish"]
            /\ UNCHANGED <<batch, launch, wmarker>>
       ELSE IF ToSend(r) = {}
       THEN /\ batch' = [batch EXCEPT ![r] = @ + 1]
            /\ UNCHANGED <<phase, launch, wmarker>>
       ELSE IF FixPendingLaunch
       THEN /\ launch' = [launch EXCEPT ![Cur(r)] = "pending"]
            /\ wmarker' = IF Fix504 THEN [wmarker EXCEPT ![Cur(r)] = "locked"] ELSE wmarker
            /\ phase' = [phase EXCEPT ![r] = "pending"]
            /\ UNCHANGED batch
       ELSE /\ phase' = [phase EXCEPT ![r] = "pending"]
            /\ UNCHANGED <<batch, launch, wmarker>>
    /\ UNCHANGED <<todo, over, jobvars, dlock, rec>>

\* submitit starts each job's controller.
Submit(r) ==
    /\ phase[r] = "pending"
    /\ LET s == SortedSeq(ToSend(r))
           ks == 1..NumJobs(s)
           job(k) == <<r, batch[r], k>>
       IN /\ jstate' = [j \in JobIds |->
                          IF \E k \in ks : j = job(k) THEN "starting" ELSE jstate[j]]
          /\ jcells' = [j \in JobIds |->
                          IF \E k \in ks : j = job(k) THEN Chunk(s, j[3]) ELSE jcells[j]]
    /\ phase' = [phase EXCEPT ![r] = "submitted"]
    /\ UNCHANGED <<batch, todo, over, jpos, jin, jreq, jrunat, jresult, jsaved,
                   launch, wmarker, dlock, rec>>

\* The submission raises once it has started the first k of the launch's jobs
\* (k = 0: it sent nothing), and run() raises with it, letting go of its
\* locks; the started jobs run on. Where what was sent is known (a local
\* launch, by mushin's executor; on SLURM, no new script, or sbatch refusing
\* it), the launch file names the jobs started, or there is none, and the
\* sending record goes. Where it is not known, the record stays: that is a
\* Kill after Submit, with Submit sending a prefix the readers cannot tell.
SubmitFails(r) ==
    /\ FixPendingLaunch
    /\ phase[r] = "pending"
    /\ LET s == SortedSeq(ToSend(r))
           job(k) == <<r, batch[r], k>>
       IN \E k \in 0..(NumJobs(s) - 1) :
            /\ jstate' = [j \in JobIds |->
                             IF \E i \in 1..k : j = job(i) THEN "starting" ELSE jstate[j]]
            /\ jcells' = [j \in JobIds |->
                             IF \E i \in 1..k : j = job(i) THEN Chunk(s, j[3]) ELSE jcells[j]]
            /\ launch' = [launch EXCEPT ![Cur(r)] = IF k > 0 THEN "file" ELSE "none"]
    /\ wmarker' = [wmarker EXCEPT ![Cur(r)] = "none"]
    /\ dlock' = IF dlock = r THEN 0 ELSE dlock
    /\ phase' = [phase EXCEPT ![r] = "raised"]
    /\ UNCHANGED <<batch, todo, over, jpos, jin, jreq, jrunat, jresult, jsaved, rec>>

\* record_launch: the launch file, with each job's id and start.
Record(r) ==
    /\ phase[r] = "submitted"
    /\ launch' = [launch EXCEPT ![Cur(r)] = "file"]
    /\ phase' = [phase EXCEPT ![r] = "recorded"]
    /\ UNCHANGED <<batch, todo, over, jobvars, wmarker, dlock, rec>>

\* waiting_on: the marker, locked for the wait (already, where the launch was
\* recorded before its jobs were sent).
Lock(r) ==
    /\ phase[r] = "recorded"
    /\ wmarker' = IF Fix504 THEN [wmarker EXCEPT ![Cur(r)] = "locked"] ELSE wmarker
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ UNCHANGED <<batch, todo, over, jobvars, launch, dlock, rec>>

\* A `show` in the driver's own process, while it waits. Where flock is
\* emulated, the lock is the process's: before #569 its check took the lock
\* and, closing the marker, let it go for every other process too.
SelfShow(r) ==
    /\ phase[r] = "waiting"
    /\ ~Fix569 /\ EmulatedFlock
    /\ wmarker[Cur(r)] = "locked"
    /\ wmarker' = [wmarker EXCEPT ![Cur(r)] = "unlocked"]
    /\ UNCHANGED <<phase, batch, todo, over, jobvars, launch, dlock, rec>>

\* Once each job has ended (`Over`), record_dead_cell records each of its
\* cells that holds no end of this run's own as failed, over whatever record
\* is there.
Dead(r) ==
    /\ phase[r] = "waiting"
    /\ \A j \in JobsOf(r, batch[r]) : Over(j)
    /\ rec' = [c \in Cells |->
                IF c \in LaunchCells(r, batch[r])
                   /\ ~(rec[c].run = r /\ rec[c].st \in Ended)
                THEN [run |-> r, job |-> JobOf(r, batch[r], c), st |-> "failed"]
                ELSE rec[c]]
    /\ phase' = [phase EXCEPT ![r] = "forget"]
    /\ UNCHANGED <<batch, todo, over, jobvars, launch, wmarker, dlock>>

\* forget_launch: the file and its marker go; on to the next launch.
Forget(r) ==
    /\ phase[r] = "forget"
    /\ launch' = [launch EXCEPT ![Cur(r)] = "none"]
    /\ wmarker' = [wmarker EXCEPT ![Cur(r)] = "none"]
    /\ batch' = [batch EXCEPT ![r] = @ + 1]
    /\ phase' = [phase EXCEPT ![r] = "next"]
    /\ UNCHANGED <<todo, over, jobvars, dlock, rec>>

\* run() returns: it removes the launch files it found over.
Finish(r) ==
    /\ phase[r] = "finish"
    /\ launch' = [l \in Runs \X BatchIds |->
                    IF l \in over[r] THEN "none" ELSE launch[l]]
    /\ dlock' = IF dlock = r THEN 0 ELSE dlock
    /\ phase' = [phase EXCEPT ![r] = "done"]
    /\ UNCHANGED <<batch, todo, over, jobvars, wmarker, rec>>

\* The driver is killed (SIGKILL, a lost node): the system lets go of its
\* locks; its files stay, and its jobs run on.
Kill(r) ==
    /\ phase[r] \in Alive
    /\ phase' = [phase EXCEPT ![r] = "killed"]
    /\ wmarker' = [l \in Runs \X BatchIds |->
                    IF l[1] = r /\ wmarker[l] = "locked" THEN "unlocked" ELSE wmarker[l]]
    /\ dlock' = IF dlock = r THEN 0 ELSE dlock
    /\ UNCHANGED <<batch, todo, over, jobvars, launch, rec>>

-----------------------------------------------------------------------------
(* A job: its controller starts, runs each of its cells in turn, writing   *)
(* the cell's record as it starts and as it ends, and may die anywhere. A  *)
(* SLURM job then writes its result and exits; SLURM may requeue it while  *)
(* it runs, and run it again.                                              *)

\* The positions of the cells the job has yet to run: from where it is, but
\* those it saved.
Todo(j) == {i \in jpos[j]..Len(jcells[j]) : jcells[j][i] \notin jsaved[j]}

\* The controller starts the job (again). A SLURM run begins with
\* `_begin_run`: the result an earlier run left goes, and the run records
\* which it is; a job of several cells then goes through its cells from the
\* first, skipping those it saved (#590).
Exec(j) ==
    /\ jstate[j] = "starting"
    /\ jstate' = [jstate EXCEPT ![j] = "running"]
    /\ IF Slurm
       THEN /\ jresult' = [jresult EXCEPT ![j] = FALSE]
            /\ jrunat' = [jrunat EXCEPT ![j] = jreq[j]]
            /\ jpos' = [jpos EXCEPT ![j] = 1]
       ELSE UNCHANGED <<jresult, jrunat, jpos>>
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jin, jreq, jsaved,
                   launch, wmarker, dlock, rec>>

StartCell(j) ==
    /\ jstate[j] = "running" /\ ~jin[j] /\ Todo(j) # {}
    /\ LET p == SetMin(Todo(j))
           c == jcells[j][p]
       IN /\ rec' = [rec EXCEPT ![c] = [run |-> j[1], job |-> j, st |-> "running"]]
          /\ jpos' = [jpos EXCEPT ![j] = p]
    /\ jin' = [jin EXCEPT ![j] = TRUE]
    /\ UNCHANGED <<phase, batch, todo, over, jstate, jcells, jreq, jrunat, jresult,
                   jsaved, launch, wmarker, dlock>>

\* The cell completes. A job of several cells saves it (`_save_cell`), with
\* #590, which mushin does just after the record: the model takes the two as
\* one step (a job stopped between them runs that one cell again).
EndCell(j) ==
    /\ jin[j]
    /\ LET c == jcells[j][jpos[j]]
       IN /\ rec' = [rec EXCEPT ![c] = [run |-> j[1], job |-> j, st |-> "completed"]]
          /\ jsaved' = IF Saves /\ Fix590 THEN [jsaved EXCEPT ![j] = @ \cup {c}] ELSE jsaved
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ jpos' = [jpos EXCEPT ![j] = @ + 1]
    /\ jstate' = [jstate EXCEPT ![j] =
                    IF ~Slurm /\ jpos[j] = Len(jcells[j]) THEN "exited" ELSE @]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jreq, jrunat, jresult,
                   launch, wmarker, dlock>>

\* The SIGTERM of a requeue kills the cell's worker processes (a
\* DataLoader's): the cell fails, and the job goes on to its next one. Saved
\* only before #590's review (`Fix590Failed`), which a rerun then skips.
FailCell(j) ==
    /\ Slurm /\ jin[j] /\ Requeued(j)
    /\ LET c == jcells[j][jpos[j]]
       IN /\ rec' = [rec EXCEPT ![c] = [run |-> j[1], job |-> j, st |-> "sigfail"]]
          /\ jsaved' = IF Saves /\ Fix590 /\ ~Fix590Failed
                       THEN [jsaved EXCEPT ![j] = @ \cup {c}] ELSE jsaved
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ jpos' = [jpos EXCEPT ![j] = @ + 1]
    /\ UNCHANGED <<phase, batch, todo, over, jstate, jcells, jreq, jrunat, jresult,
                   launch, wmarker, dlock>>

\* A SLURM job's cells are done: submitit writes its result, and its
\* process exits after (the task's exit handlers run), while the controller
\* still shows the run going.
WriteResult(j) ==
    /\ Slurm /\ jstate[j] = "running" /\ ~jin[j] /\ Todo(j) = {}
    /\ jresult' = [jresult EXCEPT ![j] = TRUE]
    /\ jstate' = [jstate EXCEPT ![j] = "exiting"]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, jin, jreq, jrunat, jsaved,
                   launch, wmarker, dlock, rec>>

\* The process has exited, not requeued: the controller shows the run ended
\* (COMPLETING, then COMPLETED).
Exit(j) ==
    /\ Slurm /\ jstate[j] = "exiting" /\ ~Requeued(j)
    /\ jstate' = [jstate EXCEPT ![j] = "exited"]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, jin, jreq, jrunat, jresult,
                   jsaved, launch, wmarker, dlock, rec>>

\* SLURM requeues the job while its run goes, its result written or not
\* (`scontrol requeue`, a preemption, a node failure): the controller counts
\* the requeue at once (COMPLETING, Restarts one more), and sends the run
\* SIGTERM, which submitit's process ignores. The run goes on until KillWait
\* has passed (a node failure: at once), so it may still end cells, fail one
\* (`FailCell`) and write its result.
Requeue(j) ==
    /\ Slurm /\ jstate[j] \in {"running", "exiting"} /\ ~Requeued(j)
    /\ jreq[j] < Requeues
    /\ jreq' = [jreq EXCEPT ![j] = @ + 1]
    /\ UNCHANGED <<phase, batch, todo, over, jstate, jcells, jpos, jin, jrunat, jresult,
                   jsaved, launch, wmarker, dlock, rec>>

\* KillWait over: SLURM kills what is left of the run and queues the job
\* again (PENDING): its next run is `Exec`. Its files stay as they were.
Killed(j) ==
    /\ Slurm /\ jstate[j] \in {"running", "exiting"} /\ Requeued(j)
    /\ jstate' = [jstate EXCEPT ![j] = "starting"]
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, jreq, jrunat, jresult,
                   jsaved, launch, wmarker, dlock, rec>>

\* The job dies, not to be run again: killed out of memory, at its time
\* limit, by scancel (pending or not), on a node lost for good. Not a run
\* SLURM requeued, which `Killed` ends.
Die(j) ==
    /\ jstate[j] \in {"starting", "running", "exiting"} /\ ~Requeued(j)
    /\ jstate' = [jstate EXCEPT ![j] = IF Slurm THEN "dead" ELSE "exited"]
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, jreq, jrunat, jresult,
                   jsaved, launch, wmarker, dlock, rec>>

-----------------------------------------------------------------------------

Next ==
    \/ \E r \in Runs :
          \/ Begin(r) \/ Check(r) \/ Next1(r) \/ Submit(r) \/ SubmitFails(r)
          \/ Record(r) \/ Lock(r)
          \/ SelfShow(r) \/ Dead(r) \/ Forget(r) \/ Finish(r) \/ Kill(r)
    \/ \E j \in JobIds :
          \/ Exec(j) \/ StartCell(j) \/ EndCell(j) \/ FailCell(j) \/ WriteResult(j)
          \/ Exit(j) \/ Requeue(j) \/ Killed(j) \/ Die(j)

Spec == Init /\ [][Next]_vars

-----------------------------------------------------------------------------
(* What must hold.                                                         *)

\* No two jobs are inside one cell at once.
OneJobPerCell ==
    \A c \in Cells :
        Cardinality({j \in JobIds : jin[j] /\ jcells[j][jpos[j]] = c}) <= 1

\* While a driver still waits on a launch, `show` lists each of its cells that
\* holds no record of the driver's run as queued: not missing, and not an
\* earlier run's record.
ShowListsWaitedCells ==
    \A r \in Runs :
        phase[r] \in {"recorded", "waiting"} =>
            \A c \in LaunchCells(r, batch[r]) :
                rec[c].run # r => ShowOf(c) = "queued"

\* A run that returned has recorded an end for each cell it ran, unless a
\* later run has written the cell since.
DoneRunsRecorded ==
    \A r \in Runs :
        phase[r] = "done" =>
            \A c \in todo[r] : rec[c].run > r \/ (rec[c].run = r /\ rec[c].st \in Ended)

\* No run writes a cell after a later run has written it.
RecordsMoveForward == [][\A c \in Cells : rec'[c].run >= rec[c].run]_vars

\* Once a driver has taken a launch's jobs for ended and recorded their
\* cells, none of them runs again: it took no result a run SLURM then ran
\* again wrote.
NoJobRunsAfterItsWait ==
    \A r \in Runs, b \in BatchIds :
        (b < batch[r] \/ (b = batch[r] /\ phase[r] = "forget")) =>
            \A j \in JobsOf(r, b) : ~Live(j)

\* A job whose run went to its end leaves no cell failed of a requeue's
\* SIGTERM: the run after the requeue ran the cell again.
RequeuedCellsRunAgain ==
    \A j \in JobIds :
        jstate[j] = "exited" =>
            \A i \in 1..Len(jcells[j]) :
                rec[jcells[j][i]].job = j => rec[jcells[j][i]].st # "sigfail"

\* A job of several cells never runs a cell it completed again: a run of it
\* again skips the cells it saved.
CompletedCellsStay ==
    [][\A c \in Cells :
         (Saves /\ rec[c].st = "completed" /\ rec[c].job # NoJob
          /\ rec'[c].job = rec[c].job) => rec'[c] = rec[c]]_vars

=============================================================================
