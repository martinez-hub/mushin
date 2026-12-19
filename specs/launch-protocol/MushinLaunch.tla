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
    Fix504,         \* #504: a waiting driver holds a marker that `show` reads
    Fix547,         \* #547: a job's process is judged by its recorded start
    Fix556,         \* #556: a job of several cells ends with its last cell's record
    Fix569,         \* #569: a driver answers its own marker checks from memory
    FixDriverLock,  \* a run() holds the working dir's lock for as long as it runs
    FixPendingLaunch\* a launch is recorded as sending before its jobs are sent

ASSUME Runs \subseteq Nat \ {0} /\ Cells \subseteq Nat /\ CellsPerJob \in Nat \ {0}

NB == Len(Batches)
BatchIds == 1..NB
JobIds == Runs \X BatchIds \X (1..Cardinality(Cells))
NoJob == <<0, 0, 0>>
Ended == {"completed", "failed"}

RECURSIVE SortedSeq(_)
SortedSeq(S) ==
    IF S = {} THEN <<>>
    ELSE LET m == CHOOSE x \in S : \A y \in S : x <= y
         IN <<m>> \o SortedSeq(S \ {m})

Min(a, b) == IF a < b THEN a ELSE b

\* The cells of the k-th job of a launch of the cells in seq s.
NumJobs(s) == (Len(s) + CellsPerJob - 1) \div CellsPerJob
Chunk(s, k) == SubSeq(s, (k - 1) * CellsPerJob + 1, Min(k * CellsPerJob, Len(s)))

VARIABLES
    phase,    \* each run()'s driver: where it is (see Driver below)
    batch,    \* the launch it is at
    todo,     \* the cells it runs: those with no completed record when it checked
    over,     \* the launch files it found over, removed once it has launched
    jstate,   \* each job: "none" (not sent), "starting", "running", "exited"
    jcells,   \* the cells it runs in turn
    jpos,     \* the cell it is at
    jin,      \* whether it is inside that cell (has recorded it running)
    launch,   \* each launch's file: "none", "pending", "file"
    wmarker,  \* each launch's waiting marker: "none", "locked", "unlocked"
    dlock,    \* the run that holds the working dir's lock, or 0
    rec       \* each cell dir's record: the run and job that wrote it, its status

vars == <<phase, batch, todo, over, jstate, jcells, jpos, jin,
          launch, wmarker, dlock, rec>>

Phases == {"idle", "begun", "refused", "next", "pending", "submitted",
           "recorded", "waiting", "forget", "finish", "done", "killed", "raised"}

TypeOK ==
    /\ phase \in [Runs -> Phases]
    /\ batch \in [Runs -> 1..(NB + 1)]
    /\ todo \in [Runs -> SUBSET Cells]
    /\ over \in [Runs -> SUBSET (Runs \X BatchIds)]
    /\ jstate \in [JobIds -> {"none", "starting", "running", "exited"}]
    /\ jcells \in [JobIds -> Seq(Cells)]
    /\ jpos \in [JobIds -> Nat]
    /\ jin \in [JobIds -> BOOLEAN]
    /\ launch \in [Runs \X BatchIds -> {"none", "pending", "file"}]
    /\ wmarker \in [Runs \X BatchIds -> {"none", "locked", "unlocked"}]
    /\ dlock \in Runs \cup {0}
    /\ rec \in [Cells -> [run : Runs \cup {0}, job : JobIds \cup {NoJob},
                         st : {"none", "running", "completed", "failed"}]]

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

\* `_any_alive` as `show` asks it, and as run() and collect ask it
\* (own_command): before #547 a controller still starting read its parent's
\* command line, which is not a controller's, and so as ended.
AliveToShow(j) == jstate[j] \in {"starting", "running"}
AliveToRefuse(j) ==
    IF Fix547 THEN jstate[j] \in {"starting", "running"} ELSE jstate[j] = "running"

\* refuse_live_launches: a cell's job ended once a record of the launch's run
\* says so, by the cell's number, or by the job's id when the job runs that
\* cell alone (#556: before, by its id whatever it ran).
Shared(j) == Len(jcells[j]) > 1
EndedByRecords(r, c, j) ==
    LET byNum == rec[c].run = r /\ rec[c].st \in Ended
        byJob == \E d \in Cells : rec[d].run = r /\ rec[d].job = j /\ rec[d].st \in Ended
    IN IF Fix556 THEN byNum \/ (~Shared(j) /\ byJob) ELSE byNum \/ byJob

LiveByJobs(r, b) ==
    \E c \in LaunchCells(r, b) :
        /\ ~EndedByRecords(r, c, JobOf(r, b, c))
        /\ AliveToRefuse(JobOf(r, b, c))

\* What blocks a run from starting: another run's driver still running, a
\* launch whose jobs may still run, or a launch whose jobs are not known.
Blocks(r) ==
    \E r2 \in Runs \ {r}, b \in BatchIds :
        \/ launch[<<r2, b>>] = "pending"
        \/ launch[<<r2, b>>] = "file" /\ LiveByJobs(r2, b)

\* `ended_locally`: none of a launch's jobs runs and no driver still waits.
EndedLocally(r, b) ==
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
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, launch, wmarker, rec>>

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
    /\ UNCHANGED <<batch, jstate, jcells, jpos, jin, launch, wmarker, rec>>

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
    /\ UNCHANGED <<todo, over, jstate, jcells, jpos, jin, dlock, rec>>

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
    /\ UNCHANGED <<batch, todo, over, jpos, jin, launch, wmarker, dlock, rec>>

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
    /\ UNCHANGED <<batch, todo, over, jpos, jin, rec>>

\* record_launch: the launch file, with each job's id and start.
Record(r) ==
    /\ phase[r] = "submitted"
    /\ launch' = [launch EXCEPT ![Cur(r)] = "file"]
    /\ phase' = [phase EXCEPT ![r] = "recorded"]
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, wmarker, dlock, rec>>

\* waiting_on: the marker, locked for the wait (already, where the launch was
\* recorded before its jobs were sent).
Lock(r) ==
    /\ phase[r] = "recorded"
    /\ wmarker' = IF Fix504 THEN [wmarker EXCEPT ![Cur(r)] = "locked"] ELSE wmarker
    /\ phase' = [phase EXCEPT ![r] = "waiting"]
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, launch, dlock, rec>>

\* A `show` in the driver's own process, while it waits. Where flock is
\* emulated, the lock is the process's: before #569 its check took the lock
\* and, closing the marker, let it go for every other process too.
SelfShow(r) ==
    /\ phase[r] = "waiting"
    /\ ~Fix569 /\ EmulatedFlock
    /\ wmarker[Cur(r)] = "locked"
    /\ wmarker' = [wmarker EXCEPT ![Cur(r)] = "unlocked"]
    /\ UNCHANGED <<phase, batch, todo, over, jstate, jcells, jpos, jin, launch, dlock, rec>>

\* Once each job has ended, record_dead_cell records each of its cells that
\* holds no end of this run's own as failed, over whatever record is there.
Dead(r) ==
    /\ phase[r] = "waiting"
    /\ \A j \in JobsOf(r, batch[r]) : jstate[j] = "exited"
    /\ rec' = [c \in Cells |->
                IF c \in LaunchCells(r, batch[r])
                   /\ ~(rec[c].run = r /\ rec[c].st \in Ended)
                THEN [run |-> r, job |-> JobOf(r, batch[r], c), st |-> "failed"]
                ELSE rec[c]]
    /\ phase' = [phase EXCEPT ![r] = "forget"]
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, launch, wmarker, dlock>>

\* forget_launch: the file and its marker go; on to the next launch.
Forget(r) ==
    /\ phase[r] = "forget"
    /\ launch' = [launch EXCEPT ![Cur(r)] = "none"]
    /\ wmarker' = [wmarker EXCEPT ![Cur(r)] = "none"]
    /\ batch' = [batch EXCEPT ![r] = @ + 1]
    /\ phase' = [phase EXCEPT ![r] = "next"]
    /\ UNCHANGED <<todo, over, jstate, jcells, jpos, jin, dlock, rec>>

\* run() returns: it removes the launch files it found over.
Finish(r) ==
    /\ phase[r] = "finish"
    /\ launch' = [l \in Runs \X BatchIds |->
                    IF l \in over[r] THEN "none" ELSE launch[l]]
    /\ dlock' = IF dlock = r THEN 0 ELSE dlock
    /\ phase' = [phase EXCEPT ![r] = "done"]
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, wmarker, rec>>

\* The driver is killed (SIGKILL, a lost node): the system lets go of its
\* locks; its files stay, and its jobs run on.
Kill(r) ==
    /\ phase[r] \in Alive
    /\ phase' = [phase EXCEPT ![r] = "killed"]
    /\ wmarker' = [l \in Runs \X BatchIds |->
                    IF l[1] = r /\ wmarker[l] = "locked" THEN "unlocked" ELSE wmarker[l]]
    /\ dlock' = IF dlock = r THEN 0 ELSE dlock
    /\ UNCHANGED <<batch, todo, over, jstate, jcells, jpos, jin, launch, rec>>

-----------------------------------------------------------------------------
(* A job: its controller starts, runs each of its cells in turn, writing   *)
(* the cell's record as it starts and as it ends, and may die anywhere.    *)

Exec(j) ==
    /\ jstate[j] = "starting"
    /\ jstate' = [jstate EXCEPT ![j] = "running"]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, jin, launch, wmarker, dlock, rec>>

StartCell(j) ==
    /\ jstate[j] = "running" /\ ~jin[j]
    /\ LET c == jcells[j][jpos[j]]
       IN rec' = [rec EXCEPT ![c] = [run |-> j[1], job |-> j, st |-> "running"]]
    /\ jin' = [jin EXCEPT ![j] = TRUE]
    /\ UNCHANGED <<phase, batch, todo, over, jstate, jcells, jpos, launch, wmarker, dlock>>

EndCell(j) ==
    /\ jin[j]
    /\ LET c == jcells[j][jpos[j]]
       IN rec' = [rec EXCEPT ![c] = [run |-> j[1], job |-> j, st |-> "completed"]]
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ jpos' = [jpos EXCEPT ![j] = @ + 1]
    /\ jstate' = [jstate EXCEPT ![j] = IF jpos[j] = Len(jcells[j]) THEN "exited" ELSE "running"]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, launch, wmarker, dlock>>

Die(j) ==
    /\ jstate[j] \in {"starting", "running"}
    /\ jstate' = [jstate EXCEPT ![j] = "exited"]
    /\ jin' = [jin EXCEPT ![j] = FALSE]
    /\ UNCHANGED <<phase, batch, todo, over, jcells, jpos, launch, wmarker, dlock, rec>>

-----------------------------------------------------------------------------

Next ==
    \/ \E r \in Runs :
          \/ Begin(r) \/ Check(r) \/ Next1(r) \/ Submit(r) \/ SubmitFails(r)
          \/ Record(r) \/ Lock(r)
          \/ SelfShow(r) \/ Dead(r) \/ Forget(r) \/ Finish(r) \/ Kill(r)
    \/ \E j \in JobIds : Exec(j) \/ StartCell(j) \/ EndCell(j) \/ Die(j)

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

=============================================================================
