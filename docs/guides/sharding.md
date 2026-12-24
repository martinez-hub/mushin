# Sharded training under Hydra (FSDP)

`HydraDDP` is **data-parallel**: it replicates the whole model on each GPU. When a
model does **not** fit on one GPU you need **sharding**: splitting parameters,
gradients, and optimizer state across GPUs, which is Lightning's `FSDPStrategy`.
`HydraFSDP` is the sharded counterpart of `HydraDDP`: it makes FSDP work correctly
under Hydra `--multirun`.

## Why not stock `FSDPStrategy` under `--multirun`?

Lightning's `FSDPStrategy` (like `DDPStrategy`) launches ranks by **re-executing
the script with `sys.argv`**. Inside a Hydra sweep that argv is the *sweep*
command, so child ranks re-run the wrong job. `HydraFSDP` instead re-execs each
rank against the job's saved `config.yaml` (via `mushin.lightning._pl_main`),
exactly as `HydraDDP` does for DDP, so a `--multirun` sweep runs each job
correctly.

## When to shard vs DDP

| Question | Use |
|---|---|
| Model fits on one GPU | `HydraDDP` |
| Model / optimizer state does **not** fit on one GPU | `HydraFSDP` |

## Configure with hydra-zen

`HydraFSDP` needs the `lightning` extra, and this configuration the `zen`
extra: `pip install "mushin-py[lightning,zen]"`.

```python
import pytorch_lightning as pl
from hydra_zen import builds, make_config

from mushin import HydraFSDP

TrainerConf = builds(
    pl.Trainer,
    accelerator="gpu",
    devices=4,
    strategy=builds(HydraFSDP),
    populate_full_signature=True,
)
Config = make_config(trainer=TrainerConf, module=...)  # your LightningModule config
```

`HydraFSDP` requires Hydra to save a `config.yaml` with `trainer` and `module`
keys in the job dir (the same contract as `HydraDDP`). Its launcher is
`HydraDDP`'s, which CI runs on two CPU ranks; no automated test runs FSDP
itself, which needs GPUs (torch's FSDP refuses a process with no accelerator).
The manual check is a run of `examples/sharding_fsdp_multirun.py` on a host
with two GPUs: a 2-job sweep whose task loads weights into its module before
training, and which raises on any rank that does not shard those weights.

## Every rank shards rank 0's module

`HydraFSDP` has FSDP broadcast rank 0's module states to every rank as it
wraps the module (`sync_module_states=True`, unless you pass
`sync_module_states` to `HydraFSDP` yourself). So the task may load a
checkpoint into its module, or initialize or change it, before it trains:
every rank shards the module rank 0 holds. Without it, FSDP would shard each
rank's own copy as it is, with no error: on a single node the other ranks
build their module from the job's config and do not run the task, and under
SLURM or torchrun each rank runs the task with a seed of its own
(`seed_everything_per_rank`).

torch broadcasts a module's states only from a GPU (Lightning has FSDP move
the module to the rank's GPU first). On any device but CUDA, `HydraFSDP`
refuses a run of more than one rank as its stage starts; `HydraDDP`
shares rank 0's module states on any device.

## How the other ranks start

On a single node, rank 0 (the process the job runs in) starts each other
rank as a Python process of its own, with the same interpreter, in rank 0's
working directory (the job's output dir under `run()`, which changes into
it), so a relative path in the config, a dataset's root say, names the same
place on every rank. Before that rank imports anything else, it takes rank 0's
`sys.path` as its own, whole and in rank 0's order, so it imports what rank
0 imports, from where rank 0 does: a module in a file next to your script,
notebook or `python -c` included (a `""` entry, as `python -c`, IPython and
a notebook's kernel hold the working dir, and a relative entry are taken
from the dir you launched the job from). A notebook's dir stays where
IPython puts it, after the standard library, so a file there named like a
standard-library module (`random.py`) shadows nothing. The rank's
`PYTHONPATH` is yours, unchanged, so another Python it starts gets yours
only.

A rank rank 0 starts takes its UTF-8 mode from the `PYTHONUTF8` it
inherits, one set in `os.environ` once rank 0 runs (in a notebook) included,
and where there is none, from rank 0's own mode, on or off
(`python -X utf8`, `-X utf8=0`, or the default, on in Python 3.15). Every
rank logs to the job's log, `<job_name>.log`, through Hydra's job logging,
which a rank rank 0 starts configures as Hydra does by default: an override
of `hydra.job_logging`, such as
`+hydra.job_logging.handlers.file.encoding=utf-8`, reaches rank 0's log
handler only. Where the locale's encoding lacks a character the ranks log
(on Windows before Python 3.15), run Python in UTF-8 mode for the job's log
to hold every rank's lines.

Ranks that log at the same moment never overwrite each other's lines in
the job's log, on any platform, in the log's default mode (`a`, append):
each record goes to the end of the file in one write. Linux and macOS
append that way themselves. On Windows, where
Python appends to a file by seeking to its end, then writing, `HydraDDP`
and `HydraFSDP` reopen the job's log on every rank to append in one step,
on rank 0 before it starts the others. This covers each plain
`logging.FileHandler` on the root logger, where Hydra's job logging puts
the job's log; another file handler there (a rotating one, say) is left as
it is, with a warning. An override of the log's mode to `w`
(`+hydra.job_logging.handlers.file.mode=w`) reaches rank 0's handler only,
which then writes at its own offset on Linux and macOS, over lines the
other ranks logged (on Windows, the reopen appends whatever the mode); keep
the default mode under `HydraDDP` and `HydraFSDP`.

## Rank-launch stagger

`HydraDDP`/`HydraFSDP` wait 1 second between spawning each child rank (it
avoids dataloader startup contention). For short jobs in large sweeps that
per-cell tax adds up; set `MUSHIN_DDP_LAUNCH_DELAY=0` (any float works) to
tune or disable it.

## A slow process-group start on macOS

On GitHub's macOS runners, which run headless, the python.org build of
Python waits 35 seconds on each lookup of the machine's own name, of
`127.0.0.1` and of `::1`. torch.distributed makes such lookups whenever a
process group forms: gloo looks up the host's name, and the TCP store looks
up each peer's address for its logs. A two-rank `HydraDDP` run on CPU spent
70 to 140 seconds forming its group there, against 0.3 seconds on uv's own
Python (python-build-standalone). Apple's `python3`, and the python.org
build run as root, answered the same lookups at once. Setting
`GLOO_SOCKET_IFNAME=lo0` removes only gloo's lookup, and renaming the host
or mapping it in `/etc/hosts` did not help.

If `HydraDDP` or `HydraFSDP` on macOS spends tens of seconds before each
job's ranks start work, time one such lookup with the Python the job runs:

```bash
python -c "import socket, time; t = time.monotonic(); socket.getnameinfo(('127.0.0.1', 0), 0); print(f'{time.monotonic() - t:.1f} s')"
```

If it takes seconds, run on another Python: uv's own, for instance
(`UV_PYTHON_PREFERENCE=only-managed uv sync`), as mushin's macOS CI does.
Only the python.org build has been seen to wait, and only headless. The
pattern fits macOS's local network privacy, which asks the user once
before an app reaches the local network and which no one can answer on a
headless machine; that is not confirmed, and whether a desktop install of
that build waits after the prompt is answered has not been checked.

## When a stage ends

Each child rank runs one stage (`fit`, `validate`, `test` or `predict`) and
exits. The stage ends on every rank together, at a closing step: each rank
whose stage ended sets a key of its own in the process group's store (which
rank 0 serves), since rank 0 can be done while another rank is still at work
(predict has no collective of its own, and its ranks get uneven shares). A
rank rank 0 started waits for rank 0's key with no time limit, while rank
0's process lives, then sets its own (rank 0 may close the store once it has
seen them all); rank 0 sets its key, then waits for theirs within the
strategy's `timeout` (Lightning's default is 30 minutes). That `timeout`
bounds how far behind rank 0 another rank may end its stage, not the other
way round: a rank 0 that ends late (rank-zero-only work at the end of its
stage) times no one out. For a long, uneven predict, whose slowest rank may lag by more,
raise it: `builds(HydraDDP, timeout=builds(timedelta, hours=2))`. The
stage's end hooks (`on_fit_end`, `teardown`) then run on every rank, with
the process group whole, so a collective in them works as in plain
Lightning.

Once the stage has returned on rank 0, `HydraDDP`/`HydraFSDP` wait for the
ranks they started to exit, up to 60 seconds in all, so that none is left
behind when the next job of a sweep starts in the same process, and destroy
rank 0's process group alongside (over NCCL a rank's exit can wait for it).

Any rank that does not end cleanly fails the stage, and the job: in a sweep
under `on_error="nan"`, its cell is recorded failed, naming the rank, and the
sweep goes on. No rank's failure kills rank 0's process, the sweep's driver:
mushin watches the ranks it started with an observer of its own, in place of
Lightning's, which SIGKILLs it.

- A rank that fails before the closing step says so under a key of its own
  (before any other callback's `on_exception`, which could wait in a barrier
  rank 0 is not in), and exits. mushin's observer then kills the other ranks
  and, over NCCL, aborts rank 0's communicators through the public
  `ProcessGroup.abort`, so that a collective rank 0 waits in raises at once. Rank 0 fails the stage at its next collective, or
  at the closing step. Over gloo, which has nothing to
  abort, a collective rank 0 waits in fails when the rank's process is gone:
  at once over gloo's TCP transport (Linux), at the strategy's `timeout`
  over its libuv one (Windows, macOS).
- A rank that fails before it joins the process group (it cannot build the
  module its config names, say) leaves rank 0 in the group's rendezvous,
  which waits for every rank up to the strategy's `timeout` (30 minutes by
  default) and which nothing can cut short; mushin says so as soon as the
  rank exits, naming it and the bound, and the stage fails when the
  rendezvous times out. A later job in the same process (a sweep's next
  cell) forms its group as usual: torch counts the process groups it names,
  a failed rendezvous advances that count without giving it back, and the
  next group would then be named apart from its ranks' and never form, so
  mushin sets the count back. A module in a file next to your script or
  notebook is no such case: the ranks import it as rank 0 does
  ([How the other ranks start](#how-the-other-ranks-start)).
- A rank that passes the closing step, then exits with an error (a failing
  end hook, a crash at exit), or is still running 60 seconds after the stage
  returned (it is killed): rank 0 names it, by rank and pid, in the error
  its stage raises.

When the stage fails on rank 0, the other ranks cannot finish it, and are
killed at once.

Each rank mushin starts destroys its process group as its stage returns,
before it exits, as torch asks of every rank. One that exited with its group
alive could, on Python 3.13 or earlier with a torch before 2.15, abort at
exit ("terminate called without an active exception") or never exit, and so
fail a stage that had ended. torch 2.8 is the first release whose destroy
cannot deadlock on the group's own threads, which is why mushin requires it.

A rank that torchrun or SLURM starts runs the whole task, every stage in it,
in one process group: a later stage, or a later Trainer's, keeps the group
the first formed, as in plain Lightning. mushin destroys that group as the
process exits, from an `atexit` hook it registers at the rank's first stage,
so a hook of yours registered before that stage runs after mushin's and finds
the group gone: register it after the first stage to use the group at exit.
It does so after a stage that raised too, so a task that catches a stage's
error still ends cleanly; a collective left in flight then holds the exit
until its peers' processes end, or until the group's timeout.

None of the NCCL paths runs in CI, which has no GPUs. From a checkout of the
repository, `tests/test_lightning_hydra_ddp.py` runs them on a machine with two
GPUs, and `tests/test_slurm_gpu.py` on a SLURM cluster, where it also trains
with `HydraFSDP`.

## Checkpoints

A stage's `ckpt_path` reaches every rank. `HydraDDP` and `HydraFSDP` resolve
it on rank 0, as Lightning does for the stage (`"best"` and `"last"` from the
Trainer's checkpoint callback, a path as given), and the ranks they start
restore that same file, with the stage's `weights_only`. A relative path,
given or resolved (under a relative `default_root_dir`), that names a file
from rank 0's working directory is handed on absolute. So
`trainer.fit(module, ckpt_path="last")` resumes every rank from the same
point, `trainer.test(ckpt_path="best")` after a fit tests the best weights on
every rank, and FSDP, which restores a checkpoint after it wraps the module,
has every rank load it.

## Several stages in one task

A task can run several stages on one `HydraDDP` Trainer (`fit`, then `test`),
as in plain Lightning. Each stage starts the other ranks anew, from the job's
saved config, in that stage's mode, and Lightning gives them rank 0's module
states as the stage sets up (DDP's wrapper for `fit`, a broadcast for the
other stages), so they test what the fit trained. Only what the module's
state dict holds is shared: the other ranks build everything else from the
config, not from what the task did to rank 0's objects.

A `HydraFSDP` Trainer runs one stage: a second raises a `RuntimeError` before
it starts any rank. The ranks a stage starts take rank 0's module states as
FSDP wraps the module, but after the first stage rank 0's module is wrapped
already, so new ranks would wait for states it does not send. Run each later
stage in a job of its own, given the checkpoint the fit saved
(`trainer.test(module, ckpt_path=...)`, which every rank restores), or start
every rank yourself (SLURM, torchrun), where each rank runs the whole task.

## DeepSpeed

DeepSpeed ZeRO is the same idea; you would wrap `DeepSpeedStrategy` the same way.
mushin does not ship a `HydraDeepSpeed` class or the `deepspeed` dependency;
configure `DeepSpeedStrategy` directly if you need it.

## mushin is unchanged

Sharding only changes the Trainer `strategy`. `MetricsCallback`, checkpoints,
`load_experiment`, and the `compare`/significance pipeline are identical.
