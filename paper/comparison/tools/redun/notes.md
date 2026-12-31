# redun 0.51.1, Python 3.13

`D` is <https://insitro.github.io/redun>, `S` the installed `redun/`. "Stub": a run by hand
with a `train` that does not train; the rest was run with the probes.
No telemetry in the source, but `redun run` tags each run with the AWS and Google Cloud account
(`S/cli.py:850-866`): it asks AWS (with keys and no connection the run ends there, exit 1; stub)
and starts `gcloud`. The two `--exclude-user` flags in `tool.json` stop both.
By hand in `sweep.py`: the table (lines 16, 23-25). `cache=False` (line 14) is there because
`report` must be called on every run; otherwise redun would reuse the dataset too.

## Probes
- **fresh**: 12 cells, right. Results and call graph go to SQLite, `.redun/redun.db`. The
  commit is there as a tag of the run: "By default, redun automatically adds tags to
  Executions and Jobs to record metadata such as, redun version, username, git commit"
  <D/tags.html>. Only the command line does so; from Python pass `tags=`. No library versions.
- **again**: 0 computed: "intermediate results are cached centrally and reused" <D/index.html>
- **killed**: 5 finished, 0 again. Each result is saved as its cell ends (`S/scheduler.py:1892`).
- **failing**: 11 finish, exit 1, the next run computes 1, by `catch_all` (line 26), off by
  default: exceptions "are caught and processed only after all expressions succeed or fail"
  (`S/scheduler.py:2683`). Without it the others still run to their end, since the thread
  pool is waited for (`S/executors/local.py:152`), but those that end after the failure are
  not saved: the next run computed 5, and 7 and 10 with 20 threads. Errors are not reused.
- **extended**: 4 new, 0 old. "Task caching operates at the granularity of a single call to a
  Task with concrete arguments." <D/scheduler.html> The grid must be inside `main` (or its
  argument): `main` is cached too, and an edit to a list beside it is not seen (stub).
- **parallel**: 2 at a time by `max_workers` in `.redun/redun.ini`, which are threads. By
  default 20: "the maximum number of workers to use in the thread/process pool"
  <D/config.html>. All twelve cells then run at once, and `killed` finds no moment to kill
  ("it ended before the kill"); our `redun.ini` is there for that alone. Processes (stub):
  `task(executor="process", load_module="sweep", ...)(train)`; without `load_module` the
  worker looks for the task in `model` and fails.

## The two edits
"By default, Tasks are hashed by their name, namespace, and source code." <D/tasks.html>
| how `train` becomes a task | body | constant |
| --- | --- | --- |
| `task(...)(train)`, as in `sweep.py`: nothing declared | 12 | **0, stale** |
| a task that calls `train`, nothing declared | **0, stale** | **0, stale** |
| the same with `hash_includes=[train]` | 12 | **0, stale** |
| `task(hash_includes=[SPLIT])(train)`, or `[File("model.py")]` | 12 | 12 |

(cells computed; a stale dataset comes without a warning.) The docs say so: "redun cannot hash
the contents of a plain Python function", so changes there "will not trigger re-execution. It
becomes the responsibility of the user"; `hash_includes` is "especially useful to force
re-execution of a task if its plain Python helper functions change" <D/tasks.html>. On constants
they only advise against "module variables". `MODELS` cannot be listed (`PicklingError`, it holds
lambdas). `File` covers all of `model.py`, not what it imports, and hashes path, size and mtime
(`S/file.py:466`): after a `touch` all 12 are computed. A comment inside `train` counts as an
edit too; undoing an edit brings the old results back, 0 computed (all three: stub).
The wrapper around `train` hides nothing: `inspect.getsource` (`S/utils.py:324`) looks through it,
and a `model.py` without it gives the same task hashes, before and after each edit.

## Questions
- **SLURM**: no, nor a plugin that I found. Executors: local, Docker, AWS Batch, AWS Glue,
  Google Batch, Kubernetes (`S/executors/`, <D/executors.html>).
- **Arrays or tables**: neither; any value is pickled, a Dataset too. **Statistical tests**: none.
- **Code changes**: detected in the tasks themselves, see above.
- **Beyond a small library**: workflows of many tasks, recursive too; files as checked values; the
  call graph, browsed by `redun log` and `redun console`; cloud executors; a shared PostgreSQL store.
