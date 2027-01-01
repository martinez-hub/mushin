# Experimaestro 3.1.2 (Python 3.13; the package asks for >= 3.11.5)

D = https://experimaestro-python.readthedocs.io/en/latest ; S = `site-packages/experimaestro` of 3.1.2.

- **Form.** D/experiments.html: the context manager is "Best for Notebooks, one-off scripts, tests"; "Stay there as long as it is enough." For sweeps the docs recommend a *plan* run by `experimaestro run`, but "Plans are in alpha", and it takes more files.
- **By hand:** `execute` writes a text file; `rows` and the table (the last three lines). The tool gives the folder, the path (`PathGenerator`) and the labels (`tag`).
- **`XPM_WORKDIR` in `tool.json`** is for the harness, not something a user needs. D/experiments/tokens.html says "A token is stored as a file in the workspace", but the file is in the connector's folder, by default `~/.local/share/experimaestro` (S/connectors/local.py:276-307), so all projects of a machine share it.

## Probes

- **fresh**: right. The commit and all package versions are in `environment.json`, the tool's own. D/experiments/workspace.html: "The environment.json file captures the complete runtime environment when the experiment starts". The project is found by the first caller whose path does not contain "experimaestro" (S/scheduler/experiment.py, `__init__`), so in a folder of that name no commit is recorded.
- **again**: 0 cells, the tool's own. D/concepts.html: "a task is run at most once per identifier".
- **killed**: resumes, the tool's own: a job with a `.done` file is kept (S/scheduler/base.py:1275). No token in this script, so all 12 cells start at once and the number finished at the kill can vary. A finished cell runs again if the kill falls between `train`'s end and `.done`.
- **killed, with a token (not in the table): the next run waits forever.** See below.
- **failing**: the other 11 cells finish and the next run computes only the failed one, the tool's own. D/troubleshooting.html: "Running the experiment again only runs the failed tasks again." The exit code 1 is this script's: `rows` finds no file. D/experiments/cli-runner.html: "the experiment context does not raise in that case: check xp.failed after xp.wait()"; `experimaestro run` exits with 1 by itself.
- **extended**: only the 4 new cells, the tool's own (as in *again*).
- **edited**: 0 cells, the old dataset; the only sign is the warning on uncommitted changes. Here every run gives it, because of `results/`; with `results/` in `.gitignore` two runs on a clean tree gave none, and a third, after an edit, did. The body of `train` and the constant `SPLIT` are the same to it: the identifier holds the task's name and parameter values, no code. D/comparison.html, "What Experimaestro does not do": "Detecting code changes: changing the code of a task does not run it again."
- **parallel**: 2 at a time with `xp.token("cpu", 2)`, the tool's own. D/experiments/tokens.html: "at most 2 run at the same time". Without a token every cell starts at once.

## Optional features, off by default

Checked with a one-line task that imports an edited module, not with the probes.

- `dirty_git=DirtyGitAction.ERROR` (plus a `.gitignore` for `results/`): after an uncommitted edit the run stops with `DirtyGitError`, exit code 1 and no job. So *edited* would end with no dataset instead of the old one, and *extended* and *parallel* would need a commit first. Once the edit is committed, the old results are used again.
  The default only warns of an uncommitted or untracked file, here on every run because of `results/`. D/experiments/cli-runner.html: "warn Log a warning if there are uncommitted changes (default)".
- `Constant`: a version the user raises by hand. D/experiments/config.html: "useful to note that the behavior of a configuration/task has changed". Not used, since the study is edited without raising it. A hash of `model.py` as the constant (`version: Constant[str] = sha256(...)`, about three lines by hand, not in the docs) did make the edited task run again; it runs every cell again for any edit of that file.

## The token of a killed job

With `cpu = xp.token("cpu", 1)` in the script, the `killed` probe's second run does not end in 300 s. If driver and job are both SIGKILLed (a machine that goes down), the job's holder file stays in `tokens/cpu.counter/jobs/`. Checked with sleeping tasks: the next run waits forever if it starts within 30 s of the job's start, or, at any time, if the killed job is the first to ask, as when a sweep is run again in the same order. It recovers after 30 s if another job asks first. Deleting the holder file frees it; `experimaestro workspace cleanup` does not.
Why: a dead PID reads as "no process" (S/connectors/local.py:135-142); the purge of such holders needs a file 30 s old and a free job lock (S/locking.py:890-960), but the job has taken its own lock before it asks for the token (S/scheduler/base.py:1830-1842); the waiter then sleeps until the folder changes (S/locking.py:1542). It looks like a bug: D/development/filesystem-protocol.html, I7: "Crash at any point is recoverable." If only the driver is killed, the job goes on and frees its token itself (same page, "Tokens"; not run).

## Questions

- **SLURM**: its own feature, no plugin (`SlurmLauncher`, generated launcher files, fallback partitions, retries after a time limit). D/launchers/index.html: "The Slurm workload manager launcher is supported."
- **Arrays or tables**: neither. D/experiments/analysis.html: "Combine loaded configs with tags to build a pandas DataFrame" is code the user writes, on `load_xp_info` and `get_tags_map`.
- **Statistical tests**: none in the docs or the source.
- **Code changes**: not detected (*edited*); the commit is recorded and uncommitted changes are warned of or refused.
- **More than a small library**: graphs of dependent typed tasks that share upstream results across experiments; terminal and web monitors, also over SSH; resumable tasks with retries; random and Optuna search (alpha); carbon tracking; actions, services.
- **Telemetry**: none found in the source. The carbon tracker is not installed; without it each run prints a banner and sleeps 3 s (S/scheduler/experiment.py:384), which `no_environmental_impact=True` turns off.
