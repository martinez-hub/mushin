# MLflow Tracking 3.19.0

MLflow records runs; it does not launch them. Its own: the store, the tags, autologging, `search_runs`. By hand in `sweep.py`: the grid, the loop and its processes (joblib), the skip (first two statements of `cell`), and the way from MLflow's table to xarray (the four lines above `report`).
Docs are under https://mlflow.org/docs/latest/ ; source paths are inside the installed `mlflow/`.

- **Store**: SQLite in the working directory, no server. "SQLite is the default backend store" (self-hosting/architecture/backend-store/). A plain `./mlruns` file store now raises: "is in maintenance mode" (`store/tracking/file_store.py:257`).
- **Telemetry**: on by default; `tool.json` turns it off: "Users can opt out of telemetry at any time by setting the environment variable MLFLOW_DISABLE_TELEMETRY=true or DO_NOT_TRACK=true" (community/usage-tracking/).

## Probes

- **fresh**: @FRESH@ The commit is MLflow's own tag: "mlflow.source.git.commit / Git commit hash / When run from git repo" (ml/tracking/tracking-api/, System Tags). The scikit-learn version comes with autologging (one line, off by default), in the logged model's `requirements.txt`: "MLflow automatically infers the required dependencies for the model flavor" (ml/model/dependencies/). @AUTOLOG@
- **again**: @AGAIN@ By hand: a query for a FINISHED run with these parameters. MLflow has no skip of its own; its official example hand-writes one too, `_already_ran`, "Best-effort detection of if a run with the given entrypoint name, parameters, and experiment id already ran" (github.com/mlflow/mlflow, examples/multistep_workflow/main.py).
- **killed**: @KILLED@ A killed run stays RUNNING in the store, so the query for FINISHED passes it over. (A status is MLflow's; the filter is ours.)
- **failing**: @FAILING@ MLflow marks the run FAILED and lets the exception through (`tracking/fluent.py:473`: `RunStatus.FINISHED if exc_type is None else RunStatus.FAILED`), so the loop, joblib's here, stops. Going on or not is the launcher's doing. @POOL@
- **extended**: @EXTENDED@ Follows from the hand-written skip.
- **edited**: @EDITED@ Nothing compares code. Tracking stores the HEAD commit only, with no mark that the tree was dirty (`tracking/context/git_context.py:19`; the tags `mlflow.source.git.dirty` and `.diff` are set only by `genai/git_versioning/`). The official example says of its own cache: "This is not great because it doesn't account for: - changes in code - changes in dependent steps". @COMMIT@
- **parallel**: @PARALLEL@ joblib's processes; MLflow's part is a store that several can write to: "MLflow supports launching multiple runs in parallel e.g. multi processing / threading" (ml/tracking/).

## Questions

- **SLURM**: not Tracking. MLflow Projects run on "local", "databricks" and "kubernetes" backends (ml/projects/); a third party's `mlflow-slurm` (PyPI, github.com/ncsa/mlflow-slurm) adds one for Projects. joblib does not submit.
- **Tables**: a pandas DataFrame, "where each metric, parameter, and tag is expanded into its own column" (`search_runs`, `tracking/fluent.py:3486`). Parameters come back as strings (`fluent.py:1514`), hence the `astype`. No xarray.
- **Statistical tests**: none on tracked metrics. `mlflow.genai.compare_evaluations`: "Compare two :py:func:`mlflow.genai.evaluate` runs with paired statistical tests" (McNemar, Wilcoxon, t; `genai/evaluation/comparison/comparison.py:30`): GenAI evaluation runs only.
- **Code changes**: see *edited*: recorded as a commit, never detected.
- **What a small library does not do**: a web UI with plots and run comparison, a shared server and SQL backends, artifacts and models with their environments, a model registry, autologging for many frameworks, Python, R, Java and REST APIs, system metrics, GenAI tracing and evaluation.

## Weights & Biases (from its documentation; NOT run: it needs an account or a server)

Pages are under https://docs.coreweave.com/ (docs.wandb.ai redirects there); `S/` is support/models/articles/.

- **Runs, fresh**: `wandb.init` records a run. The commit is its own: "We'll still save the current commit if we're in a git repo" (products/wandb/track/environment-variables).
- **Sweeps, parallel**: launches, unlike MLflow. `method` is "`bayes`, `grid`, `random`, or `custom`" (products/wandb/sweeps/sweep-config-keys); more agents on one sweep ID run in parallel (.../sweeps/parallelize-agents). SLURM by hand: "run `wandb agent --count 1 SWEEP_ID` in each scheduled job" (S/how-should-i-run-sweeps-on-slurm).
- **again**: with the same sweep ID, "The sweep doesn't rerun parameter combinations that already completed" (S/how-do-i-rerun-a-grid-search).
- **killed, failing**: a killed run is "CRASHED after about five minutes" (products/wandb/runs/resuming); to run it again, "delete those runs to rerun them. Then select the **Resume** button" (S/how-do-i-rerun-a-grid-search). Within a sweep, "Run resumption is not supported" (S/can-i-resume-a-run-inside-a-sweep); outside one, `resume=` continues a run's log by its ID. Whether an agent goes on after a failed run: not stated on the pages read.
- **extended**: "Once a W&B Sweep starts, you can't change the sweep configuration" (S/is-there-a-way-to-add-extra-values-to-a-): a new sweep.
- **edited, code saving**: "By default, Weights & Biases disables code saving for all teams"; with it, code is an artifact and uncommitted changes a `diff.patch` (products/wandb/app/features/panels/code). No page read says that an edit reruns completed runs.
- **Table**: built by hand from `wandb.Api().runs` (products/wandb/track/public-api-guide).
