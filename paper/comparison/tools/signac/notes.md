# signac 2.4.2 + signac-flow 0.29.1 (Python 3.13)
S = https://signac.readthedocs.io/en/latest, F = S/flow-project.html; source paths are
in site-packages. No telemetry in either package.
**Flow or row.** F says "signac-flow is no longer maintained. Switch to row."
(signac, the storage half, is maintained: 2.4.2 is of 2026-11-13.) We ran flow all the
same: row (1.2.0) is a Rust program installed from conda-forge, crates.io or GitHub
(https://row.readthedocs.io/en/latest/guide/install.html), not from PyPI, whose `row`
is an unrelated project, and this study was limited to PyPI. **Row was not run.** Its
docs give the same storage (signac), a `workflow.toml` and an `actions.py` with its
own argparse block, and `row submit --cluster=none` to run locally.
signac alone, with `if "accuracy" not in job.doc` and joblib by hand for flow's
conditions and pool, takes about as many lines as flow and gives the same probe results.

- **fresh**: right. Each cell is a signac *job*: a directory `workspace/<hash of the
  state point>` with the parameters and a job document, both JSON (the tool's).
  By hand: the grid loop and pandas' `set_index(...).to_xarray()`. Commit
  and versions are not recorded by default. The tool can record the commit: with
  `@TrackOperations(strict_git=False).install_operation_hooks(Study)` (two lines, and
  GitPython) it is in each job's `signac_execution_history.log`; library versions are
  not. S/hooks.html: "a user may record the git commit ID upon the start of an operation".
- **again**: 0 cells. The tool's own rule, on a condition we write (the `post` line): "An
  operation is only executed if all preconditions are met, and at at least one
  postcondition is not met." (F, sic)
- **killed**: nothing lost. The document is written after each cell, to a temporary
  file that then replaces the old one (signac/job.py:568,
  synced_collections/backends/collection_json.py:204-209).
- **failing**: the tool stops at the first exception (`raise UserOperationError`,
  flow/project.py:3550), exit code 1; no option to continue is documented. The next
  run computes the 7 cells without a result. The 5 is an accident: cells run in the
  order of `os.listdir` (signac/project.py:571). A cell that *keeps* failing blocks
  those after it: three runs of `sweep.py` on a stub `train` left 5 results each. With
  `np=2`, the pool is also stopped at the first failure. On a cluster each cell is
  its own job by default, so the others should go on (not tried).
- **extended**: 4 cells. `init()` is idempotent (S/tutorial.html: "it is safe to call
  it multiple times"). The converse: `to_dataframe()` returns the whole project, so after
  a seed is *removed* from the grid the dataset still holds it (we tried); a filter
  such as `study.find_jobs({"seed.$in": SEEDS})` is then needed.
- **edited**: 0 cells, the old dataset, no warning. Eligibility looks only at the
  conditions (`_eligible`, flow/project.py:491), and the job id only at the
  parameters. The hook above changes nothing here: it logs the commit and whether the
  tree was dirty but only as a cell runs. To recompute, the user runs with
  `ignore_conditions=IgnoreConditions.POST`, deletes the results, or puts a version
  in the state point.
- **parallel**: `run(np=2)`, the tool's own process pool ("Parallelize to the
  specified number of processors", `FlowProject.run`).

**SLURM**: its own feature, no plugin; also PBS and LSF, with templates for named
clusters. `python project.py submit` "will submit all eligible job-operations to the
cluster scheduler and block that specific job-operation from resubmission"
(S/cluster_submission.html). It wants the class in a file that ends in
`Study().main()`: the scripts call `<file> run -o evaluate -j <id>`, which `sweep.py`
would ignore. We generated the scripts (`submit(pretend=True)`) and submitted none.

**Results**: a pandas DataFrame (`to_dataframe`, signac/project.py:2124), no xarray.
**Statistical tests**: none. **Code changes**: not detected.
**Beyond a small sweep library**: a database of directories that any program can write
files into, with queries (`signac find doc.accuracy.\$gt 0.9`), schema migration, linked
views, sync, archives and HDF5; workflows of several operations, shell commands and
aggregates of cells; bundling into cluster jobs; `status`; signac-dashboard, a web view.
