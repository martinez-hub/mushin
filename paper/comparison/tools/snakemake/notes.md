# Snakemake 9.27.2 on Python 3.13

3.13 works (the package wants 3.11 or later and lists 3.11 to 3.14). I found no
telemetry in its source, so nothing is turned off. The Snakefile is formatted with the
project's own `snakefmt` 2.1.3, because ruff cannot parse one. It puts each directive's
value on its own line: 19 lines, not 16. `Paramspace`, its grid helper, or `script:`: 22.
`DOCS` is https://snakemake.readthedocs.io/en/stable; `src` is the installed package.

- **fresh**: 12 cells, dataset right. Snakemake's own: the grid (`expand`), one file per
  cell. By hand: `Path(...).write_text`/`read_text`, the `int()` of the wildcards (they
  are strings), and the `index` and `ds` lines. `study` has no output, so it always runs
  ("Rules with a run or shell declaration but no output are always executed.",
  `src/jobs.py`). The harness needs that; a usual workflow writes a file here, and a
  second run then does nothing. The git commit and scikit-learn's version are not
  recorded. `.snakemake/metadata` holds each file's rule, code, params, times, and input
  names and checksums. Software is recorded only when declared (`conda:`, a container):
  "we therefore disallow the conda directive together with the run block" (DOCS/project_info/faq.html).
- **again**: 0 cells. Its own: it reruns for changed inputs, "the non-file parameters, the
  set of input files, and the code of the rule" (faq.html).
- **killed**: 0 of 5 finished cells computed again, but NOT by the same command. A
  SIGKILL leaves the lock, and the same command then exits 1 with a `LockException` that
  names `--unlock`; no dataset. So `rerun` is `snakemake --unlock && snakemake ...`.
  "Stale locks can appear if your machine is powered off with a running Snakemake
  instance." (faq.html). `--nolock` also works, "at your own risk". In five kills by
  hand the fifth file had no metadata yet, but its job had already cleared the
  "incomplete" mark (`src/persistence/__init__.py:526`), so it was kept.
  `--rerun-incomplete` (off by default) made no difference: `train` returns before the
  file is opened. A toy rule killed while writing gave `IncompleteFilesException` and
  exit 1, also after `--unlock`; with the flag its file was made again. "Re-run all jobs
  the output of which is recognized as incomplete." (DOCS/executing/cli.html)
- **failing**: exit 1, 11 other cells finished, no dataset; the next run computes 1.
  `--keep-going` is off by default: "Go on with independent jobs if a job fails during
  execution." (cli.html). Without it the run stopped at the failure, after 7 other cells
  in my run. That number depends on the scheduler's order, which is not the grid's.
- **extended**: 4 new cells, 0 old. Its own: missing files are made (`src/dag.py:1510`).
- **edited**: 12 cells, dataset right, because `cell` lists `model.py` as an input. That
  is one entry written by hand; comparing it is Snakemake's. Its triggers (code, input,
  mtime, params, software-env) are all on by default, but none follows an import:
  - `run:` without the entry: 0 cells, exit 0, the OLD dataset. The code trigger compares
    the text of the `run:` block (`src/persistence/__init__.py:706`).
  - `script: "cell.py"` without the entry: a dry run plans 0 cells. It sees a change to
    `cell.py` by its modification time (`src/jobs.py:413`), not one to `model.py`.
  By hand, `--forcerun cell` computes all 12. I found no advice on imported modules; the
  nearest is for a rule's own script: "you may want to have the script as an input file"
  (DOCS/snakefiles/rules.html#as-py-module). An input up to 1 MB is compared by checksum:
  a `touch` reruns nothing, a new comment does. What `model.py` imports must be listed too.
  `--rerun-triggers params code software-env` still plans all 12 (`src/dag.py:1523`).
- **parallel**: 2 at a time with `--cores 2`: "Use at most N CPU cores/jobs in parallel."
  (cli.html). Its own.

**SLURM**: a plugin of the project, `pip install snakemake-executor-plugin-slurm`, then
`--executor slurm` (https://snakemake.github.io/snakemake-plugin-catalog/plugins/executor/slurm.html).
Not tested. **Labeled arrays, DataFrame**: neither; results are files. **Statistical
tests**: none. **Its own code**: as above: a rule's code and params, and declared inputs.

**What it does that a small sweep library does not**: pipelines of many steps, in any
language, that rebuild only what is out of date; a conda or container environment per
rule; threads, memory and GPUs per job; cloud, cluster and storage plugins; HTML reports
(`--report`); a cache shared between workflows; dry runs that give a reason per job.
