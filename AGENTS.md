# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Copilot, Cursor, and the like)
working in this repository. Humans should start with
[CONTRIBUTING.md](CONTRIBUTING.md); this file states the same rules, plus the
non-obvious ones that CI enforces and a newcomer would otherwise learn by
breaking them. Where a test enforces a rule, it is named: its failure message
and docstring say more.

## What mushin is

A boilerplate-free sweep engine built on Hydra: decorate an experiment, sweep
its parameters, and get the results back as a labeled `xarray.Dataset`. The core
install is that sweep -> dataset path. An optional evaluation layer (`compare`,
the metric batteries and LLM evaluation) lives behind the `eval` extra.
The PyPI distribution is `mushin-py`; the import name is `mushin`.

mushin launches sweeps through Hydra itself and does not import hydra-zen,
which users build their configs with (`builds`, `make_config`); the task
wrapper and markers it took from hydra-zen are its own (`_zen.py`).
hydra-zen is the `zen` extra, and torch and pytorch-lightning the `lightning`
extra: none is in the core, so code treats them as optional (see the invariants
below).

## Commands

Everything runs through [uv](https://docs.astral.sh/uv/). `make help` lists
the targets.

```bash
uv sync --extra eval --extra lightning      # dev environment (same as `make sync`)
make check                # lint + format-check + spell + lock-check + tests: what CI runs
make lint                 # uv run ruff check .
make format               # uv run ruff format .
make spell                # codespell over the CI scope
make lock-check           # uv lock --check: uv.lock matches pyproject.toml
make test                 # full suite, fast hypothesis profile
make docs-build           # mkdocs build --strict (CI fails on any warning)
```

The suite needs the `eval` and `lightning` extras; without them pytest stops
at startup with exit code 4 (`tests/conftest.py`). Run one test file or test:

```bash
uv run --extra eval --extra lightning pytest tests/test_show.py -k mid_sweep \
    --hypothesis-profile fast -p no:cacheprovider
```

CI (`.github/workflows/ci.yml`) has two depths. A PR's is kept short, about two
and a half minutes: the whole suite once, on Linux (arm64) and the newest
Python, split over machines (`--shard K/N`), and only a quick case of each test
(`--quick`) on Windows, and on x86-64 Linux at the dependency floors and on
Hydra's pre-release. `tests/_shards.py` implements both options from the test
times in `tests/durations.json` (CONTRIBUTING.md says when to refresh them). The
full depth runs every test on
every supported Python on Linux and Windows, at the floors and on the
pre-release, and the SLURM jobs whatever changed. The nightly workflow
(`.github/workflows/nightly.yml`) runs it on `main` and files an issue when it
fails, and a manual run of the CI workflow has it by default: start one for a
PR that could break a platform or a version its own run does not cover, and
before a release (`RELEASING.md`). A push to `main` whose files its PR's run
tested runs only the jobs every change runs. No CI job runs macOS, whose
GitHub runners are scarce: `.github/workflows/macos.yml` runs the suite there
once a day, on the oldest and the newest Python.

Every job uses one pytest-xdist worker per logical CPU (`-n logical`; add it
locally to match). The nightly workflow also runs the suite in an order shuffled
across modules, and with the `nightly` Hypothesis profile. A shuffled
failure's issue has the command that reproduces it. Run that command whole:
one file alone runs in another order, and its `CI=true` makes Hypothesis draw
what CI drew.

Execute the example notebooks the way CI does (only needed when you touch
`docs/notebooks/` or code they exercise):

```bash
uv run --extra eval --extra lightning --extra viz --extra netcdf \
    pytest --nbmake docs/notebooks/ -p no:cacheprovider
```

Tests marked `slurm_cluster` (`tests/test_slurm_cluster.py`) run sweeps on a
real SLURM and are deselected by default. The two CI jobs that run them take
several minutes, so a PR has them only when it touches the SLURM code or
Lightning launchers, the tests of those, or `.github/workflows/ci.yml` (its
`slurm` filter lists the paths).
CI's `slurm-cluster` job starts a
single-node cluster on its Ubuntu runner (`tests/slurm_cluster/start.sh`, run
as root), runs them, then alone the ones marked `slurm_exclusive`, which
preempt or down the node. Tests marked `slurm_multinode`
(`tests/test_slurm_multinode.py`) need two nodes: CI's `slurm-multinode` job
starts a cluster of three Docker containers (`tests/slurm_multinode/start.sh`),
whose cells train with `HydraDDP` over gloo on two nodes, and runs them from
the runner with `--basetemp` in a directory the cluster shares. Tests marked
`slurm_gpu` (`tests/test_slurm_gpu.py`) need a real cluster of GPU nodes, so no
CI job runs them: run by hand from a login node (its docstring says how), they
train with `HydraDDP` and `HydraFSDP` over NCCL on one node and two, pack cells
onto GPUs, and check the driver lock on the cluster's filesystems and from a
second login node. A local pass covers none of these markers; do not claim it does.

## Layout

| Path | What lives there |
| --- | --- |
| `src/mushin/__init__.py` | The public namespace, including the lazy-import tables (see below). |
| `src/mushin/agent_guide.md`, `__main__.py` | The usage guide for agents that *use* mushin, printed by `python -m mushin guide` and shown at `docs/for-agents.md`. |
| `src/mushin/workflows.py`, `_sweep_decorator.py` | `MultiRunMetricsWorkflow` and `@mushin.sweep`: the core. |
| `src/mushin/_resume.py`, `_options.py`, `_sweep_io.py`, `_provenance.py` | Resumable sweeps, the warning for a task that reads the command line by itself, per-cell sidecars and manifest, provenance capture. Every module builds the paths of the layout Hydra writes (`multirun.yaml`, each job's `.hydra/`) through `_sweep_io.py`'s `multirun_path` and `snapshot_path` (`tests/test_sweep_layout.py`). |
| `src/mushin/_hydra.py` | The boundary to the internals of Hydra, OmegaConf, hydra-zen, submitit and stdlib `logging`, and to what differs between their releases (`launch`, `version_base`, the ConfigStore, `instantiate`); also the one read of the running Hydra job (`job_context`, or `read_as_job` outside the job). See the invariants. |
| `src/mushin/_zen.py` | What mushin took from hydra-zen, as its own: `zen` (`run()`'s default task wrapper), the `multirun`/`hydra_list` markers, `ConfigValidationError`, and the shims that still take hydra-zen's. |
| `src/mushin/_show.py`, `export.py`, `_jobs.py` | Offline views of a sweep directory (`show`, `best`, `diff`, CSV export), and the launch files from which `show` lists queued cells. |
| `src/mushin/_slurm.py`, `_collect.py` | `mushin.slurm` (the resources a sweep's SLURM jobs ask for) and `mushin.collect` (finishes a run submitted with `wait=False`). |
| `src/mushin/_packing.py` | GPU packing (`pin_gpu_round_robin`). |
| `src/mushin/benchmark/` | `compare`, the task registry, the batteries, the statistics (`eval` extra). |
| `src/mushin/llm/` | `compare_scores` and `llm_judge` (`eval` extra). |
| `src/mushin/lightning/` | `HydraDDP`, `HydraFSDP`, `MetricsCallback`, cluster helpers. |
| `src/hydra_plugins/mushin_submitit/` | The launchers `run()` uses in place of `submitit_slurm`/`submitit_local`: a cell that needs no job is settled in the driver, every job is waited on, and `cells_per_job` runs several cells in one job. Hydra imports this module in every Hydra app, so it imports nothing heavy and, without the `slurm` extra, defines nothing (CI's `core-only` job checks). |
| `src/mushin/testing/` | Small Lightning modules and datasets the tests and a `HydraDDP` docstring example use. It ships in the wheel but is not public API. |
| `.claude-plugin/`, `plugins/mushin/` | The Claude Code plugin marketplace and its one plugin, whose `guide` skill prints the installed agent guide (`tests/test_plugin.py`). The manifests set no `version`, which would keep installed copies from updating (`validate` warns of that). Nothing in CI runs Claude Code: after changing them, run `claude plugin validate plugins/mushin` and `claude plugin validate .` by hand. |
| `tests/` | pytest + hypothesis. `tests/plugins/hydra_plugins/` holds a test sweeper plugin. |
| `examples/` | Runnable scripts; CI runs them through `tests/test_examples*.py`. |
| `docs/` | The mkdocs-material site. `docs/reference/` renders docstrings via mkdocstrings (`:::`). |
| `docs/notebooks/` | Example notebooks with committed outputs; CI re-executes them. |
| `docs/superpowers/` | Internal design specs and plans. Excluded from the site; never link to it from published docs. |
| `docs/llms.txt` | The LLM-facing index of the docs site, served at <https://martinez-hub.github.io/mushin/llms.txt>. |
| `scripts/release.py` | Prepares a release's files and prints its notes; the release workflows run it (`RELEASING.md`). |
| `scripts/llms_full.py` | The mkdocs hook that writes `llms-full.txt` (every page but the contributing guide and the changelog, as one Markdown file) into the built site. |
| `scripts/ci_env.sh` | Makes the environment CI's Linux jobs test in: the locked packages with the CPU build of torch, or the lowest versions `pyproject.toml` admits (`make test-lowest`). |
| `specs/launch-protocol/`, `scripts/check_launch_model.py` | A TLA+ model of how two `run()` calls on one `working_dir` keep from writing one cell (the driver lock, the sending record, launch files, the waiting marker, what `show` lists; on SLURM, the requeues that run a job again), and the script that model-checks it with TLC; CI's `launch-model` job runs it when either changes. A change to that protocol in the code needs one in the model: its README says what maps to what, and `tests/test_launch_model.py` pins the names. |
| `.claude/settings.json`, `.claude/hooks/` | Claude Code hooks for contributors (`tests/test_claude_hooks.py`): an edit to `CHANGELOG.md` or `uv.lock` is refused with what to do instead, and each Python, notebook or Markdown file Claude edits is run through `ruff format`. They run in the project's environment (`uv run --no-sync`), so `uv sync` first. |
| `changes/` | Towncrier news fragments (see below). |
| `paper/` | The technical report (LaTeX) and what its content comes from: the study it walks through and the checks of its statements (`paper/tutorial/`), the same study in each tool it compares mushin with (`paper/comparison/`), the measurements (`paper/experiments/`), and what they all saved (`paper/results/`). Never type a measured number or a program's output into `paper/mushin.tex`: `paper/experiments/report.py` writes the numbers and the comparison table (`tests/test_paper.py`). Built by `.github/workflows/paper-pdf.yml`; `paper/README.md` says how to measure again and submit. |

## Invariants that CI enforces

- **`import mushin` stays light.** A bare import must not load `torch`,
  `pytorch_lightning`, `torchmetrics`, `scipy`, `hydra_zen`, `mushin.benchmark`
  or `mushin.llm`, and no module under `src/` imports `hydra_zen` other than
  inside a function (`tests/test_lazy_imports.py`). Expose a name from a heavy
  subpackage through the `_LAZY_BENCHMARK` / `_LAZY_LIGHTNING` tables, the
  `TYPE_CHECKING` block and `__all__` in `src/mushin/__init__.py`; never
  import it eagerly.
- **The core works with no extras.** Only `benchmark/` and `llm/`, which
  check for the `eval` extra as they load, may import `torchmetrics` or
  `scipy` at module level (scipy is absent from a core install), and only
  they, `lightning/` and `testing/` may import torch or Lightning there
  (`tests/test_lazy_imports.py` scans for it). Elsewhere, import them inside
  the function that needs them, after `_extras.require_lightning(...)`, or
  reach the eval layer through `mushin.benchmark`, so a missing extra raises
  an `ImportError` naming `mushin-py[lightning]` or `mushin-py[eval]`. CI's
  `core-only` job installs no extras, and checks that a sweep runs and each
  such name raises.
- **Upstream internals go through `src/mushin/_hydra.py`.** A private module
  or attribute of Hydra, OmegaConf, hydra-zen, submitit or stdlib `logging`
  (`hydra._internal`, `JobReturn._return_value`, `logging._handlerList`) is
  reached through a helper there, or listed with its reason in
  `tests/test_upstream_internals.py`, whose scan of `src/` fails on any
  other (Lightning's and torch's are listed there: `_hydra.py` must not
  import them). Read YAML back through `_hydra.load_yaml`, not
  `OmegaConf.load`, and the running job through `_hydra.job_context`, not
  `HydraConfig`. CI's `hydra-prerelease` job runs the suite against the Hydra
  pre-releases pinned in its `HYDRA_PRERELEASE` env
  (`.github/workflows/ci.yml`), with Hydra's deprecations as errors; move
  that pin in a PR of its own, fixing what the newer pre-release breaks.
- **A marker that excuses something says why.** ruff (`BLE`, `RUF100`,
  `PGH003`/`PGH004`) and `tests/test_source_hygiene.py` enforce it: a blind
  `except Exception` names what it expects or carries
  `# noqa: BLE001 - <reason>`; a to-do marker cites an issue (`#NNN`); `src/`
  has no `pragma: no cover` (no coverage gate runs); a warning is caught in
  `src/` only by `warn_best_effort` (`src/mushin/_console.py`); and a
  workflow `run:` block that pipes runs under `pipefail` (`shell: bash`).
- **Dependency floors are justified and tested.** Every floor of the core and
  the extras carries a comment that names the package and the floor and says
  why (`tests/test_dependency_floors.py`, which also refuses a platform
  marker), and CI's `min-versions` job runs the suite at the floors
  (`make test-lowest` reproduces it in Docker; a PR runs a quick case of each
  test there, the nightly run every test). Avoid upper bounds: a ceiling
  on a library propagates into every downstream resolution. Two caps
  exist, the docs group's `mkdocs-material < 10` and
  `mkdocstrings[python] < 2`, which constrain only the docs build. Ask the
  maintainer before adding or removing a cap.
- **`uv.lock` is generated and must be current.** Change dependencies in
  `pyproject.toml`, run `uv lock`, and commit both; never edit the lockfile by
  hand. `make lock-check` (in CI's lint job) fails on a stale lock.
- **Python 3.11 is the floor** (`target-version = "py311"`); 3.11 to 3.15 are
  the supported versions: a PR's CI runs the oldest and the newest, the full
  run all of them.
- **The citable version is the package version.** `CITATION.cff`'s `version`
  and `date-released`, the README's BibTeX `version`, the newest
  `CHANGELOG.md` section and its footer links, and `__version__` in
  `src/mushin/__init__.py` must name the version in `pyproject.toml`
  (`tests/test_release_metadata.py`); `scripts/release.py` bumps them
  together.
- **Documented numbers are pinned by tests.** `tests/test_docs_claims.py`
  checks the numbers and claims the guides quote against the code. Change
  both sides together; do not just edit the test.
- **What a guide or an example imports, it says to install.** An example's
  docstring and a page whose code imports torch, Lightning or hydra-zen name
  the extra in a `pip install` line (`tests/test_docs_claims.py`).
- **`docs/llms.txt` lists every nav page.** Adding, renaming or removing a page
  in `mkdocs.yml`'s `nav` means editing `docs/llms.txt` too
  (`tests/test_llms_txt.py`, which also checks the facts it states against
  `pyproject.toml`).
- **`llms-full.txt` is built, not written:** change the pages. A `:::`
  directive may set only `heading_level` and `show_bases` until the hook
  renders more (`tests/test_llms_full.py`).
- **`AGENTS.md` is tested.** The paths, make targets, extras, groups and docs
  tests it names must exist and match CI, and its Layout must list every
  subpackage (`tests/test_agents_md.py`). Update it in the same PR as the
  change it describes.
- **The agent guide is tested.** `src/mushin/agent_guide.md` is ASCII, its
  python blocks run in order as one script, its `run()` keywords and links
  resolve, and it fits in what an agent sees of one command's output
  (`tests/test_agent_guide.py`). When you change behavior the guide describes,
  change the guide; detail goes in the docs page that covers it.
- **Notebooks declare their own installs.** Each notebook's
  `%pip install ...` line must cover its imports
  (`scripts/check_notebook_prereqs.py` runs it in a venv holding exactly
  that). Outputs are committed (notebook 08 ships without them), kept by the
  `nbstripout` hook and refreshed after each release by
  `.github/workflows/notebooks-refresh.yml`. Execute a notebook against a
  clean, committed tree so its provenance records `dirty=false`.

## Conventions

- **Every PR adds a news fragment** under `changes/`, named
  `<PR-number>.<type>.md` with `<type>` one of `added`, `changed`, `fixed`,
  `removed`, `deprecated`, `misc`. Before the PR exists, use `+<slug>.<type>.md`;
  the release numbers it from the merge commit that added it, so it needs no
  rename. A `misc` fragment (CI, refactor, typo; nothing user-facing) is an
  empty file. See `changes/README.md`.
- **Never edit `CHANGELOG.md` directly.** CI rejects it unless the PR has the
  `changelog-exempt` label, which only release PRs use (`RELEASING.md`).
- **Commit messages** use conventional prefixes, as in `git log`: `feat:`,
  `fix:`, `docs:`, `test:`, `ci:`, `build:`, `build(deps):`, `chore:`,
  `refactor:`, `perf:`, `release:`. The subject says what changed; the body
  says why. A squash merge makes the PR title the subject on `main`, so
  `.github/workflows/pr-title.yml` checks the PR title for one of these
  prefixes.
- **No AI attribution.** Commits, PR bodies, code and docs carry no
  `Co-Authored-By:` trailers, "Generated with" footers or session links for AI
  tools.
- **Patch-only Dependabot PRs merge themselves**
  (`.github/workflows/dependabot-auto-merge.yml` says which). Pushing your own
  commit to one turns its auto-merge off, so it then waits for someone to
  merge it.
- **Public API** is the top-level `mushin` namespace plus the documented
  `mushin.workflows`, `mushin.benchmark` and `mushin.llm` symbols. Underscore
  modules are internal. The project is pre-1.0: a breaking change goes in a
  minor release with migration notes in its fragment, and a moved top-level
  name keeps working for a release, warning with a `DeprecationWarning` from the
  module `__getattr__` in `src/mushin/__init__.py`. Keep such a name out of
  `__all__` (`help(mushin)` reads every listed name, so the warning would fire
  on every render, an error under `-W error`), and do not cache it in
  `globals()`, or it warns only once.
- **Docstrings** on public functions are NumPy style; mkdocstrings renders
  them into the API reference, so they are user-facing docs.
- **Comments explain why.** The codebase documents the reason behind each
  floor, workaround and guard (read `pyproject.toml` for the register). Match
  that density in code you touch.
- **License header.** Most source and test files open with the MIT header:
  `# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY` then
  `# SPDX-License-Identifier: MIT`. Copy it from a neighboring file.
- **Docs prose avoids em dashes** (#229). Use a colon, semicolon, comma or
  parentheses, whichever fits the clause. `CHANGELOG.md` is shipped history
  and keeps its original punctuation.
- **Python inside Markdown is formatted too.** `ruff format --check .` covers
  code blocks in `.md` files and cells in `.ipynb` files, so a doc snippet can
  fail CI.
- **Tests** that run a sweep write a `multirun/` directory into the current
  directory unless told otherwise. Pass `working_dir=tmp_path` to `run(...)`,
  as the existing tests do, or request the `cleandir` fixture, which changes
  into a temporary directory. Requesting `tmp_path` alone isolates nothing.
- `pytest.importorskip` is only for a package outside the core, the `eval`
  extra and the dev group, which every test environment installs (inspect-ai);
  put a platform limit in an explicit skip before the import. A check of what
  a docs page says goes in a file the CI docs job runs, usually
  `tests/test_docs_claims.py`, since the `test` job skips docs-only PRs.
  `tests/test_source_hygiene.py` enforces both.
- A test that stores a ConfigStore group must both mark itself
  `@pytest.mark.config_group("name")` and request the `restore_config_group`
  fixture, which is not autouse (see `tests/test_workflows.py`). The
  benchmark task registry, by contrast, is restored after every test
  automatically.
- **A test leaves process-global state as it found it.** The leak guard
  (`tests/_global_state.py`, whose docstring lists what it compares: the
  working directory, `os.environ`, Hydra's global state, the ConfigStore,
  loggers, torch's process group and more) fails the test that changed one,
  once the test's own fixtures are torn down. Put back what a test changes
  (`monkeypatch`, a fixture's teardown, `try`/`finally`). A test that runs
  Hydra's own logging setup in its process (Hydra's or hydra-zen's `launch`
  called directly, a child rank's entry point) requests the
  `logging_put_back` fixture, or wraps the call in
  `_global_state.logging_kept()`: Hydra configures logging there and puts
  nothing back, where `run()` does. The guard's allow-lists hold only what an
  import or a first use changes once per process; they are not for excusing
  a leak, which makes the suite pass only in the order it happens to run in.

## Before you push

1. `make check` passes.
2. Docs or `src/mushin/agent_guide.md` touched (including `mkdocs.yml` or
   `docs/llms.txt`): `make docs-build` passes, and so does
   `uv run --extra eval --extra lightning --group docs pytest tests/test_llms_txt.py tests/test_llms_full.py tests/test_docs_claims.py tests/test_agent_guide.py tests/test_plugin.py tests/test_reference_pages.py tests/test_agents_md.py tests/test_docs_snippets.py tests/test_release_script.py tests/test_release_metadata.py`
   (the docs group gives the guide's render test its Markdown extensions).
3. Notebooks or code they exercise touched: the nbmake command above passes.
4. A fragment exists in `changes/`.

## Using mushin from an agent

If you are writing code that *uses* mushin rather than changing it, run
`python -m mushin guide` (mushin 0.16 or later), or read the docs index at
<https://martinez-hub.github.io/mushin/llms.txt>. To inspect completed runs,
call `mushin.show`, `mushin.best` and `mushin.diff`, or reload a sweep with
`MultiRunMetricsWorkflow().load_from_dir`.
