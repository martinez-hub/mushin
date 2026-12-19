# AGENTS.md

Guidance for coding agents (Claude Code, Codex, Copilot, Cursor, and the like)
working in this repository. Humans should start with
[CONTRIBUTING.md](CONTRIBUTING.md); this file states the same rules, plus the
non-obvious ones that CI enforces and a newcomer would otherwise learn by
breaking them.

## What mushin is

A boilerplate-free sweep engine built on Hydra: decorate an experiment, sweep
its parameters, and get the results back as a labeled `xarray.Dataset`. The core
install is that sweep -> dataset path. An optional evaluation layer (`compare`,
the metric batteries, LLM evaluation, and the deprecated `Study`) lives behind
the `eval` extra.
The PyPI distribution is `mushin-py`; the import name is `mushin`.

mushin launches sweeps through Hydra itself and no longer imports hydra-zen,
which users build their configs with (`builds`, `make_config`): the task
wrapper and the `multirun`/`hydra_list` markers it took from hydra-zen are
its own. hydra-zen stays a core dependency for one release, and is the `zen`
extra too; the next release keeps it only in the extra. torch and
pytorch-lightning go the same way: core dependencies for this release, and the
`lightning` extra too, which the next release keeps them only in.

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

The test suite needs the `eval` extra: without it (no scipy), pytest stops at
startup with exit code 4 and says so (`tests/conftest.py`). Running the suite
without the extra is not a supported setup; what a core install needs is
checked by the core-only CI job's script.

Run one test file or test:

```bash
uv run --extra eval --extra lightning pytest tests/test_show.py -k mid_sweep \
    --hypothesis-profile fast -p no:cacheprovider
```

CI runs the whole suite on one pytest-xdist worker per logical CPU
(`-n logical`) in every test leg but the shuffled one below, in `min-versions`
and in the Hydra pre-release job; add `-n logical` to a local run to match.

The suite also runs shuffled (pytest-random-order). One CI test leg (Linux,
the newest Python, serially) shuffles the tests within each module, with a seed taken
from the commit under test, so a re-run replays its order; the nightly
workflow (`.github/workflows/nightly.yml`) shuffles across modules with a
fresh seed each night. The leg prints its seed and the whole command in a
notice; the nightly run puts them in the issue it files. Reproduce a failure
with that command: the whole suite, serially, with the failing run's extras
(the order is drawn over every collected test, so one file alone runs in
another order):

```bash
CI=true uv run --extra eval --extra lightning --extra detection --extra image --extra audio \
    pytest tests/ --hypothesis-profile fast -p no:cacheprovider \
    --random-order-bucket=module --random-order-seed=<seed>
```

`CI=true` makes Hypothesis draw what CI drew: under CI it loads its
derandomized `ci` profile, which `fast` inherits there. The nightly workflow
also runs the suite in the usual order under the `nightly` Hypothesis profile
(`tests/conftest.py`: many more examples per property than a PR's run, a fresh
draw each night), on Linux with Python 3.11 and the newest, and on Windows; it
keeps Hypothesis's example database between nights, so a failing example is
tried first until it is fixed, and its issue lists every
`@reproduce_failure(...)` line. Run that
profile with `--hypothesis-profile nightly -n logical` (pytest-xdist).

Execute the example notebooks the way CI does (only needed when you touch
`docs/notebooks/` or code they exercise):

```bash
uv run --extra eval --extra lightning --extra viz --extra netcdf \
    pytest --nbmake docs/notebooks/ -p no:cacheprovider
```

Tests marked `real_data` are deselected by default (they download data);
`.github/workflows/latest-deps.yml` runs them once a day on `main`. The
`HydraDDP` tests run two ranks, on two GPUs where a host has them, else on the
CPU over gloo (on Linux, macOS and Windows alike). No test runs multi-node DDP
or `HydraFSDP` end to end (FSDP needs GPUs): `docs/guides/multinode.md` and
`examples/sharding_fsdp_multirun.py` are their manual checks. A local pass
therefore does not cover these, and you should not claim it does.

## Layout

| Path | What lives there |
| --- | --- |
| `src/mushin/__init__.py` | The public namespace, including the lazy-import tables (see below). |
| `src/mushin/agent_guide.md`, `__main__.py` | The usage guide for agents that *use* mushin, printed by `python -m mushin guide` and shown at `docs/for-agents.md`. |
| `src/mushin/workflows.py`, `_sweep_decorator.py` | `MultiRunMetricsWorkflow` and `@mushin.sweep`: the core. |
| `src/mushin/_resume.py`, `_sweep_io.py`, `_provenance.py` | Resumable sweeps, per-cell sidecars and manifest, provenance capture. `_sweep_io.py` also names the layout Hydra writes (`multirun.yaml`, each job's `.hydra/` snapshot), and every other module builds those paths through its `multirun_path` and `snapshot_path` (`tests/test_sweep_layout.py`). |
| `src/mushin/_hydra.py` | Where mushin depends on Hydra, OmegaConf or hydra-zen internals, or on a behaviour that differs between their releases (`launch`, which runs a sweep through Hydra's own multirun; `version_base`; the ConfigStore; `instantiate` and Hydra 1.4's execution whitelist; reading YAML back; the two fixes hydra-zen's import applied, now applied where mushin needs them), each behind a helper; also the stdlib `logging` internals that keep the caller's log handlers working through a launch. And the one read of the Hydra job a process runs (`job_context`: its number, id, group choices, mode and dirs), so nothing else reads `HydraConfig` (`tests/test_upstream_internals.py`); a reader of a job's config outside that job resolves its `${hydra:...}` against the job's own record through `read_as_job`, which neither reads nor sets the process's `HydraConfig`. |
| `src/mushin/_zen.py` | What mushin took from hydra-zen, as its own: `zen` (`run()`'s default task wrapper), the `multirun`/`hydra_list` markers, `ConfigValidationError`, and the shims that still take hydra-zen's. |
| `src/mushin/_show.py`, `export.py`, `_jobs.py` | Offline views of a sweep directory (`show`, `best`, `diff`, CSV export), and the launch files from which `show` lists queued cells. |
| `src/mushin/_tuning.py`, `_packing.py` | Auto-tuning (`tune_batch_size`, `tune_learning_rate`: deprecated in 0.22, removed in 0.23) and GPU packing. |
| `src/mushin/benchmark/` | `compare`, the task registry, the batteries, the statistics (`eval` extra). The detection, retrieval, image-quality and audio batteries and their built-in tasks are deprecated in 0.22 and removed in 0.23, with the `detection`, `image` and `audio` extras. |
| `src/mushin/llm/` | `compare_scores`, `llm_judge` and `compare_llms` (`eval` extra). `compare_llms`, its output cache and its `System`, `Metric` and `Example` aliases are deprecated in 0.22 and removed in 0.23. |
| `src/mushin/study/` | `Study`: a training sweep routed into `compare`, deprecated in 0.22 and removed in 0.23. Its features need the `eval` extra, but `import mushin` loads it. |
| `src/mushin/lightning/` | `HydraDDP`, `HydraFSDP`, `MetricsCallback`, cluster helpers. |
| `src/mushin/mcp/` | The read-only `mushin-mcp` server (`mcp` extra). It also serves the agent guide as the `guide` prompt and the `mushin://guide` resource. Deprecated in 0.22 and removed in 0.23, with the `mcp` extra. |
| `src/hydra_plugins/mushin_submitit/` | The launchers `run()` uses in place of `submitit_slurm`/`submitit_local`: the plugin's own, but a cell that needs no job (left out by `sample=`, reused by a resume, a `cache_dir` hit) is settled in the driver instead of submitted, every job is waited on (a SLURM job until SLURM says it has ended, `slurm_ended` in `src/mushin/_jobs.py`, not by submitit's own `done()`, which takes a suspended job for ended), and a job that ends without a result is a failed cell, unless its cell recorded the result the job could not return. With `cells_per_job` above 1, each job runs several cells in turn (`_CellGroup`). Each launch records its job ids for `show` until its jobs have been waited on. A `submitit_local` job's controller is submitit's, started through `src/hydra_plugins/mushin_submitit/_controller.py`, which makes the job's log folder before the controller opens its logs there. Hydra imports this module in every Hydra app, so it imports nothing heavy and, without the `slurm` extra, defines nothing. |
| `src/mushin/testing/` | Small Lightning modules and datasets the tests and a `HydraDDP` docstring example use. It ships in the wheel but is not public API. |
| `.claude-plugin/`, `plugins/mushin/` | The Claude Code plugin marketplace and its one plugin, whose `guide` skill prints the installed agent guide. `tests/test_plugin.py` pins the manifests and the skill; after changing them, run `claude plugin validate plugins/mushin` and `claude plugin validate .` by hand (nothing in CI runs Claude Code). |
| `tests/` | pytest + hypothesis. `tests/plugins/hydra_plugins/` holds a test sweeper plugin. |
| `examples/` | Runnable scripts; CI runs them through `tests/test_examples*.py`. |
| `docs/` | The mkdocs-material site. `docs/reference/` renders docstrings via mkdocstrings (`:::`). |
| `docs/notebooks/` | Example notebooks with committed outputs; CI re-executes them. |
| `docs/superpowers/` | Internal design specs and plans. Excluded from the site; never link to it from published docs. |
| `docs/llms.txt` | The LLM-facing index of the docs site, served at <https://martinez-hub.github.io/mushin/llms.txt>. |
| `scripts/release.py` | Prepares a release's files (changelog, version, `uv.lock`, citation metadata) and prints a version's release notes; the Prepare release and Tag and release workflows run it (`RELEASING.md`). |
| `scripts/llms_full.py` | An mkdocs hook (`hooks:` in `mkdocs.yml`) that writes `llms-full.txt`, every page but the contributing guide and the changelog as one Markdown file, into the built site next to `docs/llms.txt` on every build. |
| `specs/launch-protocol/`, `scripts/check_launch_model.py` | A TLA+ model of how two `run()` calls on one `working_dir` keep from writing one cell (the driver lock, the sending record, launch files, the waiting marker, what `show` lists), and the script that model-checks it with TLC; CI's `launch-model` job runs it when either changes. A change to that protocol in the code needs one in the model: its README says what maps to what, and `tests/test_launch_model.py` pins the names. |
| `changes/` | Towncrier news fragments (see below). |
| `paper/` | The paper source (LaTeX); built by `.github/workflows/paper-pdf.yml`. |

## Invariants that CI enforces

- **`import mushin` stays light.** A bare import must not load `torch`,
  `pytorch_lightning`, `torchmetrics`, `scipy`, `hydra_zen`, `mushin.benchmark`
  or `mushin.llm` (`tests/test_lazy_imports.py` checks each one, and that no
  module under `src/` imports `hydra_zen` other than inside a function). Expose a name
  from a heavy subpackage by adding it to the `_LAZY_BENCHMARK` /
  `_LAZY_LIGHTNING` tables, the `TYPE_CHECKING` block, and `__all__` in
  `src/mushin/__init__.py`; never import it eagerly.
- **The core works with no extras.** Only `benchmark/` and `llm/` may import
  `torchmetrics`/`scipy` at module level, because `import mushin` loads them
  lazily. scipy is absent from a core install, so a stray eager import breaks
  it; torchmetrics arrives anyway through `pytorch-lightning`, so a stray
  import of it costs import time instead. `study/` is imported eagerly (`from .study import Study`), so it
  imports `mushin.benchmark` inside functions or under `TYPE_CHECKING`, as
  `study/_study.py` and `study/_load.py` do. Touching an `eval` name without
  the extra must raise an `ImportError` that names `mushin-py[eval]`; the
  `core-only` CI job installs no extras and checks that.
  torch and Lightning are core dependencies for this release only (the
  `lightning` extra), so the same holds for them: only `lightning/`,
  `testing/`, `benchmark/` and `llm/` may import them at module level
  (`tests/test_lazy_imports.py` scans `src/`). Elsewhere import them inside
  the function that needs them, after `_extras.require_lightning(...)`, which
  raises an `ImportError` naming `mushin-py[lightning]`. The `core-only` job
  then uninstalls them and checks that a sweep runs and that each Lightning
  name raises that error.
- **Upstream internals go through `src/mushin/_hydra.py`.** A private module
  or attribute of Hydra, OmegaConf, hydra-zen, submitit or the standard
  library's `logging` (`hydra._internal`, `omegaconf._utils`,
  `JobReturn._return_value`, `logging._handlerList`) is reached through a
  helper there, or listed with its reason in `tests/test_upstream_internals.py`;
  one of Lightning's (`_SubprocessScriptLauncher`) is listed there, since
  `_hydra.py` must not import Lightning.
  Its scan of `src/` fails on any other private import from upstream, string
  naming an upstream private module, or private attribute that only
  upstream's classes define, read off any object (for `logging`, any private
  name reached from the module, however imported or aliased). A contract
  test there pins, on every CI Python, the `logging` behaviour `_hydra.py`
  relies on to keep a caller's log handlers working through a launch. Read YAML back through
  `_hydra.load_yaml`, not `OmegaConf.load`. The `latest-deps` workflow runs the suite
  each day against the newest releases and against Hydra's newest
  pre-releases, with Hydra's deprecations raised as errors. CI's
  `hydra-prerelease` job does the same on every PR that touches code,
  against one pre-release of Hydra, OmegaConf and Hydra's launcher plugins
  installed over `uv.lock`, so a PR that breaks Hydra's coming release
  cannot merge. Those versions are pinned in one place, the job's
  `HYDRA_PRERELEASE` env in `.github/workflows/ci.yml`, so a broken new
  pre-release turns the daily run red (it files an issue), not every PR.
  Move the pin in a PR of its own when Hydra publishes a newer pre-release,
  fixing what it breaks in that PR. A pin the lock is not behind (Hydra's
  release locked) is not installed: the job then tests the locked versions,
  still with deprecations as errors, and a notice in its run says the pin
  is obsolete.
- **A marker that excuses something says why.** ruff selects `BLE`: a blind
  `except Exception` names what it expects, or carries
  `# noqa: BLE001 - <reason>` where swallowing everything is the policy.
  `RUF100` refuses a `noqa` that suppresses nothing, and `PGH003`/`PGH004` a
  `type: ignore` or `noqa` with no code (no type checker runs). In tests
  only `B905`, `B028` and `B007` are off; `pytest.raises(Exception)` (B017)
  is not allowed. `tests/test_source_hygiene.py` checks the rest: the
  reason after every `noqa: BLE001`, no `pragma: no cover` in `src/` (no
  coverage gate runs), an issue (`#NNN`) on every to-do marker in `src/`
  and `tests/`, a warning caught in `src/` only by
  `warn_best_effort` in `src/mushin/_console.py` (a warning about work that
  goes on regardless: under `-W error` it logs the text on the `mushin`
  logger instead of raising or dropping it), and `pipefail` for every
  workflow `run:` block that pipes (give the step `shell: bash`).
- **Dependency floors are justified and tested.** Most floors in
  `pyproject.toml` carry a comment saying why they are that version
  (`omegaconf`, `torchmetrics`, `netCDF4`, `lpips`, `pystoi` and `mcp` do not
  yet); add one with any new floor. The `min-versions` job runs the suite with
  the core, the `eval`, `lightning`, `detection`, `image` and `audio` extras
  and the dev group at their floors, and installs nothing beyond that resolution
  (`make test-lowest` reproduces it in Docker). The other extras' packages are
  in the dev group or the core, so every floor is floor-tested
  (`tests/test_dependency_floors.py`). No dependency carries a platform
  marker, so each installs alike on Linux, macOS and Windows.
  Avoid upper bounds: a ceiling on a library propagates into every downstream
  resolution. Three caps exist. `mcp >= 2, < 3` dates from the move to the 2.x
  SDK, which removed the 1.x module the server was built on (0.12.0 in
  `CHANGELOG.md`, #163); the cap guards against the next major doing the same,
  though no comment says so; it goes with the `mcp` extra, deprecated in 0.22
  and removed in 0.23. The docs group's `mkdocs-material < 10` and
  `mkdocstrings[python] < 2` constrain only the docs build. Ask the maintainer
  before adding or removing a cap.
- **`uv.lock` is generated and must be current.** Change dependencies in
  `pyproject.toml`, then run `uv lock` (or `uv sync`) and commit both. Never
  edit the lockfile by hand. CI's lint job runs `uv lock --check`
  (`make lock-check`) and fails on a lock that no longer matches.
- **Python 3.11 is the floor** (`target-version = "py311"`); 3.11 to 3.15 are
  the supported, CI-required versions.
- **The citable version is the package version.** `CITATION.cff`'s `version`
  and `date-released`, the README's BibTeX `version`, the newest
  `CHANGELOG.md` section and its footer links, and `__version__` in
  `src/mushin/__init__.py` (which provenance records) must all name the
  version in `pyproject.toml` (`tests/test_release_metadata.py`), so a release
  bumps them together (`scripts/release.py` does).
- **Documented numbers can be pinned by tests.** `tests/test_docs_claims.py`
  checks that thresholds quoted in `docs/guides/statistics.md` match the code.
  If you change one side, change the other; do not just edit the test.
- **`docs/llms.txt` lists every nav page.** Adding, renaming or removing a page
  in `mkdocs.yml`'s `nav` means editing `docs/llms.txt` too.
  `tests/test_llms_txt.py` fails otherwise; it also checks that the install
  name, Python range and extras listed there match `pyproject.toml`, and runs
  its code example. The docs job in CI runs it, with the other docs-pinning
  tests listed under "Before you push", on every PR, since the `test` job
  skips docs-only PRs.
- **`llms-full.txt` is built, not written.** The hook in
  `scripts/llms_full.py` assembles it from the nav pages at build time
  (snippet includes resolved, API directives rendered from the docstrings,
  notebook outputs dropped), so there is no file to keep in step: change the
  pages. `tests/test_llms_full.py` checks what it holds against a real
  `mkdocs build`. A `:::` directive may set only `heading_level` and
  `show_bases`; the test fails on any other option until the hook renders it.
- **`AGENTS.md` is tested.** The paths, Makefile targets, extras and groups it
  names must exist, its Layout must list every subpackage, its "Before you
  push" docs tests must be every test the CI docs job runs, and its Python range and fragment
  types must match `pyproject.toml` (`tests/test_agents_md.py`). Update this
  file in the same PR as the change it describes.
- **The agent guide is tested.** `src/mushin/agent_guide.md` is ASCII, its
  python blocks run in order as one script, the keywords of its `run()` calls
  exist and its links are nav pages (`tests/test_agent_guide.py`); its seed
  floors are pinned in `tests/test_docs_claims.py`. When you change behavior
  the guide describes, change the guide.
- **Notebooks declare their own installs.** Each notebook shows a
  `%pip install ...` line, and `scripts/check_notebook_prereqs.py` runs it in a
  venv holding exactly that, so the line must cover every import. Outputs are
  committed (notebook 08 ships without them); the `nbstripout` hook runs with
  `--keep-output --keep-id`. Execute
  a notebook against a clean, committed tree so its provenance records
  `dirty=false`. After each release,
  `.github/workflows/notebooks-refresh.yml` re-runs the notebooks that have
  outputs at the release tag and opens the PR with their new outputs, which
  merges itself once its CI runs are approved and pass.

## Conventions

- **Every PR adds a news fragment** under `changes/`, named
  `<PR-number>.<type>.md` with `<type>` one of `added`, `changed`, `fixed`,
  `removed`, `deprecated`, `misc`. Before the PR exists, use `+<slug>.<type>.md`;
  there is no need to rename it afterwards, because the release numbers it from
  the merge commit that added it (`scripts/release.py`). A `misc` fragment (CI,
  refactor, typo; nothing user-facing) is an empty file. See
  `changes/README.md`.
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
- **Patch-only Dependabot PRs merge themselves.**
  `.github/workflows/dependabot-auto-merge.yml` turns on auto-merge for a
  Dependabot PR whose largest bump is a patch, unless its `uv.lock` collapses a
  package locked more than once or it edits `pyproject.toml` (its uv updates
  are `lockfile-only`, so it should not; it raised floors there before, see
  `.github/dependabot.yml`), and the PR merges when `ci-ok` passes. Pushing
  your own commit to a Dependabot PR turns auto-merge off, so it then merges
  only when someone merges it. A merge made this way starts no
  workflows on `main` (no CI run, no docs deploy); `.github/workflows/docs.yml`
  checks once a day and deploys when the site is behind `main`.
- **Public API** is the top-level `mushin` namespace plus the documented
  `mushin.workflows`, `mushin.benchmark` and `mushin.llm` symbols. Underscore
  modules are internal. The project is pre-1.0: a breaking change goes in a
  minor release with migration notes in its fragment, and a moved top-level
  name keeps working for a release, warning with a `DeprecationWarning` from the
  module `__getattr__` in `src/mushin/__init__.py`. Keep such a name out of
  `__all__` (so out of `dir()`: `help(mushin)` reads every listed name, and the
  warning then fires on every render, an error under `-W error`), and do not
  cache it in `globals()`, or it warns only once.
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
  extra and the dev group (a battery extra, inspect-ai): every test
  environment installs those three, so import them plainly, and put a
  platform limit in an explicit skip before the import. A check of what a
  docs page says goes in a file the CI docs job runs, usually
  `tests/test_docs_claims.py`, since the `test` job skips docs-only PRs.
  `tests/test_source_hygiene.py` enforces both.
- A test that stores a ConfigStore group must both mark itself
  `@pytest.mark.config_group("name")` and request the `restore_config_group`
  fixture; the fixture is not autouse, so the marker alone does nothing (see
  `tests/test_workflows.py`). The benchmark task registry, by contrast, is
  restored after every test automatically.
- **A test leaves process-global state as it found it.** The leak guard
  (`tests/_global_state.py`, a plugin `tests/conftest.py` registers) compares
  the working directory, `os.environ`, `HydraConfig`'s config, whether
  `GlobalHydra` is initialized, the ConfigStore, OmegaConf's resolvers,
  PyYAML's loader and dumper tables, each logger (its level, handlers,
  filters, `propagate` and `disabled`, and `logging.disable`'s level),
  torch's default process group and mushin's record of the variables a
  `HydraDDP`/`HydraFSDP` launch exported (which its teardown puts back)
  after each test, once the test's own
  fixtures (`monkeypatch` included) are torn down, with what they were
  before, and fails the test that changed one, naming each change. Put back
  what a test changes (`monkeypatch`, a fixture's teardown,
  `try`/`finally`). A test that runs Hydra's own logging setup in its
  process (Hydra's or hydra-zen's `launch` called directly, a child rank's
  entry point) requests the `logging_put_back` fixture, or wraps the call in
  `_global_state.logging_kept()`: Hydra configures logging there and puts
  nothing back, where `run()` does. Its allow-lists hold only what an import
  or a first use changes once per process, each with its evidence and the
  modules that make it; they are not for excusing a leak. The nightly
  shuffled run passes `--check-allowances`, which fails on an allowance
  whose module was imported but whose change never happened: remove such an
  entry. A test that leaks makes the suite pass only in the order it happens
  to run in, which the shuffled runs above then break.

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
`MultiRunMetricsWorkflow().load_from_dir`. The `mushin-mcp` server
(`pip install "mushin-py[mcp]"`), which gives an MCP client read-only tools
over a directory of runs ([docs/guides/mcp.md](docs/guides/mcp.md)), is
deprecated in 0.22 and removed in 0.23.
