# Contributing to mushin

Thanks for your interest in contributing! mushin is a community-maintained
fork of the `rai_toolbox.mushin` workflow layer. Contributions of all kinds are
welcome: bug reports, fixes, docs, and features.

By participating you agree to abide by our [Code of Conduct](CODE_OF_CONDUCT.md).

## Development setup

This project uses [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/martinez-hub/mushin
cd mushin
uv sync                 # create the dev environment from uv.lock
pre-commit install      # optional but recommended (see below)
```

## The local gate

Before opening a PR, please run the same checks CI runs:

```bash
make check              # lint + format-check + spell + lock-check + tests
```

Or individually:

```bash
make lint               # ruff check
make format             # ruff format
make spell              # codespell
make test               # pytest (fast hypothesis profile)
make test-py PYTHON=3.12 # run the suite on a specific Python version
```

CI on a pull request is kept to about two and a half minutes. It runs every test
once, on Linux (arm64) and the newest Python, split over machines, and only a
quick case of each test on Windows, at the lowest dependency versions and on
Hydra's pre-release. The rest (every test on every supported Python, on x86-64
Linux and on Windows) runs each night on `main`, so a change can pass its PR and
fail there. If yours might, start the **CI** workflow by hand on your branch (in the
Actions tab), which runs everything. macOS has a daily run of its own.

A test that leaves global state changed (the working directory, an environment
variable, Hydra's, OmegaConf's or PyYAML's global state, a torch process group)
fails wherever it runs. The nightly workflow also runs the suite in a shuffled
order and with many more Hypothesis examples, and files an issue for each of
these that fails. A later night that passes closes the issue of the full run,
and of the properties, since it tries the saved failing examples first. The
shuffled order's issue stays open until a fix closes it: the next night tries
another order ([AGENTS.md](AGENTS.md#commands) says how to replay one from its
seed). The other scheduled workflows (macOS, the newest dependencies,
advisories, external links) close their issue too, once a run passes again.

CI splits the suite by the times in `tests/durations.json`. A test that is not
in it still runs once, and a wrong time only makes one machine take longer than
the others. When their times drift apart, measure anew on an idle machine and
commit the file:

```bash
uv run --no-sync pytest tests/ --hypothesis-profile fast -p no:cacheprovider \
    -n logical --store-durations tests/durations.json
```

Another CI job runs against a pre-release of Hydra, OmegaConf and
Hydra's launcher plugins, installed over the lock, with Hydra's deprecation
warnings raised as errors (`HYDRA_DEPRECATION_WARNINGS_AS_ERRORS=1`). It
fails a PR that breaks Hydra's coming release, which no user has yet. The
pre-release is pinned, in the job's `HYDRA_PRERELEASE` env in
`.github/workflows/ci.yml`, so a new one cannot break your PR: a scheduled
workflow tries the newest pre-release each day and files an issue when it
fails. Moving the pin to a newer pre-release is a PR of its own, which fixes
whatever the new pre-release breaks; [AGENTS.md](AGENTS.md) has the details.

We also provide [pre-commit](https://pre-commit.com/) hooks that run ruff and
codespell on changed files automatically. They run from the dev environment
(`uv run`), so they use the same versions CI does; `uv sync` first:

```bash
pre-commit install      # then hooks run on every `git commit`
pre-commit run --all-files
```

### A note on torch versions

PyTorch's behavior changes across versions (e.g. `torch.load` defaults). If your
change touches model/metric loading or anything torch/numpy-version sensitive,
please verify against a recent torch: the full CI run (Python 3.11–3.15, nightly
on `main` or started by hand on your branch) is the source of truth.

## Submitting changes

1. Fork the repo and create a topic branch from `main`.
2. Make your change, with tests. We use `pytest` + `hypothesis`.
3. Ensure `make check` passes.
4. Add a news fragment under `changes/` (see [Changelog](#changelog) below).
5. Open a pull request against `main`, filling out the PR template and linking
   any related issue.
6. CI (lint, the tests, the Hydra pre-release job and the changelog gate) must
   pass. `main` is protected and merges require a
   passing CI run.

### Changelog

Every PR with a user-facing change must add a **news fragment** under
[`changes/`](changes/README.md): a file named `changes/<PR-or-issue>.<type>.md`
(types: `added`, `changed`, `fixed`, `removed`, `deprecated`). One line of
Markdown, written for users. For example, `changes/123.fixed.md` containing:

```
`Study.from_checkpoints` now validates that the checkpoint list is non-empty.
```

CI enforces this. For CI-only, refactor, or typo PRs with nothing user-facing,
add a `misc` fragment instead (e.g. `changes/42.misc.md`) — it satisfies the gate
and adds only a terse `- #42` under a "Misc" section. See
[`changes/README.md`](changes/README.md) for details.

## Style

- Formatting and linting are handled by **ruff** (config in `pyproject.toml`).
- Public functions should keep their NumPy-style docstrings.
- Add or update tests for any behavior change.

### Adding a docs page

A new page goes in `mkdocs.yml`'s `nav` **and** in
[`docs/llms.txt`](docs/llms.txt), the index LLMs and coding agents read instead
of crawling the site. `tests/test_llms_txt.py` fails if the two disagree, and
CI runs it on every PR, docs-only ones included. Check locally with:

```bash
make docs-build
uv run --extra eval --extra lightning pytest tests/test_llms_txt.py tests/test_docs_claims.py
```

## Coding agents

If you work with a coding agent, point it at [AGENTS.md](AGENTS.md) (Claude Code
reads it through [CLAUDE.md](CLAUDE.md)). It covers the same rules as this file
plus the invariants CI enforces.

## Reporting bugs / requesting features

Use the issue templates (bug report / feature request). For **security
vulnerabilities**, do not open a public issue — see [SECURITY.md](SECURITY.md).
