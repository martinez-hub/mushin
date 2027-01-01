# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Keep the CI workflows from passing what they should fail.

Each of these was a way a run could stay green, or a step be skipped, while
something it existed to check went wrong: a matrix leg that could be marked
`continue-on-error`, a suite run on Hypothesis's default deadline (a slow
runner then fails it, and the scheduled job files an issue blaming an
upstream release), a release step skipped whenever a `gh` probe failed, and a
change to a file the suite tests that the `code` filter counted as docs, so
the tests of it never ran.
"""

from __future__ import annotations

import fnmatch
import importlib.util
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import textwrap
import tomllib
from functools import cache
from pathlib import Path

import pytest
import yaml
from hypothesis import settings
from packaging.requirements import Requirement
from packaging.version import Version

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = sorted((ROOT / ".github" / "workflows").glob("*.yml"))


@cache
def _workflow(name: str) -> dict:
    return yaml.safe_load((ROOT / ".github/workflows" / name).read_text("utf-8"))


def _runs(workflow: dict) -> list[str]:
    return [
        step["run"]
        for job in workflow["jobs"].values()
        for step in job.get("steps", [])
        if "run" in step
    ]


def _suite_runs(text: str) -> list[str]:
    """The commands in ``text`` that run the whole test suite (pytest over
    the `tests/` directory, not a list of its files), each on one line."""
    joined = re.sub(r"\\\n\s*", " ", text)
    suite = re.compile(r"\bpytest\b.*\stests/?(\s|$)")
    return [line for line in joined.splitlines() if suite.search(line)]


def test_every_workflow_is_read():
    assert {p.name for p in WORKFLOWS} >= {"ci.yml", "latest-deps.yml", "nightly.yml"}


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_every_suite_run_turns_the_deadline_off(path):
    """Every run of the whole suite names a Hypothesis profile that has no
    per-example deadline; without one Hypothesis applies its 200 ms default."""
    commands = [c for run in _runs(_workflow(path.name)) for c in _suite_runs(run)]
    for command in commands:
        match = re.search(r"--hypothesis-profile (\w+)", command)
        assert match, f"{path.name}: {command}"
        assert settings.get_profile(match.group(1)).deadline is None, command


def test_every_make_suite_run_turns_the_deadline_off():
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    default = re.search(r"^HYPOTHESIS_PROFILE \?= (\w+)", text, re.M).group(1)
    commands = _suite_runs(text.replace("$(HYPOTHESIS_PROFILE)", default))
    assert len(commands) >= 3, commands  # test, test-py, test-lowest
    for command in commands:
        match = re.search(r"--hypothesis-profile (\w+)", command)
        assert match, command
        assert settings.get_profile(match.group(1)).deadline is None, command


def test_the_suite_runs_are_found():
    """Guards the two checks above: a command they miss passes vacuously."""
    ci = [c for run in _runs(_workflow("ci.yml")) for c in _suite_runs(run)]
    assert len(ci) >= 2  # the test matrix and min-versions
    assert _suite_runs("uv run --no-sync \\\n  pytest tests/ -p no:cacheprovider")
    assert not _suite_runs("uv run pytest tests/test_plugin.py -p no:cacheprovider")


def test_no_ci_job_or_step_may_fail_without_failing_ci():
    """`continue-on-error` reports a failed leg as a success to `ci-ok`, the
    one required check, so a failure there would block nothing."""
    for name, job in _workflow("ci.yml")["jobs"].items():
        assert "continue-on-error" not in job, name
        for step in job.get("steps", []):
            assert "continue-on-error" not in step, (name, step.get("name"))


def _needs(job: dict) -> list[str]:
    needs = job.get("needs", [])
    return [needs] if isinstance(needs, str) else needs


def _skipped_in_silence(jobs: dict) -> list[str]:
    """The jobs that GitHub skips, in a run that passes, because a job further
    up was skipped, though the job they wait for went ahead without it."""
    goes_ahead = re.compile(r"\b(always|cancelled|failure)\(\)")

    def past_a_skip(name: str) -> bool:
        job = jobs[name]
        ahead = _needs(job) and goes_ahead.search(str(job.get("if", "")))
        return bool(ahead) or any(map(past_a_skip, _needs(job)))

    return [
        name
        for name, job in jobs.items()
        if any(map(past_a_skip, _needs(job)))
        and not goes_ahead.search(str(job.get("if", "")))
    ]


@pytest.mark.parametrize("path", WORKFLOWS, ids=lambda p: p.name)
def test_no_job_is_skipped_for_one_that_the_job_before_it_did_without(path):
    """A job with no `always()` or `!cancelled()` in its `if` runs only when
    every job before it succeeded, not only those it `needs`. The docs site's
    `deploy` waited for a `build` that goes ahead when the daily check is
    skipped, as it is on a push, and so was skipped itself: for a month no push
    published the site, and each run passed."""
    assert _skipped_in_silence(yaml.safe_load(path.read_text("utf-8"))["jobs"]) == []


def test_a_job_skipped_in_silence_is_found():
    check = {"if": "github.event_name == 'schedule'"}
    build = {"needs": "check", "if": "${{ !cancelled() }}"}
    deploy = {"needs": ["build"]}
    jobs = {"check": check, "build": build, "deploy": deploy}
    assert _skipped_in_silence(jobs) == ["deploy"]
    jobs["announce"] = {"needs": "deploy", "if": "github.ref_name == 'main'"}
    assert _skipped_in_silence(jobs) == ["deploy", "announce"]
    told = "${{ !cancelled() && needs.build.result == 'success' }}"
    assert _skipped_in_silence({**jobs, "deploy": {**deploy, "if": told}}) == [
        "announce"
    ]
    assert _skipped_in_silence({"check": check, "build": {"needs": "check"}}) == []


def test_the_release_starts_its_notebook_refresh_unconditionally():
    """A release starts notebooks-refresh.yml at its tag. Behind a probe
    (`if gh workflow view ...`), any failure of the probe skipped the refresh
    without notice, and the release shipped stale notebook outputs. Run
    unconditionally, a failed dispatch fails the step (bash runs `-e`)."""
    runs = _runs(_workflow("release-tag.yml"))
    dispatches = [
        line
        for run in runs
        for line in run.splitlines()
        if "gh workflow run notebooks-refresh.yml" in line
    ]
    assert len(dispatches) == 1, runs
    # Not nested in an `if`, a loop or a `||`: at the script's top level.
    assert dispatches[0] == dispatches[0].lstrip(), dispatches
    assert "||" not in dispatches[0] and "&&" not in dispatches[0], dispatches


def _release_limits():
    spec = importlib.util.spec_from_file_location(
        "release", ROOT / "scripts" / "release.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.PR_BODY_LIMIT, module.RELEASE_BODY_LIMIT


def _notes_call(run: str) -> list[str]:
    """The arguments of the one `release.py notes` command in ``run``."""
    joined = re.sub(r"\\\n\s*", " ", run)
    (line,) = [x for x in joined.splitlines() if "release.py notes" in x]
    return shlex.split(line)


def _option(args: list[str], name: str) -> str:
    return args[args.index(name) + 1]


def test_release_notes_are_cut_to_what_github_accepts():
    """GitHub refuses a PR body over 65,536 characters and a Release body over
    125,000. The 0.22.0 notes ran to 137,879: Prepare release pushed the
    branch and failed to open the PR, and Tag and release would have pushed
    the tag, then failed to create the Release, so publish.yml never ran."""
    pr_limit, release_limit = _release_limits()
    steps = _workflow("release-prepare.yml")["jobs"]["prepare"]["steps"]
    (prepare,) = [s["run"] for s in steps if "release.py notes" in s.get("run", "")]
    (body,) = [s["run"] for s in steps if "gh pr create" in s.get("run", "")]
    args = _notes_call(prepare)
    # The body is the notes plus text the PR step writes: its script is longer
    # than that text, so this leaves room for it.
    assert int(_option(args, "--limit")) + len(body) <= pr_limit
    assert _option(args, "--full-notes-at").endswith(
        "/blob/release/$version/CHANGELOG.md"
    )

    (tag,) = _runs(_workflow("release-tag.yml"))
    args = _notes_call(tag)
    assert int(_option(args, "--limit")) <= release_limit
    assert _option(args, "--full-notes-at").endswith("/blob/v$version/CHANGELOG.md")
    # Cut before the tag is pushed: notes that cannot be posted must not leave
    # a tag with no Release behind them.
    assert tag.index("release.py notes") < tag.index("git push origin")


def test_prepare_release_refuses_a_branch_an_earlier_run_left():
    """A run that pushed its branch and then failed leaves the branch behind,
    and the next run's push of a new one is refused with a bare "rejected".
    The PR step checks for it first and says what to do."""
    steps = _workflow("release-prepare.yml")["jobs"]["prepare"]["steps"]
    (body,) = [s["run"] for s in steps if "gh pr create" in s.get("run", "")]
    check = body.index('git ls-remote --exit-code --heads origin "$branch"')
    assert check < body.index('git switch -c "$branch"') < body.index("git push")


def _commands(run: str) -> list[str]:
    """The lines of a `run:` script that are commands, stripped: no blank
    lines, no comments."""
    lines = (line.strip() for line in run.splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def test_a_workflow_that_opens_a_pr_pushes_its_branch_only_before_it():
    """GitHub holds the CI runs of each commit a workflow pushes to a PR it
    opened, and only the head's runs are approved: a push after `gh pr
    create` left the commit before it with held runs, which GitHub failed
    when the PR merged. The notebook refresh did this to number its
    changelog fragment (#549). So the branch is pushed before the PR opens,
    and nothing in that job pushes after."""
    opens = re.compile(r"(^|\$\()gh pr create\b")
    openers = []
    for path in WORKFLOWS:
        for name, job in _workflow(path.name)["jobs"].items():
            lines = [
                line
                for step in job.get("steps", [])
                for line in _commands(step.get("run", ""))
            ]
            created = [i for i, line in enumerate(lines) if opens.search(line)]
            if not created:
                continue
            openers.append(path.name)
            pushes = [i for i, line in enumerate(lines) if line.startswith("git push")]
            assert pushes, (path.name, name)
            assert max(pushes) < min(created), (path.name, name, lines)
    # The scan finds both workflows that open a PR.
    assert sorted(openers) == ["notebooks-refresh.yml", "release-prepare.yml"]


def test_the_release_numbers_the_notebook_refresh_fragment(tmp_path):
    """The refresh's fragment keeps its slug, since numbering it would take a
    push after the PR opened (above). The release numbers it instead, from
    the squash commit that added it, so the subject the refresh sets must end
    in the `(#N)` that scripts/release.py reads."""
    (run,) = [
        r for r in _runs(_workflow("notebooks-refresh.yml")) if "gh pr merge" in r
    ]
    joined = re.sub(r"\\\n\s*", " ", run)
    fragment = re.search(r': > "changes/([^"]+)"', joined)[1]
    subject = re.search(r'gh pr merge .*--subject "([^"]+)"', joined)[1]

    def render(text: str) -> str:
        return text.replace("$version", "0.0.1").replace("$number", "549")

    spec = importlib.util.spec_from_file_location(
        "release", ROOT / "scripts/release.py"
    )
    release = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(release)

    (tmp_path / "changes").mkdir()
    (tmp_path / "changes" / render(fragment)).write_text("", encoding="utf-8")
    for args in (
        ["init", "-q"],
        ["add", "changes"],
        ["commit", "-q", "-m", render(subject)],
    ):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )
    assert release.number_fragments(tmp_path) == [(render(fragment), "549.misc.md")]


def test_the_link_check_skips_settings_pages_and_badges_and_nothing_else():
    """A repository's settings pages answer 404 to anyone but its admins, the
    link check's token included, so the weekly check filed the one that
    RELEASING.md links as broken (#446). A shields.io badge answers 200 for
    a package or repository that does not exist, so the check can never
    find one broken, only time out while shields.io is slow (#524). It skips
    both, and no other link: not the pages the badges link to, nor another
    host's badge. Judged on URLs written here, not on the pages: a docs-only
    PR, which CI's test job skips, may change what they link."""
    steps = _workflow("link-check.yml")["jobs"]["links"]["steps"]
    (step,) = [s for s in steps if s.get("id") == "lychee"]
    args = shlex.split(step["with"]["args"])
    excludes = [re.compile(args[i + 1]) for i, a in enumerate(args) if a == "--exclude"]
    assert excludes
    for skipped in (
        "https://github.com/martinez-hub/mushin/settings/environments",
        "https://github.com/martinez-hub/mushin/settings",
        "https://github.com/someone/else/settings/secrets/actions",
        "https://img.shields.io/pypi/v/mushin-py.svg",
        "https://img.shields.io/github/v/release/martinez-hub/mushin?label=release",
        "https://img.shields.io/badge/License-MIT-yellow.svg",
    ):
        assert any(e.search(skipped) for e in excludes), skipped
    for kept in (
        "https://github.com/martinez-hub/mushin",
        "https://github.com/martinez-hub/mushin/blob/main/RELEASING.md",
        "https://github.com/martinez-hub/mushin/blob/main/settings/x.md",
        "https://github.com/martinez-hub/mushin/settings-guide",
        "https://github.com/settings/tokens",
        "https://example.org/a/b/settings/c",
        "https://pypi.org/project/mushin-py/",
        "https://github.com/martinez-hub/mushin/releases/latest",
        "https://github.com/martinez-hub/mushin/actions/workflows/ci.yml/badge.svg",
        "https://zenodo.org/badge/DOI/10.5281/zenodo.21436444.svg",
        "https://shields.io/badges",
        "https://example.org/?img.shields.io/",
    ):
        assert not any(e.search(kept) for e in excludes), kept


@cache
def _code_filter() -> list[str]:
    steps = _workflow("ci.yml")["jobs"]["changes"]["steps"]
    (step,) = [s for s in steps if s.get("id") == "filter"]
    return yaml.safe_load(step["with"]["filters"])["code"]


def _is_code(path: str) -> bool:
    return any(fnmatch.fnmatchcase(path, glob) for glob in _code_filter())


def test_what_the_suite_tests_counts_as_code():
    """A PR that changes only these must run the tests of them:
    tests/test_release_script.py loads scripts/release.py (which the release
    workflows run), tests/test_claude_hooks.py runs the Claude Code hooks,
    tests/test_release_metadata.py reads the README's BibTeX and
    CITATION.cff, and tests/test_dependency_floors.py reads the Makefile."""
    scripts = sorted(
        p.relative_to(ROOT).as_posix()
        for pattern in ("scripts/*", ".claude/*", ".claude/hooks/*")
        for p in ROOT.glob(pattern)
        if p.is_file()
    )
    assert "scripts/release.py" in scripts and ".claude/settings.json" in scripts
    for path in [*scripts, "README.md", "CITATION.cff", "Makefile"]:
        assert _is_code(path), path


def test_the_code_filter_is_read():
    """Guards the check above: the changelog is not code."""
    assert _is_code("src/mushin/workflows.py")
    assert not _is_code("CHANGELOG.md")


def test_every_full_leg_fails_where_pyyaml_lacks_libyaml():
    """Every leg installs PyYAML from a wheel, which bundles libyaml, so a leg
    without it built PyYAML from source and would skip its libyaml tests while
    staying green. The check runs on every leg (no `if:`), before the suite,
    and fails without libyaml; tests/test_no_libyaml.py covers the read
    without it instead."""
    steps = _workflow("ci.yml")["jobs"]["test-full"]["steps"]
    [check] = [s for s in steps if "__with_libyaml__" in s.get("run", "")]
    assert "if" not in check and "continue-on-error" not in check
    [suite] = [s for s in steps if s.get("name") == "Run tests"]
    assert _suite_runs(suite["run"])
    assert steps.index(check) < steps.index(suite)
    code = re.search(r'python -c "([^"]+)"', check["run"]).group(1)
    hidden = "import sys\nsys.modules['yaml._yaml'] = None\n"
    without = subprocess.run([sys.executable, "-c", hidden + code], check=False)
    assert without.returncode != 0


#: The one condition of a job that only a PR's depth has, and the one of a job
#: that only the full depth has. A job without either runs at both.
_PR_ONLY = (
    "needs.changes.outputs.code == 'true' && needs.changes.outputs.full != 'true'"
)
_FULL_ONLY = "needs.changes.outputs.full == 'true'"


def _command(step: dict) -> str:
    """A step's script as one line, each run of spaces as one."""
    return " ".join(step["run"].split())


def test_a_pr_runs_the_whole_suite_once_split_over_machines():
    """Each machine runs the share of its number out of as many as there are,
    so adding one to the matrix is all it takes, and no number is missing:
    tests/test_shards.py checks that the shares hold every test once."""
    job = _workflow("ci.yml")["jobs"]["test"]
    assert job["if"] == _PR_ONLY and job["runs-on"] == "ubuntu-24.04-arm"
    assert set(job["strategy"]["matrix"]) == {"share"}
    shares = job["strategy"]["matrix"]["share"]
    assert shares == list(range(1, len(shares) + 1))
    assert job["strategy"]["fail-fast"] is False
    command = _command(job["steps"][-1])
    assert _suite_runs(command) == [command]
    assert command.endswith(
        " -n logical --maxschedchunk 1"
        " --shard ${{ matrix.share }}/${{ strategy.job-total }}"
    )
    assert "--quick" not in command
    assert f"scripts/ci_env.sh {_newest_python()}" in _runs({"jobs": {"test": job}})[0]


def test_the_jobs_of_a_pr_fit_on_the_machines_github_runs_at_once():
    """That is 20 of the repository's jobs, two of them CodeQL's, which GitHub
    sets up itself. With 27 a share of the tests waited over a minute for a
    machine, and the PR for that share. The jobs left out here are over within
    some 20 seconds, or run only for a PR that touches what they test."""
    jobs = _workflow("ci.yml")["jobs"]
    short = {"changes", "changelog", "ci-ok"}
    for_some = {"notebook-prereqs", "launch-model", "slurm-cluster", "slurm-multinode"}
    at_once = 0
    for name in set(jobs) - short - for_some:
        job = jobs[name]
        # One that waits for another takes over its machine.
        if job.get("if") != _FULL_ONLY and job.get("needs", "changes") == "changes":
            at_once += len(job.get("strategy", {}).get("matrix", {}).get("share", [0]))
    assert at_once + 2 <= 20


def test_the_short_checks_run_one_after_the_other_whatever_the_last_one_found():
    jobs = _workflow("ci.yml")["jobs"]
    chain = ["lint", "core-only", "batteries-clean-install", "inspect-ai-adapter"]
    assert "needs" not in jobs["lint"] and "if" not in jobs["lint"]
    for before, job in zip(chain, chain[1:]):
        assert jobs[job]["needs"] == before
        assert jobs[job]["if"] == "${{ !cancelled() }}", job


def test_a_pr_runs_a_quick_case_of_each_test_where_it_does_not_run_them_all():
    """On Windows, at the floors and on Hydra's pre-release. At the full depth
    the last two run every case, and `test-full` runs Windows."""
    jobs = _workflow("ci.yml")["jobs"]
    windows = jobs["test-windows"]
    assert windows["runs-on"] == "windows-latest" and windows["if"] == _PR_ONLY
    shares = windows["strategy"]["matrix"]["share"]
    assert shares == list(range(1, len(shares) + 1))
    assert _command(windows["steps"][-1]).endswith(
        " --quick --shard ${{ matrix.share }}/${{ strategy.job-total }}"
    )
    quick_in_a_pr = re.compile(
        r"\$\{\{ needs\.changes\.outputs\.full != 'true' && '[^']*--quick' \|\| '([^']*)' \}\}"
    )
    for name in ("min-versions", "hydra-prerelease"):
        assert jobs[name]["if"] == "needs.changes.outputs.code == 'true'"
        depth = quick_in_a_pr.search(
            _command(_step(jobs[name]["steps"], name="Run tests"))
        )
        assert depth and "--quick" not in depth.group(1), name


def test_windows_installs_from_a_cache_on_the_checkouts_drive():
    """uv's own choice is on `C:`, from which it copies every file: 65 to 85
    seconds, against 10 to 17."""
    ci = _workflow("ci.yml")["jobs"]
    for job in ("test-windows", "test-full"):
        [sync] = [s for s in ci[job]["steps"] if "uv sync" in s.get("run", "")]
        assert sync["env"] == {"UV_CACHE_DIR": "${{ runner.temp }}/uv-cache"}, job


def test_the_full_depth_runs_every_supported_python_on_linux_and_windows():
    """As uv.lock has them: the PRs' Linux jobs install torch's CPU build."""
    job = _workflow("ci.yml")["jobs"]["test-full"]
    assert job["if"] == _FULL_ONLY
    assert job["strategy"]["matrix"] == {
        "os": ["ubuntu-latest", "windows-latest"],
        "python-version": ["3.11", "3.12", "3.13", "3.14", "3.15"],
    }
    commands = _runs({"jobs": {"test-full": job}})
    assert commands[0] == (
        "uv sync --extra eval --extra lightning --python ${{ matrix.python-version }}"
    )
    assert _suite_runs(commands[-1]) and commands[-1].endswith(" -n logical")


def test_the_full_depth_runs_every_job():
    """Each output a job's condition reads is true there, whatever changed."""
    workflow = _workflow("ci.yml")
    outputs = workflow["jobs"]["changes"]["outputs"]
    assert outputs["full"] == "${{ inputs.full == true }}"
    for name in set(outputs) - {"full"}:
        assert outputs[name] == (
            "${{ inputs.full == true || (steps.filter.outputs." + name + " == 'true'"
            " && steps.tested.outputs.tested != 'true') }}"
        ), name
    # YAML 1.1 reads the key `on` as true.
    for trigger in ("workflow_dispatch", "workflow_call"):
        asked = workflow[True][trigger]["inputs"]["full"]
        assert asked["type"] == "boolean" and asked["default"] is True


def test_the_nightly_run_has_the_full_depth():
    """With the permissions ci.yml's jobs ask for: a called workflow gets no
    more than its caller gives, and one that asks for more does not start."""
    full = _nightly()["jobs"]["full"]
    assert full["uses"] == "./.github/workflows/ci.yml"
    assert full["with"] == {"full": True}
    ci = _workflow("ci.yml")
    asked = [
        ci["permissions"],
        *(j.get("permissions", {}) for j in ci["jobs"].values()),
    ]
    assert full["permissions"] == {name: "read" for one in asked for name in one}
    assert {access for one in asked for access in one.values()} == {"read"}


def test_no_job_of_ci_waits_for_a_macos_runner():
    """GitHub is short of them, and a job that gets none is cancelled, which
    fails the run with no test failing: macos.yml runs the suite there."""
    assert "macos-latest" not in (ROOT / ".github/workflows/ci.yml").read_text("utf-8")


# What a push to main asks of GitHub (`gh api`), and what it answers.
_MERGED, _HEAD = "a" * 40, "b" * 40
_FAKE_API = """#!/usr/bin/env bash
case "$2" in
  "repos/owner/repo/pulls/7") body=$FAKE_PULL ;;
  "repos/owner/repo/git/commits/$FAKE_HEAD") body=$FAKE_COMMIT ;;
  "repos/owner/repo/commits/$FAKE_HEAD/check-runs?check_name=ci-ok") body=$FAKE_CHECKS ;;
  *) echo "unexpected: $*" >&2; exit 1 ;;
esac
[ -n "$body" ] || exit 1
jq -r "$4" <<< "$body"
"""


def _tested(tmp_path: Path, subject: str = "fix: a thing (#7)", **answers) -> bool:
    """Whether ci.yml, on a push of a commit with this subject, takes the files
    as tested by the PR's run. ``answers`` replace what GitHub says of it."""
    step = _step(_workflow("ci.yml")["jobs"]["changes"]["steps"], id="tested")
    assert step["if"] == "github.event_name == 'push'"
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "gh").write_text(_FAKE_API)
    (bin_dir / "git").write_text(
        '#!/bin/sh\ncase $1 in log) echo "$FAKE_SUBJECT" ;; rev-parse) echo tree ;; esac\n'
    )
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    checks = answers.pop("conclusions", ["success"])
    app = {"slug": "github-actions"}
    said = {
        "FAKE_PULL": {"merge_commit_sha": _MERGED, "head": {"sha": _HEAD}},
        "FAKE_COMMIT": {"tree": {"sha": "tree"}},
        "FAKE_CHECKS": {"check_runs": [{"app": app, "conclusion": c} for c in checks]},
        **answers,
    }
    output = tmp_path / "output"
    output.write_text("")
    done = subprocess.run(
        [shutil.which("bash") or "bash", "-eo", "pipefail", "-c", step["run"]],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GITHUB_REPOSITORY": "owner/repo",
            "GITHUB_SHA": _MERGED,
            "GITHUB_OUTPUT": str(output),
            "FAKE_SUBJECT": subject,
            "FAKE_HEAD": _HEAD,
            **{k: v if v == "" else json.dumps(v) for k, v in said.items()},
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return output.read_text() == "tested=true\n"


_needs_bash_and_jq = pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("jq"),
    reason="the steps run in Linux's bash; the fake gh filters with jq",
)


@_needs_bash_and_jq
def test_a_merge_of_what_its_prs_run_tested_is_not_tested_again(tmp_path):
    assert _tested(tmp_path)


@_needs_bash_and_jq
@pytest.mark.parametrize(
    "case",
    [
        {"subject": "fix: pushed to main"},
        {"subject": "fix: the bug of (#7) again"},
        {"FAKE_PULL": {"merge_commit_sha": "c" * 40, "head": {"sha": _HEAD}}},
        {"FAKE_COMMIT": {"tree": {"sha": "another"}}},
        {"conclusions": ["failure"]},
        {"conclusions": ["success", "failure"]},
        {"conclusions": []},
        {"conclusions": [None]},
        {"FAKE_PULL": ""},
        {"FAKE_COMMIT": ""},
        {"FAKE_CHECKS": ""},
    ],
    ids=[
        "no-pr",
        "names-a-pr",
        "another-merge",
        "behind-main",
        "failed",
        "failed-once",
        "never-ran",
        "running",
        "no-pull",
        "no-commit",
        "no-checks",
    ],
)
def test_any_other_push_is_tested(tmp_path, case):
    """Whatever GitHub does not answer, too: the step then says nothing."""
    assert not _tested(tmp_path, **case)


def test_every_job_runs_on_a_machine_that_is_free():
    """GitHub charges a public repository nothing for its standard runners,
    these among them, and bills every larger one by the minute."""
    free = {"ubuntu-latest", "ubuntu-24.04", "ubuntu-24.04-arm"}
    free |= {"windows-latest", "macos-latest"}
    used = set()
    for path in sorted((ROOT / ".github/workflows").glob("*.yml")):
        for name, job in _workflow(path.name)["jobs"].items():
            if "uses" in job:  # another workflow, whose jobs are read there
                continue
            label = job["runs-on"]
            if label.startswith("${{"):
                assert label == "${{ matrix.os }}", (path.name, name)
                matrix = job["strategy"]["matrix"]
                legs = matrix.get("include") or [{"os": os} for os in matrix["os"]]
                used |= {leg["os"] for leg in legs}
            else:
                used.add(label)
    assert used <= free and len(used) > 1


def test_a_push_runs_ci_only_on_main():
    """What makes a push mean a merge, whose PR ran CI."""
    # YAML 1.1 reads the key `on` as true.
    assert _workflow("ci.yml")[True]["push"] == {"branches": ["main"]}


def test_macos_runs_daily_on_the_oldest_and_newest_python_apart_from_ci():
    """In a workflow of its own, which no push or PR triggers: main's CI badge
    is ci.yml's, and a job no runner took leaves its whole run cancelled."""
    macos = _workflow("macos.yml")
    # YAML 1.1 reads the key `on` as true.
    assert set(macos[True]) == {"schedule", "workflow_dispatch"}
    [schedule] = macos[True]["schedule"]
    minute, hour, *days = schedule["cron"].split()
    assert minute.isdigit() and hour.isdigit() and days == ["*", "*", "*"]
    [job] = macos["jobs"].values()
    assert job["runs-on"] == "macos-latest"
    assert job["strategy"]["fail-fast"] is False
    assert [leg["python-version"] for leg in _matrix_legs(job)] == [
        _oldest_python(),
        _newest_python(),
    ]
    # What a hang leaves time to report is the step's timeout, not the job's.
    assert "timeout-minutes" not in job
    assert _step(job["steps"], name="Run tests")["timeout-minutes"] < 360


def test_the_daily_macos_job_runs_what_a_full_ci_leg_does():
    """Its steps, up to the ones that file and close its issue, are those of
    ci.yml's `test-full`, but for the two on the Python only macOS has, and
    where uv's cache is, which is for Windows."""

    def kept(step: dict) -> dict:
        own = ("timeout-minutes", "with", "env")
        return {k: v for k, v in step.items() if k not in own}

    ci = [kept(s) for s in _workflow("ci.yml")["jobs"]["test-full"]["steps"]]
    daily = _workflow("macos.yml")["jobs"]["test"]["steps"]
    own = {"Use uv's own Python", "Check that the Python looks names up at once"}
    same = [kept(s) for s in daily if s.get("name") not in own]
    assert same[: len(ci)] == ci
    assert [s["if"] for s in same[len(ci) :]] == ["failure()", "success()"]
    assert not any("if" in s or "continue-on-error" in s for s in same[: len(ci)])


_LOOKUP_CHECK = "scripts/check_name_lookups.py"


def test_macos_legs_run_on_uvs_own_python_and_check_it():
    """The python.org build a macOS runner installs waits 35 s on each lookup
    of the machine's name or a loopback address there, and torch.distributed
    makes several as each process group forms: the DDP tests took 110 minutes
    a leg on it. Every macOS leg runs on uv's own Python instead, set before
    the environment is made, and checks the Python it got before the suite."""
    steps = _workflow("macos.yml")["jobs"]["test"]["steps"]
    names = [s.get("name") for s in steps]
    use = steps[names.index("Use uv's own Python")]
    check = steps[names.index("Check that the Python looks names up at once")]
    sync = next(
        i for i, s in enumerate(steps) if s.get("run", "").startswith("uv sync")
    )
    assert not any("if" in s for s in (use, check))
    assert use["run"] == 'echo "UV_PYTHON_PREFERENCE=only-managed" >> "$GITHUB_ENV"'
    assert names.index("Use uv's own Python") < sync < names.index(check["name"])
    assert names.index(check["name"]) < names.index("Run tests")
    # The check runs the synced environment's Python, the one the suite runs
    # on, not the runner's python3.
    assert check["run"] == f"uv run --no-sync python {_LOOKUP_CHECK}"
    assert not any("continue-on-error" in s for s in (use, check))


@pytest.mark.parametrize(
    ("clock", "fails_on"),
    [
        ([0.0, 0.1, 0.0, 0.1], None),
        ([0.0, 35.0], "the machine's name"),
        ([0.0, 0.1, 0.0, 35.0], "127.0.0.1"),
    ],
    ids=["fast", "slow-own-name", "slow-loopback"],
)
def test_the_macos_lookup_check_fails_a_slow_lookup(clock, fails_on):
    # The lookups are stood in for, and the clock says how long each took.
    stand_in = (
        "import socket, time\n"
        "socket.getaddrinfo = lambda *args: []\n"
        "socket.getnameinfo = lambda *args: ('localhost', '0')\n"
        f"_clock = iter({clock!r})\n"
        "time.monotonic = lambda: next(_clock)\n"
    )
    run = subprocess.run(
        [sys.executable, "-c", stand_in + (ROOT / _LOOKUP_CHECK).read_text("utf-8")],
        capture_output=True,
        text=True,
    )
    if fails_on is None:
        assert run.returncode == 0, run.stderr
    else:
        assert run.returncode == 1, run.stdout + run.stderr
        assert f"Looking up {fails_on} took 35 s" in run.stderr
        assert "`Use uv's own Python`" in run.stderr


# --- the shuffled order, and the nightly runs ---------------------------------


def _pythons() -> list[str]:
    """The Pythons the full depth runs, oldest first."""
    versions = _workflow("ci.yml")["jobs"]["test-full"]["strategy"]["matrix"][
        "python-version"
    ]
    return sorted(versions, key=lambda v: tuple(int(n) for n in v.split(".")))


def _newest_python() -> str:
    return _pythons()[-1]


def _oldest_python() -> str:
    project = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))["project"]
    oldest = project["requires-python"].removeprefix(">=")
    assert oldest == _pythons()[0]
    return oldest


def _step(steps: list[dict], **match) -> dict:
    [step] = [s for s in steps if all(s.get(k) == v for k, v in match.items())]
    return step


def _uploads(steps: list[dict], path: str) -> list[dict]:
    return [
        s
        for s in steps
        if s.get("uses", "").startswith("actions/upload-artifact@")
        and s["with"]["path"] == path
    ]


def _pytest_args(command: str) -> str:
    """A command's pytest arguments, from `pytest tests/` to a redirection."""
    return command[command.index("pytest tests/") :].split(" 2>&1")[0].strip()


def _extras(command: str) -> set[str]:
    return set(re.findall(r"--extra (\S+)", command))


@cache
def _nightly() -> dict:
    return _workflow("nightly.yml")


def test_the_nightly_workflow_runs_each_night_and_on_demand():
    on = _nightly()[True]  # YAML 1.1 reads the `on` key as a boolean
    [schedule] = on["schedule"]
    assert len(schedule["cron"].split()) == 5
    assert "workflow_dispatch" in on


def test_the_nightly_jobs_write_nothing_but_the_reports_issues():
    assert _nightly()["permissions"] == {"contents": "read"}
    jobs = _nightly()["jobs"]
    assert "permissions" not in jobs["random-order"]
    assert "permissions" not in jobs["properties"]
    # `actions`: the names of the full run's jobs that failed.
    assert jobs["report"]["permissions"] == {"actions": "read", "issues": "write"}


def test_the_nightly_shuffled_run_draws_a_fresh_seed_and_prints_it():
    """Across modules (`global`), serially (the seed then names the order
    the tests ran in), with a seed drawn each night, not from the commit.
    Its report's reproduce command is the run's own, with that seed."""
    job = _nightly()["jobs"]["random-order"]
    steps = job["steps"]
    order = _step(steps, id="order")
    assert "secrets.randbelow" in order["run"]
    assert "--random-order-bucket=global --random-order-seed=$seed" in order["run"]
    assert 'echo "Test order: $args"' in order["run"]
    [suite] = _suite_runs(_step(steps, id="tests")["run"])
    assert "${{ steps.order.outputs.args }}" in suite
    assert " -n " not in suite
    assert "--hypothesis-profile fast" in suite
    assert "--check-allowances" in suite  # the whole suite runs here
    report = _step(steps, name="Write the failure report")
    assert report["if"] == "failure()"
    assert report["env"]["KIND"] == "random-order"
    reproduce = report["env"]["REPRODUCE"]
    assert reproduce.startswith("CI=true uv run ")
    assert _pytest_args(reproduce) == _pytest_args(suite)
    sync = _step(steps, name="Sync environment (Python 3.15)")
    assert _extras(reproduce) == _extras(sync["run"])
    assert "3.15" == _newest_python()


def test_the_nightly_property_run():
    """The fixed order, one worker per logical CPU (`-n auto` counts
    physical cores, half of a GitHub runner's), under the `nightly` profile,
    on the oldest and newest Python and on Windows, within four hours; the
    suite step's own timeout ends it in time for the report and the
    database."""
    job = _nightly()["jobs"]["properties"]
    assert job["timeout-minutes"] == 240
    legs = {
        (leg["os"], leg["python-version"])
        for leg in job["strategy"]["matrix"]["include"]
    }
    newest = _newest_python()
    assert legs == {
        ("ubuntu-latest", "3.11"),
        ("ubuntu-latest", newest),
        ("windows-latest", newest),
    }
    tests = _step(job["steps"], id="tests")
    [suite] = _suite_runs(tests["run"])
    assert "--hypothesis-profile nightly" in suite and " -n logical " in suite
    # The slowest single property bounds the run: its time is printed.
    assert "--durations=25" in suite
    assert "random-order" not in suite
    # A run-wide seed would turn the example database off.
    assert "--hypothesis-seed" not in suite
    assert tests["shell"] == "bash" and suite.endswith("| tee pytest.log")
    assert tests["timeout-minutes"] < job["timeout-minutes"]
    report = _step(job["steps"], name="Write the failure report")
    assert report["if"] == "failure()"
    assert report["env"]["KIND"] == "properties"
    assert _pytest_args(report["env"]["REPRODUCE"]) == _pytest_args(suite)


def test_the_nightly_profile():
    """Many examples, no deadline, a fresh draw, the blob printed, and a
    database, under CI too: there Hypothesis loads its built-in `ci`
    profile, which derandomizes and has no database, and a profile
    registered without a parent would inherit both."""
    from hypothesis.database import DirectoryBasedExampleDatabase

    nightly = settings.get_profile("nightly")
    # Sized to the measured runs (tests/conftest.py): 1000 took 197 minutes
    # on 3.15 and ran past the 225-minute step limit on 3.11, and so did 400
    # on 3.11 once the suite had grown, on two workers.
    assert nightly.max_examples == 300
    assert nightly.deadline is None
    assert nightly.derandomize is False
    assert nightly.print_blob is True
    assert isinstance(nightly.database, DirectoryBasedExampleDatabase)


def test_the_nightly_property_run_keeps_its_example_database():
    """Restored from the newest earlier night of the same job, OS and
    Python, saved after the tests even when they fail (actions/cache's own
    post step saves only on success), and uploaded with a failure."""
    steps = _nightly()["jobs"]["properties"]["steps"]
    restore = _step(steps, uses="actions/cache/restore@v6")
    save = _step(steps, uses="actions/cache/save@v6")
    tests = _step(steps, id="tests")
    assert steps.index(restore) < steps.index(tests) < steps.index(save)
    assert save["if"] == "${{ !cancelled() }}"
    key = restore["with"]["key"]
    assert save["with"]["key"] == key
    for part in ("github.job", "runner.os", "matrix.python-version", "github.run_id"):
        assert "${{ " + part + " }}" in key, part
    prefix = restore["with"]["restore-keys"].strip()
    assert key.startswith(prefix) and "run_id" not in prefix
    assert restore["with"]["path"] == save["with"]["path"] == ".hypothesis/examples"
    [upload] = _uploads(steps, ".hypothesis/examples")
    assert upload["if"] == "failure()" and upload["with"]["include-hidden-files"]
    report = _step(steps, name="Write the failure report")
    assert report["env"]["DATABASE"] == upload["with"]["name"]


def test_the_nightly_report_files_one_issue_per_kind():
    """After every job, whatever they did: an issue per failing kind under
    its own label, from the reports the failing legs upload (the full run's
    from the names of its jobs that failed), and the full and properties
    kinds' closed when they passed
    (`test_a_passing_night_closes_what_it_answers`)."""
    jobs = _nightly()["jobs"]
    report = jobs["report"]
    assert set(report["needs"]) == {"full", "random-order", "properties"}
    assert report["if"] == "${{ !cancelled() }}"
    download = _step(report["steps"], uses="actions/download-artifact@v8")
    # A night that passes uploads no report: nothing to download.
    assert download["if"] == "${{ contains(needs.*.result, 'failure') }}"
    assert download["with"] == {
        "pattern": "nightly-report-*",
        "merge-multiple": True,
        "path": "nightly-report",
    }
    for name in ("random-order", "properties"):
        [upload] = _uploads(jobs[name]["steps"], "nightly-report/")
        assert upload["if"] == "failure()"
        assert upload["with"]["name"].startswith("nightly-report-")
    [issues] = [s for s in report["steps"] if "gh issue" in s.get("run", "")]
    env = issues["env"]
    assert env["FULL"] == "${{ needs.full.result }}"
    assert env["RANDOM_ORDER"] == "${{ needs.random-order.result }}"
    assert env["PROPERTIES"] == "${{ needs.properties.result }}"
    assert env["GH_TOKEN"] == "${{ github.token }}"
    assert env["GH_REPO"] == "${{ github.repository }}"
    assert env["RUN_URL"].endswith("/actions/runs/${{ github.run_id }}")
    calls = re.findall(r'^file (\S+) "\$(\w+)" (\S+) \\$', issues["run"], re.M)
    assert calls == [
        ("full", "FULL", "nightly-full"),
        ("random-order", "RANDOM_ORDER", "nightly-random-order"),
        ("properties", "PROPERTIES", "nightly-properties"),
    ]
    assert 'nightly-report/"$1"--*.md' in issues["run"]


#: The workflows that file an issue when a scheduled run fails, each with
#: the job that files it.
_FILERS = {
    "latest-deps.yml": "latest",
    "advisories.yml": "audit",
    "link-check.yml": "links",
    "macos.yml": "test",
}


def _matrix_legs(job: dict) -> list[dict]:
    return job.get("strategy", {}).get("matrix", {}).get("include", [{}])


def _resolved(value: str, leg: dict) -> str:
    """``value`` with a matrix leg's `${{ matrix.x }}` filled in."""
    return re.sub(r"\$\{\{ matrix\.([\w-]+) \}\}", lambda m: str(leg[m[1]]), value)


def _filed_and_closed() -> list[tuple[str, dict, dict, dict]]:
    """(workflow, matrix leg, filing step, closing step) per issue a
    workflow files and closes on its own."""
    found = []
    for name, job_name in _FILERS.items():
        job = _workflow(name)["jobs"][job_name]
        [filer] = [s for s in job["steps"] if "gh issue create" in s.get("run", "")]
        [closer] = [s for s in job["steps"] if "gh issue close" in s.get("run", "")]
        found += [(name, leg, filer, closer) for leg in _matrix_legs(job)]
    return found


def _filed_title(filer: dict, leg: dict) -> str:
    [title] = re.findall(r'gh issue create --title "([^"]+)"', filer["run"])
    return _resolved(filer["env"]["TITLE"], leg) if title == "$TITLE" else title


def _filed_label(filer: dict, leg: dict) -> str:
    [label] = re.findall(r"gh label create (\S+)", filer["run"])
    return _resolved(filer["env"]["LABEL"], leg) if label == '"$LABEL"' else label


@pytest.mark.parametrize(
    "name, leg, filer, closer",
    _filed_and_closed(),
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_each_issue_a_run_files_a_passing_run_closes(name, leg, filer, closer):
    """Under the label and title the failing run filed it with, as the
    job's last step, once every step before it passed: #508, #509 and #511
    sat open for days after their runs passed again."""
    steps = _workflow(name)["jobs"][_FILERS[name]]["steps"]
    assert steps[-1] is closer and steps.index(filer) < steps.index(closer)
    assert closer["if"] == "success()"
    env = {k: _resolved(str(v), leg) for k, v in closer["env"].items()}
    assert env["LABEL"] == _filed_label(filer, leg)
    assert env["TITLE"] == _filed_title(filer, leg)


def test_the_nightly_report_closes_every_issue_but_the_shuffled_runs():
    """A full run that passes ran the tests that failed, and a night whose
    properties pass the saved failing examples first, so each answers its
    kind's issue; a shuffled run that passes ran another order than the one
    that failed, so it answers nothing."""
    [issues] = [
        s
        for s in _nightly()["jobs"]["report"]["steps"]
        if "gh issue" in s.get("run", "")
    ]
    filed = dict(
        re.findall(r'^file \S+ "\$\w+" (\S+) \\\n\s+"([^"]+)"', issues["run"], re.M)
    )
    closed = re.findall(r'^close "\$(\w+)" (\S+) \\\n\s+"([^"]+)"', issues["run"], re.M)
    assert closed == [
        ("FULL", "nightly-full", filed["nightly-full"]),
        ("PROPERTIES", "nightly-properties", filed["nightly-properties"]),
    ]


_FAKE_GH = """#!/usr/bin/env bash
# `gh`, as far as the closing steps use it: `gh api URL --jq FILTER` runs the
# canned response for URL through the step's own filter; the rest is logged.
printf '%s\\n' "$*" >> "$GH_LOG"
if [ "$1" = api ]; then
  case "$2" in
    "repos/$GH_REPO") body=$FAKE_REPO ;;
    "repos/$GH_REPO/issues?"*) body=$FAKE_ISSUES ;;
    "repos/$GH_REPO/actions/runs/7/jobs?"*) body=$FAKE_JOBS ;;
    *) echo "unexpected: $*" >&2; exit 1 ;;
  esac
  [ "$3" = --jq ] || { echo "no --jq: $*" >&2; exit 1; }
  jq -r "$4" <<< "$body"
elif [ "$1 $2" = "issue list" ]; then
  :
fi
"""


def _open_issues(title: str) -> list[dict]:
    bot = {"login": "github-actions[bot]"}
    return [
        {"number": 1, "title": title, "user": bot},
        {"number": 2, "title": title, "user": {"login": "someone"}},
        {"number": 3, "title": f"{title} (2)", "user": bot},
        {"number": 4, "title": title, "user": bot, "pull_request": {"url": "x"}},
        {"number": 5, "title": title, "user": bot},
    ]


def _nights_jobs() -> list[dict]:
    """A night's jobs as GitHub lists them while the report runs: a called
    workflow's under the name of the job that calls it."""
    conclusions = {
        "full / lint": "success",
        "full / test-full (windows-latest, 3.12)": "failure",
        "full / changelog": "skipped",
        "random-order (ubuntu-latest, 3.15)": "failure",
        "report": None,
    }
    return [
        {"name": name, "conclusion": conclusion, "html_url": f"https://jobs/{n}"}
        for n, (name, conclusion) in enumerate(conclusions.items())
    ]


def _run_closing(tmp_path: Path, script: str, env: dict, title: str, ref: str):
    """Runs ``script`` as a step would, against the fake `gh`: on ``ref``,
    with the open issues of `_open_issues`. Returns the calls it made."""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    gh = bin_dir / "gh"
    gh.write_text(_FAKE_GH)
    gh.chmod(0o755)
    log = tmp_path / "gh.log"
    log.write_text("")
    done = subprocess.run(
        [
            shutil.which("bash") or "bash",
            "--noprofile",
            "--norc",
            "-eo",
            "pipefail",
            "-c",
            script,
        ],
        env={
            **os.environ,
            "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
            "GH_LOG": str(log),
            "GH_REPO": "owner/repo",
            "GITHUB_REF_NAME": ref,
            "RUN_URL": "https://github.com/owner/repo/actions/runs/7",
            "FAKE_REPO": json.dumps({"default_branch": "main"}),
            "FAKE_ISSUES": json.dumps(_open_issues(title)),
            "FAKE_JOBS": json.dumps({"jobs": _nights_jobs()}),
            **env,
        },
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    return log.read_text().splitlines()


def _closed(calls: list[str]) -> list[str]:
    return [c.split()[2] for c in calls if c.startswith("issue close ")]


@_needs_bash_and_jq
@pytest.mark.parametrize(
    "name, leg, filer, closer",
    _filed_and_closed(),
    ids=lambda v: v if isinstance(v, str) else None,
)
@pytest.mark.parametrize("ref", ["main", "a-branch"])
def test_a_passing_run_closes_its_own_issue(tmp_path, name, leg, filer, closer, ref):
    """On the default branch, every open issue the workflow filed: its
    label, its title, the bot its author. Not an issue a person filed under
    that label, nor another title, nor a pull request; and nothing from a
    run on a branch, which says nothing about the default one."""
    env = {
        k: _resolved(str(v), leg)
        for k, v in closer["env"].items()
        if k in ("LABEL", "TITLE", "PASSED")
    }
    calls = _run_closing(tmp_path, closer["run"], env, env["TITLE"], ref)
    if ref != "main":
        assert _closed(calls) == []
        assert not any("/issues?" in c for c in calls), calls
        return
    [listing] = [c for c in calls if "/issues?" in c]
    assert "state=open" in listing and f"labels={env['LABEL']}&" in listing
    assert _closed(calls) == ["1", "5"]
    closing = [c for c in calls if c.startswith("issue close ")]
    assert all("--reason completed" in c for c in closing)
    assert all(env["PASSED"] in c and "/actions/runs/7" in c for c in closing)


@_needs_bash_and_jq
@pytest.mark.parametrize(
    "result, closes", [("success", True), ("failure", False), ("skipped", False)]
)
@pytest.mark.parametrize("random_order", ["success", "failure"])
@pytest.mark.parametrize(
    "kind, title",
    [
        ("FULL", "The full CI run fails on main"),
        ("PROPERTIES", "A property fails under the nightly Hypothesis profile"),
    ],
)
def test_a_passing_night_closes_what_it_answers(
    tmp_path, kind, title, random_order, result, closes
):
    """Through the report job's own script, every kind's result given. The
    fake `gh` has the title's issues under any label, so only one kind may
    pass at a time."""
    calls = _run_closing(
        tmp_path, _report_script(), _night(kind, result, random_order), title, "main"
    )
    assert _closed(calls) == (["1", "5"] if closes else [])
    assert not any("labels=nightly-random-order" in c for c in calls), calls


@_needs_bash_and_jq
def test_the_full_runs_issue_names_its_jobs_that_failed(tmp_path):
    night = _night("FULL", "failure")
    calls = _run_closing(tmp_path, _report_script(), night, "a title", "main")
    logged = "\n".join(calls)
    [created] = re.findall(r"^issue create .*", logged, re.M)
    assert "--label nightly-full" in created
    named = re.findall(r"^- \[(.+)\]\((.+)\): (.+)$", logged, re.M)
    assert named == [
        ("full / test-full (windows-latest, 3.12)", "https://jobs/1", "failure")
    ]


def _report_script() -> str:
    steps = _nightly()["jobs"]["report"]["steps"]
    [script] = [s["run"] for s in steps if "gh issue" in s.get("run", "")]
    return script


def _night(kind: str, result: str, random_order: str = "success") -> dict[str, str]:
    """The report step's results: ``kind``'s, and "skipped" for the others."""
    others = {"FULL": "skipped", "PROPERTIES": "skipped", "GITHUB_RUN_ID": "7"}
    return {**others, "RANDOM_ORDER": random_order, kind: result}


def _nightly_report():
    spec = importlib.util.spec_from_file_location(
        "nightly_report", ROOT / "scripts" / "nightly_report.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_FAILING_PROPERTY = """
from hypothesis import given, settings, strategies as st


@settings(print_blob=True, database=None, derandomize=True)
@given(st.integers())
def test_small(x):
    assert x < 10


@settings(print_blob=True, database=None, derandomize=True)
@given(st.text())
def test_short(s):
    assert len(s) < 2
"""


@pytest.mark.parametrize("ci", [True, False], ids=["ci", "not-ci"])
def test_the_nightly_report_holds_what_reproduces_each_failure(
    pytester, monkeypatch, ci
):
    """Run on what Hypothesis and pytest print for real (under xdist, as
    the property legs run), the report has the commit, the run, the
    reproduce command, the failing tests, and each `@reproduce_failure`
    line once, with its test. Under CI, pytest 7.4 and later repeat each
    failure's message whole in the short summary, the decorator included
    (the next test pins that case whatever pytest is installed)."""
    for name in ("CI", "BUILD_NUMBER"):  # what pytest reads to tell CI
        monkeypatch.delenv(name, raising=False)
    if ci:
        monkeypatch.setenv("CI", "true")
    pytester.makepyfile(test_props=_FAILING_PROPERTY)
    log = "\n".join(
        pytester.runpytest_subprocess("-p", "no:cacheprovider", "-n", "2").outlines
    )
    nightly_report = _nightly_report()
    text = nightly_report.report(
        log,
        leg="properties (ubuntu-latest, Python 3.11)",
        commit="0123abcd",
        run_url="https://github.invalid/runs/1",
        reproduce="uv run pytest tests/ --hypothesis-profile nightly",
        database="hypothesis-db-Linux-py3.11",
    )
    for part in (
        "0123abcd",
        "https://github.invalid/runs/1",
        "uv run pytest tests/ --hypothesis-profile nightly",
        "`hypothesis-db-Linux-py3.11`",
        "FAILED test_props.py::test_small",
        "FAILED test_props.py::test_short",
    ):
        assert part in text, part
    blobs = nightly_report.reproduce_failures(log)
    assert sorted(b.split(":")[0] for b in blobs) == ["test_short", "test_small"], log
    for blob in blobs:
        assert blob.split(": ", 1)[1].startswith("@reproduce_failure(")
        assert blob in text
    assert "did not finish" not in text and "before the tests ran" not in text


def test_a_decorator_the_summary_repeats_is_named_once_with_its_test():
    log = textwrap.dedent(
        """\
        ________________________________ test_a ________________________________
        E       You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'AAA=') as a decorator on your test function
        ________________________________ test_b ________________________________
        E       You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'BBB=') as a decorator on your test function
        =========================== short test summary info ============================
        FAILED t.py::test_a - assert 10 < 10
        You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'AAA=') as a decorator on your test function
        FAILED t.py::test_b[x] - assert 2 < 2
        You can reproduce this test case by temporarily adding @reproduce_failure('6.1', b'BBB=') as a decorator on your test function
        ========================= 2 failed in 1.00s =========================
        """
    )
    assert _nightly_report().reproduce_failures(log) == [
        "test_a: @reproduce_failure('6.1', b'AAA=')",
        "test_b: @reproduce_failure('6.1', b'BBB=')",
    ]


def test_the_nightly_report_names_the_stale_allowances(pytester):
    """From the leak guard's own output: its stale-allowance section, run for
    real with --check-allowances on an allowance nothing makes."""
    tests = pytester.mkdir("tests")
    (tests / "conftest.py").write_text(
        f"import sys\nsys.path.insert(0, {str(ROOT / 'tests')!r})\n"
        "pytest_plugins = ['_global_state']\n"
        "import _global_state as guard\n"
        "guard.ENVIRON_SET_ALLOWED['MUSHIN_REPORT_STALE'] = guard.Allowed(\n"
        "    'nothing sets it', ('json',)\n"
        ")\n",
        encoding="utf-8",
    )
    (tests / "test_one.py").write_text(
        "import json  # noqa: F401\ndef test_one():\n    pass\n", encoding="utf-8"
    )
    result = pytester.runpytest_subprocess(
        "-p", "no:cacheprovider", "--check-allowances", "tests"
    )
    log = "\n".join(result.outlines)
    stale = _nightly_report().stale_allowances(log)
    assert "os.environ (set where unset): MUSHIN_REPORT_STALE" in stale, log
    text = _nightly_report().report(
        log, leg="l", commit="c", run_url="u", reproduce="r"
    )
    assert "os.environ (set where unset): MUSHIN_REPORT_STALE" in text
    assert "did not finish" not in text


def test_the_nightly_report_says_when_pytest_did_not_finish():
    nightly_report = _nightly_report()
    kwargs = dict(leg="leg", commit="c", run_url="u", reproduce="r")
    unfinished = nightly_report.report("tests/test_a.py ....", **kwargs)
    assert "pytest did not finish" in unfinished
    assert "before the tests ran" in nightly_report.report(None, **kwargs)


def test_the_nightly_report_is_written_where_the_report_job_reads_it(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "pytest.log").write_text("FAILED tests/test_a.py::test_x\n")
    for name, value in {
        "KIND": "properties",
        "LEG": "properties (windows-latest, Python 3.15)",
        "RUN_URL": "u",
        "REPRODUCE": "r",
        "GITHUB_SHA": "c",
    }.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("DATABASE", raising=False)
    _nightly_report().main()
    written = sorted(p.name for p in (tmp_path / "nightly-report").iterdir())
    stem = "properties--properties-windows-latest-Python-3.15"
    assert written == [f"{stem}.log", f"{stem}.md"]
    assert fnmatch.fnmatch(f"{stem}.md", "properties--*.md")


# --- the Hydra pre-release job ------------------------------------------------
#
# A PR that broke the suite on Hydra's 1.4 pre-release passed every CI leg,
# since only the daily latest-deps.yml installed it, on main: the breakage
# surfaced after the merge. CI's `hydra-prerelease` job runs the suite on
# every code PR with a pinned pre-release installed over the lock and Hydra's
# deprecations raised as errors.


@cache
def _hydra_job() -> dict:
    return _workflow("ci.yml")["jobs"]["hydra-prerelease"]


def _pins() -> list[Requirement]:
    return [Requirement(pin) for pin in _hydra_job()["env"]["HYDRA_PRERELEASE"].split()]


def _pinned(req: Requirement) -> str:
    [spec] = req.specifier
    return spec.version


def test_every_ci_job_is_required():
    """`ci-ok` is the one required check: a job it does not need can fail
    without blocking a merge. It runs whatever happened to them."""
    jobs = _workflow("ci.yml")["jobs"]
    assert jobs["ci-ok"]["if"] == "always()"
    assert set(jobs["ci-ok"]["needs"]) == set(jobs) - {"ci-ok"}
    assert "hydra-prerelease" in jobs["ci-ok"]["needs"]


def test_the_slurm_cluster_tests_run_in_their_job_and_only_there():
    """addopts deselects the tests marked `slurm_cluster`, which need a
    SLURM cluster, so the `slurm-cluster` job is the one place they run, on
    every PR that touches what they test and in every full run: it starts the
    cluster, runs the tests that share it on several workers, then the
    `slurm_exclusive` ones, which preempt or down the node, on one."""
    ini = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    addopts = ini["tool"]["pytest"]["ini_options"]["addopts"]
    assert re.search(r"-m '[^']*not slurm_cluster\b", addopts)
    marked = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_*.py")
        if path.name != Path(__file__).name
        and "pytest.mark.slurm_cluster" in path.read_text("utf-8")
    )
    assert marked == ["tests/test_slurm_cluster.py"]
    job = _workflow("ci.yml")["jobs"]["slurm-cluster"]
    assert job["needs"] == "changes"
    assert job["if"] == "needs.changes.outputs.slurm == 'true'"
    runs = [re.sub(r"\\\n\s*", " ", step.get("run", "")) for step in job["steps"]]
    [start] = [i for i, run in enumerate(runs) if "tests/slurm_cluster/start.sh" in run]
    [shared] = [
        i
        for i, run in enumerate(runs)
        if '-m "slurm_cluster and not slurm_exclusive"' in run
    ]
    [alone] = [i for i, run in enumerate(runs) if "-m slurm_exclusive" in run]
    assert start < shared < alone
    for i in (shared, alone):
        assert "pytest tests/test_slurm_cluster.py " in runs[i]
    assert " -n " in runs[shared] and " -n " not in runs[alone]


def test_the_multinode_tests_run_in_their_job_and_only_there():
    """addopts deselects the tests marked `slurm_multinode`, which need the
    Docker cluster tests/slurm_multinode/start.sh starts, so the
    `slurm-multinode` job is the one place they run, on every PR that
    touches what they test and in every full run: it starts the cluster,
    sharing the checkout, uv's interpreter (the venv's, a build of uv's own)
    and the tests' temporary directory, which pytest's basetemp is under."""
    ini = tomllib.loads((ROOT / "pyproject.toml").read_text("utf-8"))
    addopts = ini["tool"]["pytest"]["ini_options"]["addopts"]
    assert re.search(r"-m '[^']*not slurm_multinode\b", addopts)
    marked = sorted(
        path.relative_to(ROOT).as_posix()
        for path in (ROOT / "tests").rglob("test_*.py")
        if path.name != Path(__file__).name
        and "pytest.mark.slurm_multinode" in path.read_text("utf-8")
    )
    assert marked == ["tests/test_slurm_multinode.py"]
    job = _workflow("ci.yml")["jobs"]["slurm-multinode"]
    assert job["needs"] == "changes"
    assert job["if"] == "needs.changes.outputs.slurm == 'true'"
    runs = [re.sub(r"\\\n\s*", " ", step.get("run", "")) for step in job["steps"]]
    [install] = [step for step in job["steps"] if "ci_env.sh" in step.get("run", "")]
    assert install["env"] == {"UV_MANAGED_PYTHON": "1"}
    [start] = [
        i for i, run in enumerate(runs) if "tests/slurm_multinode/start.sh" in run
    ]
    shared = re.search(
        r'start\.sh "\$GITHUB_WORKSPACE" "\$\(uv python dir\)" "([^"]+)"', runs[start]
    )
    assert shared, runs[start]
    [tests] = [i for i, run in enumerate(runs) if "-m slurm_multinode" in run]
    assert start < tests
    assert "pytest tests/test_slurm_multinode.py " in runs[tests]
    basetemp = re.search(r'--basetemp "([^"]+)"', runs[tests])
    assert basetemp and basetemp.group(1).startswith(shared.group(1) + "/")


@pytest.mark.skipif(
    sys.platform == "win32" or not shutil.which("jq"),
    reason="the step runs in Linux's bash, with jq",
)
@pytest.mark.parametrize(
    "result, passes",
    [("success", True), ("skipped", True), ("failure", False), ("cancelled", False)],
)
def test_ci_ok_counts_a_skipped_hydra_prerelease_job_as_passing(result, passes):
    """As it does the test matrix's: a docs-only PR skips both."""
    ok = _workflow("ci.yml")["jobs"]["ci-ok"]
    [step] = ok["steps"]
    needs = {name: {"result": "success", "outputs": {}} for name in ok["needs"]}
    needs["hydra-prerelease"]["result"] = result
    done = subprocess.run(
        [shutil.which("bash") or "bash", "-eo", "pipefail", "-c", step["run"]],
        env={**os.environ, "NEEDS": json.dumps(needs)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert (done.returncode == 0) is passes, done.stdout + done.stderr
    if not passes:
        assert f"hydra-prerelease: {result}" in done.stdout


def test_the_hydra_prerelease_job_runs_where_the_tests_do():
    """On every PR that touches code (docs-only ones skip it, as they skip
    the tests), on the environment `test` installs, on Linux (x86-64, where
    `test` runs on arm64) and the newest Python, with the workflow's
    read-only permissions."""
    workflow = _workflow("ci.yml")
    job, test = _hydra_job(), workflow["jobs"]["test"]
    assert job["needs"] == test["needs"] == "changes"
    assert job["runs-on"] == "ubuntu-latest"
    assert "permissions" not in job and workflow["permissions"] == {"contents": "read"}
    install = f"Install (Python {_newest_python()}, CPU torch)"
    assert _step(job["steps"], name=install) == _step(test["steps"], name=install)


def test_the_hydra_prerelease_job_pins_latest_deps_packages_exactly_in_one_place():
    """The four packages latest-deps.yml installs at their newest
    pre-releases, each pinned to one pre-release, in the job's env and
    nowhere else in ci.yml, so moving the pin is a one-line change."""
    latest = _step(_latest_steps(), id="newest")["env"]["PACKAGES"].split()
    assert len(latest) == 4, latest
    pins = _pins()
    assert sorted(req.name for req in pins) == sorted(latest)
    for req in pins:
        [spec] = req.specifier
        assert spec.operator == "==", req
        assert Version(spec.version).is_prerelease, req

    def strings(node):
        if isinstance(node, dict):
            for value in node.values():
                yield from strings(value)
        elif isinstance(node, list):
            for value in node:
                yield from strings(value)
        elif isinstance(node, str):
            yield node

    workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    del workflow["jobs"]["hydra-prerelease"]["env"]["HYDRA_PRERELEASE"]
    for req in pins:
        named = [s for s in strings(workflow) if _pinned(req) in s]
        assert not named, (req, named)


def test_the_hydra_prerelease_job_raises_hydras_deprecations():
    """The suite, after the pins are chosen, installed and checked, with
    Hydra's deprecation warnings as errors, run at the full depth as
    latest-deps.yml's pre-release entry runs it, on one worker per logical
    CPU, as the other jobs run it."""
    job = _hydra_job()
    steps = job["steps"]
    [suite] = [s for s in steps if _suite_runs(s.get("run", ""))]
    env = {**job.get("env", {}), **suite.get("env", {})}
    assert env.get("HYDRA_DEPRECATION_WARNINGS_AS_ERRORS") == "1"
    command = _command(suite)
    assert command.startswith("uv run --no-sync pytest tests/")
    full = re.search(r"\$\{\{ .* \|\| '([^']+)' \}\}$", command)
    command = command.replace(full.group(0), full.group(1))
    tests = _step(_workflow("latest-deps.yml")["jobs"]["latest"]["steps"], id="tests")
    asked = set(_pytest_args(tests["run"]).split())
    assert set(_pytest_args(command).split()) == asked and "logical" in asked
    pins = _step(steps, id="pins")
    install = _step(steps, name="Install the pinned pre-releases")
    check = _step(
        steps, name="Show resolved environment, and check the versions under test"
    )
    assert steps.index(pins) < steps.index(install) < steps.index(check)
    assert steps.index(check) < steps.index(suite)
    assert install["if"] == "steps.pins.outputs.install != ''"
    assert "if" not in check and "if" not in suite
    for step in (install, check):
        assert step["env"] == {"WANT": "${{ steps.pins.outputs.want }}"}


def _fake_uv(
    tmp_path: Path, installed: dict[str, str], compiled: str = ""
) -> dict[str, str]:
    """An environment in which `uv run --no-sync python` is this Python,
    seeing `installed` as those packages' versions, `uv pip compile` keeps
    its input in `compile.in` and prints `compiled`, and any other `uv`
    command is logged to `uv.log` instead of run."""
    site = tmp_path / "site"
    shutil.rmtree(site, ignore_errors=True)
    for name, version in installed.items():
        info = site / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir(parents=True)
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n", "utf-8"
        )
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    (tmp_path / "compiled").write_text(compiled, "utf-8")
    uv = bin_dir / "uv"
    uv.write_text(
        "#!/bin/sh\n"
        'if [ "$1 $2 $3" = "run --no-sync python" ]; then\n'
        f'  shift 3; exec {shlex.quote(sys.executable)} "$@"\n'
        "fi\n"
        f'echo "uv $*" >> {shlex.quote(str(tmp_path / "uv.log"))}\n'
        'if [ "$1 $2" = "pip compile" ]; then\n'
        f"  cat > {shlex.quote(str(tmp_path / 'compile.in'))}\n"
        f"  cat {shlex.quote(str(tmp_path / 'compiled'))}\n"
        "fi\n",
        "utf-8",
    )
    uv.chmod(0o755)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        # Ahead of site-packages, so these are the versions Python finds.
        "PYTHONPATH": str(site),
        "GITHUB_OUTPUT": str(tmp_path / "output"),
        "HYDRA_PRERELEASE": _hydra_job()["env"]["HYDRA_PRERELEASE"],
    }


def _run_step(
    name: str, env: dict[str, str], steps: list[dict] | None = None, **extra: str
):
    """Runs a step of ci.yml's pre-release job, or of ``steps``, as Actions
    would: `shell: bash` adds pipefail, and the step's own env applies where
    it is not an expression (the test passes those in ``extra``)."""
    step = _step(_hydra_job()["steps"] if steps is None else steps, name=name)
    flags = "-eo pipefail" if step.get("shell") == "bash" else "-e"
    own = {k: v for k, v in step.get("env", {}).items() if "${{" not in v}
    return subprocess.run(
        [shutil.which("bash") or "bash", *flags.split(), "-c", step["run"]],
        env={**env, **own, **extra},
        capture_output=True,
        text=True,
        check=False,
    )


def _choose(tmp_path: Path, locked: dict[str, str]):
    """Runs the step choosing the versions under test over a lock holding
    `locked`: its outputs, and the notices it printed."""
    env = _fake_uv(tmp_path, locked)
    done = _run_step("Choose the versions under test", env)
    assert done.returncode == 0, done.stdout + done.stderr
    lines = Path(env["GITHUB_OUTPUT"]).read_text("utf-8").splitlines()
    outputs = dict(line.split("=", 1) for line in lines)
    assert set(outputs) == {"install", "want"}
    notices = [line for line in done.stdout.splitlines() if line.startswith("::notice")]
    return outputs["install"].split(), outputs["want"].split(), notices


def _check(tmp_path: Path, installed: dict[str, str], want: list[str]):
    env = _fake_uv(tmp_path, installed)
    return _run_step(
        "Show resolved environment, and check the versions under test",
        env,
        WANT=" ".join(want),
    )


_bash_only = pytest.mark.skipif(
    sys.platform == "win32", reason="the steps run in Linux's bash"
)


@_bash_only
def test_a_lock_behind_the_pins_gets_every_pin(tmp_path):
    """Today's case: the lock has Hydra 1.3, below every pin. Each pin is
    installed, and the check passes once they are and fails until then."""
    pins = _pins()
    locked = {req.name: "0.0.1" for req in pins}
    install, want, notices = _choose(tmp_path, locked)
    assert install == want == [str(req) for req in pins]
    assert notices == []
    env = _fake_uv(tmp_path, locked)
    done = _run_step("Install the pinned pre-releases", env, WANT=" ".join(want))
    assert done.returncode == 0, done.stderr
    log = (tmp_path / "uv.log").read_text("utf-8")
    assert log == f"uv pip install --prerelease=explicit {' '.join(want)}\n"
    assert _check(tmp_path, {r.name: _pinned(r) for r in pins}, want).returncode == 0
    # A pin that did not take: the lock's version is still there.
    not_taken = _check(tmp_path, locked, want)
    assert not_taken.returncode != 0
    assert f"{pins[0].name} 0.0.1, not =={_pinned(pins[0])}" in not_taken.stderr


@_bash_only
def test_a_lock_caught_up_with_the_pins_is_tested_as_locked(tmp_path):
    """Hydra's release locked: nothing is installed, which would downgrade,
    each package is tested at its locked version, and a notice per pin says
    which version that is and that the pin is obsolete."""
    pins = _pins()
    # The release a pre-release precedes, which a string compare puts first.
    locked = {req.name: Version(_pinned(req)).base_version for req in pins}
    for req in pins:
        assert locked[req.name] < _pinned(req), req
        assert Version(locked[req.name]) > Version(_pinned(req)), req
    install, want, notices = _choose(tmp_path, locked)
    assert install == []
    assert want == [f"{name}=={version}" for name, version in locked.items()]
    assert len(notices) == len(pins)
    for req, notice in zip(pins, notices, strict=True):
        assert notice.startswith("::notice title=Obsolete Hydra pre-release pin::")
        assert f"this job tests {req.name} {locked[req.name]}" in notice
        assert f"pinned {_pinned(req)}" in notice and "obsolete" in notice
    assert _check(tmp_path, locked, want).returncode == 0


@_bash_only
def test_each_pin_is_compared_with_its_locked_version_as_a_version(tmp_path):
    """Package by package, in version order (where string order is wrong),
    and a package the lock is not behind is held at its locked version
    while the others are installed, so their install cannot move it."""
    pins = {req.name: req for req in _pins()}
    hydra, omegaconf = pins["hydra-core"], pins["omegaconf"]
    submitit = pins["hydra-submitit-launcher"]
    joblib = pins["hydra-joblib-launcher"]
    major, minor = Version(_pinned(submitit)).release[:2]
    locked = {
        hydra.name: Version(_pinned(hydra)).base_version,  # above, string-below
        omegaconf.name: "0.0.1",  # below
        submitit.name: f"{major}.{minor + 10}.0",  # above, string-below
        joblib.name: _pinned(joblib),  # the pin itself
    }
    assert locked[submitit.name] < _pinned(submitit)
    assert Version(locked[submitit.name]) > Version(_pinned(submitit))
    install, want, notices = _choose(tmp_path, locked)
    assert install == [str(omegaconf)]
    assert sorted(want) == sorted(
        [
            f"{hydra.name}=={locked[hydra.name]}",
            str(omegaconf),
            f"{submitit.name}=={locked[submitit.name]}",
            f"{joblib.name}=={locked[joblib.name]}",
        ]
    )
    noticed = [n.split("::")[2].split(" ")[0] for n in notices]
    assert sorted(noticed) == sorted([hydra.name, submitit.name, joblib.name])
    after = {**locked, omegaconf.name: _pinned(omegaconf)}
    assert _check(tmp_path, after, want).returncode == 0
    # Installing omegaconf's pin took Hydra down to its pre-release.
    moved = _check(tmp_path, {**after, hydra.name: _pinned(hydra)}, want)
    assert moved.returncode != 0
    assert f"{hydra.name} {_pinned(hydra)}, not =={locked[hydra.name]}" in moved.stderr


@_bash_only
def test_the_check_fails_when_no_versions_were_chosen(tmp_path):
    """An output the steps misname reads as empty: a check of nothing
    would pass, and the suite run on the lock alone."""
    done = _check(tmp_path, {}, [])
    assert done.returncode != 0
    assert "no versions to check" in done.stderr


# --- latest-deps.yml's pre-release entry ---------------------------------------
#
# It asked uv for `hydra-core>=0.0.0.dev0` and the like under
# `--prerelease=explicit`. uv 0.13 reads no such range as asking for a
# pre-release, so it kept the releases the lock holds, and the entry ran the
# suite on Hydra 1.3.8 and OmegaConf 2.3.1 every day and passed. It now finds
# the newest versions first, installs exactly those, and checks they took.


def _latest_steps() -> list[dict]:
    return _workflow("latest-deps.yml")["jobs"]["latest"]["steps"]


# What the step's `uv pip compile` printed with uv 0.13.12 on 2026-12-05:
# the four packages' dependencies too, which the entry must not install.
_RESOLVED = """\
cloudpickle==3.1.3
hydra-core==1.4.0rc3
hydra-joblib-launcher==1.4.0rc3
hydra-submitit-launcher==1.4.0rc3
joblib==1.6.0
omegaconf==2.4.1rc4
pyyaml==6.0.4
submitit==1.5.4
typing-extensions==4.16.0
"""
_NEWEST = [
    "hydra-core==1.4.0rc3",
    "omegaconf==2.4.1rc4",
    "hydra-submitit-launcher==1.4.0rc3",
    "hydra-joblib-launcher==1.4.0rc3",
]
_LOCKED = {
    "hydra-core": "1.3.8",
    "omegaconf": "2.3.1",
    "hydra-submitit-launcher": "1.2.0",
    "hydra-joblib-launcher": "1.2.0",
}


def _find_newest(tmp_path: Path, compiled: str):
    env = _fake_uv(tmp_path, {}, compiled)
    return env, _run_step("Find Hydra's newest pre-releases", env, _latest_steps())


def _install_newest(tmp_path: Path, installed: dict[str, str], want: list[str]):
    env = _fake_uv(tmp_path, installed)
    return _run_step(
        "Install Hydra's newest pre-releases",
        env,
        _latest_steps(),
        WANT=" ".join(want),
    )


def test_latest_deps_runs_the_suite_after_installing_what_it_found():
    """Both steps run on the pre-release entry alone, in that order, before
    the suite, with pipefail (`shell: bash`), so a failed resolve fails."""
    steps = _latest_steps()
    newest = _step(steps, id="newest")
    install = _step(steps, id="install_prerelease")
    tests = _step(steps, id="tests")
    assert steps.index(newest) < steps.index(install) < steps.index(tests)
    assert newest["if"] == install["if"] == "matrix.prerelease"
    assert newest["shell"] == install["shell"] == "bash"
    assert install["env"] == {"WANT": "${{ steps.newest.outputs.want }}"}


@_bash_only
def test_latest_deps_finds_the_newest_of_each_hydra_package(tmp_path):
    """Resolved together with pre-releases allowed, and only the four
    packages kept, each at one exact version, in the order they are named."""
    env, done = _find_newest(tmp_path, _RESOLVED)
    assert done.returncode == 0, done.stdout + done.stderr
    log = (tmp_path / "uv.log").read_text("utf-8")
    assert log.startswith("uv pip compile --prerelease=allow "), log
    asked = (tmp_path / "compile.in").read_text("utf-8").split()
    assert asked == [r.split("==")[0] for r in _NEWEST]
    output = Path(env["GITHUB_OUTPUT"]).read_text("utf-8")
    assert output == f"want={' '.join(_NEWEST)}\n"


@_bash_only
def test_latest_deps_fails_when_a_package_is_not_in_the_resolution(tmp_path):
    """Not a run on three of the four: the step fails and prints what it got."""
    resolved = _RESOLVED.replace("omegaconf==2.4.1rc4\n", "")
    env, done = _find_newest(tmp_path, resolved)
    assert done.returncode != 0
    assert "::error::omegaconf is not in the resolution" in done.stdout
    assert not Path(env["GITHUB_OUTPUT"]).exists()


@_bash_only
def test_latest_deps_fails_when_a_pre_release_did_not_take(tmp_path):
    """The bug: uv installed nothing and the lock's releases stayed, so the
    suite ran on them. Each version found is installed as an exact pin, and
    the step fails unless every package is at it.

    Regression: CI only (the entry ran on Hydra 1.3.8 since it was added)."""
    done = _install_newest(tmp_path, _LOCKED, _NEWEST)
    assert done.returncode != 0
    assert "Not the versions under test" in done.stderr
    assert "hydra-core 1.3.8, not ==1.4.0rc3" in done.stderr
    assert "omegaconf 2.3.1, not ==2.4.1rc4" in done.stderr
    log = (tmp_path / "uv.log").read_text("utf-8")
    assert log == f"uv pip install --prerelease=explicit {' '.join(_NEWEST)}\n"
    installed = {r.split("==")[0]: r.split("==")[1] for r in _NEWEST}
    done = _install_newest(tmp_path, installed, _NEWEST)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "Under test: hydra-core 1.4.0rc3, omegaconf 2.4.1rc4" in done.stdout
    # One package moved while the others took.
    moved = _install_newest(tmp_path, {**installed, "omegaconf": "2.4.1rc3"}, _NEWEST)
    assert moved.returncode != 0
    assert "omegaconf 2.4.1rc3, not ==2.4.1rc4" in moved.stderr


@_bash_only
def test_latest_deps_fails_when_no_versions_were_found(tmp_path):
    """An output the steps misname reads as empty: installing and checking
    nothing would pass, and the suite run on the releases alone."""
    done = _install_newest(tmp_path, _LOCKED, [])
    assert done.returncode != 0
    assert "no versions to install" in done.stdout
    assert not (tmp_path / "uv.log").exists()


# --- Dependabot auto-merge ----------------------------------------------------

_PYPROJECT = '[project]\nname = "mushin-py"\ndependencies = ["pandas >= 2.2.2"]\n'


def _lock(*packages: tuple[str, str]) -> str:
    return "version = 1\n" + "".join(
        f'\n[[package]]\nname = "{name}"\nversion = "{version}"\n'
        for name, version in packages
    )


def _decide(
    tmp_path,
    base: dict[str, str],
    head: dict[str, str],
    *,
    outcome: str = "success",
    update: str = "version-update:semver-patch",
) -> tuple[str, str]:
    """Runs the auto-merge workflow's decision on the files a stand-in `gh`
    serves at the PR's base and head: what it writes for the next step, and
    what it prints."""
    files = tmp_path / "files"
    for sha, tree in (("base", base), ("head", head)):
        (files / sha).mkdir(parents=True)
        for name, text in tree.items():
            (files / sha / name).write_text(text, encoding="utf-8")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    gh = bin_dir / "gh"
    # The step asks `gh api ... repos/<repo>/contents/<path>?ref=<sha>`. A file
    # missing at that commit fails, as gh does on the API's 404.
    gh.write_text(
        textwrap.dedent(
            r"""
            #!/usr/bin/env bash
            for arg; do url=$arg; done
            path=${url#repos/*/contents/}
            exec cat "$FILES/${path##*\?ref=}/${path%%\?ref=*}"
            """
        ).lstrip(),
        encoding="utf-8",
    )
    gh.chmod(0o755)
    step = _step(
        _workflow("dependabot-auto-merge.yml")["jobs"]["auto-merge"]["steps"],
        id="decide",
    )
    assert "${{" not in step["run"]
    output = tmp_path / "output"
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "FILES": str(files),
        "META_OUTCOME": outcome,
        "UPDATE_TYPE": update,
        "REPO": "martinez-hub/mushin",
        "BASE_SHA": "base",
        "HEAD_SHA": "head",
        "GH_TOKEN": "unused",
        "RUNNER_TEMP": str(tmp_path),
        "GITHUB_OUTPUT": str(output),
    }
    done = subprocess.run(
        [shutil.which("bash") or "bash", "-eo", "pipefail", "-c", step["run"]],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return output.read_text(encoding="utf-8"), done.stdout


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in Linux's bash")
def test_a_patch_bump_of_the_lock_alone_merges_itself(tmp_path):
    written, printed = _decide(
        tmp_path,
        {"pyproject.toml": _PYPROJECT, "uv.lock": _lock(("pandas", "3.1.1"))},
        {"pyproject.toml": _PYPROJECT, "uv.lock": _lock(("pandas", "3.1.2"))},
    )
    assert written == "eligible=true\n"
    assert "Left for review" not in printed


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in Linux's bash")
@pytest.mark.parametrize("head", ["raised", "unreadable"])
def test_a_dependabot_pr_that_edits_pyproject_waits_for_a_person(tmp_path, head):
    """Regression: #516, a patch bump of the locked pandas, also raised its
    floor in pyproject.toml from 2.2.2 to 3.1.2 (a major version: every
    install on pandas 2 broke) and merged itself, as the workflow read only
    the size of the lock's bump. A pyproject.toml it cannot read to tell
    waits too."""
    files = {"uv.lock": _lock(("pandas", "3.1.2"))}
    if head == "raised":
        files["pyproject.toml"] = _PYPROJECT.replace(
            '"pandas >= 2.2.2"', '"pandas>=3.1.2"'
        )
    written, printed = _decide(
        tmp_path,
        {"pyproject.toml": _PYPROJECT, "uv.lock": _lock(("pandas", "3.1.1"))},
        files,
    )
    assert written == "eligible=false\n"
    assert "Left for review: it edits pyproject.toml" in printed


def test_dependabot_moves_only_the_lock_of_the_python_dependencies():
    """Under its default strategy Dependabot raised floors in pyproject.toml
    whenever [project].description differed from the latest release's PyPI
    summary (#154; #516 took pandas from 2.2.2 to 3.1.2). `lockfile-only`
    keeps its uv updates to uv.lock; the check above holds back any PR that
    edits pyproject.toml all the same."""
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text("utf-8"))
    (uv,) = [u for u in config["updates"] if u["package-ecosystem"] == "uv"]
    assert uv.get("versioning-strategy") == "lockfile-only"


def test_dependabot_leaves_the_versions_the_report_measured():
    """#650, a security update, moved a version that the technical report's
    comparison was measured with, to one its script fails on. Only `ignore`
    stops those: `open-pull-requests-limit` does not count them."""
    config = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text("utf-8"))
    (pip,) = [u for u in config["updates"] if u["package-ecosystem"] == "pip"]
    assert pip["ignore"] == [{"dependency-name": "*"}]
    covered = {
        folder for glob in pip["directories"] for folder in ROOT.glob(glob.lstrip("/"))
    }
    pinned = {file.parent for file in (ROOT / "paper").rglob("requirements*.txt")}
    assert pinned and pinned <= covered


def test_a_dependabot_pr_is_known_by_its_author():
    """`github.actor` names whoever started a run, not who opened the PR. When
    a person brought main into Dependabot's #551 ("Update branch"), the
    changelog job's exemption, which read the actor, no longer held, and the
    job failed the PR for a fragment Dependabot never writes. So each
    condition that picks out Dependabot's PRs reads the PR's author."""
    conditions: dict[tuple[str, str], list[str]] = {}
    for path in WORKFLOWS:
        text = path.read_text("utf-8")
        # However it is spelled (in a condition, an env value or a script),
        # the actor is never what tells Dependabot's PR apart.
        assert not re.search(r"\b(triggering_)?actor\b[^\n]*dependabot", text), path
        for name, job in yaml.safe_load(text)["jobs"].items():
            for where in (job, *job.get("steps", [])):
                if "dependabot[bot]" in str(where.get("if", "")):
                    conditions.setdefault((path.name, name), []).append(where["if"])
    assert {
        ("ci.yml", "changelog"),
        ("dependabot-auto-merge.yml", "auto-merge"),
    } <= conditions.keys()
    for where, ifs in conditions.items():
        for condition in ifs:
            assert "github.event.pull_request.user.login" in condition, where


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in Linux's bash")
@pytest.mark.parametrize(
    "outcome, update, reason",
    [
        ("failure", "version-update:semver-patch", "commits that are not Dependabot's"),
        ("success", "version-update:semver-minor", "largest update is version-update"),
        ("success", "", "its largest update is unknown"),
    ],
)
def test_a_dependabot_pr_that_is_not_a_patch_of_its_own_waits(
    tmp_path, outcome, update, reason
):
    tree = {"pyproject.toml": _PYPROJECT, "uv.lock": _lock(("pandas", "3.1.1"))}
    written, printed = _decide(tmp_path, tree, tree, outcome=outcome, update=update)
    assert written == "eligible=false\n"
    assert reason in printed


@pytest.mark.skipif(sys.platform == "win32", reason="the step runs in Linux's bash")
def test_a_dependabot_pr_that_collapses_a_package_locked_twice_waits(tmp_path):
    written, printed = _decide(
        tmp_path,
        {
            "pyproject.toml": _PYPROJECT,
            "uv.lock": _lock(("numpy", "2.2.6"), ("numpy", "2.3.5")),
        },
        {"pyproject.toml": _PYPROJECT, "uv.lock": _lock(("numpy", "2.2.7"))},
    )
    assert written == "eligible=false\n"
    assert "uv.lock collapses the entries of: numpy" in printed
