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
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

import pytest
import yaml
from hypothesis import settings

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
    assert {p.name for p in WORKFLOWS} >= {"ci.yml", "latest-deps.yml"}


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
    workflows run), tests/test_release_metadata.py reads the README's BibTeX
    and CITATION.cff, and tests/test_dependency_floors.py reads the Makefile."""
    scripts = sorted(p.relative_to(ROOT).as_posix() for p in ROOT.glob("scripts/*"))
    assert scripts
    for path in [*scripts, "README.md", "CITATION.cff", "Makefile"]:
        assert _is_code(path), path


def test_the_code_filter_is_read():
    """Guards the check above: the changelog is not code."""
    assert _is_code("src/mushin/workflows.py")
    assert not _is_code("CHANGELOG.md")


def test_every_test_leg_fails_where_pyyaml_lacks_libyaml():
    """Every leg installs PyYAML from a wheel, which bundles libyaml, so a leg
    without it built PyYAML from source and would skip its libyaml tests while
    staying green. The check runs on every leg (no `if:`), before the suite,
    and fails without libyaml; tests/test_no_libyaml.py covers the read
    without it instead."""
    steps = _workflow("ci.yml")["jobs"]["test"]["steps"]
    [check] = [s for s in steps if "__with_libyaml__" in s.get("run", "")]
    assert "if" not in check and "continue-on-error" not in check
    [suite] = [s for s in steps if _suite_runs(s.get("run", ""))]
    assert steps.index(check) < steps.index(suite)
    code = re.search(r'python -c "([^"]+)"', check["run"]).group(1)
    hidden = "import sys\nsys.modules['yaml._yaml'] = None\n"
    without = subprocess.run([sys.executable, "-c", hidden + code], check=False)
    assert without.returncode != 0
