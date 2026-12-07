# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Keep every dependency floor tested, and every dependency installed, on
every platform.

CI's `min-versions` job installs the lowest versions pyproject.toml allows
and runs the suite, so a floor it installs is a floor that is tested. It used
to leave out the battery extras, so their floors went untested: pycocotools'
(2.0.7) could not even import under the NumPy 2 the core requires, and
torchvision 0.19.0's Windows wheels require numpy<2. It also installed an old
setuptools after resolving, so it tested an environment no user at the floors
has. And a platform marker drops a dependency from every install on that
platform without a word: `sys_platform != 'win32'` took pycocotools and pystoi
out of every Windows install of their extras, for a native build neither
needed (both install from wheels there).
"""

from __future__ import annotations

import re
import tomllib
from functools import cache
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
# Marker variables that pick a platform, as opposed to a Python version.
PLATFORM_MARKERS = ("sys_platform", "platform_system", "os_name", "platform_machine")


@cache
def _pyproject() -> dict:
    return tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))


@cache
def _ci() -> dict:
    return yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))


def _makefile_recipe(target: str) -> str:
    """A Makefile target's recipe, its `\\` continuations joined."""
    text = (ROOT / "Makefile").read_text(encoding="utf-8")
    match = re.search(rf"^{target}:.*\n((?:\t.*\n?)+)", text, re.M)
    assert match, f"the Makefile has no {target} target"
    return re.sub(r"\\\n\s*", " ", match.group(1))


def _floor_sync_ci() -> str:
    """The min-versions job's resolving command."""
    runs = [step.get("run", "") for step in _ci()["jobs"]["min-versions"]["steps"]]
    syncs = [run for run in runs if "--resolution lowest-direct" in run]
    assert len(syncs) == 1, runs
    return syncs[0]


def _extras_of(command: str) -> set[str]:
    return set(re.findall(r"--extra (\S+)", command))


def _names(requirements: list[str]) -> set[str]:
    return {canonicalize_name(Requirement(r).name) for r in requirements}


def _all_requirements() -> dict[str, list[str]]:
    """Every requirement list in pyproject.toml, by where it is declared."""
    project = _pyproject()["project"]
    found = {"dependencies": project["dependencies"]}
    for extra, reqs in project["optional-dependencies"].items():
        found[f"extra {extra}"] = reqs
    for group, reqs in _pyproject()["dependency-groups"].items():
        found[f"group {group}"] = [r for r in reqs if isinstance(r, str)]
    return found


def test_the_floor_job_installs_every_floor():
    """Every package an extra adds is resolved at its floor by min-versions:
    as a core dependency, through the dev group, or because the job installs
    that extra."""
    project = _pyproject()["project"]
    installed_extras = _extras_of(_floor_sync_ci())
    assert installed_extras <= set(project["optional-dependencies"]), installed_extras
    covered = _names(project["dependencies"]) | _names(
        _pyproject()["dependency-groups"]["dev"]
    )
    own = canonicalize_name(project["name"])
    untested = {
        f"{extra}: {req}"
        for extra, reqs in project["optional-dependencies"].items()
        if extra not in installed_extras
        for req in reqs
        if canonicalize_name(Requirement(req).name) not in covered | {own}
    }
    assert not untested, (
        "floors no CI job tests (add the extra to min-versions' `uv sync` in "
        f"ci.yml and to the Makefile's test-lowest): {sorted(untested)}"
    )


def test_make_test_lowest_matches_the_floor_job():
    """`make test-lowest` is how the floor job is reproduced locally."""
    recipe = _makefile_recipe("test-lowest")
    syncs = re.findall(r"uv sync [^&\"]*--resolution lowest-direct[^&\"]*", recipe)
    assert len(syncs) == 1, recipe
    assert _extras_of(syncs[0]) == _extras_of(_floor_sync_ci())


def test_make_test_lowest_runs_the_suite_as_the_floor_job_does():
    """The floor job runs the suite on one xdist worker per logical CPU, as
    the test matrix's fixed-order legs do, and `make test-lowest` runs the
    same command."""
    [suite] = [
        step["run"]
        for step in _ci()["jobs"]["min-versions"]["steps"]
        if step.get("name") == "Run tests"
    ]
    assert suite.endswith(" -n logical")
    assert f'&& {suite}"' in _makefile_recipe("test-lowest")


def test_the_floor_job_installs_nothing_beyond_the_resolution():
    """A package installed after the floor resolution (as `setuptools<81`
    once was) makes the job test an environment no user at the floors has,
    and hides the breakage it would show them. A floor that needs another
    package is raised instead."""
    runs = [step.get("run", "") for step in _ci()["jobs"]["min-versions"]["steps"]]
    for command in [*runs, _makefile_recipe("test-lowest")]:
        assert not re.search(r"\bpip install\b", command), command


@pytest.mark.parametrize("where", sorted(_all_requirements()))
def test_no_dependency_is_dropped_on_a_platform(where):
    """A platform marker removes a dependency from every install on that
    platform, silently: the features that need it go missing and their tests
    skip. Every dependency here installs on Linux, macOS and Windows."""
    marked = [
        req
        for req in _all_requirements()[where]
        if (marker := Requirement(req).marker) is not None
        and any(name in str(marker) for name in PLATFORM_MARKERS)
    ]
    assert not marked, f"{where}: platform-gated dependencies {marked}"


def test_a_platform_marker_is_seen():
    """Guards the check above: a marker it misses would pass vacuously."""
    marker = Requirement("pycocotools >= 2.0.8 ; sys_platform != 'win32'").marker
    assert any(name in str(marker) for name in PLATFORM_MARKERS)
