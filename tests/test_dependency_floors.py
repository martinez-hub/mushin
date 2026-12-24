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
has. (Those extras went in 0.23, with their batteries.) And a platform marker
drops a dependency from every install on that platform without a word:
`sys_platform != 'win32'` took pycocotools and pystoi out of every Windows
install of their extras, for a native build neither needed (both install from
wheels there).

A floor also needs its reason beside it, or the next change cannot tell
whether it may move: six floors of the core and the extras once had none,
and the reasons later found for them were six different ones.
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
from packaging.version import Version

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


def _floor_job() -> tuple[str, str]:
    """The min-versions job's two commands: one installs, one runs the suite."""
    runs = [step.get("run", "") for step in _ci()["jobs"]["min-versions"]["steps"]]
    install, suite = filter(None, runs)
    return install, " ".join(suite.split())


def _floor_install() -> str:
    """How scripts/ci_env.sh installs the floors: its one command that takes
    the resolution it was asked for."""
    script = (ROOT / "scripts" / "ci_env.sh").read_text(encoding="utf-8")
    joined = re.sub(r"\\\n\s*", " ", script)
    [command] = [ln for ln in joined.splitlines() if '--resolution "$resolution"' in ln]
    return command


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
    assert _floor_job()[0] == "bash scripts/ci_env.sh 3.11 lowest-direct"
    command = _floor_install()
    assert "--group dev " in command
    [extras] = re.findall(r'--editable "\.\[([\w,]+)\]"', command)
    installed_extras = set(extras.split(","))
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
        "floors no CI job tests (add the extra to the floors' install in "
        f"scripts/ci_env.sh): {sorted(untested)}"
    )


def test_make_test_lowest_does_what_the_floor_job_does():
    """`make test-lowest` is how the floor job is reproduced locally: the same
    install, and the suite as the job runs it at its full depth (a PR's run
    adds `--quick`)."""
    install, suite = _floor_job()
    suite, _, depth = suite.partition(" ${{ ")
    assert suite.endswith(" -n logical")
    assert depth == "needs.changes.outputs.full != 'true' && '--quick' || '' }}"
    recipe = " ".join(_makefile_recipe("test-lowest").split())
    assert f'&& {install} && {suite}"' in recipe


def test_the_floor_job_installs_nothing_beyond_the_resolution():
    """A package installed after the floor resolution (as `setuptools<81`
    once was) makes the job test an environment no user at the floors has,
    and hides the breakage it would show them. A floor that needs another
    package is raised instead."""
    for command in [*_floor_job(), _makefile_recipe("test-lowest")]:
        assert not re.search(r"\bpip install\b", command), command
    script = (ROOT / "scripts" / "ci_env.sh").read_text(encoding="utf-8")
    floors = script[script.index("\nelse\n") : script.index("\nfi\n")]
    after = script[script.index("\nfi\n") :]
    assert floors.count("pip install") == 1 and "pip install" not in after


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


def _requirement_comments(text: str) -> dict[tuple[str, str], str]:
    """The comment that goes with each requirement of the core and the
    extras (what a user installs; the groups are this repository's own),
    keyed by where it is declared, as `_all_requirements` names it, and the
    requirement: the comment lines directly above it, its own trailing
    comment, and those of the line that opens its list, which speak for the
    whole list (`lightning = [`). tomllib drops comments, so the text is read
    line by line."""
    found: dict[tuple[str, str], str] = {}
    table = where = None
    above: list[str] = []
    opener: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if header := re.fullmatch(r"\[\[?([^\]]+)\]\]?\s*(#.*)?", stripped):
            table, where, above = header[1], None, []
            continue
        if not stripped:
            above = []
            continue
        if stripped.startswith("#"):
            above.append(stripped[1:])
            continue
        code, _, comment = line.partition("#")
        own = [*above, comment]
        above = []
        key = re.match(r"\s*([\w-]+)\s*=", code)
        if key and table == "project":
            where = "dependencies" if key[1] == "dependencies" else None
            opener = own
        elif key and table == "project.optional-dependencies":
            where, opener = f"extra {key[1]}", own
        if where is None:
            continue
        for requirement in re.findall(r'"([^"]*)"', code):
            found[where, requirement] = " ".join([*opener, *own])
        # A `]` outside the strings closes the list (`mushin-py[eval]` holds one).
        if "]" in re.sub(r'"[^"]*"', "", code):
            where = None
    return found


def _floor(requirement: Requirement) -> Version | None:
    """The lowest version a requirement allows, if it sets one."""
    lows = [
        Version(spec.version)
        for spec in requirement.specifier
        if spec.operator in (">=", ">", "==", "~=")
    ]
    return max(lows, default=None)


def _names_its_floor(comment: str, requirement: Requirement) -> bool:
    """Whether a comment names the package (in any spelling pip would
    accept: `PyYAML`, `PyTorch Lightning`) and its floor (`2.4` for 2.4.0;
    `2.x` for 2, but not `0.22`)."""
    words = re.sub(r"[\s._-]+", "-", comment.lower())
    name = re.escape(canonicalize_name(requirement.name))
    named = re.search(rf"(?<![a-z0-9]){name}(?![a-z0-9])", words)
    versions = re.findall(r"(?<![\w.])\d+(?:\.\d+)*", comment)
    return bool(named) and _floor(requirement) in {Version(v) for v in versions}


@cache
def _floor_comments() -> dict[tuple[str, str], str]:
    return _requirement_comments((ROOT / "pyproject.toml").read_text("utf-8"))


def test_the_comment_reader_finds_every_requirement_of_the_core_and_extras():
    """Guards the check below: a requirement the line reader misses is one
    it passes unread."""
    declared = {
        (where, requirement)
        for where, requirements in _all_requirements().items()
        if not where.startswith("group ")
        for requirement in requirements
    }
    assert set(_floor_comments()) == declared


def test_every_floor_of_the_core_and_extras_says_why():
    """A floor with no reason beside it cannot be judged: the next change
    cannot tell whether it may move. Its comment (on its line, directly
    above it, or above the line that opens its list) names the package and
    the floor, and says why that version; only the first two can be checked."""
    unexplained = [
        f"{where}: {requirement}"
        for (where, requirement), comment in _floor_comments().items()
        if _floor(Requirement(requirement)) is not None
        and not _names_its_floor(comment, Requirement(requirement))
    ]
    assert not unexplained, (
        "floors whose comment does not name the package and the floor version "
        f"(say why it is that version): {unexplained}"
    )


def test_a_floor_comment_is_read_where_it_is_written():
    """Guards the check above on a made-up pyproject.toml."""
    text = (
        "[project]\n"
        'name = "demo"\n'
        "dependencies = [\n"
        "    # numpy 2 only: ...\n"
        "    #\n"
        "    # (a second paragraph of the same comment)\n"
        '    "numpy >= 2",\n'
        '    "omegaconf >= 2.2",\n'
        '    "pandas >= 2.2.2",  # pandas 2.2.2: the first that reads NumPy 2\n'
        "]\n"
        "\n"
        "[project.optional-dependencies]\n"
        "# torch 2.8.0 and Lightning 2.4, because ...\n"
        "lightning = [\n"
        '    "torch >= 2.8.0",\n'
        '    "pytorch-lightning >= 2.4.0",\n'
        "]\n"
        "# The viz extra, added in 0.38.\n"
        'viz = ["matplotlib >= 3.8, < 4"]\n'
        'detection = ["mushin-py[eval]", "pycocotools >= 2.0.8"]\n'
        "\n"
        "[dependency-groups]\n"
        'dev = ["ruff >= 0.16"]\n'
    )
    comments = _requirement_comments(text)
    assert ("extra detection", "mushin-py[eval]") in comments  # no floor to check
    explained = {
        key: _names_its_floor(comment, Requirement(key[1]))
        for key, comment in comments.items()
        if _floor(Requirement(key[1])) is not None
    }
    assert explained == {
        ("dependencies", "numpy >= 2"): True,
        ("dependencies", "omegaconf >= 2.2"): False,  # no comment
        ("dependencies", "pandas >= 2.2.2"): True,
        ("extra lightning", "torch >= 2.8.0"): True,
        # Names Lightning, not pytorch-lightning, which `torch` is no part of.
        ("extra lightning", "pytorch-lightning >= 2.4.0"): False,
        ("extra viz", "matplotlib >= 3.8, < 4"): False,  # 0.38 is not 3.8
        # A list closed on one line does not lend its comment to the next.
        ("extra detection", "pycocotools >= 2.0.8"): False,
    }
