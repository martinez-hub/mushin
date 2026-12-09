# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The release script's edits, run against the repository's real files.

`scripts/release.py` rewrites CITATION.cff, the README's BibTeX block and the
CHANGELOG.md footer for the Prepare release workflow, and cuts the GitHub
Release notes out of CHANGELOG.md for the Tag and release workflow. Each edit
is a regex over a file someone may reformat by hand, so these tests run them
on the files as they are now: a change that would make a release edit the
wrong line, or nothing, fails here instead of in the release.
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "release.py"


def _load():
    spec = importlib.util.spec_from_file_location("release", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


release = _load()


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _current() -> str:
    return tomllib.loads(_read("pyproject.toml"))["project"]["version"]


def _changed_lines(before: str, after: str) -> list[str]:
    return [b for a, b in zip(before.splitlines(), after.splitlines()) if a != b]


@pytest.mark.parametrize(
    "spec, expected",
    [("patch", "1.4.3"), ("minor", "1.5.0"), ("major", "2.0.0"), ("1.10.0", "1.10.0")],
)
def test_next_version(spec, expected):
    assert release.next_version("1.4.2", spec) == expected


@pytest.mark.parametrize("spec", ["1.4.2", "1.4.1", "1.4", "v1.5.0", "next"])
def test_next_version_refuses_a_version_not_above_the_current_one(spec):
    with pytest.raises(SystemExit):
        release.next_version("1.4.2", spec)


def test_a_release_needs_fragments():
    with pytest.raises(SystemExit, match="nothing to release"):
        release.check_fragments([], "1.4.2", "1.4.3")


def test_a_removal_needs_a_minor_release():
    fragments = ["12.removed.md", "13.fixed.md"]
    with pytest.raises(SystemExit, match="12.removed.md"):
        release.check_fragments(fragments, "1.4.2", "1.4.3")
    release.check_fragments(fragments, "1.4.2", "1.5.0")
    release.check_fragments(["+slug.misc.md"], "1.4.2", "1.4.3")


@pytest.mark.parametrize(
    "name, expected",
    [
        ("12.fixed.md", "fixed"),
        ("+some-slug.added.md", "added"),
        ("12.fixed.1.md", "fixed"),
        ("418.misc.md", "misc"),
    ],
)
def test_fragment_type(name, expected):
    assert release.fragment_type(name) == expected


def test_fragment_type_refuses_a_name_without_a_type():
    with pytest.raises(SystemExit, match="not a fragment name"):
        release.fragment_type("notes.md")


@pytest.mark.parametrize(
    "fragments, expected",
    [
        (["12.fixed.md", "13.misc.md"], "patch"),
        (["13.misc.md"], "patch"),
        (["12.fixed.md", "+slug.added.md"], "minor"),
        (["12.changed.md"], "minor"),
        (["12.deprecated.md"], "minor"),
        (["12.removed.md", "13.fixed.md"], "minor"),
    ],
)
def test_suggest_bump(fragments, expected):
    assert release.suggest_bump(fragments) == expected


def test_every_fragment_type_has_a_bump():
    # A new towncrier type must be sorted into minor or patch on purpose:
    # anything outside MINOR_TYPES silently counts as a patch.
    types = {t["directory"] for t in release._towncrier_types()}
    assert types - release.MINOR_TYPES == {"fixed", "misc"}


def test_list_fragments_skips_the_readme_and_hidden_files(tmp_path):
    changes = tmp_path / "changes"
    changes.mkdir()
    for name in ["README.md", ".gitkeep", "12.fixed.md", "+slug.added.md"]:
        (changes / name).write_text("", encoding="utf-8")
    assert release.list_fragments(tmp_path) == ["+slug.added.md", "12.fixed.md"]
    # What changes/ holds right now is all fragments the type check accepts.
    for name in release.list_fragments():
        release.fragment_type(name)


def test_auto_never_picks_a_release_check_fragments_refuses():
    fragments = ["12.removed.md", "13.fixed.md"]
    new = release.next_version("1.4.2", release.suggest_bump(fragments))
    release.check_fragments(fragments, "1.4.2", new)


def test_update_citation_sets_only_version_and_date():
    before = _read("CITATION.cff")
    after = release.update_citation(before, "9.8.7", "2031-02-03")
    assert sorted(_changed_lines(before, after)) == [
        'date-released: "2031-02-03"',
        'version: "9.8.7"',
    ]


def test_update_readme_sets_only_the_bibtex_version_and_year():
    before = _read("README.md")
    after = release.update_readme(before, "9.8.7", "2031")
    changed = _changed_lines(before, after)
    assert any(re.fullmatch(r"\s*version\s*=\s*\{9\.8\.7\},?", c) for c in changed)
    assert all(re.match(r"\s*(version|year)\s*=", c) for c in changed), changed
    assert len(after.splitlines()) == len(before.splitlines())


def test_update_changelog_footer_links_the_new_version():
    current = _current()
    after = release.update_changelog_footer(_read("CHANGELOG.md"), "9.8.7", current)
    url = release.REPO_URL
    assert (
        f"[Unreleased]: {url}/compare/v9.8.7...HEAD\n"
        f"[9.8.7]: {url}/compare/v{current}...v9.8.7\n"
        f"[{current}]: "
    ) in after


def test_update_changelog_footer_refuses_a_footer_it_does_not_recognize():
    with pytest.raises(SystemExit, match="footer"):
        release.update_changelog_footer(_read("CHANGELOG.md"), "9.8.7", "0.0.1")


def test_release_notes_are_one_section_without_its_heading():
    changelog = _read("CHANGELOG.md")
    versions = re.findall(r"(?m)^## \[(\d[^\]]*)\] - ", changelog)
    newest, oldest = versions[0], versions[-1]
    notes = release.release_notes(changelog, newest)
    assert notes.strip() and "## [" not in notes
    assert notes.strip() in changelog
    # The oldest section runs into the link-reference footer, not past it.
    assert "[Unreleased]:" not in release.release_notes(changelog, oldest)


def test_release_notes_refuse_an_unknown_version():
    with pytest.raises(SystemExit, match="no section"):
        release.release_notes(_read("CHANGELOG.md"), "9.8.7")


def test_number_fragments_takes_the_pr_from_the_commit_that_added_it(tmp_path):
    changes = tmp_path / "changes"
    changes.mkdir()

    def git(*args):
        subprocess.run(
            ["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
            cwd=tmp_path,
            check=True,
            capture_output=True,
        )

    def add(name, subject):
        (changes / name).write_text("", encoding="utf-8")
        git("add", f"changes/{name}")
        git("commit", "-q", "-m", subject)

    git("init", "-q")
    # changes/ holds these beside the fragments; numbering must pass them by.
    add("README.md", "docs: how to write a fragment")
    add(".gitkeep", "chore: keep the directory")
    add("+one.fixed.md", "fix: one (#12)")
    add("+two.misc.md", "ci: pushed straight to main, no PR")
    add("13.added.md", "feat: three (#13)")
    add("+four.added.md", "feat: a second fragment of #13 (#13)")
    add("+five.added.md", "feat: a third fragment of #13 (#13)")
    add("+six.fixed.md", "fix: one's sibling, of another type than #13's (#13)")
    # Misc shows only PR numbers: a PR's second misc fragment would list it
    # twice, so it goes, while #14's first misc one is numbered as usual.
    add("+seven.misc.md", "ci: a misc change (#13)")
    add("+eight.misc.md", "ci: another misc change of #13 (#13)")
    add("14.misc.1.md", "ci: numbered by hand, with a counter (#14)")
    add("+nine.misc.md", "ci: a second misc change of #14 (#14)")

    assert release.number_fragments(tmp_path) == [
        ("+eight.misc.md", "13.misc.md"),
        ("+five.added.md", "13.added.1.md"),
        ("+four.added.md", "13.added.2.md"),
        ("+one.fixed.md", "12.fixed.md"),
        ("+six.fixed.md", "13.fixed.md"),
    ]
    # Only the fragment no PR merge added keeps its slug.
    assert sorted(p.name for p in changes.iterdir()) == [
        "+two.misc.md",
        ".gitkeep",
        "12.fixed.md",
        "13.added.1.md",
        "13.added.2.md",
        "13.added.md",
        "13.fixed.md",
        "13.misc.md",
        "14.misc.1.md",
        "README.md",
    ]
    # The removal is staged, as towncrier's `git rm` of the rest will be. (The
    # files are all empty, so rename detection would pair them at random.)
    staged = subprocess.run(
        ["git", "status", "--porcelain", "--no-renames", "--", "changes"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    assert "D  changes/+nine.misc.md" in staged
    assert "D  changes/+seven.misc.md" in staged


def test_a_numbered_fragment_renders_tagged_with_its_pr(tmp_path):
    # The counter in `13.added.1.md` must read to towncrier as a second entry
    # of #13, not as a fragment of an issue named "13.added" or a file it
    # skips: the release relies on that to tag every entry with its PR.
    changes = tmp_path / "changes"
    changes.mkdir()
    (tmp_path / "pyproject.toml").write_text(_read("pyproject.toml"), encoding="utf-8")
    (tmp_path / "CHANGELOG.md").write_text(_read("CHANGELOG.md"), encoding="utf-8")
    for name, text in [
        ("13.added.md", "First."),
        ("13.added.1.md", "Second."),
        ("13.added.2.md", "Third."),
    ]:
        (changes / name).write_text(text, encoding="utf-8")
    draft = subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--draft", "--version", "9.9.9"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    assert {"- First. (#13)", "- Second. (#13)", "- Third. (#13)"} <= set(
        draft.splitlines()
    ), draft


# A list marker or heading where a fragment's text starts: towncrier puts its
# own "- " in front, so a fragment written as a list renders as "- - item", the
# first item a list inside an empty entry.
_NOT_A_FIRST_LINE = re.compile(r"(?:[-*+]|\d+[.)]|#+)(?:\s|$)")


def test_every_fragment_opens_with_a_line_of_prose():
    for name in release.list_fragments():
        text = (ROOT / "changes" / name).read_text(encoding="utf-8").lstrip()
        assert not _NOT_A_FIRST_LINE.match(text), (
            f"changes/{name} opens with a list marker or heading; open it with "
            "a line of prose and put the list after a blank line "
            "(changes/README.md)"
        )


@pytest.mark.parametrize(
    "text",
    ["- item", "* item", "+ item", "1. item", "2) item", "# Title", "-"],
)
def test_the_first_line_check_catches_each_list_marker_and_heading(text):
    assert _NOT_A_FIRST_LINE.match(text)


@pytest.mark.parametrize(
    "text",
    ["`compare` no longer crashes.", "-0.0 and 0 are one label now.", "**Bold** lead:"],
)
def test_the_first_line_check_passes_prose(text):
    assert not _NOT_A_FIRST_LINE.match(text)
