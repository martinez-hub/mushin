"""Prepare a release's files, or print a released version's notes.

`RELEASING.md` used to list these as hand edits, each of which went stale
silently when forgotten. The Prepare release workflow runs `prepare`, and the
Tag and release workflow runs `notes`; both work the same way locally.

    python scripts/release.py prepare {auto,patch,minor,major,X.Y.Z}
        `auto` picks the bump from the fragments in changes/: minor when one
        adds, changes, removes or deprecates something, patch when all are
        fixes or misc. Numbers each `+<slug>` fragment after the PR that
        added it, builds the CHANGELOG.md section from changes/ (towncrier,
        which also deletes the fragments), sets the version in pyproject.toml
        and uv.lock (`uv version --no-sync`), and brings CITATION.cff, the
        README's BibTeX block, the CHANGELOG.md footer links and
        `mushin.__version__` to the new version, so
        tests/test_release_metadata.py passes. Prints the new version.

    python scripts/release.py notes X.Y.Z [--limit BYTES --full-notes-at URL]
        Prints that version's CHANGELOG.md section, without its heading, as
        the GitHub Release notes. With --limit, notes longer than that are cut
        to whole entries that fit, opening with a line that links the full
        section in the CHANGELOG.md at URL (GitHub refuses a PR body over
        65,536 characters and a release body over 125,000).

`prepare` imports towncrier, so run it in the dev environment; `notes` needs
only the standard library.
"""

from __future__ import annotations

import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/martinez-hub/mushin"
PACKAGE_INIT = "src/mushin/__init__.py"
VERSION_RE = re.compile(r"\d+\.\d+\.\d+")


def _parse(version: str) -> tuple[int, int, int]:
    if not VERSION_RE.fullmatch(version):
        raise SystemExit(f"not an X.Y.Z version: {version!r}")
    major, minor, patch = (int(part) for part in version.split("."))
    return major, minor, patch


def next_version(current: str, spec: str) -> str:
    """The version `spec` names: `patch`, `minor` or `major` bumps `current`,
    and anything else must be an explicit X.Y.Z above it."""
    major, minor, patch = _parse(current)
    bumped = {
        "patch": f"{major}.{minor}.{patch + 1}",
        "minor": f"{major}.{minor + 1}.0",
        "major": f"{major + 1}.0.0",
    }
    new = bumped.get(spec, spec)
    if _parse(new) <= _parse(current):
        raise SystemExit(f"{new} is not above the current version {current}")
    return new


def fragment_type(name: str) -> str:
    """The type of a towncrier fragment: `12.fixed.md`, `+slug.fixed.md`, or
    `12.fixed.1.md` (a PR's second `fixed` entry) are all `fixed`. Like
    towncrier, it takes the last dotted part that names a configured type."""
    types = {t["directory"] for t in _towncrier_types()}
    for part in reversed(name.split(".")):
        if part in types:
            return part
    raise SystemExit(f"changes/{name}: not a fragment name (<id>.<type>.md)")


# Pre-1.0, anything that adds, changes, removes or deprecates behavior has
# shipped as a minor release, and fixes alone as a patch: every release from
# 0.15.0 to 0.20.0 follows this rule. Older ones sometimes shipped an addition
# in a patch.
MINOR_TYPES = frozenset({"added", "changed", "removed", "deprecated"})


def suggest_bump(fragments: list[str]) -> str:
    """`minor` when a fragment adds, changes, removes or deprecates something,
    `patch` when every fragment is a fix or misc. Never `major`: that stays a
    person's call."""
    types = {fragment_type(f) for f in fragments}
    return "minor" if types & MINOR_TYPES else "patch"


def check_fragments(fragments: list[str], current: str, new: str) -> None:
    """Refuse a release with nothing to announce, and a patch release carrying a
    removal: the project is pre-1.0, so breaking changes take a minor bump
    (RELEASING.md)."""
    if not fragments:
        raise SystemExit("changes/ holds no fragments: there is nothing to release")
    removed = [f for f in fragments if fragment_type(f) == "removed"]
    if removed and _parse(new)[:2] == _parse(current)[:2]:
        raise SystemExit(
            f"{', '.join(removed)} removes something, which needs a minor "
            f"release, not {new}"
        )


def _numbered_name(changes: Path, pr: str, kind: str) -> Path:
    """The first free name for a fragment of PR `pr`: `<PR>.<type>.md`, then
    `<PR>.<type>.1.md`, `.2.md`... towncrier reads the trailing number as a
    counter, so every one of them renders as an entry of its own tagged with
    the PR. A PR often adds two fragments of one type (a fix and a second fix,
    a change and its migration), and before the counter all but the first
    kept their slug and went out untagged."""
    target = changes / f"{pr}.{kind}.md"
    counter = 0
    while target.exists():
        counter += 1
        target = changes / f"{pr}.{kind}.{counter}.md"
    return target


def _has_entry(changes: Path, pr: str, kind: str) -> bool:
    """Whether PR `pr` has a numbered `kind` fragment already, with or without
    a counter. The name alone decides: changes/ also holds README.md."""
    pattern = re.compile(rf"{pr}\.{re.escape(kind)}(\.\d+)?\.md")
    return any(pattern.fullmatch(p.name) for p in changes.iterdir())


def number_fragments(root: Path = ROOT) -> list[tuple[str, str]]:
    """Rename each `+<slug>.<type>.md` fragment to `<PR>.<type>.md`, or
    `<PR>.<type>.<n>.md` when the PR has one of that type already, so the
    changelog entry carries its PR number. The PR is the one whose squash merge
    added the fragment: its subject ends in `(#123)`. A fragment with no such
    commit keeps its slug. In a section that shows only PR numbers (`misc`,
    `showcontent = false`), a PR's second fragment would list the PR twice, so
    it is removed instead. Returns the (old, new) name pairs of the renames."""
    numbers_only = {t["directory"] for t in _towncrier_types() if not t["showcontent"]}
    renamed = []
    for path in sorted((root / "changes").glob("+*.md")):
        subjects = subprocess.run(
            ["git", "log", "--diff-filter=A", "--format=%s", "--", path.name],
            cwd=path.parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()
        match = re.search(r"\(#(\d+)\)$", subjects[0]) if subjects else None
        if match is None:
            print(
                f"{path.name}: no PR number found, so it keeps its slug",
                file=sys.stderr,
            )
            continue
        kind = fragment_type(path.name)
        if kind in numbers_only and _has_entry(path.parent, match[1], kind):
            print(
                f"{path.name}: #{match[1]} is listed under {kind} already, so it "
                "is removed",
                file=sys.stderr,
            )
            subprocess.run(["git", "rm", "-q", path.name], cwd=path.parent, check=True)
            continue
        target = _numbered_name(path.parent, match[1], kind)
        # `git mv`, so towncrier's later `git rm` of the fragment still works.
        subprocess.run(
            ["git", "mv", path.name, target.name], cwd=path.parent, check=True
        )
        renamed.append((path.name, target.name))
    return renamed


def update_citation(text: str, version: str, date: str) -> str:
    text, n_version = re.subn(r'(?m)^version: ".*"$', f'version: "{version}"', text)
    text, n_date = re.subn(
        r'(?m)^date-released: ".*"$', f'date-released: "{date}"', text
    )
    if (n_version, n_date) != (1, 1):
        raise SystemExit("CITATION.cff: expected one version: and one date-released:")
    return text


def update_readme(text: str, version: str, year: str) -> str:
    """Set `version` and `year` in the README's BibTeX block, and nowhere else."""
    block = re.search(r"```bibtex\n.*?```", text, re.DOTALL)
    if block is None:
        raise SystemExit("README.md: no ```bibtex block")
    new_block, n_version = re.subn(
        r"(?m)^(\s*version\s*=\s*)\{[^}]*\}", rf"\g<1>{{{version}}}", block.group(0)
    )
    new_block, n_year = re.subn(
        r"(?m)^(\s*year\s*=\s*)\{[^}]*\}", rf"\g<1>{{{year}}}", new_block
    )
    if (n_version, n_year) != (1, 1):
        raise SystemExit("README.md: the BibTeX block needs one version and one year")
    return text[: block.start()] + new_block + text[block.end() :]


def update_package_version(text: str, version: str) -> str:
    """Set `__version__` in `src/mushin/__init__.py`, which provenance
    records as the version of the code that ran."""
    text, n = re.subn(r'(?m)^__version__ = ".*"$', f'__version__ = "{version}"', text)
    if n != 1:
        raise SystemExit("src/mushin/__init__.py: expected one __version__ line")
    return text


def update_changelog_footer(text: str, version: str, previous: str) -> str:
    """Point `[Unreleased]` at the new version and add the new version's link."""
    old = f"[Unreleased]: {REPO_URL}/compare/v{previous}...HEAD"
    if text.count(old) != 1:
        raise SystemExit(f"CHANGELOG.md: expected the footer line {old!r}")
    new = (
        f"[Unreleased]: {REPO_URL}/compare/v{version}...HEAD\n"
        f"[{version}]: {REPO_URL}/compare/v{previous}...v{version}"
    )
    return text.replace(old, new)


def section_date(changelog: str, version: str) -> str:
    match = re.search(
        rf"(?m)^## \[{re.escape(version)}\] - (\d{{4}}-\d{{2}}-\d{{2}})$", changelog
    )
    if match is None:
        raise SystemExit(f"CHANGELOG.md has no section for {version}")
    return match.group(1)


def release_notes(changelog: str, version: str) -> str:
    """The body of `version`'s CHANGELOG.md section, up to the next section or
    the link-reference footer."""
    section_date(changelog, version)  # fails clearly when the section is missing
    start = re.search(rf"(?m)^## \[{re.escape(version)}\] - .*\n", changelog).end()
    end = re.compile(r"(?m)^(## \[|\[Unreleased\]: )").search(changelog, start)
    return changelog[start : end.start() if end else len(changelog)].strip() + "\n"


# GitHub refuses a pull request body over 65,536 characters and a release body
# over 125,000. The 0.22.0 notes ran to 137,879: the Prepare release workflow
# could not open its PR, and Tag and release would have pushed the tag, then
# failed to create the Release, so publish.yml never started.
PR_BODY_LIMIT = 65_536
RELEASE_BODY_LIMIT = 125_000

# The order in which sections give up entries when notes must be cut: Misc
# lists only PR numbers and Fixed is the longest, while a removal, a
# deprecation or a change of behavior is what a reader must not miss.
_TRIM_ORDER = ("Misc", "Fixed", "Added", "Changed", "Deprecated", "Removed")


def heading_anchor(heading: str) -> str:
    """GitHub's anchor for a Markdown heading: lowercased, with every
    character but letters, digits, `_`, `-` and spaces dropped and each space
    made a `-`. `## [0.22.0] - 2026-12-09` is `0220---2026-12-09`."""
    text = re.sub(r"[^\w\- ]", "", heading.lstrip("#").strip().lower())
    return text.replace(" ", "-")


def _sections(notes: str) -> tuple[str, list[list]]:
    """Split notes into the text before the first `### ` heading and, per
    section, [heading block, entries], each entry an `- ` item with its
    continuation lines and the blank lines after it, verbatim."""
    preamble, sections = [], []
    for line in notes.splitlines(keepends=True):
        if line.startswith("### "):
            sections.append([line, []])
        elif not sections:
            preamble.append(line)
        elif line.startswith("- "):
            sections[-1][1].append(line)
        elif sections[-1][1]:
            sections[-1][1][-1] += line
        else:
            sections[-1][0] += line
    return "".join(preamble), sections


def _left_out(count: int) -> str:
    return (
        f"- {count} more {'entry' if count == 1 else 'entries'} in the full notes.\n\n"
    )


def fit_notes(notes: str, limit: int, full_notes: str) -> str:
    """`notes` as they are when they fit in `limit` bytes of UTF-8 (never fewer
    than the characters GitHub counts). Otherwise they keep whole entries
    only: the last entries of each section in _TRIM_ORDER go first, each cut
    section ends with a line counting what it left out, and the notes open
    with a line saying so and linking `full_notes`, the complete section."""
    if len(notes.encode()) <= limit:
        return notes
    preamble, sections = _sections(notes)
    order = sorted(
        range(len(sections)),
        key=lambda i: (
            _TRIM_ORDER.index(name)
            if (name := sections[i][0][4:].strip()) in _TRIM_ORDER
            else len(_TRIM_ORDER)
        ),
    )
    kept = [len(entries) for _, entries in sections]

    def render() -> str:
        cut = sum(len(e) for _, e in sections) - sum(kept)
        header = (
            f"These notes leave out {cut} {'entry' if cut == 1 else 'entries'} "
            "to fit GitHub's length limit; each section that lost some says how "
            f"many at its end. The full notes: {full_notes}\n\n"
        )
        body = "".join(
            head
            + "".join(entries[:n])
            + (_left_out(len(entries) - n) if n < len(entries) else "")
            for (head, entries), n in zip(sections, kept, strict=True)
        )
        return (header + preamble + body).rstrip() + "\n"

    for i in order:
        while kept[i] and len(render().encode()) > limit:
            kept[i] -= 1
    text = render()
    if len(text.encode()) > limit:
        raise SystemExit(
            f"the notes do not fit in {limit} bytes even without their entries"
        )
    return text


def _read(name: str) -> str:
    return (ROOT / name).read_text(encoding="utf-8")


def _write(name: str, text: str) -> None:
    (ROOT / name).write_text(text, encoding="utf-8")


def list_fragments(root: Path = ROOT) -> list[str]:
    """The fragment names in changes/: everything but README.md and hidden
    files such as .gitkeep, which towncrier skips too. Counting .gitkeep would
    let a release with nothing in it past the "nothing to release" check."""
    return sorted(
        p.name
        for p in (root / "changes").iterdir()
        if p.name != "README.md" and not p.name.startswith(".")
    )


def _towncrier_types() -> list[dict]:
    return tomllib.loads(_read("pyproject.toml"))["tool"]["towncrier"]["type"]


def prepare(spec: str) -> str:
    pyproject = tomllib.loads(_read("pyproject.toml"))
    current = pyproject["project"]["version"]
    fragments = list_fragments()
    if spec == "auto":
        spec = suggest_bump(fragments)
        types = ", ".join(sorted({fragment_type(f) for f in fragments}))
        print(
            f"auto: a {spec} release, from {types or 'no'} fragments", file=sys.stderr
        )
    new = next_version(current, spec)
    # Checked before numbering, so a refused release renames nothing.
    check_fragments(fragments, current, new)
    for old, renamed in number_fragments():
        print(f"{old} -> {renamed}", file=sys.stderr)

    # towncrier writes today's date into the heading and `git rm`s the
    # fragments; CITATION.cff then takes its date from that heading. Their
    # output goes to stderr, so stdout carries only the new version.
    subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--yes", "--version", new],
        cwd=ROOT,
        check=True,
        stdout=sys.stderr,
    )
    subprocess.run(
        ["uv", "version", new, "--no-sync"], cwd=ROOT, check=True, stdout=sys.stderr
    )

    changelog = _read("CHANGELOG.md")
    date = section_date(changelog, new)
    _write("CHANGELOG.md", update_changelog_footer(changelog, new, current))
    _write("CITATION.cff", update_citation(_read("CITATION.cff"), new, date))
    _write("README.md", update_readme(_read("README.md"), new, date[:4]))
    _write(PACKAGE_INIT, update_package_version(_read(PACKAGE_INIT), new))
    return new


def main(argv: list[str]) -> None:
    match argv:
        case ["prepare", spec]:
            print(prepare(spec))
        case ["notes", version]:
            sys.stdout.write(release_notes(_read("CHANGELOG.md"), version))
        case ["notes", version, "--limit", limit, "--full-notes-at", url] if (
            limit.isdigit()
        ):
            changelog = _read("CHANGELOG.md")
            heading = f"## [{version}] - {section_date(changelog, version)}"
            notes = release_notes(changelog, version)
            full = f"{url}#{heading_anchor(heading)}"
            sys.stdout.write(fit_notes(notes, int(limit), full))
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
