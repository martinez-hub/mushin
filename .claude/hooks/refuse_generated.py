# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Claude Code's PreToolUse hook for edits (`.claude/settings.json`): refuse
an edit to a file a tool generates, before it is made, and say what to do
instead.

CI rejects a hand edit to either file, but only once it is pushed (the
changelog job, and `uv lock --check`). Exit 2 blocks the edit and shows
Claude the reason; any other outcome lets the edit through, so a hook that
cannot read its input never stops work.
"""

from __future__ import annotations

import sys

from _edited import edited

#: Each generated file, by its path from the repository root, and why.
GENERATED = {
    "CHANGELOG.md": (
        "CHANGELOG.md is assembled from the news fragments in changes/ when a "
        "release is cut (scripts/release.py), and CI rejects a PR that edits "
        "it. Add a fragment under changes/ instead (changes/README.md). If "
        "the maintainer asked for this edit in a release PR, ask them to make "
        "it."
    ),
    "uv.lock": (
        "uv.lock is generated: change pyproject.toml, run `uv lock`, and commit both."
    ),
}


def main() -> int:
    found = edited()
    reason = GENERATED.get(found[1]) if found else None
    if reason is None:
        return 0
    print(f"mushin: {reason}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
