# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Claude Code's PostToolUse hook for edits (`.claude/settings.json`): format
the file just written or edited with the project's ruff, as `make format`
does, so CI's format check finds nothing to change.

That covers Python files, notebooks' cells and the Python code blocks of
Markdown files, which `ruff format --check .` reads too. Only `ruff format`:
`ruff check --fix` would remove an import added in one edit to be used in
the next. The hook never blocks: a file ruff cannot parse yet (midway
through a change), a ruff that is not installed (before `uv sync`), or a
path the project's ruff configuration excludes is left as it is.
"""

from __future__ import annotations

import subprocess
import sys

from _edited import edited, root

#: What `ruff format` formats in this repository.
SUFFIXES = {".py", ".pyi", ".ipynb", ".md"}


def main() -> int:
    found = edited()
    if found is None or found[0].suffix not in SUFFIXES or not found[0].is_file():
        return 0
    try:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ruff",
                "format",
                "--quiet",
                # Excluded paths stay excluded though named.
                "--force-exclude",
                str(found[0]),
            ],
            cwd=root(),
            capture_output=True,
            timeout=25,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
