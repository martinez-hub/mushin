# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What the Claude Code hooks in this directory share: the file a tool call
edits, read from the JSON the hook gets on stdin.

Claude Code runs each hook with `uv run --no-sync` (`.claude/settings.json`),
so only the standard library is assumed here: `--no-sync` leaves the
environment as `uv sync` made it, where a plain `uv run` would sync it to
the core install and drop the extras a contributor synced.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def root() -> Path:
    """The repository: Claude Code names it in ``CLAUDE_PROJECT_DIR``."""
    named = os.environ.get("CLAUDE_PROJECT_DIR")
    return Path(named) if named else Path(__file__).resolve().parents[2]


def edited(stream=None) -> tuple[Path, str] | None:
    """The file the tool call on ``stream`` (stdin by default) edits, and
    its path from the repository root with ``/`` between its parts; None
    for input that names no file, or a file outside the repository, which
    no hook here has a say over."""
    try:
        payload = json.load(sys.stdin if stream is None else stream)
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("tool_input"), dict):
        return None
    tool_input = payload["tool_input"]
    # Edit and Write name a file_path, NotebookEdit a notebook_path.
    path = tool_input.get("file_path") or tool_input.get("notebook_path")
    if not isinstance(path, str) or not path:
        return None
    base = root()
    target = Path(path)
    if not target.is_absolute():
        cwd = payload.get("cwd")
        target = (Path(cwd) if isinstance(cwd, str) and cwd else base) / target
    target = target.resolve()
    try:
        name = target.relative_to(base.resolve()).as_posix()
    except ValueError:
        return None
    return target, name
