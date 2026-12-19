# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The Claude Code hooks for contributors (`.claude/settings.json`): each is
run as Claude Code runs it, a script given the tool call's JSON on stdin."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
HOOKS = ROOT / ".claude" / "hooks"
SETTINGS = json.loads((ROOT / ".claude" / "settings.json").read_text("utf-8"))
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}


def _hook(script: str, payload, project: Path) -> subprocess.CompletedProcess:
    stdin = payload if isinstance(payload, str) else json.dumps(payload)
    return subprocess.run(
        [sys.executable, str(HOOKS / script)],
        input=stdin,
        capture_output=True,
        text=True,
        env={**os.environ, "CLAUDE_PROJECT_DIR": str(project)},
        timeout=60,
        check=False,
    )


def _edit(path, **extra) -> dict:
    return {"tool_name": "Edit", "tool_input": {"file_path": str(path)}, **extra}


def _scripts(event: str) -> list[str]:
    """The scripts the settings run on ``event``, for the edit tools."""
    found = []
    for entry in SETTINGS["hooks"][event]:
        assert set(entry["matcher"].split("|")) == EDIT_TOOLS
        for hook in entry["hooks"]:
            words = shlex.split(hook["command"])
            # The project's environment, as `uv sync` left it.
            assert words[:4] == ["uv", "run", "--no-sync", "--project"], words
            found.append(Path(words[-1]).name)
    return found


def test_the_settings_run_each_hook_on_every_edit_tool():
    assert _scripts("PreToolUse") == ["refuse_generated.py"]
    assert _scripts("PostToolUse") == ["format_edited.py"]
    for script in ("refuse_generated.py", "format_edited.py"):
        assert (HOOKS / script).is_file()


@pytest.mark.parametrize(
    "name, says",
    [("CHANGELOG.md", "changes/"), ("uv.lock", "uv lock")],
)
def test_an_edit_to_a_generated_file_is_refused(name, says):
    done = _hook("refuse_generated.py", _edit(ROOT / name), ROOT)
    assert done.returncode == 2, done
    assert says in done.stderr


def test_a_relative_path_is_read_from_the_calls_working_directory():
    payload = {**_edit("uv.lock"), "cwd": str(ROOT)}
    assert _hook("refuse_generated.py", payload, ROOT).returncode == 2
    payload = {**_edit("../uv.lock"), "cwd": str(ROOT / "changes")}
    assert _hook("refuse_generated.py", payload, ROOT).returncode == 2


@pytest.mark.parametrize(
    "payload",
    [
        _edit(ROOT / "changes" / "README.md"),
        _edit(ROOT / "changes" / "CHANGELOG.md"),
        {"tool_name": "NotebookEdit", "tool_input": {"notebook_path": "x.ipynb"}},
        {"tool_name": "Edit", "tool_input": {}},
        {"tool_name": "Edit"},
        [],
        "not json",
    ],
)
def test_any_other_edit_or_input_goes_through(payload):
    done = _hook("refuse_generated.py", payload, ROOT)
    assert done.returncode == 0, done
    assert done.stderr == ""


def test_a_file_outside_the_repository_is_not_refused(tmp_path):
    done = _hook("refuse_generated.py", _edit(tmp_path / "CHANGELOG.md"), ROOT)
    assert done.returncode == 0, done


def test_an_edited_python_file_is_formatted(tmp_path):
    path = tmp_path / "module.py"
    path.write_text("x=[1,\n 2]\n", encoding="utf-8")
    done = _hook("format_edited.py", _edit(path), tmp_path)
    assert done.returncode == 0, done
    assert path.read_text(encoding="utf-8") == "x = [1, 2]\n"


def test_a_markdown_files_python_blocks_are_formatted(tmp_path):
    path = tmp_path / "page.md"
    path.write_text("# Page\n\n```python\nx=1\n```\n", encoding="utf-8")
    assert _hook("format_edited.py", _edit(path), tmp_path).returncode == 0
    assert path.read_text(encoding="utf-8") == "# Page\n\n```python\nx = 1\n```\n"


@pytest.mark.parametrize(
    "name, text",
    [
        # Midway through a change: ruff cannot parse it, and leaves it.
        ("broken.py", "def f(:\n"),
        # Not a file ruff formats.
        ("notes.txt", "x=1\n"),
    ],
)
def test_a_file_ruff_cannot_format_is_left_as_it_is(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    done = _hook("format_edited.py", _edit(path), tmp_path)
    assert done.returncode == 0, done
    assert path.read_text(encoding="utf-8") == text


def test_a_file_outside_the_repository_is_not_formatted(tmp_path):
    project = tmp_path / "project"
    project.mkdir()
    path = tmp_path / "elsewhere.py"
    path.write_text("x=1\n", encoding="utf-8")
    assert _hook("format_edited.py", _edit(path), project).returncode == 0
    assert path.read_text(encoding="utf-8") == "x=1\n"


def test_a_local_settings_file_is_not_committed():
    """Claude Code keeps a contributor's own settings, and the permissions
    they grant, in settings.local.json beside the shared file."""
    done = subprocess.run(
        ["git", "check-ignore", "-q", ".claude/settings.local.json"],
        cwd=ROOT,
        check=False,
    )
    assert done.returncode == 0
