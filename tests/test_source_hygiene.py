# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Markers in the source that excuse something must say why, and the ones
that cannot be checked must not be there.

ruff enforces the rest of this class (`pyproject.toml`): BLE flags a blind
``except Exception``, RUF100 a ``noqa`` that suppresses nothing, PGH003 and
PGH004 a ``type: ignore`` or ``noqa`` with no code. What ruff cannot see:

- a ``noqa: BLE001`` with no reason after it (``# noqa: BLE001 - <reason>``):
  the reason is the only record of why that swallow is the policy;
- ``pragma: no cover`` in ``src/``: no coverage gate runs, so it hides a
  branch from nothing but the reader (one marked a dead guard; another sat
  on a branch every multi-cell sweep takes);
- a to-do marker with no issue: it records work nobody tracks;
- a warning caught in ``src/`` anywhere but `warn_best_effort`, which logs
  what a warnings filter raised; anywhere else the catch drops the notice
  for the user who asked for the strictest handling;
- a GitHub workflow ``run:`` block that pipes without ``pipefail``: Actions
  runs a step with no ``shell:`` as ``bash -e {0}``, so a pipeline's status is
  its last command's, and ``pytest ... | tee log`` passes when pytest fails.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
PYTHON_DIRS = [ROOT / d for d in ("src", "tests", "scripts", "examples")]


def _python_files(dirs):
    for d in dirs:
        yield from (p for p in sorted(d.rglob("*.py")) if "__pycache__" not in p.parts)


def _text_files(dirs):
    for d in dirs:
        for p in sorted(d.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts:
                continue
            try:
                yield p, p.read_text(encoding="utf-8")
            except UnicodeDecodeError:  # a binary fixture: no comments to read
                continue


def _hits(files, pattern):
    return [
        f"{path.relative_to(ROOT)}:{n}: {line.strip()}"
        for path, text in files
        for n, line in enumerate(text.splitlines(), 1)
        if pattern.search(line)
    ]


# --- markers in Python and text files ----------------------------------------

# A `noqa` naming BLE001, then no ` - <reason>`.
_BLE_WITHOUT_REASON = re.compile(r"noqa:\s*(?:[A-Z]+\d+\s*,\s*)*BLE001\b(?!.*\s-\s+\S)")
# Spelled in pieces, so that this file holds none of the markers it looks for.
_PRAGMA = re.compile("pragma: " + "no cover")
_TODO = re.compile(
    r"\b(?:" + "|".join(["TO" + "DO", "FIX" + "ME", "X" + "XX"]) + r")\b"
)
_ISSUE = re.compile(r"#\d+")


def test_every_blind_except_noqa_gives_its_reason():
    files = ((p, p.read_text(encoding="utf-8")) for p in _python_files(PYTHON_DIRS))
    assert _hits(files, _BLE_WITHOUT_REASON) == [], (
        "write the reason the swallow is the policy: `# noqa: BLE001 - <reason>`"
    )


def test_src_has_no_coverage_pragma():
    files = ((p, p.read_text(encoding="utf-8")) for p in _python_files([SRC]))
    assert _hits(files, _PRAGMA) == [], (
        "no coverage gate runs: delete the pragma (and the branch, if it is dead)"
    )


def test_every_todo_cites_an_issue():
    found = [
        hit
        for hit in _hits(_text_files([SRC, ROOT / "tests"]), _TODO)
        if not _ISSUE.search(hit.split(": ", 1)[1])
    ]
    assert found == [], "open an issue and cite it (`#NNN`), or do the work"


def _catches_a_warning(handler: ast.ExceptHandler) -> bool:
    types = handler.type.elts if isinstance(handler.type, ast.Tuple) else [handler.type]
    for t in types:
        name = t.attr if isinstance(t, ast.Attribute) else getattr(t, "id", "")
        if name.endswith("Warning"):
            return True
    return False


def test_a_warning_is_caught_in_src_only_by_warn_best_effort():
    found = set()
    for path in _python_files([SRC]):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found |= {
            f"{path.relative_to(ROOT)}:{node.lineno}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ExceptHandler)
            and node.type is not None
            and _catches_a_warning(node)
        }
    assert sorted(found - _warn_best_effort_handlers()) == [], (
        "a warning that must not fail the work goes through "
        "mushin._console.warn_best_effort, which logs what a filter raised"
    )


def _warn_best_effort_handlers() -> set[str]:
    path = SRC / "mushin" / "_console.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    [fn] = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "warn_best_effort"
    ]
    return {
        f"{path.relative_to(ROOT)}:{n.lineno}"
        for n in ast.walk(fn)
        if isinstance(n, ast.ExceptHandler)
    }


# --- pipefail in GitHub workflows ---------------------------------------------

_EXPRESSION = re.compile(r"\$\{\{.*?\}\}", re.S)
_HEREDOC = re.compile(r"<<(-?)[ \t]*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\2")
_SET_PIPEFAIL = re.compile(
    r"^[ \t]*set[ \t]+(?:-[A-Za-z]+[ \t]+)*-[A-Za-z]*o[ \t]+pipefail\b", re.M
)
# Shells whose `|` is not a POSIX pipe; a step that names one is not judged.
_OTHER_SHELLS = {"pwsh", "powershell", "cmd", "python"}


def _first_pipe(script: str) -> int | None:
    """Offset of the first shell pipe (``|`` or ``|&``, not ``||``) in a
    ``run:`` block, or None. Quotes, comments, heredoc bodies and ``${{ }}``
    expressions hold no pipe; a command substitution does, inside double
    quotes too. It reports more rather than less: a ``|`` in a case pattern
    or in ``$(( ))`` arithmetic counts, which a ``shell: bash`` then covers
    harmlessly."""
    text = _EXPRESSION.sub(lambda m: " " * len(m.group()), script)
    code = ("", "$(", "(", "`")
    ctx = [""]
    heredocs: list[tuple[bool, str]] = []
    word_start = True
    i, n = 0, len(text)
    while i < n:
        c, top = text[i], ctx[-1]
        if top in ("'", "$'"):
            if c == "\\" and top == "$'":
                i += 2
                continue
            if c == "'":
                ctx.pop()
            i += 1
            continue
        if c == "\\":
            i += 2
            word_start = False
            continue
        if top == '"':
            if c == '"':
                ctx.pop()
            elif text.startswith("$(", i):
                ctx.append("$(")
                i += 2
                word_start = True
                continue
            elif c == "`":
                ctx.append("`")
            i += 1
            continue
        assert top in code
        if c == "\n" and heredocs:
            i += 1
            for strip_tabs, word in heredocs:
                while i < n:
                    end = text.find("\n", i)
                    end = n if end == -1 else end
                    line = text[i:end]
                    i = end + 1
                    if (line.lstrip("\t") if strip_tabs else line) == word:
                        break
            heredocs = []
            word_start = True
            continue
        if text.startswith("<<<", i):
            i += 3
            word_start = True
            continue
        heredoc = _HEREDOC.match(text, i)
        if heredoc:
            heredocs.append((heredoc.group(1) == "-", heredoc.group(3)))
            i = heredoc.end()
            word_start = False
            continue
        if c == "#" and word_start:
            end = text.find("\n", i)
            i = n if end == -1 else end
            continue
        if text.startswith("$'", i):
            ctx.append("$'")
            i += 2
            continue
        if c in "'\"":
            ctx.append(c)
        elif text.startswith("$(", i):
            ctx.append("$(")
            i += 2
            word_start = True
            continue
        elif c == "(":
            ctx.append("(")
        elif c == ")" and top in ("$(", "("):
            ctx.pop()
        elif c == "`":
            if top == "`":
                ctx.pop()
            else:
                ctx.append("`")
        elif c == "|":
            if text.startswith("||", i):
                i += 2
                word_start = True
                continue
            return i
        word_start = c in " \t\n;&|()<>"
        i += 1
    return None


@pytest.mark.parametrize(
    ("script", "piped"),
    [
        ("pytest -q | tee out.txt", True),
        ("a |& b", True),
        ('x="$(git diff | head -1)"', True),
        ("x=$(printf '%s' \"$J\" | jq .)", True),
        ("cat <<'PY'\nprint('a' | 'b')\nPY\nfoo | bar", True),
        ("cat <<EOF\ndon't\nEOF\nfoo | bar", True),
        ("a || b", False),
        ("grep -E 'a|b' f", False),
        ('echo "a|b"', False),
        ("echo $'it\\'s | here'", False),
        ("# a | b\necho ok", False),
        ("x=${#arr} # c | d", False),
        ("if [ ${{ a || b }} ]; then :; fi", False),
        ("python - <<'PY'\nprint(1 | 2)\nPY", False),
        ('grep x <<< "$a" || [ $? -eq 1 ]', False),
    ],
)
def test_the_pipe_finder_reads_shell_as_bash_does(script, piped):
    assert (_first_pipe(script) is not None) is piped


def _steps():
    for wf in sorted((ROOT / ".github" / "workflows").glob("*.y*ml")):
        doc = yaml.safe_load(wf.read_text(encoding="utf-8"))
        default = ((doc.get("defaults") or {}).get("run") or {}).get("shell")
        for job_name, job in (doc.get("jobs") or {}).items():
            job_default = ((job.get("defaults") or {}).get("run") or {}).get("shell")
            for n, step in enumerate(job.get("steps") or []):
                if "run" in step:
                    shell = step.get("shell") or job_default or default
                    where = f"{wf.name}: {job_name}: {step.get('name') or f'step {n}'}"
                    yield where, shell, step["run"]


def test_steps_are_found():
    assert sum(1 for _ in _steps()) > 50


def test_every_workflow_pipe_runs_under_pipefail():
    """`shell: bash` (Actions' `bash --noprofile --norc -eo pipefail {0}`), a
    custom shell that sets pipefail, or `set -o pipefail` before the pipe."""
    found = []
    for where, shell, script in _steps():
        pipe = _first_pipe(script)
        if pipe is None or (shell or "").split(" ")[0] in _OTHER_SHELLS:
            continue
        if shell == "bash" or "pipefail" in (shell or ""):
            continue
        set_pipefail = _SET_PIPEFAIL.search(script)
        if set_pipefail and set_pipefail.start() < pipe:
            continue
        found.append(where)
    assert found == [], (
        "a pipeline's status is its last command's without pipefail: give the "
        "step `shell: bash`, or avoid the pipe"
    )
