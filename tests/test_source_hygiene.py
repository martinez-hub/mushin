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
import importlib.metadata
import re
import tomllib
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


# --- what a test may skip, and where a docs check runs ----------------------


def _declared() -> set[str]:
    """The distributions every test environment installs: the core, the
    `eval` extra and the dev group (CI's test legs and min-versions install
    all three, at their locked or lowest versions)."""
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name

    project = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    reqs = [
        *project["project"]["dependencies"],
        *project["project"]["optional-dependencies"]["eval"],
        *(r for r in project["dependency-groups"]["dev"] if isinstance(r, str)),
    ]
    own = canonicalize_name(project["project"]["name"])
    return {canonicalize_name(Requirement(r).name) for r in reqs} - {own}


def _modules_of(dist_name: str) -> set[str]:
    """The importable names a distribution installs: its top-level modules and
    regular packages (a directory with an `__init__.py`), so a namespace
    package that several distributions share (`hydra_plugins`) is none's."""
    files = importlib.metadata.distribution(dist_name).files or []
    names = set()
    for f in files:
        parts = f.parts
        if parts[0] == ".." or parts[0].endswith((".dist-info", ".data")):
            continue
        if f.name == "__init__.py":
            names.add(".".join(parts[:-1]))
        elif len(parts) == 1 and f.suffix in (".py", ".so", ".pyd"):
            names.add(f.name.split(".", 1)[0])
    return names


def _owner(module: str, modules: dict[str, str]) -> str | None:
    """The declared distribution that installs `module` (or a package it is
    in), or None."""
    parts = module.split(".")
    for n in range(len(parts), 0, -1):
        found = modules.get(".".join(parts[:n]))
        if found:
            return found
    return None


def _importorskips(path: Path) -> list[tuple[int, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [
        (node.lineno, node.args[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "importorskip"
        and node.args
        and isinstance(node.args[0], ast.Constant)
        and isinstance(node.args[0].value, str)
    ]


def test_no_test_skips_on_a_package_every_environment_installs():
    """`pytest.importorskip` is for a package a test environment may lack (an
    extra such as `detection`, or inspect-ai). On one the core, `eval` or the
    dev group declares, a failed import is a broken install or floor
    (ipykernel 6.0.2 failed on an undeclared ipython_genutils), and the skip
    hides it. Import it; a platform limit is an explicit skip before the
    import."""
    modules: dict[str, str] = {}
    for dist in sorted(_declared()):
        for name in _modules_of(dist):
            modules.setdefault(name, dist)
    assert {"yaml", "torch", "scipy", "sklearn", "IPython"} - set(modules) == {
        "IPython"
    }, "the map from distributions to modules is incomplete"
    assert _owner("hydra_plugins.hydra_submitit_launcher.config", modules) == (
        "hydra-submitit-launcher"
    )
    found = [
        f"{path.relative_to(ROOT)}:{line}: importorskip({module!r}) ({dist})"
        for path in _python_files([ROOT / "tests"])
        for line, module in _importorskips(path)
        if (dist := _owner(module, modules))
    ]
    assert found == []


# A docs path in code: under docs/ (or `"docs"` joined with `/`), llms.txt,
# llms-full.txt or mkdocs.yml.
_DOCS_PATH = re.compile(r"^(?:docs/.*|.*\bllms(?:-full)?\.txt\b.*|mkdocs\.yml)$", re.S)


def _reads_docs(path: Path) -> bool:
    """Whether a test file names a docs path in code (`ROOT / "docs"`,
    `"docs/llms.txt"`, `mkdocs.yml`; a docstring does not count) or imports
    `_docs_site`, the helper that reads the site's pages."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(
            node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
        )
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    joined = {
        id(side)
        for node in ast.walk(tree)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div)
        for side in (node.left, node.right)
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module == "_docs_site":
            return True
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            continue
        if id(node) in docstrings:
            continue
        if _DOCS_PATH.match(node.value) or (
            node.value == "docs" and id(node) in joined
        ):
            return True
    return False


def _docs_job_tests() -> set[str]:
    ci = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text("utf-8"))
    return {
        test
        for step in ci["jobs"]["docs"]["steps"]
        if "pytest" in step.get("run", "")
        for test in re.findall(r"tests/\S+\.py", step["run"])
    }


def test_a_test_that_reads_the_docs_runs_in_the_docs_job():
    """CI's `test` job skips a docs-only PR, the one most likely to break a
    check of what a page says, so such a check belongs in a file the docs job
    runs on every PR (`tests/test_docs_claims.py` holds the general ones)."""
    in_docs_job = _docs_job_tests()
    assert "tests/test_docs_claims.py" in in_docs_job
    found = [
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if _reads_docs(path)
    ]
    assert "tests/test_llms_txt.py" in found  # the scan sees a docs read
    assert sorted(set(found) - in_docs_job) == []


def test_the_docs_scan_reads_code_not_docstrings(tmp_path):
    path = tmp_path / "test_x.py"
    path.write_text('"""See docs/guides/x.md."""\nX = 1\n', encoding="utf-8")
    assert not _reads_docs(path)
    path.write_text('JOB = ci["jobs"]["docs"]\n', encoding="utf-8")
    assert not _reads_docs(path)  # a job named docs is not a page
    path.write_text('P = ROOT / "docs" / "x.md"\n', encoding="utf-8")
    assert _reads_docs(path)
    # Spelled in pieces, so that this file reads no docs itself.
    path.write_text('P = ROOT / "docs/llms' + '.txt"\n', encoding="utf-8")
    assert _reads_docs(path)


# --- OmegaConf resolvers in test modules ----------------------------------------
#
# pytest imports every test module to collect it, so a resolver a test module
# registers at import time is in OmegaConf's resolver table for the whole
# session. Hydra's joblib launcher pickles that table to its workers, and a
# resolver closing over something that cannot be pickled (an itertools.count)
# then fails every joblib sweep later in the run, far from its cause. A test
# registers its resolver in a fixture and clears it afterwards. The helper
# modules the submitit and SLURM jobs import are the exceptions: a job
# registers its resolvers by importing the module it unpickles its task from,
# so they register at import, with replace=True (`_slurm_tasks` only where
# the variable its driver sets is, which the test process never sets).
_RESOLVER_MODULES = {"tests/_submitit_tasks.py", "tests/_slurm_tasks.py"}


def _module_level_resolvers(path: Path) -> list[int]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    lines = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(node):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "register_new_resolver"
            ):
                lines.append(sub.lineno)
    return lines


def test_no_test_module_registers_a_resolver_at_import():
    found = [
        f"{path.relative_to(ROOT).as_posix()}:{line}"
        for path in _python_files([ROOT / "tests"])
        if path.relative_to(ROOT).as_posix() not in _RESOLVER_MODULES
        for line in _module_level_resolvers(path)
    ]
    assert found == [], (
        "register the resolver in a fixture and clear it afterwards: " + str(found)
    )


def test_the_resolver_scan_sees_module_level_calls_only(tmp_path):
    path = tmp_path / "t.py"
    path.write_text(
        "from omegaconf import OmegaConf\n"
        "OmegaConf.register_new_resolver('a', lambda: 1)\n"
        "def f():\n"
        "    OmegaConf.register_new_resolver('b', lambda: 2)\n"
        "if True:\n"
        "    OmegaConf.register_new_resolver('c', lambda: 3)\n",
        encoding="utf-8",
    )
    assert _module_level_resolvers(path) == [2, 6]
