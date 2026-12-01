# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs in a notebook task's code record.

A notebook has no file to compare: ``resume=True`` and ``cache_dir=`` compare
the definitions the task reaches through the kernel's namespace, and the
project modules its cells and its reached code name. The invariant each fix
below restored: an edit to code the task can reach (a cell's class, a project
submodule, a definition below a form feed) changes the record, and an edit to
code it cannot reach does not. Each property drives a simulated kernel (cells
compiled under IPython's names, kept in ``linecache`` as IPython keeps them)
through generated cells and edits, over a project package written per example.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import importlib
import importlib.util
import itertools
import linecache
import sys
import tempfile
import types
import warnings
from pathlib import Path
from unittest import mock

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

import mushin._resume as resume
from mushin._resume import changed_project_code, project_fingerprints

_KERNELS = itertools.count()
_CELLS = itertools.count(1)
_PACKAGES = itertools.count()


class Kernel:
    """A kernel's namespace as IPython keeps it: each cell compiled under a
    name that linecache serves from memory (no mtime, as IPython 8.6+ writes
    it), run in a module that has no file. With ``history``, each cell is also
    stored in a shell's input history as IPython stores it (as compiled,
    without trailing newlines), and kept as IPython keeps it: as its
    ``str.splitlines()`` lines."""

    def __init__(self, history: list | None = None):
        self.module = types.ModuleType(f"mushin_t_rcn_kernel_{next(_KERNELS)}")
        sys.modules[self.module.__name__] = self.module
        self.ns = self.module.__dict__
        self.names: list[str] = []
        self.history = history

    def run(self, text: str) -> None:
        digest = hashlib.sha1(text.encode()).hexdigest()[:12]
        # Numbered across kernels: no two examples share a cell's name.
        name = f"<ipython-input-{next(_CELLS)}-{digest}>"
        if self.history is not None:
            lines = [line + "\n" for line in text.splitlines()]
            self.history.append(text.rstrip("\n"))
        else:
            lines = text.splitlines(True)
        linecache.cache[name] = (len(text), None, lines, name)
        self.names.append(name)
        # As IPython compiles a cell: without this module's future import.
        exec(compile(text, name, "exec", dont_inherit=True), self.ns)

    def close(self) -> None:
        sys.modules.pop(self.module.__name__, None)
        for name in self.names:
            linecache.cache.pop(name, None)


@contextlib.contextmanager
def _kernel(history: list | None = None):
    kernel = Kernel(history)
    try:
        yield kernel
    finally:
        kernel.close()


def _record(kernel_or_root, name: str = "task") -> dict:
    """The record's code entries for the kernel's ``name`` (or a root), with
    the record's own warnings (a file edited after this process loaded it)
    silenced: each property checks what the record holds."""
    root = (
        kernel_or_root.ns[name]
        if isinstance(kernel_or_root, Kernel)
        else kernel_or_root
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        record = project_fingerprints(root)
    assert record is not None
    return record["code"]


def _changed(before: dict, after: dict) -> list[str]:
    """The keys a resume would re-run for (``changed_project_code``)."""
    return changed_project_code({"code": before}, {"code": after}) or []


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A directory for each example's project (``tempfile.mkdtemp`` in it)."""
    return tmp_path_factory.mktemp("notebook_projects")


#: The source of each module of the generated package: what the cells' code
#: names in it (a function, a base class, a constant, a decorator).
SUB_SOURCE = (
    "def f(x):\n    return x + 1\n\n\nclass Base:\n    pass\n\n\nCONST = 1\n\n\n"
    "def deco(fn):\n    return fn\n\n\nVALUE = {V}\n"
)


@contextlib.contextmanager
def _package(base_dir: Path):
    """A fresh project package (``pkg``, ``pkg.sub``, ``pkg.other``,
    ``pkg.a``, ``pkg.a.b``) on ``sys.path`` under a name no other example
    uses; yields ``(name, edit)``, where ``edit(dotted, value)`` rewrites a
    module's ``VALUE``. None of it is imported yet."""
    name = f"mushin_t_rcn_pkg{next(_PACKAGES)}"
    root = Path(tempfile.mkdtemp(dir=base_dir))
    (root / name / "a").mkdir(parents=True)
    (root / name / "__init__.py").write_text("INIT = 0\n")
    (root / name / "a" / "__init__.py").write_text("")
    files = {
        f"{name}.sub": root / name / "sub.py",
        f"{name}.other": root / name / "other.py",
        f"{name}.a.b": root / name / "a" / "b.py",
    }
    for path in files.values():
        path.write_text(SUB_SOURCE.replace("{V}", "1"))

    def edit(dotted: str, value: int) -> None:
        files[dotted].write_text(SUB_SOURCE.replace("{V}", str(value)))

    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield name, edit
    finally:
        sys.path.remove(str(root))
        for module in [m for m in sys.modules if m.partition(".")[0] == name]:
            sys.modules.pop(module)


def _fill(template: str, **parts: str) -> str:
    """``template`` with each ``{KEY}`` replaced (cells hold dict braces)."""
    for key, value in parts.items():
        template = template.replace("{" + key + "}", value)
    return template


def _no_cell_scan():
    """The scan of every module the kept cells import (#294) turned off: it
    records any module a cell imports, so it would hide what the reached
    code's own reading (#291, #293) misses."""
    return mock.patch.object(resume, "_kept_cell_reading", lambda *scan: (set(), {}))


# --- a definition an annotation names (B029, #335) --------------------------------

HELPER = "class Helper:\n    def m(self):\n        return {V}\n"

#: Reached code with an annotation ``{H}``: ``(cells, whether a hint reader
#: evaluates it)``. A local variable's annotation is never evaluated.
ANNOTATED = {
    "parameter": (["def task(a: {H}):\n    return a\n"], True),
    "return": (["def task(a) -> {H}:\n    return a\n"], True),
    "keyword-only": (["def task(a, *, b: {H} = None):\n    return a\n"], True),
    "star argument": (["def task(a, *rest: {H}):\n    return a\n"], True),
    "reached method": (
        [
            "class Model:\n    def fit(self, h: {H}):\n        return 1\n",
            "def task(a):\n    return Model().fit(a)\n",
        ],
        True,
    ),
    "reached dataclass field": (
        [
            "import dataclasses\n\n\n@dataclasses.dataclass\nclass Cfg:\n"
            "    h: {H} = None\n",
            "def task(a):\n    return Cfg()\n",
        ],
        True,
    ),
    "nested function": (
        [
            "def task(a):\n    def inner(h: {H}):\n        return h\n\n    return inner(a)\n"
        ],
        True,
    ),
    "local variable": (["def task(a):\n    h: {H} = a\n    return h\n"], False),
}
#: How the annotation names ``Helper``.
NAMINGS = [
    "Helper",
    "'Helper'",
    "list['Helper']",
    "\"list['Helper']\"",
    "'Helper | None'",
]


@given(
    site=st.sampled_from(sorted(ANNOTATED)),
    naming=st.sampled_from(NAMINGS),
    future=st.booleans(),
    values=st.lists(st.integers(0, 3), min_size=2, max_size=4),
)
@example(site="parameter", naming="Helper", future=False, values=[1, 2])
@example(site="parameter", naming="'Helper'", future=False, values=[1, 2])
@example(site="reached dataclass field", naming="Helper", future=False, values=[1, 2])
@settings(deadline=None)
def test_a_cell_definition_an_annotation_names_is_compared(
    site, naming, future, values
):
    """Re-running the cell of a class that an annotation of the reached code
    names, with another body, changes the record exactly when a type-hint
    reader would evaluate that annotation (not a local variable's); the same
    body again leaves it as it was.

    Regression: 0.19.0 (#335): a notebook class named only in an annotation
    (`def task(x: Helper)`, `x: "Helper"`, a dataclass field) was not
    compared, so editing it reused the completed cells."""
    cells, evaluated = ANNOTATED[site]
    future_line = "from __future__ import annotations\n\n\n" if future else ""
    with _kernel() as kernel:
        kernel.run(_fill(HELPER, V=str(values[0])))
        for cell in cells:
            kernel.run(future_line + _fill(cell, H=naming))
        record = _record(kernel)
        for before, after in itertools.pairwise(values):
            kernel.run(_fill(HELPER, V=str(after)))
            again = _record(kernel)
            if evaluated and after != before:
                assert "Helper (notebook)" in _changed(record, again)
            elif not evaluated:
                assert again == record
            record = again


# --- a class with no method of its own (B044, #295) --------------------------------

#: Classes no method of their own locates: ``{V}`` is the edited value.
METHODLESS = {
    "constants": "class Cfg:\n    LR = {V}\n    STEPS = 10\n",
    "dataclass": (
        "import dataclasses\n\n\n@dataclasses.dataclass\nclass Cfg:\n"
        "    lr: float = {V}\n    steps: int = 10\n"
    ),
    "Enum": "import enum\n\n\nclass Cfg(enum.Enum):\n    LR = {V}\n    STEPS = 99\n",
    "subclass of a constants class": "class Cfg(Base0):\n    LR = {V}\n",
    "every method wrapped": (
        "class Cfg:\n    @wrap\n    def f(self, x):\n        return x * {V}\n"
    ),
}
#: What the other cells hold: a base for the subclass, and a notebook
#: decorator whose wrapper keeps no `__wrapped__`, so its code is that cell's.
SUPPORT = [
    "class Base0:\n    K = 1\n",
    "def wrap(fn):\n    def wrapper(*a):\n        return fn(*a)\n\n    return wrapper\n",
]
#: How the task reaches the class.
CLASS_REACH = {
    "by name": ["def task(a):\n    return (Cfg, a)\n"],
    "through a helper": [
        "def helper():\n    return Cfg\n",
        "def task(a):\n    return (helper(), a)\n",
    ],
    "as a base": [
        "class Child(Cfg):\n    def go(self):\n        return 1\n",
        "def task(a):\n    return Child().go()\n",
    ],
}


@given(
    kind=st.sampled_from(sorted(METHODLESS)),
    reach=st.sampled_from(sorted(CLASS_REACH)),
    values=st.lists(st.integers(0, 3), min_size=2, max_size=4),
    task_first=st.booleans(),
)
@example(kind="constants", reach="by name", values=[1, 2], task_first=False)
@example(kind="Enum", reach="by name", values=[1, 2], task_first=False)
@settings(deadline=None)
def test_a_class_with_no_method_of_its_own_is_compared(kind, reach, values, task_first):
    """Re-running the cell of a class the task reaches that has no method of
    its own (a class of constants, a dataclass, an `Enum`, one whose every
    method a notebook decorator wraps) with another value changes the record.

    Regression: 0.17.1 (#295): such a class was found through its methods
    only, so it had none to be found by and editing it reused the cells."""
    # An Enum with members cannot be subclassed.
    assume(not (kind == "Enum" and reach == "as a base"))
    with _kernel() as kernel:
        for cell in SUPPORT:
            kernel.run(cell)
        reach_cells = CLASS_REACH[reach]
        if task_first and reach == "by name":
            # The task's cell may run first: its name is looked up when it runs.
            kernel.run(reach_cells[0])
            kernel.run(_fill(METHODLESS[kind], V=str(values[0])))
        else:
            kernel.run(_fill(METHODLESS[kind], V=str(values[0])))
            for cell in reach_cells:
                kernel.run(cell)
        record = _record(kernel)
        for before, after in itertools.pairwise(values):
            kernel.run(_fill(METHODLESS[kind], V=str(after)))
            if reach == "as a base":
                kernel.run(reach_cells[0])  # a subclass is made from the class
            again = _record(kernel)
            if after != before:
                assert _changed(record, again), (record, again)
            record = again


# --- a cell split where `compile` does not end a line (B040, #299) -----------------

#: The characters `str.splitlines` ends a line at and `compile` does not.
SPLIT_ONLY = ["\f", "\v", "\x1c", "\x1d", "\x1e", "\x85", "\u2028", "\u2029"]
#: Where a cell can hold one above a definition; each compiles.
SPLIT_HEADS = {
    "comment": "# a{c}b\n",
    "triple-quoted string": 'S = """a{c}b"""\n',
    "string": 'S = "a{c}b"\n',
    # Outside a string or a comment only a form feed is whitespace.
    "page break": "x = 1\f\n",
}
#: The definition below it, edited by ``{V}``.
SPLIT_DEFINITIONS = {
    "function": (
        "def helper(a):\n    return a * {V}\n",
        "def task(a):\n    return helper(a)\n",
    ),
    "lambda": ("helper = lambda a: a * {V}\n", "def task(a):\n    return helper(a)\n"),
    "class": (
        "class Helper:\n    def f(self, a):\n        return a * {V}\n",
        "def task(a):\n    return Helper().f(a)\n",
    ),
}


class _HistoryShell:
    """A shell with IPython's input history and event hooks, nothing more."""

    def __init__(self):
        self.events = types.SimpleNamespace(
            register=lambda *a: None, unregister=lambda *a: None
        )
        self.user_ns = {"__name__": "mushin_t_rcn_fake_shell"}
        self.history_manager = types.SimpleNamespace(input_hist_parsed=[""])

    def transform_cell(self, raw):
        return raw


@given(
    char=st.sampled_from(SPLIT_ONLY),
    head=st.sampled_from(sorted(SPLIT_HEADS)),
    heads=st.integers(1, 3),
    definition=st.sampled_from(sorted(SPLIT_DEFINITIONS)),
    values=st.lists(st.integers(0, 3), min_size=2, max_size=5),
)
@example(char="\f", head="page break", heads=1, definition="function", values=[2, 3, 3])
@settings(deadline=None)
def test_a_definition_below_a_line_break_compile_ignores_is_compared(
    char, head, heads, definition, values
):
    """For a definition below any number of characters that end a line for
    `str.splitlines` but not for `compile` (a form feed, U+2028, ...), the
    record changes exactly when a re-run of its cell changes the definition:
    an edit is seen, and the same text again keeps the digest.

    Regression: 0.17.2 (#299): IPython keeps a cell as its `splitlines()`
    lines, so such a definition was not found where its code said, got one
    fixed digest and an edit to it reused the cells."""
    shell = _HistoryShell()
    history = shell.history_manager.input_hist_parsed
    cell, task = SPLIT_DEFINITIONS[definition]
    key = ("Helper" if definition == "class" else "helper") + " (notebook)"
    above = _fill(SPLIT_HEADS[head], c=char) * heads
    with mock.patch.object(resume, "_shell", lambda: shell), _kernel(history) as kernel:
        kernel.run(task)
        digests = []
        for value in values:
            kernel.run(above + _fill(cell, V=str(value)))
            digests.append(_record(kernel)[key])
    for (one, d1), (two, d2) in itertools.combinations(
        zip(values, digests, strict=True), 2
    ):
        assert (d1 == d2) is (one == two)


# --- project submodules the notebook's code reaches (B041, B042, B043) -------------

#: Cells and a task that reach module ``{M}`` (``{P}.sub`` or ``{P}.a.b``) in
#: one way each. ``{P}`` is the package, ``{S}`` the module's path in it,
#: ``{PARENT}`` and ``{LEAF}`` its parent and its own name.
SUBMODULE_REACH = {
    # #291: a cell's `import pkg.sub` binds only `pkg`.
    "task body": (["import {M}\n"], "def task(a):\n    return {M}.f(a)\n"),
    "helper body": (
        ["import {M}\n", "def helper(x):\n    return {M}.f(x)\n"],
        "def task(a):\n    return helper(a)\n",
    ),
    "class base": (
        [
            "import {M}\n",
            "class Model({M}.Base):\n    def f(self, x):\n        return x\n",
        ],
        "def task(a):\n    return Model().f(a)\n",
    ),
    "decorator": (
        ["import {M}\n", "@{M}.deco\ndef helper(x):\n    return x\n"],
        "def task(a):\n    return helper(a)\n",
    ),
    "default": (
        ["import {M}\n", "def helper(x, g={M}.f):\n    return g(x)\n"],
        "def task(a):\n    return helper(a)\n",
    ),
    "class attribute": (
        [
            "import {M}\n",
            "class Model:\n    K = {M}.CONST\n\n    def f(self, x):\n        return x * self.K\n",
        ],
        "def task(a):\n    return Model().f(a)\n",
    ),
    "import in the body": ([], "def task(a):\n    import {M}\n\n    return {M}.f(a)\n"),
    "from-import in the body": (
        [],
        "def task(a):\n    from {PARENT} import {LEAF}\n\n    return {LEAF}.f(a)\n",
    ),
    # #293: through an alias of the package, a function's import, a class body's.
    "package alias": (
        ["import {M}\n", "m = {P}\n"],
        "def task(a):\n    return m.{S}.f(a)\n",
    ),
    "parameter default": (
        ["import {M}\n"],
        "def task(a, m={P}):\n    return m.{S}.f(a)\n",
    ),
    "factory's import": (
        [
            "def make():\n    import {M}\n\n    class Model({M}.Base):\n"
            "        def f(self, x):\n            return x\n\n    return Model\n",
            "Model = make()\n",
        ],
        "def task(a):\n    return Model().f(a)\n",
    ),
    "class body import": (
        [
            "class Model:\n    import {M} as s\n\n    def f(self, x, g=s.f):\n"
            "        return g(x)\n",
        ],
        "def task(a):\n    return Model().f(a)\n",
    ),
    "local alias": (
        ["import {M}\n"],
        "def task(a):\n    m = {P}\n    return m.{S}.f(a)\n",
    ),
    "alias of a local alias": (
        ["import {M}\n"],
        "def task(a):\n    m = {P}\n    n = m\n    return n.{S}.f(a)\n",
    ),
    "local alias of the submodule": (
        ["import {M}\n"],
        "def task(a):\n    s = {M}\n    return s.f(a)\n",
    ),
    "alias in a factory's closure": (
        ["import {M}\n"],
        "def make(lib):\n    m = lib\n\n    def task(a):\n        return m.{S}.f(a)\n\n"
        "    return task\n\n\ntask = make({P})\n",
    ),
    "factory's default": (
        ["import {M}\n"],
        "def make():\n    import {PARENT} as s\n\n    def task(a, lib=s):\n"
        "        return lib.{LEAF}.f(a)\n\n    return task\n\n\ntask = make()\n",
    ),
}

#: The reaches whose task cell reads the package when it runs.
EVALUATED_AT_DEFINITION = {"parameter default", "alias in a factory's closure"}

#: Cells the task never reaches: they import and name another submodule.
UNREACHED_CELLS = [
    "import {P}.other\n",
    "def unused(x):\n    return {P}.other.f(x)\n",
]


@given(
    reach=st.sampled_from(sorted(SUBMODULE_REACH)),
    module=st.sampled_from(["sub", "a.b"]),
    unreached=st.lists(st.sampled_from(UNREACHED_CELLS), max_size=2),
    task_first=st.booleans(),
)
@example(reach="task body", module="sub", unreached=[], task_first=False)
@example(reach="local alias", module="sub", unreached=[], task_first=False)
@example(reach="parameter default", module="sub", unreached=[], task_first=False)
@settings(deadline=None)
def test_a_submodule_the_reached_code_names_is_compared(
    base, reach, module, unreached, task_first
):
    """Whatever way the reached code names a project submodule (through its
    package, an alias of it, a default, a function's or a class body's
    import), the submodule's file is in the record and editing it changes the
    record; a submodule only unreached code names is not in it. (The scan of
    every module a cell imports, which would record it anyway, is off: this
    is the reached code's own reading.)

    Regression: 0.17.1 (#291, #293): `import pkg.sub` in a cell, then
    `pkg.sub.f` in the task (or through `m = pkg`, `m=pkg` as a default, an
    import inside a function) did not record `pkg/sub.py`, so editing it
    reused the cells."""
    # A default, or a factory called in the task's cell, runs when that cell
    # does: the package must be imported by then, as in a notebook.
    assume(not (task_first and reach in EVALUATED_AT_DEFINITION))
    with _package(base) as (pkg, edit), _no_cell_scan(), _kernel() as kernel:
        dotted = f"{pkg}.{module}"
        parent, _, leaf = dotted.rpartition(".")
        parts = dict(M=dotted, P=pkg, S=module, PARENT=parent, LEAF=leaf)
        cells, task = SUBMODULE_REACH[reach]
        if task_first:
            kernel.run(_fill(task, **parts))
        for cell in [*cells, *unreached]:
            kernel.run(_fill(cell, **parts))
        if not task_first:
            kernel.run(_fill(task, **parts))
        record = _record(kernel)
        assert f"{dotted} (file)" in record, sorted(record)
        assert f"{pkg}.other (file)" not in record
        edit(dotted, 2)
        assert f"{dotted} (file)" in _changed(record, _record(kernel))


#: The ways a cell imports a submodule ``{M}`` (``{N}`` numbers the cell).
IMPORT_FORMS = [
    "import {M}\n",
    "import {M} as alias{N}\n",
    "from {PARENT} import {LEAF}\n",
    "from {M} import f as f{N}\n",
    "if True:\n    import {M}\n",
    "try:\n    import {M}\nexcept ImportError:\n    pass\n",
]


#: How the task reaches the first imported module ``{P}.{S}``, in ways the
#: syntax cannot follow: ``(cells, task)``.
INDIRECT_REACH = {
    "names none": ([], "def task(a):\n    return a\n"),
    "conditional local": (
        [],
        "def task(a):\n    m = {P} if a else None\n    return m.{S}.f(a)\n",
    ),
    "argument": (
        ["def helper(m, x):\n    return m.{S}.f(x)\n"],
        "def task(a):\n    return helper({P}, a)\n",
    ),
    "call's result": (
        ["def get():\n    return {P}\n"],
        "def task(a):\n    return get().{S}.f(a)\n",
    ),
}


@given(
    imports=st.lists(
        st.tuples(
            st.sampled_from(["sub", "other", "a.b"]), st.sampled_from(IMPORT_FORMS)
        ),
        min_size=1,
        max_size=4,
    ),
    reach=st.sampled_from(sorted(INDIRECT_REACH)),
    task_first=st.booleans(),
    edited=st.integers(0, 3),
)
@example(
    imports=[("sub", "import {M}\n")], reach="names none", task_first=False, edited=0
)
@example(
    imports=[("sub", "import {M}\n")],
    reach="conditional local",
    task_first=False,
    edited=0,
)
@settings(deadline=None)
def test_every_project_module_a_cell_imports_is_compared(
    base, imports, reach, task_first, edited
):
    """Every project module a kept cell imports, in any import form, is in
    the record however the task reaches it (not at all, a local name, an
    argument, a call's result), and editing it changes the record; a module
    no cell imports is not in it.

    Regression: 0.17.1 (#294): only a module the task's code named was
    compared, so a module the task reached otherwise (`m = pkg if a else
    None`, an argument, a call's result) was edited without the cells
    re-running."""
    with _package(base) as (pkg, edit), _kernel() as kernel:
        cells, task = INDIRECT_REACH[reach]
        parts = dict(P=pkg, S=imports[0][0])
        if task_first:
            kernel.run(_fill(task, **parts))
        for n, (module, form) in enumerate(imports):
            dotted = f"{pkg}.{module}"
            parent, _, leaf = dotted.rpartition(".")
            kernel.run(_fill(form, M=dotted, N=str(n), PARENT=parent, LEAF=leaf))
        for cell in cells:
            kernel.run(_fill(cell, **parts))
        if not task_first:
            kernel.run(_fill(task, **parts))
        record = _record(kernel)
        imported = {f"{pkg}.{module}" for module, _ in imports}
        for module in ("sub", "other", "a.b"):
            dotted = f"{pkg}.{module}"
            assert (f"{dotted} (file)" in record) is (dotted in imported), sorted(
                record
            )
        target = sorted(imported)[edited % len(imported)]
        edit(target, 2)
        assert f"{target} (file)" in _changed(record, _record(kernel))


# --- a module loaded through importlib.util.LazyLoader (B039, #304) ----------------

_LAZY = itertools.count()


def _lazy(name: str):
    """As `lazy_loader.load` does: the module's file runs on its first read."""
    spec = importlib.util.find_spec(name)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@given(
    reach=st.sampled_from(["notebook name", "task's import", "partial", "provenance"]),
    shape=st.sampled_from(["module", "package"]),
    broken=st.booleans(),
    used=st.booleans(),
)
@example(reach="notebook name", shape="module", broken=True, used=False)
@example(reach="task's import", shape="package", broken=False, used=True)
@settings(deadline=None)
def test_taking_the_record_never_runs_a_lazy_loader_module(
    base, reach, shape, broken, used
):
    """However the record (or provenance) comes to a module that
    `importlib.util.LazyLoader` made, taking it runs none of its code: the
    module stays unloaded, is still recorded by its file, and the user's own
    first read gets the module's own error (or its value).

    Regression: 0.18.0 (#304): the record read such a module with `getattr`,
    which ran it inside `except Exception`: its error was hidden and the
    module left half loaded, so the next read raised `AttributeError`."""
    from mushin import _provenance

    n = next(_LAZY)
    lazy_name = f"mushin_t_rcn_lazy{n}"
    ran = f"mushin_t_rcn_ran{n}"
    root = Path(tempfile.mkdtemp(dir=base))
    (root / f"{ran}.py").write_text("RAN = []\n")
    body = f"import {ran}\n{ran}.RAN.append(__name__)\n"
    body += "raise RuntimeError('broken on import')\n" if broken else "VALUE = 3\n"
    if shape == "package":
        (root / lazy_name).mkdir()
        (root / lazy_name / "__init__.py").write_text(body)
        (root / lazy_name / "sub.py").write_text("SUB = 1\n")
    else:
        (root / f"{lazy_name}.py").write_text(body)
    use = f"{lazy_name}.VALUE" if used else "None"
    (root / f"{lazy_name}_task.py").write_text(
        f"def task(a):\n    import {lazy_name}\n\n    return a, {use}\n\n\n"
        "def helper(m, a):\n    return a\n"
    )
    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    saved_torch = sys.modules.get("torch")
    try:
        ran_module = importlib.import_module(ran)
        tasks = importlib.import_module(f"{lazy_name}_task")
        if reach == "provenance":
            spec = importlib.util.spec_from_file_location(
                "torch",
                root
                / (
                    f"{lazy_name}/__init__.py"
                    if shape == "package"
                    else f"{lazy_name}.py"
                ),
            )
            spec.loader = importlib.util.LazyLoader(spec.loader)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            sys.modules["torch"] = module
            with mock.patch.object(_provenance, "_ACCELERATOR_SEEN", {}):
                assert _provenance._accelerator() is None
                assert _provenance._seen_accelerator() is None
        else:
            module = _lazy(lazy_name)
            if reach == "notebook name":
                with _kernel() as kernel:
                    kernel.ns["lazy_module"] = module
                    kernel.run(
                        f"def task(a):\n    return a, {'lazy_module.VALUE' if used else 'None'}\n"
                    )
                    record = _record(kernel)
            elif reach == "partial":
                record = _record(functools.partial(tasks.helper, module))
            else:
                record = _record(tasks.task)
            assert f"{lazy_name} (file)" in record, sorted(record)
        assert ran_module.RAN == []
        assert type(module) is importlib.util._LazyModule
        # The user's own first read: the module's own error, or its value.
        if broken:
            with pytest.raises(RuntimeError, match="broken on import"):
                module.VALUE  # noqa: B018 - the read is the test
        else:
            assert module.VALUE == 3
    finally:
        sys.path.remove(str(root))
        if saved_torch is None:
            sys.modules.pop("torch", None)
        else:
            sys.modules["torch"] = saved_torch
        for name in [m for m in sys.modules if m.startswith((lazy_name, ran))]:
            sys.modules.pop(name)
