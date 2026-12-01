# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in the code record's module reading, and in
how a task's signature is read for its record and its run.

The record compares each project file the task can run. Importing
``pkg.sub.mod`` runs ``pkg/__init__.py`` and ``pkg/sub/__init__.py`` first,
so those are code the task runs (#276). And on Python 3.14+ a task may name in
its annotations what only a type checker imports: mushin reads such a
signature without evaluating it, so the run, its guards and ``validate()``
see the same parameters as the function written (#339).
"""

from __future__ import annotations

import contextlib
import importlib
import inspect
import itertools
import sys
import tempfile
import types
import warnings
from pathlib import Path

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

from mushin._resume import (
    _record,
    changed_project_code,
    driver_script_entries,
    project_fingerprints,
)

_PACKAGES = itertools.count()


@pytest.fixture(scope="module")
def base(tmp_path_factory):
    """A directory for each example's project (``tempfile.mkdtemp`` in it)."""
    return tmp_path_factory.mktemp("module_projects")


# --- a module's packages are code it runs (#276) -----------------------------------

#: What the deepest module (the task's) imports: nothing of the project, only
#: the standard library, or a sibling module of its own package.
MODULE_BODIES = {
    "nothing": "",
    "the standard library": "import math\n",
    "a sibling": "from . import sibling\n",
}
#: How the record comes to the module.
REACHES = ["task's module", "config _target_", "script run as a module"]


@contextlib.contextmanager
def _nested_package(base_dir: Path, depth: int, body: str):
    """``top/p1/.../mod.py`` with ``depth`` packages, ``sibling.py``,
    ``unused.py`` and ``run.py`` beside ``mod.py``, and an unrelated package
    ``top_other``, under names no other example uses. Yields ``(leaf,
    packages, write)``: the innermost package's directory, the package names
    from the top, and ``write(dotted, text)`` rewriting a package's
    ``__init__.py`` or a module."""
    top = f"mushin_t_rcm_pkg{next(_PACKAGES)}"
    root = Path(tempfile.mkdtemp(dir=base_dir))
    packages = [
        ".".join([top, *(f"p{j}" for j in range(1, i))]) for i in range(1, depth + 1)
    ]
    for package in packages:
        directory = root.joinpath(*package.split("."))
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "__init__.py").write_text("VALUE = 0\n")
    leaf = root.joinpath(*packages[-1].split("."))
    (leaf / "mod.py").write_text(
        body + "\n\nclass Model:\n    pass\n\n\ndef task(a):\n    return a\n"
    )
    (leaf / "sibling.py").write_text("SIBLING = 0\n")
    (leaf / "unused.py").write_text("UNUSED = 0\n")
    (leaf / "run.py").write_text(body + "\n\ndef task(a):\n    return a\n")
    (root / f"{top}_other").mkdir()
    (root / f"{top}_other" / "__init__.py").write_text("OTHER = 0\n")

    def write(dotted: str, text: str) -> None:
        path = root.joinpath(*dotted.split("."))
        target = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
        target.write_text(text)

    sys.path.insert(0, str(root))
    importlib.invalidate_caches()
    try:
        yield leaf, packages, write
    finally:
        sys.path.remove(str(root))
        for name in [m for m in sys.modules if m.partition(".")[0].startswith(top)]:
            sys.modules.pop(name)


def _code_of(reach: str, leaf: Path, package: str) -> dict:
    """The record's code entries, taken as ``reach`` says, with the record's
    own warnings (a file edited after this process loaded it) silenced."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if reach == "task's module":
            module = importlib.import_module(f"{package}.mod")
            return project_fingerprints(module.task)["code"]
        if reach == "config _target_":
            # Found by its file, without importing it, as a cell's config is.
            return _record((), [f"{package}.mod.Model"])["code"]
        # `python -m package.run`: the script runs as `__main__` in its package.
        path = leaf / "run.py"
        namespace = {
            "__name__": "__main__",
            "__file__": str(path),
            "__package__": package,
        }
        exec(compile(path.read_bytes(), str(path), "exec"), namespace)
        given = driver_script_entries([namespace["task"]])
        return project_fingerprints(namespace["task"], scripts=given)["code"]


@given(
    depth=st.integers(1, 3),
    body=st.sampled_from(sorted(MODULE_BODIES)),
    reach=st.sampled_from(REACHES),
    edited=st.integers(0, 2),
)
@example(depth=2, body="nothing", reach="task's module", edited=0)
@example(depth=1, body="the standard library", reach="script run as a module", edited=0)
@settings(deadline=None)
def test_every_package_a_module_is_in_is_compared(base, depth, body, reach, edited):
    """Whatever nesting the task's module (a config ``_target_``'s module, a
    script run with ``python -m``) sits at, and whatever it imports, each
    package above it is in the record and editing its ``__init__.py``
    changes the record; editing a package or module nothing imports does not.

    Regression: 0.17.0 (#276, 9bd3462): a module's parent packages were
    recorded only when something imported from them, so editing
    `pkg/__init__.py` above a task module (or a `_target_`) reused the
    cells."""
    with _nested_package(base, depth, MODULE_BODIES[body]) as (leaf, packages, write):
        before = _code_of(reach, leaf, packages[-1])
        for package in packages:
            assert f"{package} (file)" in before, sorted(before)
        # Unreached code: a package nothing imports, a module nothing imports.
        write(f"{packages[0]}_other", "OTHER = 1\n")
        write(f"{packages[-1]}.unused", "UNUSED = 1\n")
        assert _code_of(reach, leaf, packages[-1]) == before
        package = packages[edited % len(packages)]
        write(package, "VALUE = 1\n")
        after = _code_of(reach, leaf, packages[-1])
        assert changed_project_code({"code": before}, {"code": after}) == [
            f"{package} (file)"
        ]


# --- a task whose annotations name a TYPE_CHECKING-only import (B032, #339) --------

PEP649 = sys.version_info >= (3, 14)

#: Annotations of a task: ``(text, evaluates)``. On 3.14+ a definition may name
#: what is not defined (PEP 649); evaluating it raises NameError (a
#: TYPE_CHECKING-only name), AttributeError (a submodule imported only so) or
#: TypeError (a string stand-in in a union).
ANNOTATIONS = {
    "evaluable": ("int", True),
    "string": ("'Decimal'", True),
    "TYPE_CHECKING name": ("Decimal", False),
    "TYPE_CHECKING submodule": ("tc_pkg.sub.T", False),
    "string stand-in in a union": ("Fraction | None", False),
}
SAFE = sorted(k for k, (_, evaluates) in ANNOTATIONS.items() if evaluates)

KINDS = ["positional", "keyword-only"]


@st.composite
def signatures(draw):
    """``(params, star, double_star, returns, resume)``: named parameters
    ``(kind, annotation, has a default)``; for ``*args`` and ``**kwargs``
    each, None when the task takes none, ``"none"`` when it takes one without
    an annotation, else its annotation; the return annotation (or None); and
    how the task takes ``mushin_resume``: not at all (None), with a default
    or without one (``"default"``, ``"required"``)."""
    forms = sorted(ANNOTATIONS) if PEP649 else SAFE
    annotation = st.one_of(st.none(), st.sampled_from(forms))
    params = draw(
        st.lists(
            st.tuples(st.sampled_from(KINDS), annotation, st.booleans()),
            max_size=4,
        )
    )
    star = draw(st.one_of(st.none(), st.just("none"), annotation.filter(bool)))
    double_star = draw(st.one_of(st.none(), st.just("none"), annotation.filter(bool)))
    resume = draw(st.sampled_from([None, "default", "required"]))
    return params, star, double_star, draw(annotation), resume


def _source(params, star, double_star, returns, resume) -> tuple[str, set[str]]:
    """The task's source, and the names a call must give it."""

    def note(form):
        return "" if form in (None, "none") else ": " + ANNOTATIONS[form][0]

    # Positional parameters with a default must follow those without one.
    positional = sorted((p for p in params if p[0] == "positional"), key=lambda p: p[2])
    keyword = [p for p in params if p[0] == "keyword-only"]
    head, tail, required = [], [], set()
    for i, (kind, form, default) in enumerate(positional + keyword):
        name = f"p{i}"
        text = f"{name}{note(form)}" + (" = 1" if default else "")
        (head if kind == "positional" else tail).append(text)
        if not default:
            required.add(name)
    if resume:
        # Keyword-only: run() injects it by name, with or without a default.
        tail.append("mushin_resume=None" if resume == "default" else "mushin_resume")
    if star is not None:
        head.append(f"*args{note(star)}")
    elif tail:
        head.append("*")  # what follows is keyword-only
    if double_star is not None:
        tail.append(f"**kwargs{note(double_star)}")
    signature = ", ".join(head + tail)
    ret = "" if returns is None else f" -> {ANNOTATIONS[returns][0]}"
    body = "    return repr(sorted((k, v) for k, v in locals().items() if k != 'mushin_resume'))\n"
    return f"def task({signature}){ret}:\n{body}", required


@given(signature=signatures())
@example(
    signature=(
        [
            ("positional", "evaluable", False),
            ("positional", "TYPE_CHECKING name", True),
        ],
        None,
        None,
        None,
        None,
    )
)
@example(signature=([("positional", "evaluable", False)], None, None, None, "required"))
@settings(deadline=None)
def test_a_task_whose_annotations_do_not_evaluate_reads_as_written(signature):
    """Whatever a task's annotations name (a TYPE_CHECKING-only import, a
    submodule imported only so, a string stand-in), mushin reads its
    signature as written: the prepared task, the required-parameter guard,
    a `zen` call and `validate()` see the same parameters, kinds and
    defaults (`mushin_resume` left out), and a call gives what calling the
    task directly does.

    Regression: 0.19.0 (#339): on 3.14+ `.run()` raised `NameError` or
    `AttributeError` for `if TYPE_CHECKING: from decimal import Decimal` then
    `def task(a: int, h: Decimal = None)`, since the signature was read by
    evaluating the annotations; and `validate()` asked for `mushin_resume`."""
    from mushin.workflows import (
        MultiRunMetricsWorkflow,
        _prepare_task,
        _required_params,
        zen,
    )

    params, star, double_star, returns, resume = signature
    forms = {form for _, form, _ in params} | {star, double_star, returns}
    # Before 3.14 a definition evaluates its annotations: one naming what is
    # not defined cannot even be written (the pinned example included).
    assume(PEP649 or forms <= {None, "none", *SAFE})
    source, required = _source(params, star, double_star, returns, resume)
    namespace = {
        "__name__": "mushin_t_rcm_tasks",
        # A module imported without the submodule the annotation names, and
        # the stand-in some code keeps for a TYPE_CHECKING-only name.
        "tc_pkg": types.ModuleType("tc_pkg"),
        "Fraction": "Fraction",
    }
    # Not under this file's future import: the annotations must be lazy
    # expressions (PEP 649) or, before 3.14, evaluated where they stand.
    exec(compile(source, "<task>", "exec", dont_inherit=True), namespace)
    task = namespace["task"]
    if PEP649:
        import annotationlib

        written = inspect.signature(task, annotation_format=annotationlib.Format.STRING)
    else:
        written = inspect.signature(task)
    expected = [
        (p.name, p.kind, p.default)
        for p in written.parameters.values()
        if p.name != "mushin_resume"
    ]

    prepared, wants = _prepare_task(task)
    assert wants is (resume is not None)
    assert [
        (p.name, p.kind, p.default)
        for p in inspect.signature(prepared).parameters.values()
    ] == expected
    assert _required_params(task) == required
    values = {name: i + 2 for i, name in enumerate(sorted(required))}
    direct = task(**values, **({"mushin_resume": None} if resume else {}))
    assert zen(prepared)(dict(values)) == direct

    fn = task

    class Workflow(MultiRunMetricsWorkflow):
        task = staticmethod(fn)

    # The config holds the required fields only: `mushin_resume` is injected
    # at run time, never a field, so validate() must not ask for it.
    Workflow(eval_task_cfg=dict(values)).validate(include_pre_task=False)
