# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixed bugs in a driver script's code record.

``resume=True`` and ``cache_dir=`` compare a digest of what the task can reach
in its driver script (``mushin._resume._script_digest``). The invariant every
fix below restored is one sentence: the digest changes when code the task can
reach changes, and does not change when only code it cannot reach changes (a
grid, a print, a name it shadows). Each property composes a script from small
building blocks (where a definition sits, how the task reaches a name, what is
edited, unrelated statements around it), edits one module-level binding and
checks the digest against what the blocks say the task reads. Where the task's
result can show the edit, the script is also run, so the expectation is
Python's own and not only the blocks' labels.
"""

from __future__ import annotations

import builtins
import io
import itertools
import keyword
import re
import sys
import tokenize
import typing

import pytest
from hypothesis import assume, example, given, settings
from hypothesis import strategies as st

import mushin
from mushin._resume import _OWN_TYPE_PARAMS_RESOLVE, _script_digest

PEP695 = sys.version_info >= (3, 12)
pep695 = pytest.mark.skipif(not PEP695, reason="PEP 695 syntax is 3.12+")

_FILES = itertools.count()

# Names the templates below spell themselves: a drawn name must not collide
# with one, or an edit of "the name" would also edit a template's own code.
_RESERVED = {
    "task", "helper", "inner", "deco", "register", "Model", "Cfg", "Base", "Box",
    "Lin", "Reg", "MODELS", "FLAG", "SCALE", "GRID", "Alias", "Alias0", "Alias1",
    "Alias2", "Row", "Later", "M", "typing", "dataclasses", "sys", "json", "run",
    "ds", "a", "x", "d", "s", "k", "n", "f", "c", "y", "self", "cls", "unrelated",
    "fit", "make", "Optional", "Literal", "Annotated", "TypeAlias", "TypeVar",
    "flag", "args", "kwargs", "results", "summary", "z", "b", "m", "ns", "v",
    "add", "bound", "real", "Outer", "division",
}  # fmt: skip


def _ok_name(name: str) -> bool:
    return (
        name not in _RESERVED
        and not keyword.iskeyword(name)
        and not keyword.issoftkeyword(name)
        and not hasattr(builtins, name)
    )


#: A module-level name the edit rebinds: any identifier the templates leave free.
names = st.from_regex(r"[A-Za-z][A-Za-z0-9_]{0,7}", fullmatch=True).filter(_ok_name)


#: The templates that spell the module's name ``lr`` themselves: the class
#: body properties that use them draw no name; ``lr`` is theirs.
_SPELL_LR = {"BODY_STATEMENTS", "SHADOWED_READS", "SHADOWING_FIRST"}


def _template_texts(value: object):
    """Each template string in ``value``, a module-level collection of them."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _template_texts(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _template_texts(item)


def _spelled(template: str) -> set[str]:
    """Every name ``template`` spells outside its placeholders, as tokens: a
    parameter, a local, a keyword's name, a definition's. Not an attribute
    after a dot, which no drawn name can collide with. A fragment (a
    decorator line, a default) is read as far as it tokenizes."""
    text = re.sub(r"\{[A-Za-z]+\}", " ", template)
    spelled, after_dot = set(), False
    try:
        for token in tokenize.generate_tokens(io.StringIO(text).readline):
            if token.type == tokenize.NAME and not after_dot:
                spelled.add(token.string)
            after_dot = token.type == tokenize.OP and token.string == "."
    except (tokenize.TokenError, SyntaxError):
        pass
    return spelled


def test_no_name_a_case_draws_is_one_a_template_spells():
    """`names` never draws a name that a template spells itself
    (`_RESERVED`): a drawn name equal to a template's parameter or local
    would be read as that, not as the module's name, so the case's
    expectation would be wrong rather than the record.

    Regression: the nightly profile drew `b`, the parameter of the
    `inner global` use's inner function (`def inner(b): return b * {N}`):
    its read was the parameter's, and the property expected the module's
    name read where the script reads none (#520)."""
    unreserved = {
        collection: sorted(
            name
            for text in _template_texts(value)
            for name in _spelled(text)
            if _ok_name(name)
            and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,7}", name)
            and not (name == "lr" and collection in _SPELL_LR)
        )
        for collection, value in globals().items()
        if collection.isupper() and not collection.startswith("_")
    }
    assert {k: v for k, v in unreserved.items() if v} == {}


#: Statements the task never reaches, anywhere among the case's own: a grid,
#: a print, an import, an unrelated helper. And statements that name the task
#: (the run call, a main block), after its definition as in a real script.
ANYWHERE = [
    "GRID = [1, 2]\n",
    "print('starting')\n",
    "import json\n",
    "def unrelated(z):\n    return z + 1\n",
    "results = {}\n",
]
TAIL = [
    "ds = run(task, a=[1, 2])\n",
    "if __name__ == '__main__':\n    summary = run(task, a=[1, 2, 3])\n",
]
noise = st.tuples(
    st.lists(st.sampled_from(ANYWHERE), max_size=3),
    st.lists(st.sampled_from(TAIL), max_size=2),
)
NO_NOISE: tuple = ([], [])


def _fill(template: str, **parts: str) -> str:
    """``template`` with each ``{KEY}`` replaced: ``str.format`` would read
    every brace of the Python it holds (dict displays, f-strings)."""
    for key, value in parts.items():
        template = template.replace("{" + key + "}", value)
    return template


def _script(head: list[str], body: list[str], extra=NO_NOISE) -> str:
    """``head``, then ``body`` with the unrelated statements ``extra[0]``
    spliced between its statements, then ``extra[1]``: the record follows
    names, not line order, so where unrelated code sits must not matter."""
    anywhere, tail = extra
    out = list(head)
    pending = list(anywhere)
    for stmt in body:
        if pending:
            out.append(pending.pop(0))
        out.append(stmt)
    out += pending + list(tail)
    return "\n\n".join(s.rstrip("\n") + "\n" for s in out)


def _digest(directory, text: str, roots=("task",)) -> str:
    """The script digest ``resume=True`` compares, for ``text`` as a file."""
    path = directory / f"mushin_t_rcs_{next(_FILES)}.py"
    path.write_text(text, encoding="utf-8")
    return _script_digest(path, frozenset(roots))[0]


def _sees(directory, template: str, one: str, two: str, roots=("task",)) -> bool:
    """Whether the record tells ``template`` with ``{V}`` as ``one`` from it
    with ``{V}`` as ``two``: whether the edit re-runs a resumed cell."""
    first = _digest(directory, _fill(template, V=one), roots)
    return first != _digest(directory, _fill(template, V=two), roots)


def _result(text: str, *args):
    """What the script's task returns once the script ran as ``__main__``
    (the error's type if either raises): Python's own answer to whether an
    edit reaches the task."""
    namespace: dict = {"__name__": "__main__", "run": lambda *a, **k: None}
    try:
        exec(compile(text, "<script>", "exec", dont_inherit=True), namespace)
        return repr(namespace["task"](*args))
    except Exception as error:  # noqa: BLE001 - a raise is a result too
        return f"raised {type(error).__name__}"


@pytest.fixture(scope="module")
def scripts(tmp_path_factory):
    """One directory for every script of the module: each file name is new,
    so examples never share a file (or a cache entry)."""
    return tmp_path_factory.mktemp("scripts")


# --- a generic definition's own type parameters (B038, #322) --------------------

#: Generic definitions whose own type parameter is ``{P}``. ``{OUT}`` is where
#: a decorator goes and ``{DEF}`` where a default goes, both evaluated outside
#: the type-parameter scope, so there ``{P}`` is the module's name.
GENERICS = {
    "def": "{OUT}def task[{P}](x: {P}{DEF}) -> {P}:\n    return x\n",
    "def-nested-types": (
        "{OUT}def task[{P}](x: list[{P}]{DEF}) -> dict[str, {P}]:\n    return x\n"
    ),
    "class": (
        "class Base[{P}]:\n    pass\n\n\n{OUT}class task[{P}](Base[{P}]):\n    pass\n"
    ),
    "class-keyword": (
        "class M(type):\n    def __new__(m, n, b, ns, **k):\n"
        "        return super().__new__(m, n, b, ns)\n\n\n"
        "{OUT}class task[{P}](metaclass=M, flag={P}):\n    pass\n"
    ),
    "type-statement": (
        "type Alias[{P}] = list[{P}]\n\n\n{OUT}def task(x: Alias{DEF}) -> Alias:\n"
        "    return x\n"
    ),
    "paramspec": (
        "{OUT}def task[**{P}](*args: {P}.args{DEF}, **kwargs: {P}.kwargs):\n"
        "    return args\n"
    ),
    "typevartuple": (
        "{OUT}def task[*{P}](*args: *{P}{DEF}) -> tuple[*{P}]:\n    return args\n"
    ),
}

#: Where the module's ``{P}`` may also be read, outside the type parameter
#: scope: ``(decorator, default, whether the module's name is read)``.
OUTER_READS = {
    "none": ("", "", False),
    "decorator": ("@deco if {P} else deco\n", "", True),
    "default": ("", ", d={P}", True),
}


@pep695
@given(
    name=names,
    form=st.sampled_from(sorted(GENERICS)),
    outer=st.sampled_from(sorted(OUTER_READS)),
    future=st.booleans(),
    extra=noise,
)
@example(name="T", form="def", outer="none", future=False, extra=NO_NOISE)
@example(name="T", form="class", outer="none", future=False, extra=NO_NOISE)
@example(name="T", form="type-statement", outer="none", future=False, extra=NO_NOISE)
@settings(deadline=None)
def test_a_generic_definitions_type_parameter_is_never_the_modules_name(
    scripts, name, form, outer, future, extra
):
    """Editing a module-level binding named like a generic definition's own
    type parameter is an edit exactly when the module's name is read outside
    that parameter's scope (a decorator, a default).

    Regression: 0.18.1 (#322): `T = TypeVar("T")` beside `def task[T](x: T)`
    counted the type parameter as a read of the module's `T`."""
    deco, default, reads_module = OUTER_READS[outer]
    if default and form.startswith("class"):
        assume(False)  # a class has no default to read it
    # Before 3.12.5 a hint reader resolves a text annotation's `T` to the
    # module's `T` (`_OWN_TYPE_PARAMS_RESOLVE`), so there the record counts it.
    assume(not future or _OWN_TYPE_PARAMS_RESOLVE)
    head = ["from __future__ import annotations\n"] if future else []
    # `T = 1` vs `T = 2`, as a leftover `T = TypeVar("T")` would be edited.
    head += [_fill("{P} = {V}\n", P=name), "def deco(f):\n    return f\n"]
    definition = _fill(
        GENERICS[form],
        OUT=_fill(deco, P=name),
        DEF=_fill(default, P=name),
        P=name,
    )
    template = _script(head, [definition], extra)
    assert _sees(scripts, template, "1", "2") is reads_module


# --- a function defined in a top-level block (B030, #337) ------------------------

#: The blocks a `def` can sit in at the top level; ``{B}`` is the block's body,
#: indented by the wrapper. Nested wrappers compose.
BLOCKS = {
    "if": "if sys:\n{B}",
    "else": "if not sys:\n    pass\nelse:\n{B}",
    "try": "try:\n{B}except Exception:\n    pass\n",
    "except": "try:\n    import mushin_t_missing_module\nexcept ImportError:\n{B}",
    "with": "import contextlib\nwith contextlib.suppress(Exception):\n{B}",
    "for": "for _ in range(1):\n{B}",
    "while": "while True:\n{B}    break\n",
    "match": "match sys.platform:\n    case _:\n{BB}",
    "main block": "if __name__ == '__main__':\n{B}",
}

#: How the function uses the edited name ``{N}``: ``(code, read as the
#: module's)``. A parameter, a local or a type parameter is the function's
#: own; its body's global, a default, a decorator argument and an annotation
#: are the module's.
USES = {
    "parameter": ("def {F}({N}):\n    return {N}\n", False),
    "local": ("def {F}(a):\n    {N} = a\n    return {N}\n", False),
    "inner parameter": (
        "def {F}(a):\n    def inner({N}):\n        return {N}\n\n    return inner(a)\n",
        False,
    ),
    "async parameter": ("async def {F}({N}):\n    return {N}\n", False),
    "generic type parameter": ("def {F}[{N}](a: {N}) -> list[{N}]:\n    return [a]\n", False),
    "body global": ("def {F}(a):\n    return a * {N}\n", True),
    "default": ("def {F}(a, s={N}):\n    return a * s\n", True),
    "keyword-only default": ("def {F}(a, *, s={N}):\n    return a * s\n", True),
    "decorator argument": (
        "@deco({N})\ndef {F}(a):\n    return a\n",
        True,
    ),
    "annotation": ("def {F}(a: {N}):\n    return a\n", True),
    "return annotation": ("def {F}(a) -> {N}:\n    return a\n", True),
    "declared global": ("def {F}(a):\n    global {N}\n    return {N}\n", True),
    "inner global": (
        "def {F}(a):\n    def inner(b):\n        return b * {N}\n\n    return inner(a)\n",
        True,
    ),
}  # fmt: skip


def _indent(text: str, by: int = 4) -> str:
    pad = " " * by
    return "".join(
        pad + line if line.strip() else line for line in text.splitlines(True)
    )


@given(
    name=names,
    blocks=st.lists(st.sampled_from(sorted(BLOCKS)), min_size=1, max_size=2),
    use=st.sampled_from(sorted(USES)),
    through_helper=st.booleans(),
    future=st.booleans(),
    extra=noise,
)
@example(
    name="lr",
    blocks=["if"],
    use="parameter",
    through_helper=True,
    future=False,
    extra=(["GRID = [1, 2]\n"], ["ds = run(task, a=GRID)\n"]),
)
@settings(deadline=None)
def test_a_function_in_a_top_level_block_reads_as_a_top_level_one(
    scripts, name, blocks, use, through_helper, future, extra
):
    """A function defined in any nesting of top-level blocks counts the
    module's name exactly when its body's globals, defaults, decorators or
    annotations read it, as a top-level function does; its parameters,
    locals and type parameters never do.

    Regression: 0.19.0 (#337): a parameter of a function in an `if`/`try`/
    `with`/loop/`match` block named like the grid (`lr = [0.1, 0.01]` beside
    `if HAS_GPU: def helper(lr)`) made extending the grid an edit."""
    code, reads_module = USES[use]
    if use == "generic type parameter":
        assume(PEP695)
        # Before 3.12.5 a hint reader resolves a text annotation's `T` to the
        # module's `T` (`_OWN_TYPE_PARAMS_RESOLVE`), so the record counts it.
        assume(not future or _OWN_TYPE_PARAMS_RESOLVE)
    function = _fill(code, F="helper" if through_helper else "task", N=name)
    for block in reversed(blocks):
        function = _fill(BLOCKS[block], B=_indent(function), BB=_indent(function, 8))
    head = ["from __future__ import annotations\n"] if future else []
    head += [
        "import sys\n",
        _fill("{N} = {V}\n", N=name),
        "def deco(n):\n    return lambda f: f\n",
    ]
    body = [function]
    if through_helper:
        body.append("def task(a):\n    return helper(a)\n")
    template = _script(head, body, extra)
    assert _sees(scripts, template, "[1, 2]", "[1, 2, 3]") is reads_module


# --- a class body's read of a name it binds (B031, #338) ---------------------------

#: Class body statements over the module's ``lr`` (an int, 1 or 2). Each reads
#: or binds the class's ``lr`` the way Python runs it: until a binding in the
#: body runs, ``lr`` is the module's. ``y{i}`` records what a read saw.
BODY_STATEMENTS = [
    "y{i} = lr\n",
    "lr = 7\n",
    "lr += 1\n",
    "for lr in range(lr):\n    pass\n",
    "if FLAG:\n    lr = 5\n",
    "if not FLAG:\n    lr = 5\n",
    "try:\n    lr = 9\nexcept Exception:\n    pass\n",
    "y{i} = [lr for _ in range(2)]\n",
    "y{i} = [x for x in range(3) if x < lr]\n",
    "def m{i}(self, x=lr):\n    return x\n\ny{i} = m{i}(None)\n",
    "try:\n    raise ValueError\nexcept ValueError as lr:\n    pass\n",
    "lr: int\n",
    "match lr:\n    case 1:\n        y{i} = 'one'\n    case _:\n        y{i} = 'other'\n",
    "if lr == 1:\n    y{i} = 'one'\nelse:\n    y{i} = 'two'\n",
    "del lr\n",
    "lr, y{i} = lr, 0\n",
]

#: Where the class sits; ``{C}`` is its statement. Each task returns what the
#: body's reads saw.
CLASS_SITES = {
    "top level": "{C}\n\ndef task(a):\n    return _seen(Cfg)\n",
    "main block": (
        "def task(a):\n    return _seen(Cfg)\n\n\nif __name__ == '__main__':\n{CI}"
    ),
    "if block": "if FLAG or True:\n{CI}\n\ndef task(a):\n    return _seen(Cfg)\n",
    "function": "def task(a):\n{CI}\n    return _seen(Cfg)\n",
    "method": (
        "class Outer:\n    def make(self):\n{CII}\n        return Cfg\n\n\n"
        "def task(a):\n    return _seen(Outer().make())\n"
    ),
    "nested class": (
        "class Outer:\n{CI}\n\ndef task(a):\n    return _seen(Outer.Cfg)\n"
    ),
}

#: What the class ended up holding: every value its body bound (not its
#: methods, whose reprs carry an address that differs run to run).
SEEN = (
    "def _seen(cls):\n"
    "    return sorted(\n"
    "        (k, repr(v))\n"
    "        for k, v in vars(cls).items()\n"
    "        if not k.startswith('__') and not callable(v)\n"
    "    )\n"
)


def _class_script(statements, site: str, flag: bool, extra) -> str:
    body = "".join(_fill(s, i=str(i)) for i, s in enumerate(statements))
    cls = "class Cfg:\n" + _indent(body)
    text = _fill(CLASS_SITES[site], C=cls, CI=_indent(cls), CII=_indent(cls, 8))
    return _script([f"FLAG = {flag}\n", "lr = {V}\n", SEEN], [text], extra)


@st.composite
def class_scripts(draw):
    """A script whose task returns what a class body, built from
    ``BODY_STATEMENTS`` and placed at one of ``CLASS_SITES``, bound."""
    return _class_script(
        draw(st.lists(st.sampled_from(BODY_STATEMENTS), min_size=1, max_size=5)),
        draw(st.sampled_from(sorted(CLASS_SITES))),
        draw(st.booleans()),
        draw(noise),
    )


@given(template=class_scripts())
@example(
    template="lr = {V}\n\n\nclass Cfg:\n    lr = lr\n\n\ndef task(a):\n    return Cfg.lr\n"
)
@example(
    template="lr = {V}\n\n\nclass Cfg:\n    lr += 1\n\n\ndef task(a):\n    return Cfg.lr\n"
)
@example(
    template="lr = {V}\n\n\ndef task(a):\n    class C:\n        lr = 1\n"
    "        ys = [lr for _ in range(2)]\n\n    return C.ys\n"
)
@settings(deadline=None)
def test_a_class_body_read_python_makes_of_the_module_counts(scripts, template):
    """Whenever running the script shows that the task's result depends on a
    module name a class body reads (before binding it, after `del`, in a
    comprehension), editing that name is an edit to the record.

    Regression: 0.19.0 (#338): a class body's `lr = lr`, `lr += ...`,
    `for lr in lr`, a read before `lr = ...` or a comprehension's read of a
    class name was not counted, so editing `lr` reused the completed cells."""
    one, two = _fill(template, V="1"), _fill(template, V="2")
    if _result(one, 0) != _result(two, 0):
        assert _sees(scripts, template, "1", "2")


#: Bodies that bind ``lr`` before any read of it, with no `del`, handler or
#: comprehension that could reach the module's: no read is the module's.
SHADOWING_FIRST = ["lr = 7\n", "lr: int = 7\n", "def lr(self):\n    return 1\n"]
SHADOWED_READS = [
    "y{i} = lr\n",
    "lr = lr + 1\n",
    "if FLAG:\n    y{i} = lr\n",
    "def m{i}(self, x=lr):\n    return x\n",
]


@given(
    first=st.sampled_from(SHADOWING_FIRST),
    reads=st.lists(st.sampled_from(SHADOWED_READS), max_size=4),
    site=st.sampled_from(["top level", "function", "nested class"]),
    extra=noise,
)
@settings(deadline=None)
def test_a_class_body_read_of_its_own_binding_is_no_edit(
    scripts, first, reads, site, extra
):
    """A class body that binds ``lr`` before reading it never reads the
    module's ``lr``: editing it is no edit, so the fix counts the reads Python
    makes and not every class-body name.

    Regression: 0.19.0 (#338): the counterpart of the reads it now counts."""
    template = _class_script([first, *reads], site, True, extra)
    # The premise, run: the module's `lr` does not reach the task.
    assert _result(_fill(template, V="1"), 0) == _result(_fill(template, V="2"), 0)
    assert not _sees(scripts, template, "1", "2")


# --- names an annotation reads as text (B034, #328, #326) -------------------------

#: Where an annotation ``{A}`` sits, and whether a type-hint reader evaluates
#: it (a function's local annotation is never evaluated).
SITES = {
    "parameter": ("def task(a, x: {A} = None):\n    return a\n", True),
    "return": ("def task(a) -> {A}:\n    return a\n", True),
    "method": (
        "class Model:\n    def fit(self, x: {A}):\n        return x\n\n\n"
        "def task(a):\n    return Model().fit(a)\n",
        True,
    ),
    "nested function": (
        "def task(a):\n    def inner(x: {A}):\n        return x\n\n    return inner(a)\n",
        True,
    ),
    "class field": ("class Cfg:\n    x: {A} = None\n\n\ndef task(a):\n    return Cfg()\n", True),
    "local": ("def task(a):\n    x: {A} = a\n    return x\n", False),
}  # fmt: skip

#: An annotation naming ``{N}``: ``(text, whether a hint reader resolves N)``.
#: A string in `Literal[...]`, or in `Annotated[...]` after its type, is a
#: value no reader resolves.
FORMS = {
    "string": ("'{N}'", True),
    "string in a subscript": ("list['{N}']", True),
    "subscript in a string": ("'list[{N}]'", True),
    "string in a string": ("\"list['{N}']\"", True),
    "Optional string": ("Optional['{N}']", True),
    "Annotated type string": ("Annotated['{N}', 'note']", True),
    "union string": ("'{N} | None'", True),
    "Literal value": ("Literal['{N}']", False),
    "Annotated note": ("Annotated[int, '{N}']", False),
}


@given(
    name=names,
    site=st.sampled_from(sorted(SITES)),
    form=st.sampled_from(sorted(FORMS)),
    future=st.booleans(),
    extra=noise,
)
@example(name="Config", site="parameter", form="string", future=False, extra=NO_NOISE)
@example(
    name="T",
    site="parameter",
    form="string in a subscript",
    future=False,
    extra=NO_NOISE,
)
@example(name="T", site="method", form="string", future=True, extra=NO_NOISE)
@example(
    name="grid", site="parameter", form="Literal value", future=False, extra=NO_NOISE
)
@settings(deadline=None)
def test_a_name_an_annotation_reads_as_text_counts(
    scripts, name, site, form, future, extra
):
    """A module name that an annotation reads as text (a string, at any depth
    of the task's code) is an edit exactly when a type-hint reader would
    resolve it there: not in a `Literal` value, an `Annotated` note or a
    function's local annotation.

    Regression: 0.18.2 (#328): a name only a string annotation named
    (`def task(x: "Config")`, `list["T"]`), or under future annotations only a
    method's, nested function's or class field's, was not compared."""
    code, evaluated = SITES[site]
    annotation, resolved = FORMS[form]
    head = ["from __future__ import annotations\n"] if future else []
    head += [
        "from typing import Annotated, Literal, Optional\n",
        _fill("{N} = {V}\n", N=name),
    ]
    definition = _fill(code, A=_fill(annotation, N=name))
    template = _script(head, [definition], extra)
    assert _sees(scripts, template, "int", "str") is (evaluated and resolved)


#: Annotations naming ``Later``, a class defined below the task.
FORWARD = [
    "Later",
    "list[Later]",
    "Later | None",
    "dict[str, Later]",
    "tuple[Later, ...]",
]


@pytest.mark.skipif(sys.version_info < (3, 14), reason="PEP 649: lazy annotations")
@given(
    params=st.lists(st.sampled_from(FORWARD + ["int", "float"]), max_size=3),
    returns=st.sampled_from([*FORWARD, "dict"]),
)
@example(params=["Later"], returns="dict")
@settings(deadline=None)
def test_a_sweep_tasks_annotations_may_name_what_is_defined_below_it(params, returns):
    """Decorating a task with `@mushin.sweep` succeeds whatever class defined
    below the task its annotations name, and the copy it runs reads the same
    hints as the same function left undecorated.

    Regression: 0.18.2 (#326): on 3.14+, the sweep's task copy evaluated
    `__annotations__` and raised `NameError` for a class defined below."""
    signature = ", ".join(
        ["a: int", *(f"p{i}: {t} = None" for i, t in enumerate(params))]
    )
    namespace: dict = {"__name__": "mushin_t_forward_rcs", "mushin": mushin}
    source = (
        f"@mushin.sweep\ndef task({signature}) -> {returns}:\n"
        "    return {'v': float(a)}\n\n\n"
        f"def plain({signature}) -> {returns}:\n"
        "    return {'v': float(a)}\n\n\nclass Later:\n    pass\n"
    )
    # Not under this file's future import: the annotations must be lazy
    # expressions (PEP 649), not text.
    exec(compile(source, "<sweep>", "exec", dont_inherit=True), namespace)
    copy = namespace["task"].__mushin_task__
    assert typing.get_type_hints(copy) == typing.get_type_hints(namespace["plain"])


# --- strings a type-hint reader resolves in a type alias (B028, #334) ------------

#: An alias's value holding a reference ``'{R}'`` that a hint reader resolves
#: against the module, and values ``'{G}'`` that it does not (a class's name,
#: a field's name, a `Literal` value).
ALIAS_VALUES = {
    "list": "list['{R}']",
    "Optional": "typing.Optional['{R}']",
    "dict value": "dict[str, '{R}']",
    "union": "list['{R}'] | None",
    "string beside a union": "typing.List[int] | '{R}'",
    "NamedTuple field": "typing.NamedTuple('{G}', [('{G}', '{R}')])",
    "TypedDict field": "typing.TypedDict('{G}', {'{G}': '{R}'})",
    "make_dataclass field": "dataclasses.make_dataclass('{G}', [('{G}', '{R}')])",
    "TypeVar bound": "typing.TypeVar('{G}', bound='{R}')",
    "TypeVar constraint": "typing.TypeVar('{G}', '{R}', bytes)",
    "NewType supertype": "typing.NewType('{G}', '{R}')",
    "ForwardRef": "typing.ForwardRef('{R}')",
    "Literal beside it": "typing.Union['{R}', typing.Literal['{G}']]",
}
#: How an alias is bound: plain, declared `TypeAlias`, or a `type` statement.
DECLARATIONS = {
    "plain": "{A} = {X}\n",
    "declared": "{A}: TypeAlias = {X}\n",
    "type statement": "type {A} = {X}\n",
}
#: How one alias names the one before it.
CHAINS = ["list[{X}]", "typing.Optional[{X}]", "dict[str, {X}]", "{X} | None"]
#: Where the outermost alias is named.
ALIAS_SITES = {
    "parameter": "def task(a, x: {A} = None):\n    return a\n",
    "return": "def task(a) -> {A}:\n    return a\n",
    "class field": "class task:\n    x: {A} = None\n",
    "method": "class task:\n    def run(self, x: {A}):\n        return x\n",
}


@given(
    target=names,
    grid=names,
    value=st.sampled_from(sorted(ALIAS_VALUES)),
    declaration=st.sampled_from(sorted(DECLARATIONS)),
    chain=st.lists(st.sampled_from(CHAINS), max_size=2),
    site=st.sampled_from(sorted(ALIAS_SITES)),
    extra=noise,
)
@example(
    target="T",
    grid="lr",
    value="list",
    declaration="plain",
    chain=[],
    site="parameter",
    extra=NO_NOISE,
)
@example(
    target="T",
    grid="lr",
    value="NamedTuple field",
    declaration="plain",
    chain=[],
    site="return",
    extra=(["print('starting')\n"], []),
)
@settings(deadline=None)
def test_a_string_a_hint_reader_resolves_in_an_alias_counts(
    scripts, target, grid, value, declaration, chain, site, extra
):
    """In a type alias an annotation names (through other aliases too), a
    string a type-hint reader resolves names a module binding: editing it is
    an edit. A string that is a value there (a class's or a field's name, a
    `Literal`) names nothing: extending a grid spelled like it is no edit.

    Regression: 0.19.0 (#334): `Alias = list["T"]` (or a `NamedTuple`'s field
    type, a `TypeVar`'s bound, a `TypeAlias`, a `type` statement) beside
    `def task(x: Alias)` did not count `T`, so `T = int` to `T = str` reused
    the completed cells."""
    assume(target != grid)
    if declaration == "type statement":
        assume(PEP695)
    head = [
        "import dataclasses\nimport typing\nfrom typing import TypeAlias\n",
        _fill("{T} = {TV}\n", T=target),
        _fill("{G} = {GV}\n", G=grid),
    ]
    aliases = [
        _fill(
            DECLARATIONS[declaration],
            A="Alias0",
            X=_fill(ALIAS_VALUES[value], R=target, G=grid),
        )
    ]
    for i, link in enumerate(chain, start=1):
        aliases.append(f"Alias{i} = {_fill(link, X=f'Alias{i - 1}')}\n")
    use = _fill(ALIAS_SITES[site], A=f"Alias{len(chain)}")
    # The grid feeds the run call, as a sweep's grid does.
    run = _fill("ds = run(task, a={G})\n", G=grid)
    template = _script(head, [*aliases, use], (extra[0], [*extra[1], run]))
    edit_target = _fill(template, GV="[1, 2]")
    assert _sees(scripts, _fill(edit_target, TV="{V}"), "int", "str")
    extend_grid = _fill(template, TV="int")
    assert not _sees(scripts, _fill(extend_grid, GV="{V}"), "[1, 2]", "[1, 2, 3]")


# --- the driver-script rule read as Python runs it (#277) -------------------------

#: `match` statements that bind ``{S}`` from the edited value ``{V}``.
CAPTURES = {
    "mapping value": "match {'scale': {V}}:\n    case {'scale': {S}}:\n        pass\n",
    "sequence item": "match [1, {V}]:\n    case [_, {S}]:\n        pass\n",
    "star capture": "match [1, {V}]:\n    case [_, *{S}]:\n        pass\n",
    "mapping rest": "match {'a': 1, 'b': {V}}:\n    case {'a': _, **{S}}:\n        pass\n",
    "as pattern": "match {V}:\n    case int() as {S}:\n        pass\n",
    "irrefutable": "match {V}:\n    case {S}:\n        pass\n",
    "class keyword": (
        "match complex({V}, 0):\n    case complex(real={S}):\n        pass\n"
    ),
    "second case": (
        "match {V}:\n    case str():\n        pass\n    case {S}:\n        pass\n"
    ),
}


@given(
    name=names,
    capture=st.sampled_from(sorted(CAPTURES)),
    in_main=st.booleans(),
    extra=noise,
)
@example(name="SCALE", capture="mapping value", in_main=False, extra=NO_NOISE)
@settings(deadline=None)
def test_a_match_capture_binds_what_the_task_reads(
    scripts, name, capture, in_main, extra
):
    """A `match` capture binds the module's name the task reads: editing the
    value it captures is an edit, as running the script shows.

    Regression: 0.17.0 (#277, d2a0f09): a match capture bound nothing in the
    driver-script rule, so editing the matched value reused the cells."""
    match = _fill(CAPTURES[capture], S=name)
    if in_main:
        match = "if __name__ == '__main__':\n" + _indent(match)
    task = _fill("def task(a):\n    return repr({S})\n", S=name)
    template = _script([], [match, task], extra)
    # The premise, run: the task returns what the capture bound.
    assert _result(_fill(template, V="2"), 0) != _result(_fill(template, V="3"), 0)
    assert _sees(scripts, template, "2", "3")


FUTURES = sorted(
    f
    for f in __import__("__future__").all_feature_names
    if f != "barry_as_FLUFL"  # it changes the grammar of `!=`
)


@given(
    feature=st.sampled_from(FUTURES),
    name=names,
    annotated=st.booleans(),
    extra=noise,
)
@example(feature="annotations", name="SCALE", annotated=True, extra=NO_NOISE)
@settings(deadline=None)
def test_a_future_import_always_counts(scripts, feature, name, annotated, extra):
    """Adding a `from __future__` import to a driver script is an edit,
    whatever the task reads: it changes how every definition compiles.

    Regression: 0.17.0 (#277, d2a0f09): a `__future__` import bound no name
    the task read, so adding `from __future__ import annotations` (which
    turns every annotation into text) reused the cells."""
    task = (
        "def helper(x: {S}):\n    return x\n\n\n"
        "def task(a):\n    return helper.__annotations__['x']\n"
        if annotated
        else "def task(a):\n    return a * {S}\n"
    )
    body = [_fill("{S} = 2\n", S=name), _fill(task, S=name)]
    without = _digest(scripts, _script([], body, extra))
    added = _digest(
        scripts, _script([f"from __future__ import {feature}\n"], body, extra)
    )
    assert added != without


@st.composite
def main_blocks(draw):
    """Values a main block assigns to the name the task reads, which branch
    each sits in (``True``: the guard's `else`, which runs where the script is
    imported, a spawned child, instead of as `__main__`), and which one moves."""
    values = draw(st.lists(st.integers(0, 9), min_size=1, max_size=4))
    sides = draw(st.lists(st.booleans(), min_size=len(values), max_size=len(values)))
    return values, sides, draw(st.integers(0, len(values) - 1))


@given(
    name=names,
    block=main_blocks(),
    guard=st.sampled_from(["__name__ == '__main__'", "'__main__' == __name__"]),
    extra=noise,
)
@example(
    name="SCALE",
    block=([2, 20], [False, False], 1),
    guard="__name__ == '__main__'",
    extra=NO_NOISE,
)
@settings(deadline=None)
def test_moving_a_statement_between_the_main_blocks_branches_is_an_edit(
    scripts, name, block, guard, extra
):
    """Moving any one assignment between a main block's body and its `else`
    changes the record: the body runs as `__main__`, the `else` in a spawned
    child, so the task sees another value in one of them.

    Regression: 0.17.0 (#277, d2a0f09): both branches were read as one list
    of statements, so such a move was no edit."""
    values, sides, moved = block

    def text(sides):
        body = [
            f"    {name} = {v}\n" for v, s in zip(values, sides, strict=True) if not s
        ]
        other = [f"    {name} = {v}\n" for v, s in zip(values, sides, strict=True) if s]
        main = (
            f"if {guard}:\n    run(task)\n"
            + "".join(body)
            + ("else:\n" + "".join(other) if other else "")
        )
        task = f"def task(a):\n    return a * {name}\n"
        return _script([f"{name} = 1\n"], [task, main], extra)

    flipped = list(sides)
    flipped[moved] = not flipped[moved]
    assert _digest(scripts, text(sides)) != _digest(scripts, text(flipped))


#: How a decorator is made an alias of the script's ``register``.
ALIASES = {
    "name": "{A} = register\n",
    "class attribute": (
        "class Reg:\n    @staticmethod\n    def add(cls):\n"
        "        MODELS[cls.__name__] = cls\n        return cls\n\n\n{A} = Reg.add\n"
    ),
}


@given(
    first=st.sampled_from(sorted(ALIASES)),
    depth=st.integers(0, 3),
    extra=noise,
)
@example(first="name", depth=0, extra=NO_NOISE)
@settings(deadline=None)
def test_a_definition_a_decorator_alias_registers_counts(scripts, first, depth, extra):
    """A class registered into the registry the task reads, through any chain
    of aliases of the registering decorator, is code the task reaches:
    editing it is an edit, as running the script shows.

    Regression: 0.17.0 (#277, d2a0f09): `register_model = register` then
    `@register_model class Lin` was not followed, so editing `Lin` reused the
    cells."""
    aliases = [_fill(ALIASES[first], A="r0")]
    aliases += [f"r{i} = r{i - 1}\n" for i in range(1, depth + 1)]
    template = _script(
        [
            "MODELS = {}\n",
            "def register(cls):\n    MODELS[cls.__name__] = cls\n    return cls\n",
        ],
        [
            *aliases,
            f"@r{depth}\nclass Lin:\n    K = {{V}}\n",
            "def task(a):\n    return a * MODELS['Lin'].K\n",
        ],
        extra,
    )
    assert _result(_fill(template, V="2"), 1) != _result(_fill(template, V="3"), 1)
    assert _sees(scripts, template, "2", "3")
