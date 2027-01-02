# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The warning for a task that reads the command line by itself.

A cell's record holds its config and digests of the code it runs, not the values
that code has made: with ``ARGS = parser.parse_args()`` at the top of a script
and ``ARGS.lr`` in the task, ``python study.py --lr 0.5`` and ``--lr 0.1`` are the
same config and the same code, so a resume, or ``cache_dir``, gives the one the
other's results. An option passed to ``run()`` (``lr=args.lr``) is in the config.
No record could tell the values apart without reading them in every process that
runs a cell, so this reads the source, in the driver, for a parse that the task
depends on, and says so."""

from __future__ import annotations

import ast
import dis
import functools
import re
import types
from collections.abc import Iterator
from pathlib import Path

from . import _resume
from ._console import warn_best_effort
from ._resume import (
    _counted,
    _definition_kind,
    _foreign_top,
    _import_pairs,
    _parsed,
    _project_file_of,
    _resolve_imports,
    _root_definitions,
    _strip_tree,
)

#: The calls that read ``sys.argv`` when they are given no list: the methods by
#: their name (an ``argparse.ArgumentParser``'s, and those of the parsers made
#: like it), the functions by their dotted path, each with the position its list
#: may be given at, or None for by keyword only.
_METHODS = {
    "parse_args",
    "parse_args_into_dataclasses",  # transformers.HfArgumentParser
    "parse_intermixed_args",
    "parse_known_args",
    "parse_known_intermixed_args",
}
_FUNCTIONS = {
    "docopt.docopt": 1,
    "omegaconf.OmegaConf.from_cli": 0,
    "simple_parsing.parse": None,
    "tyro.cli": None,
}
#: What tells that a file may hold one.
_MENTIONS = re.compile(rb"argv|parse_\w*args|docopt|from_cli|simple_parsing|tyro")


def warn_of_command_line(roots, *, resume: bool, caching: bool) -> None:
    """Warn, in a run that resumes (``resume``) or uses ``cache_dir``
    (``caching``), when the code that ``roots`` (the task and ``pre_task``) reach
    reads the command line."""
    try:
        reads = command_line_reads(roots)
    except Exception:  # noqa: BLE001 - only an aid: source it cannot follow is not warned about
        return
    if not reads:
        return
    where = "; ".join(
        f"{path.name}, line {line}: `{text}`" for path, line, text in reads
    )
    who = "a resume" if resume else "cache_dir"
    who += ", and cache_dir," if resume and caching else ""
    warn_best_effort(
        f"resume/cache_dir: the task reads the command line by itself ({where}), and "
        f"no cell's record holds what it read: {who} reuses a cell that was computed "
        "under other options. Pass each option that the task uses to run(), as an "
        "argument of the task (`lr=args.lr`): it is then compared and recorded.",
        stacklevel=None,
    )


def command_line_reads(roots) -> list[tuple[Path, int, str]]:
    """``(file, line, its text)`` for each read of the command line (an
    ``argparse`` parse, ``sys.argv``) in the code of ``roots`` or in what it
    reaches by name: statements of its file, the main block included in a script,
    and of the project's modules, each followed only for the names that are used
    (``from config import ARGS``, ``config.ARGS``). So neither a parse whose
    result only the ``run()`` call reads, nor one in a function or a method that
    the task's code does not name, is one.

    Not seen: what is reached without its name (``globals()["scaled"]``), a
    notebook's code, what a program puts in a global of a module that holds the
    task (``config.LR = args.lr``), what a function of another module is given and
    puts in a global there (``config.setup(args)``), and a parser that `_METHODS`
    and `_FUNCTIONS` do not have.

    One that the run does not use may be there: a global counts when any method of
    a class that the task's code names reads it (`_File.nodes` says why)."""
    _module_file.cache_clear()  # a later run may have other files
    files: dict[Path, _File] = {}
    called: set[str] = set()  # the attributes that the code reads, by name
    pending = [root for root in roots if root is not None]
    seen = set(map(id, pending))
    while pending:
        for namespace, names, found, _ in _root_definitions(pending.pop()):
            kind, file = _definition_kind(namespace), namespace.get("__file__")
            main = kind == "script"
            if not main and not (kind == "file" and file.endswith(".py")):
                continue  # a notebook's, or installed
            inside = found.__qualname__.split(".")
            # No top-level name has one that another function makes, or a lambda.
            # The function around it runs in the driver, not in a cell, and the
            # values closed over are part of the task's fingerprint: so only its
            # own body counts, and the functions that it holds.
            unnamed = "<locals>" in inside or inside[0] == "<lambda>"
            if unnamed:
                held = [value for value in _held(found) if id(value) not in seen]
                seen.update(map(id, held))
                pending += held
                if not isinstance(found, types.FunctionType):
                    continue  # a class: its methods are among those
                names = _globals_read(found.__code__)
            called.add(inside[-1])
            path = Path(file).resolve()
            if path not in files:
                package = namespace.get("__package__")
                module = package if main else namespace["__name__"]
                files[path] = _File(path, module, main)
                # `runpy.run_path` and a loader of a path name the file otherwise
                files[path].guards = main and namespace["__name__"] == "__main__"
            files[path].names |= names
            if unnamed:
                code = found.__code__
                files[path].unnamed.add((code.co_name, code.co_firstlineno))

    files = _with_reads(files)
    while True:
        before = len(called), sum(len(f.names) for f in files.values())
        for file in files.values():
            nodes = list(file.nodes(called))
            called |= {n.attr for n in nodes if isinstance(n, ast.Attribute)}
            for path, names in file.used(nodes):
                if path in files:
                    files[path].names |= names
        if before == (len(called), sum(len(f.names) for f in files.values())):
            break
    reads = {
        (file.path, line)
        for file in files.values()
        for line in _reads(list(file.nodes(called)))
    }
    return [(path, n, files[path].line(n)) for path, n in sorted(reads)]


def _with_reads(files: dict[Path, _File]) -> dict[Path, _File]:
    """Those of ``files``, and of the project files that they import at any
    depth, that read the command line or import one that does: in most projects
    none, and no name needs following. At most as many files are looked at as a
    cell's record holds."""
    found = dict(files)
    pending = list(files.values())
    importers: dict[Path, list[Path]] = {}
    while pending:
        file = pending.pop()
        for path, module in file.imported():
            importers.setdefault(path, []).append(file.path)
            if path not in found and len(found) < _resume._FILES_MAX:
                found[path] = _File(path, module, False)
                pending.append(found[path])
    leading: set[Path] = set()
    reading = [path for path, file in found.items() if file.has_read()]
    while reading:
        path = reading.pop()
        if path not in leading:
            leading.add(path)
            reading += importers.get(path, ())
    return {path: file for path, file in found.items() if path in leading}


def _held(found) -> Iterator[types.FunctionType | type]:
    """The functions that a function closes over; a class's methods and bases."""
    if isinstance(found, types.FunctionType):
        for cell in found.__closure__ or ():
            try:
                value = cell.cell_contents
            except ValueError:  # an empty cell: a name that is not bound yet
                continue
            if type(value) is types.FunctionType:
                yield value
        return
    yield from found.__bases__
    for value in vars(found).values():
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        elif isinstance(value, property):
            value = value.fget
        if type(value) is types.FunctionType:
            yield value


def _globals_read(code: types.CodeType) -> set[str]:
    """The globals that a function's code, and the code nested in it, reads."""
    names = {i.argval for i in dis.get_instructions(code) if i.opname == "LOAD_GLOBAL"}
    nested = (k for k in code.co_consts if isinstance(k, types.CodeType))
    return names.union(*map(_globals_read, nested))


class _File:
    """A file of the project, and the top-level names in it that are used."""

    def __init__(self, path: Path, module: str | None, main: bool):
        """``module`` is its name, or its package where it is the script."""
        self.path, self.main = path, main
        self.guards = main  # whether `if __name__ == "__main__":` runs in it
        is_package = main or path.name == "__init__.py"
        name = module if isinstance(module, str) else ""
        self.package = name if is_package else name.rpartition(".")[0]
        self.names: set[str] = set()
        # The functions without a top-level name that the task is or closes over,
        # by their name and first line: each counts by its body.
        self.unnamed: set[tuple[str, int]] = set()
        try:
            self._source = path.read_bytes()
        except OSError:  # it is gone since it was imported
            self._source = b""
        self._counts: tuple[frozenset[str], ast.Module] | None = None

    @functools.cached_property
    def _whole(self) -> ast.Module:
        """What of it runs: a module's main block does not."""
        try:
            return _strip_tree(ast.parse(self._source), main_guards=not self.guards)
        except (SyntaxError, ValueError, RecursionError):  # edited since
            return ast.Module(body=[], type_ignores=[])

    def has_read(self) -> bool:
        """Whether any code in it reads the command line."""
        return bool(
            _MENTIONS.search(self._source) and any(_reads(list(ast.walk(self._whole))))
        )

    def imported(self) -> Iterator[tuple[Path, str]]:
        """``(its file, its name)`` for each project module that code in it
        imports, and for the packages that module is in."""
        if self.main:
            pairs = _import_pairs(self._whole)
        elif self._source:
            _, pairs = _parsed(self.path)
        else:
            return
        names = _resolve_imports(pairs, self.package)
        for name in dict.fromkeys(p for n in names for p in _prefixes(n)):
            path = _module_file(name)
            if path is not None:
                yield path, name

    def line(self, number: int) -> str:
        # As Python counts lines: `str.splitlines` also ends one at a form feed.
        lines = re.split(rb"\r\n|\r|\n", self._source)
        text = lines[number - 1].decode(errors="replace").strip()
        return text if len(text) <= 80 else f"{text[:77]}..."

    def nodes(self, called: set[str]) -> Iterator[ast.AST]:
        """Every node of what counts for the names used, but for the methods no
        attribute in ``called`` names, and of the statements that change what it
        reads (`_changes`), whose own names are used then. The globals that such a
        method reads do count: a library calls some methods by itself (Lightning a
        module's ``configure_optimizers``), and no code here names those."""
        names = frozenset(self.names)
        if self._counts is None or self._counts[0] != names:
            tree = _counted(self._source, self.path, names, main=self.guards)
            tree.body += self._unnamed_bodies()
            changes = _changes(self._whole, _loaded(ast.walk(tree)), self._own)
            tree.body += changes
            self._counts = names, tree
            self.names |= _loaded(n for c in changes for n in ast.walk(c))
        stack: list[ast.AST] = [self._counts[1]]
        while stack:
            node = stack.pop()
            yield node
            for child in ast.iter_child_nodes(node):
                method = isinstance(node, ast.ClassDef) and isinstance(child, _FUNCTION)
                if method and child.name not in called and child.name[:2] != "__":
                    continue
                stack.append(child)

    def _unnamed_bodies(self) -> Iterator[ast.stmt]:
        for node in ast.walk(self._whole) if self.unnamed else ():
            if isinstance(node, (*_FUNCTION, ast.Lambda)):
                # Where its code starts: at its first decorator, if it has any.
                lines = [d.lineno for d in getattr(node, "decorator_list", ())]
                name = getattr(node, "name", "<lambda>")
                if (name, min([node.lineno, *lines])) in self.unnamed:
                    body = node.body
                    yield from body if isinstance(body, list) else [ast.Expr(body)]

    @functools.cached_property
    def _imports(self) -> dict[str, str]:
        return _aliases(list(ast.walk(self._whole)), self.package)[0]

    def _own(self, name: str) -> bool:
        """Whether a global of it is the project's, not an installed package's
        (``os``, in ``os.environ["X"] = ...``)."""
        imports = self._imports
        return name not in imports or any(map(_module_file, _prefixes(imports[name])))

    def used(self, nodes) -> Iterator[tuple[Path, set[str]]]:
        """``(its file, the names used of it)`` for each project module that the
        nodes use."""
        named, stars = _aliases(nodes, self.package)
        loaded = _loaded(nodes)
        # What another file uses of this one can be a name that it imports.
        dotted = {named[name] for name in named.keys() & (loaded | self.names)}
        dotted |= {
            _dotted(n, named) or "" for n in nodes if isinstance(n, ast.Attribute)
        }
        for name in dotted:
            for module in _prefixes(name):
                path = _module_file(module)
                if path is not None:
                    yield path, {name[len(module) + 1 :].partition(".")[0]} - {""}
                    break
        for module in stars:
            path = _module_file(module)
            if path is not None:
                yield path, loaded | self.names


_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_SCOPE = (*_FUNCTION, ast.ClassDef)


def _loaded(nodes) -> set[str]:
    """The names that the nodes read."""
    return {
        n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
    }


def _changes(tree: ast.Module, read: set[str], own) -> list[ast.stmt]:
    """The statements that change a global in ``read``, other than by binding it
    at the top level, which `_counted` has: ``global ARGS`` and ``ARGS = ...`` in
    a function, ``CFG["lr"] = ...``, ``CFG.lr = ...``, ``CFG.update(...)`` and
    ``setattr(CFG, ...)`` anywhere; with those that bind the locals they use, the
    conditions they run under, and the calls that give a function what it puts
    there (``setup(args)``)."""
    scopes = [
        (scope, list(_parts(scope)))
        for scope in ast.walk(tree)
        if isinstance(scope, (ast.Module, *_FUNCTION))
    ]
    setters: set[str] = set()
    while True:
        before = len(setters)
        found: list[ast.stmt] = []
        for scope, around in scopes:
            parts = [p for p, _ in around]
            shared = {n for p in parts if isinstance(p, ast.Global) for n in p.names}
            bound = [(p, _stored(p)) for p in parts]
            given: set[str] = set()
            local: set[str] = set()
            if not isinstance(scope, ast.Module):
                given = {a.arg for a in ast.walk(scope.args) if isinstance(a, ast.arg)}
                local = given.union(*(names for _, names in bound)) - shared
            chosen = {
                id(p)
                for p, names in bound
                if {n for n in names & shared | _changed(p) - local if own(n)} & read
                or _called(p) & setters
            }
            while True:
                chosen |= {id(c) for p, on in around if id(p) in chosen for c in on}
                used = _loaded(n for p in parts if id(p) in chosen for n in ast.walk(p))
                more = {id(p) for p, names in bound if names & used & local} - chosen
                if not more:
                    break
                chosen |= more
            found += [p for p in parts if id(p) in chosen]
            if used & given:
                setters.add(scope.name)
        if len(setters) == before:
            return found


def _called(part: ast.stmt) -> set[str]:
    """The names of the functions that a statement calls."""
    calls = (n.func for n in ast.walk(part) if isinstance(n, ast.Call))
    return {func.id for func in calls if isinstance(func, ast.Name)}


def _parts(scope) -> Iterator[tuple[ast.stmt, tuple[ast.stmt, ...]]]:
    """``(statement, the conditions it runs under)`` for those that run in a scope,
    not in the functions and classes in it; a block's header (``for k in d``) is one,
    apart from its statements, and their condition unless it is a ``with``."""
    pending: list = [(node, ()) for node in scope.body]
    while pending:
        node, under = pending.pop()
        if isinstance(node, _SCOPE):
            continue
        if isinstance(node, ast.stmt) and not hasattr(node, "body"):
            yield node, under  # a `match` whole
            continue
        header: list[ast.expr] = []
        line = ast.Expr(ast.Tuple(header, ast.Load()))
        runs = isinstance(node, (ast.With, ast.AsyncWith))
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.expr):
                header.append(child)
            elif isinstance(child, ast.withitem):
                header += filter(None, (child.context_expr, child.optional_vars))
            elif isinstance(child, (ast.stmt, ast.excepthandler)):
                pending.append((child, under if runs else (*under, line)))
        yield line, under


def _stored(part: ast.stmt) -> set[str]:
    return {
        n.id
        for n in ast.walk(part)
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
    }


_MUTATORS = {"add", "append", "extend", "insert", "setdefault", "update"}


def _changed(part: ast.stmt) -> set[str]:
    """The names whose object a statement changes: an item or an attribute of it,
    or through a method of a list, a dict or a set."""
    nodes: list[ast.AST] = []
    for n in ast.walk(part):
        if isinstance(n, (ast.Subscript, ast.Attribute)) and isinstance(
            n.ctx, ast.Store
        ):
            nodes.append(n.value)
        elif isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute) and n.func.attr in _MUTATORS:
                nodes.append(n.func.value)
            elif isinstance(n.func, ast.Name) and n.func.id == "setattr":
                nodes += n.args[:1]
    names = set()
    for node in nodes:
        while isinstance(node, (ast.Subscript, ast.Attribute)):
            node = node.value
        if isinstance(node, ast.Name):
            names.add(node.id)
    return names


def _prefixes(name: str) -> list[str]:
    """``a.b.c``, ``a.b`` and ``a``."""
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(len(parts), 0, -1)]


@functools.lru_cache(maxsize=4096)
def _module_file(name: str) -> Path | None:
    """The project's own Python file for a module name."""
    if _foreign_top(name.partition(".")[0], loaded_only=True):
        return None
    path = _project_file_of(name)
    return path if path is not None and path.suffix == ".py" else None


def _aliases(nodes, package: str) -> tuple[dict[str, str], set[str]]:
    """What each name that the nodes import stands for, as a dotted path, and
    the modules they import everything from."""
    named: dict[str, str] = {}
    stars: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.partition(".")[0]
                named[alias.asname or top] = alias.name if alias.asname else top
        elif isinstance(node, ast.ImportFrom):
            for base in _resolve_imports([(node.module or "", node.level)], package):
                for alias in node.names:
                    if alias.name == "*":
                        stars.add(base)
                    else:
                        named[alias.asname or alias.name] = f"{base}.{alias.name}"
    return named, stars


def _reads(nodes) -> Iterator[int]:
    """The line of each read of the command line among the nodes."""
    named, _ = _aliases(nodes, "")
    # `sys.argv[0]` is the program, not an option.
    programs = {
        id(n.value)
        for n in nodes
        if isinstance(n, ast.Subscript)
        and isinstance(n.slice, ast.Constant)
        and n.slice.value == 0
    }
    for node in nodes:
        if isinstance(node, ast.Call):
            path = _dotted(node.func, named)
            if path in _FUNCTIONS:
                at = _FUNCTIONS[path]
            elif isinstance(node.func, ast.Attribute) and node.func.attr in _METHODS:
                at = 0
            else:
                continue
            given = [] if at is None else node.args[at : at + 1]
            given += [
                k.value for k in node.keywords if k.arg in ("args", "args_list", "argv")
            ]
            if not any(map(_made, given)):
                yield node.lineno
        elif isinstance(node, (ast.Attribute, ast.Name)) and id(node) not in programs:
            if isinstance(node.ctx, ast.Load) and _dotted(node, named) == "sys.argv":
                yield node.lineno


def _dotted(node: ast.expr, named: dict[str, str]) -> str | None:
    """What a name, or a name's attribute, stands for, as a dotted path."""
    parts: list[str] = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name) or node.id not in named:
        return None
    return ".".join([named[node.id], *reversed(parts)])


def _made(node: ast.expr) -> bool:
    """Whether an argument is a list that the code makes there (``[]``,
    ``shlex.split(TEXT)``), not one that may be None, for ``sys.argv``."""
    if isinstance(node, ast.Constant):
        return node.value is not None
    return isinstance(node, (ast.List, ast.Tuple, ast.Call, ast.BinOp))
