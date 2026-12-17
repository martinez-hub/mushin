# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The text a value is written as for a fingerprint reads back to that value
alone.

`_value_text` writes a value a config holds or a partial binds, and
`code_identity` writes a function by its source and the values it holds. A
reader below takes every text `_value_text` writes apart into the value's
kind and parts, as a parser that knows only the text's grammar would: were
two values written alike, it could not give back both. The same is checked
of code: two functions are written alike only where their sources and
values are."""

from __future__ import annotations

import ast
import enum
import functools
import hashlib
import inspect
import types
from pathlib import PurePath, PurePosixPath, PureWindowsPath

import numpy as np
import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from mushin import _resume
from mushin._resume import code_fingerprint, code_identity

_value_text = _resume._value_text


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


#: An enum whose names hold what delimits a text, and a dot.
_Odd = enum.Enum(
    "_Odd",
    [("a", 1), ("a,str:'x'", 2), ("b.c", 3), ("RED", 4)],
    module=__name__,
    qualname="_Odd",
)

_ENUMS = (_Color, _Odd)

_PATHS = {kind.__name__: kind for kind in (PurePosixPath, PureWindowsPath)}

#: What a text delimits by, quotes, a backslash, a line break and a space.
_HARD = list(",:=[]{}()'\"\\\n /?<>") + ["str:", "PurePosixPath:", "a", "b"]


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:16]


def _canon(value):
    """The value as a tree of its kinds and parts, taken from the value
    itself: two values have one exactly when they are the same values of
    the same types (``1``, ``1.0`` and ``True`` differ; NaN is NaN)."""
    kind = type(value)
    if value is None or kind in (bool, int, str, bytes):
        return (kind.__name__, value)
    if kind is float:
        return ("float", repr(value))
    if kind in (list, tuple):
        return (kind.__name__, tuple(_canon(v) for v in value))
    if kind is dict:
        return ("dict", frozenset((_canon(k), _canon(v)) for k, v in value.items()))
    if kind in (set, frozenset):
        return (kind.__name__, frozenset(_canon(v) for v in value))
    if isinstance(value, enum.Enum):
        return ("enum", kind, value.name)
    if isinstance(value, PurePath):
        return ("path", kind.__name__, str(value))
    array = np.asarray(value)
    return (
        "numpy",
        "array" if kind is np.ndarray else "scalar",
        repr(array.dtype.descr),
        array.shape,
        _sha(np.ascontiguousarray(array).tobytes()),
    )


class _Reader:
    """Reads a text `_value_text` wrote back into `_canon`'s tree, by the
    text's grammar alone: a kind, then the parts that kind has, each of
    which ends where the grammar says (a quoted literal at its closing
    quote, a bracketed one at its closing bracket, a plain part before the
    first character that delimits an item)."""

    def __init__(self, text: str):
        self.text, self.at = text, 0

    def peek(self, part: str) -> bool:
        return self.text.startswith(part, self.at)

    def take(self, part: str) -> None:
        assert self.peek(part), (part, self.text[self.at :])
        self.at += len(part)

    def plain(self) -> str:
        """A part up to the first character that delimits an item."""
        end = self.at
        while end < len(self.text) and self.text[end] not in ",:]}":
            end += 1
        part, self.at = self.text[self.at : end], end
        return part

    def literal(self):
        """A Python literal: a quoted string (bytes too), or one in
        brackets, to its closing quote or bracket."""
        start, depth = self.at, 0
        while True:
            char = self.text[self.at]
            if char == "b" and self.text[self.at + 1] in "'\"":
                self.at += 1
                continue
            if char in "'\"":
                self.at += 1
                while self.text[self.at] != char:
                    self.at += 2 if self.text[self.at] == "\\" else 1
            elif char in "([{":
                depth += 1
            elif char in ")]}":
                depth -= 1
            self.at += 1
            if depth == 0:
                return ast.literal_eval(self.text[start : self.at])

    def items(self, close: str) -> list:
        out = []
        while not self.peek(close):
            if out:
                self.take(",")
            out.append(self.value())
        self.take(close)
        return out

    def value(self):
        for kind in ("list", "tuple"):
            if self.peek(f"{kind}["):
                self.take(f"{kind}[")
                return (kind, tuple(self.items("]")))
        for kind in ("frozenset", "set"):
            if self.peek(f"{kind}{{"):
                self.take(f"{kind}{{")
                return (kind, frozenset(self.items("}")))
        if self.peek("dict{"):
            self.take("dict{")
            pairs = []
            while not self.peek("}"):
                if pairs:
                    self.take(",")
                key = self.value()
                self.take(":")
                pairs.append((key, self.value()))
            self.take("}")
            return ("dict", frozenset(pairs))
        if self.peek("enum:"):
            self.take("enum:")
            if self.peek("("):
                module, qualname, name = self.literal()
                [kind] = [
                    e
                    for e in _ENUMS
                    if (e.__module__, e.__qualname__) == (module, qualname)
                ]
                return ("enum", kind, kind[name].name)
            dotted = self.plain()
            [(kind, name)] = [
                (e, name)
                for e in _ENUMS
                for name in e.__members__
                if dotted == f"{e.__module__}.{e.__qualname__}.{name}"
            ]
            return ("enum", kind, name)
        if self.peek("numpy:"):
            self.take("numpy:")
            descr = self.literal()
            self.take(":")
            if self.peek("array()"):
                self.take("array()")
                kind, shape = "array", ()
            else:
                shape = self.literal()
                kind = "array" if shape else "scalar"
            self.take(":")
            return ("numpy", kind, repr(descr), shape, self.plain())
        kind = self.plain()
        self.take(":")
        if kind in _PATHS:
            text = self.literal() if self.peek("'") or self.peek('"') else self.plain()
            return ("path", kind, text)
        if kind in ("str", "bytes"):
            return (kind, self.literal())
        word = self.plain()
        read = {
            "NoneType": lambda w: {"None": None}[w],
            "bool": lambda w: {"True": True, "False": False}[w],
            "int": int,
            "float": lambda w: repr(float(w)),
        }[kind]
        return (kind, read(word))


def _read(text: str):
    reader = _Reader(text)
    value = reader.value()
    assert reader.at == len(reader.text), (text, reader.at)
    return value


_texts = st.lists(st.sampled_from(_HARD), max_size=4).map("".join)
_paths = st.builds(
    lambda kind, text: kind(text or "a"),
    st.sampled_from([PurePosixPath, PureWindowsPath]),
    _texts,
)
_numpy = st.one_of(
    st.builds(
        lambda dtype, shape, start: (
            (np.arange(int(np.prod(shape))) + start).astype(dtype).reshape(shape)
        ),
        st.sampled_from([np.int8, np.float32, np.bool_]),
        st.sampled_from([(), (0,), (2,), (1, 2)]),
        st.integers(0, 3),
    ),
    st.builds(lambda v: np.float64(v), st.floats(width=32)),
    st.builds(lambda v: np.int8(v), st.integers(-3, 3)),
    # A field name that holds what delimits a text.
    st.just(np.zeros(1, dtype=[("a,b:'c'", "<i4")])),
)
_keys = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-2, 2),
    st.floats(allow_nan=False, width=16),
    _texts,
    st.binary(max_size=2),
    st.sampled_from([*_Color, *_Odd]),
    _paths,
)
_hashable = st.recursive(
    _keys,
    lambda c: st.lists(c, max_size=3).map(tuple) | st.frozensets(c, max_size=3),
    max_leaves=6,
)
_values = st.recursive(
    _keys | st.floats(width=16) | _numpy,
    lambda c: (
        st.lists(c, max_size=3)
        | st.lists(c, max_size=3).map(tuple)
        | st.dictionaries(_hashable, c, max_size=3)
        | st.sets(_hashable, max_size=3)
        | st.frozensets(_hashable, max_size=3)
    ),
    max_leaves=8,
)

_SETTINGS = settings(deadline=None)


@_SETTINGS
@given(value=_values)
@example(value={PurePosixPath("a"), PurePosixPath("b")})
@example(value={PurePosixPath("a,PurePosixPath:b")})  # the reported case
@example(value=[PureWindowsPath("C:/data/x")])
@example(value=[np.float64(1.0), np.array(1.0)])
@example(value=[_Odd["a,str:'x'"]])
@example(value=[_Odd.a, "x"])
@example(value={"k": PurePosixPath("a'b"), PurePosixPath("c=d"): b"e"})
def test_a_value_text_reads_back_to_that_value_alone(value):
    """Every text reads back, by its grammar alone, to the value written:
    so no two values are written alike.

    Regression: a path was written as its text unquoted, so the set of two
    paths ``a`` and ``b`` was written as the set of one path ``a,PurePosixPath:b``;
    an enum member's name was too; and a numpy scalar was written as an
    array of shape ``()``."""
    assert _read(_value_text(value)) == _canon(value)


@_SETTINGS
@given(one=_values, other=_values)
@example(
    one={PurePosixPath("a"), PurePosixPath("b")},
    other={PurePosixPath("a,PurePosixPath:b")},
)
@example(one=[_Odd.a, "x"], other=[_Odd["a,str:'x'"]])
@example(one=np.float64(1.0), other=np.array(1.0))
def test_two_values_have_one_text_only_when_they_are_one_value(one, other):
    """Equal texts are equal values (of equal types), and equal values
    equal texts."""
    assert (_value_text(one) == _value_text(other)) == (_canon(one) == _canon(other))


def test_an_ordinary_path_keeps_its_text():
    """A path whose text holds none of the characters that delimit one is
    written as it always was, so a partial that binds it keeps its
    fingerprint."""
    assert _value_text(PurePosixPath("/data/x y-1.0_(v2)")) == (
        "PurePosixPath:/data/x y-1.0_(v2)"
    )
    assert _value_text(PurePosixPath("a,b")) == "PurePosixPath:'a,b'"


class _MyPath(PurePosixPath):
    pass


def test_a_path_of_a_users_class_is_named_in_full():
    """A subclass of a path class is written by its qualified name, which
    no pathlib class's text and no other kind's has."""
    assert _value_text(_MyPath("a")) == f"{__name__}._MyPath:a"


@pytest.mark.parametrize(
    "value",
    [
        np.ma.array([1, 2], mask=[False, True]),
        np.matrix([[1, 2]]),
    ],
    ids=["masked", "matrix"],
)
def test_a_numpy_array_of_a_subclass_has_no_text(value):
    """A masked array's mask and a matrix's kind are not in its bytes: it
    is not written as an array, which would take it for another.

    Regression: a masked array was written as its data, the same for
    every mask, and a matrix as the array of its items."""
    with pytest.raises(_resume._Unrepresented):
        _value_text(value)


# --------------------------------------------------------------------------
# Code: a function's parts are delimited, so a closure inside a closure is
# not read as a longer closure. These redefine `_outer` and `_wrap` (one
# source of `inner` and of `task` each, closing over more names the second
# time): `zz` is a global the first time and a parameter the second.

zz = 0


def _outer(y):
    def inner():
        return (y, zz)

    return inner


_INNER_OVER_Y = _outer(2)


def _outer(y, zz):  # the same `inner`, closing over zz too
    def inner():
        return (y, zz)

    return inner


_INNER_OVER_Y_ZZ = _outer(2, 3)


def _wrap(h):
    def task():
        return (h, zz)

    return task


#: Closes over h, an `inner` that closes over y=2 and zz=3.
_TASK_OVER_H = _wrap(_INNER_OVER_Y_ZZ)


def _wrap(h, zz):  # the same `task`, closing over zz too
    def task():
        return (h, zz)

    return task


#: Closes over h, an `inner` that closes over y=2, and zz=3.
_TASK_OVER_H_ZZ = _wrap(_INNER_OVER_Y, 3)


def test_a_closure_inside_a_closure_is_not_read_as_a_longer_one():
    """Two tasks of one source and name: one closes over a function that
    closes over y and zz, the other over a function that closes over y,
    and over zz itself. They are other code (one returns the global zz, the
    other 3), and have other fingerprints.

    Regression: a closure's values were listed with nothing to end them,
    so ``h=<inner>:closure:y=2,zz=3`` read either way and both tasks had
    one fingerprint."""
    assert _TASK_OVER_H() != _TASK_OVER_H_ZZ()
    assert code_fingerprint(_TASK_OVER_H) != code_fingerprint(_TASK_OVER_H_ZZ)


def _named(x):
    return x


def _same_code_as_named():
    """`_named`'s code under another name, one that holds what delimits a
    text: ``a:<_named's source hash>,code:<module>._named``."""
    source = _resume._short_hash(inspect.getsource(_named).encode())
    copy = types.FunctionType(_named.__code__, _named.__globals__)
    copy.__qualname__ = f"a:{source},code:{__name__}._named"
    return copy


def test_a_functions_name_cannot_read_as_the_end_of_one_item_and_another():
    """A function whose qualified name holds what delimits a text (set to
    one) is written by that name quoted: the list holding it is not written
    as a list of two functions.

    Regression: ``[copy]`` was written as ``[a, _named]`` was, a function
    named ``a`` of that source beside ``_named``."""
    copy = _same_code_as_named()
    a = types.FunctionType(_named.__code__, _named.__globals__)
    a.__qualname__ = "a"
    assert _value_text([copy]) != _value_text([a, _named])
    assert _value_text([a, _named]).startswith(f"list[code:{__name__}.a:")


def test_a_partial_binding_an_odd_path_differs_from_one_binding_two():
    """A partial's arguments are written by the same rule: one path
    ``a,PurePosixPath:b`` is not two paths."""
    one = functools.partial(_named, {PurePosixPath("a,PurePosixPath:b")})
    two = functools.partial(_named, {PurePosixPath("a"), PurePosixPath("b")})
    assert code_identity(one)[0] != code_identity(two)[0]
