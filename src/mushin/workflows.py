# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import contextlib
import copy
import dataclasses
import functools
import json
import math
import os
import re
import sys
import uuid
from collections import UserList, defaultdict
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from inspect import getattr_static
from pathlib import Path
from typing import (
    Any,
    NamedTuple,
    NoReturn,
    Self,
    TypeAlias,
    TypeGuard,
    TypeVar,
)

import numpy as np
from hydra.core.override_parser.overrides_parser import OverridesParser
from hydra.core.override_parser.types import (
    ChoiceSweep,
    Quote,
    QuotedString,
    RangeSweep,
)
from hydra.core.utils import JobReturn, JobStatus

from ._console import echo, warn_best_effort
from ._hydra import BASIC_SWEEPER as _BASIC_SWEEPER
from ._hydra import VERSION_BASE_DEFAULT as _VERSION_BASE_DEFAULT
from ._hydra import (
    JobDirs,
    UnresolvedSweepDir,
    as_job_wrote,
    hydra_at_least_14,
    initialized,
    interpolation_error,
    job_context,
    job_return_value,
    launch,
    names_group,
    read_as_job,
    reads_config,
    reads_key,
    refuse_adaptive_sweeper,
    search_path_plugins,
    subdir_depth,
    sweep_dir,
    zen_resolves,
)
from ._hydra import load_yaml as load_from_yaml
from ._sweep_io import (
    SNAPSHOT_CONFIG,
    SNAPSHOT_HYDRA,
    SNAPSHOT_OVERRIDES,
    array_like,
    array_scalar,
    cell_dirs,
    cell_name,
    multirun_output_subdir,
    multirun_path,
    multirun_task,
    read_multirun,
    snapshot_path,
)
from ._validate import value_check

# mushin's own, in place of hydra-zen's (`_zen`); `multirun` and `hydra_list`
# are public, as `mushin.multirun` and `mushin.hydra_list` too.
from ._zen import (
    ConfigValidationError,
    Zen,
    _warn_from_caller,
    as_mushin_marker,
    hydra_list,
    multirun,
    zen,
)

LoadedValue: TypeAlias = str | int | float | bool | list[Any] | dict[str, Any]

__all__ = [
    "BaseWorkflow",
    "RobustnessCurve",
    "MultiRunMetricsWorkflow",
    "ConfigValidationError",
]


T = TypeVar("T", list[Any], tuple[Any])
T1 = TypeVar("T1")


# `_VERSION_BASE_DEFAULT` ("1.3" on Hydra 1.3, not passed on 1.4, which
# deprecates the parameter) and `_hydra.NotSet` ("do not pass version_base";
# a caller's hydra-zen `_NotSet` means the same) come from `_hydra`. Either
# way the workflow keeps its per-job chdir behavior by setting
# `hydra.job.chdir=True` in run().


@dataclasses.dataclass
class _EmptyConfig:
    """``eval_task_cfg``'s default: a config with no fields, which each run's
    overrides add to (``+name=...``), as hydra-zen's ``make_config()``, the
    default while mushin imported hydra-zen, did."""


def _mtime(path: Path) -> float:
    """``path``'s modification time, or infinity if it cannot be read (so it
    never counts as older than anything)."""
    try:
        return path.stat().st_mtime
    except OSError:
        return float("inf")


def _sort_x_by_k(x: T, k: Iterable[Any]) -> T:
    k = tuple(k)
    assert len(x) == len(k)
    sorted_, _ = zip(*sorted(zip(x, k, strict=True), key=lambda x: x[1]), strict=True)
    return type(x)(sorted_)


def _identity(x: T1) -> T1:
    return x


def _to_override_element(item: Any) -> str:
    """Serialize a single multirun element to Hydra override-grammar syntax.

    Booleans/numbers are emitted unquoted; strings are single-quoted so that
    values containing commas, spaces, or '=' round-trip exactly through Hydra's
    override parser; lists/tuples are emitted recursively in Hydra's bracketed
    list syntax.
    """
    # Unwrap a NumPy/torch 0-d scalar (e.g. from ``np.arange`` or RobustnessCurve's
    # epsilon array) to its Python scalar first, so a swept number is emitted
    # unquoted rather than falling through to the quoted-string fallback.
    if array_scalar(item):
        item = item.item()

    if item is None:
        # Hydra null — the string 'None' would e.g. submit partition="None".
        return "null"
    if isinstance(item, bool):
        return "true" if item else "false"
    if isinstance(item, (int, float)):
        return str(item)
    if isinstance(item, str):
        return _quoted(item)
    if array_like(item) and getattr(item, "ndim", 0) >= 1:
        # A NumPy array (or a tensor): its elements, not its text (#321).
        return _to_override_element(item.tolist())
    # An OmegaConf ListConfig or DictConfig as it is written, an
    # interpolation (`${a}`) unresolved, for the job to resolve: iterating
    # would resolve it against the node itself, before launch.
    item = _as_written(item)
    if isinstance(item, _LIST_TYPES):
        # A list, a tuple, a range, and what main wrote as a list through its
        # repr: a nested `hydra_list`/`multirun` (UserList) or an OmegaConf
        # ListConfig (#321). Named, not `Sequence`: a UserString or a
        # bytearray is one too, and must keep the text it had.
        return "[" + ",".join(_to_override_element(x) for x in item) + "]"
    if isinstance(item, Mapping):
        # Hydra dict grammar, so e.g. a launcher's
        # additional_parameters={"requeue": True} reaches the structured config
        # as a real dict rather than a quoted Python repr that fails validation.
        return (
            "{"
            + ",".join(
                f"{_dict_key(k)}:{_to_override_element(v)}" for k, v in item.items()
            )
            + "}"
        )
    # Fall back to a quoted string representation for any other type.
    return _quoted(str(item))


#: The sequences written as a Hydra list (``_to_override_element``).
_LIST_TYPES = (list, tuple, range, UserList)

#: The types a value run() writes into an override reaches its job as, by
#: its type alone (``type(x) in``, so a subclass of one, an Enum among them,
#: is not one): None too, and NumPy's and torch's scalars, which are written
#: as the Python scalar they hold (`_to_override_element`).
_PLAIN_TYPES = (bool, int, float, str)


def _text_leaves(value: Any, path: tuple = ()) -> Iterator[tuple[tuple, Any]]:
    """``(path, leaf)`` for each leaf of ``value`` that run() writes into its
    override as its text (`_to_override_element`'s ``str()``), not as itself:
    one that is not None, a bool, an int, a float or a str, at any depth of a
    list or a dict, with the indices and keys that lead to it. Its job reads
    the text back, and a ``Path`` or an ``Enum`` field (``p: Path``) makes
    the value of it again, where an untyped key keeps the text
    (`_as_text_refusal`)."""
    if array_scalar(value):
        value = value.item()
    if value is None or type(value) in _PLAIN_TYPES:
        return
    if array_like(value) and getattr(value, "ndim", 0) >= 1:
        value = value.tolist()
    value = _as_written(value)
    if isinstance(value, _LIST_TYPES):
        for i, item in enumerate(value):
            yield from _text_leaves(item, (*path, i))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _text_leaves(item, (*path, key))
    else:
        yield path, value


def _missing_marks(value: Any, path: tuple = ()) -> Iterator[tuple]:
    """The path to each string ``'???'`` among the values ``value`` holds,
    itself included, at any depth of a list or a dict (its keys aside), with
    the indices and keys that lead to it, as `_text_leaves` walks it: an
    OmegaConf node as written (`_as_written`), so a missing value in one
    too. OmegaConf reads that string as its marker of a missing value
    wherever a config holds it, however it is quoted."""
    if array_scalar(value):
        value = value.item()
    if isinstance(value, str):
        if value == "???":
            yield path
        return
    if array_like(value) and getattr(value, "ndim", 0) >= 1:
        value = value.tolist()
    value = _as_written(value)
    if isinstance(value, _LIST_TYPES):
        for i, item in enumerate(value):
            yield from _missing_marks(item, (*path, i))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _missing_marks(item, (*path, key))


def _refuse_missing_marks(name: str, value: Any) -> None:
    """Refuse ``value``, given to run()'s keyword ``name``, if it holds the
    string ``'???'`` anywhere (`_missing_marks`): in a sweep's element, or in
    a fixed value. OmegaConf reads it as a missing value wherever a config
    holds it, so a cell given it runs with that entry unset, and fails where
    it is read: a swept ``'???'`` once raised a KeyError naming the key only
    after every cell was launched, and one in a list fails each cell with
    "Missing value at index 1", naming neither the keyword nor the value."""
    swept = isinstance(value, multirun)
    for item in value if swept else [value]:
        path = next(_missing_marks(item), None)
        if path is None:
            continue
        unset = "that entry" if path else f"`{name}`"
        if swept:
            at = f" (at {list(path)!r} of the element {item!r})" if path else ""
            raise ValueError(
                f"`{name}` sweeps the string '???'{at}, which OmegaConf reads "
                "as a missing value wherever a config holds it, so its cell "
                f"would run with {unset} unset. Sweep another string in its "
                "place, and map it to '???' in the task if that is the value "
                "meant."
            )
        at = f" (at {list(path)!r} of {value!r})" if path else ""
        raise ValueError(
            f"`{name}` is given the string '???'{at}, which OmegaConf reads as "
            "a missing value wherever a config holds it, so every cell would "
            f"run with {unset} unset. Pass another string in its place, and "
            "map it to '???' in the task if that is the value meant."
        )


def _held_strings(value: Any, path: tuple = ()) -> Iterator[tuple[tuple, str, bool]]:
    """``(path, string, as_key)`` for each string ``value`` holds, itself
    included, at any depth of a list or a dict, a dict's keys too
    (``as_key``), as `_missing_marks` walks it. A str subclass (an Enum
    mixing in str) as the plain string it is written as (`_quoted`)."""
    if array_scalar(value):
        value = value.item()
    if isinstance(value, str):
        yield path, str.__str__(value), False
        return
    if array_like(value) and getattr(value, "ndim", 0) >= 1:
        value = value.tolist()
    value = _as_written(value)
    if isinstance(value, _LIST_TYPES):
        for i, item in enumerate(value):
            yield from _held_strings(item, (*path, i))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            if isinstance(key, str):
                yield (*path, key), str.__str__(key), True
            yield from _held_strings(item, (*path, key))


def _refuse_unkept_text(values: Mapping[str, Any], overrides: Sequence[str]) -> None:
    """Refuse a string that the sweep's YAML files would not give back as
    itself (`mushin._hydra.yaml_unkept`): one held anywhere in a value given
    to run()'s keyword (``values``), swept or fixed, as a value or a dict's
    key, or in one of the task's ``overrides`` (run()'s own, from those
    keywords, and the caller's raw ones), which multirun.yaml holds as text.

    Hydra hands each job its value in memory, so its task got the string;
    but Hydra writes it into each job's config.yaml and the sweep's
    multirun.yaml, which every later reader reads back: `run()`'s dataset
    (from multirun.yaml), a reload's configs, ``load_experiment`` and
    `mushin.show`. OmegaConf 2.3 writes U+0085 (NEXT LINE) in a quoted
    string as a line break, which reads back as a space, so a sweep of
    ``["a\\x85b", "a b"]`` ran two cells and its dataset held one, ``'a
    b'``, the other cell's result lost without a word. No reader can tell
    such text from what it reads back as, so it is refused before launch,
    where the installed OmegaConf would lose it."""
    import omegaconf

    from ._hydra import yaml_unkept

    found = [
        (name, value, item, path, string, as_key)
        for name, value in values.items()
        for item in (value if isinstance(value, multirun) else [value])
        for path, string, as_key in _held_strings(item)
    ]
    task_overrides = [
        o
        for o in overrides
        if not (
            (key := o.partition("=")[0].lstrip("+~")) == "hydra"
            or key.startswith(("hydra.", "hydra/"))
        )
    ]
    as_values, as_keys = yaml_unkept(
        [s for *_, s, as_key in found if not as_key] + task_overrides,
        [s for *_, s, as_key in found if as_key],
    )
    if not as_values and not as_keys:
        return
    written = (
        f"which OmegaConf {omegaconf.__version__} writes into the sweep's YAML "
        "files (each job's config.yaml, the sweep's multirun.yaml) as text it "
        "reads back as"
    )
    for name, value, item, path, string, as_key in found:
        back = (as_keys if as_key else as_values).get(string, _NOT_TAKEN)
        if back is _NOT_TAKEN:
            continue
        what = f"the dict key {string!r}" if as_key else f"the string {string!r}"
        if isinstance(value, multirun):
            at = f" (at {list(path)!r} of the element {item!r})" if path else ""
            subject = f"`{name}` sweeps {what}{at}"
            ran = "its cell would run with it, but the run's dataset,"
        else:
            at = f" (at {list(path)!r} of {value!r})" if path else ""
            subject = f"`{name}` is given {what}{at}"
            ran = "every cell would run with it, but"
        raise ValueError(
            f"{subject}, {written} {back!r}: {ran} a reload's configs and "
            f"`mushin.show` would hold {back!r}. {_unkept_advice(string)}"
        )
    for override in task_overrides:
        if override in as_values:
            raise ValueError(
                f"The override {override!r} holds text that OmegaConf "
                f"{omegaconf.__version__} writes into the sweep's multirun.yaml "
                f"as text it reads back as {as_values[override]!r}, so the "
                "run's dataset, a reload and `mushin.show` would read that "
                f"override, not the one the cells ran. "
                f"{_unkept_advice(override)}"
            )


#: U+0085 (NEXT LINE), which OmegaConf before 2.4.1 writes as a line break.
#: Made with `chr`: a runtime string literal stays ASCII
#: (`tests/test_console_encoding.py`).
_NEXT_LINE = chr(0x85)


def _unkept_advice(text: str) -> str:
    """How to pass ``text``, refused by `_refuse_unkept_text`, so that it
    is kept."""
    if _NEXT_LINE in text:
        return (
            "OmegaConf before 2.4.1 writes U+0085 (NEXT LINE) as a line break, "
            "which reads back as a space; pass the text without it (a newline "
            "'\\n' is kept), or run on OmegaConf 2.4.1 (with Hydra 1.4), which "
            "keeps it."
        )
    return "Pass a string that reads back as itself."


def _judged_by_its_text(value: Any) -> bool:
    """Whether run() judges a fixed keyword's ``value`` by what its job
    reads back of its text (`_refuse_values_as_text`) rather than by its
    type: a value it writes as its text (`_text_leaves`: a ``Path``, an
    ``Enum``), which a field typed as it reads back. Not an iterable (a set,
    bytes, a generator, a dict view): a collection of values, which run()
    writes as one only as a `hydra_list` or a dict, so it is refused by its
    type, naming those, as a dict or None is."""
    return not isinstance(value, Iterable) and [
        path for path, _ in _text_leaves(value)
    ] == [()]


def _at(value: Any, path: tuple) -> Any:
    """What ``value``, a job's value as plain lists and dicts, holds at
    ``path`` (`_text_leaves`'): a dict key the override wrote as its text
    is read back as a str."""
    for step in path:
        if isinstance(value, Mapping) and step not in value:
            step = str(step)
        value = value[step]
    return value


def _as_text_refusal(
    name: str,
    value: Any,
    swept: bool,
    path: tuple,
    leaf: Any,
    text: str,
    got: Any,
) -> str:
    """Why run() refuses ``leaf``, of ``value`` given to ``name``, that its
    job would not read back as an equal value from ``text``, the override's
    text of ``value``: ``got`` is what the job's config holds at the leaf,
    or ``_NOT_TAKEN`` when its field does not take the text."""
    import enum
    from pathlib import PurePath

    at = ""
    if path:
        whole = "an element" if swept else "the value"
        at = f" (at {list(path)!r} of {whole} {value!r})"
    subject = (
        f"`{name}` sweeps {leaf!r}{at}, which"
        if swept
        else f"`{name}`'s value {leaf!r}{at}"
    )
    if got is _NOT_TAKEN:
        how = (
            f"{subject} would fail in its job: run() writes it as its text "
            f"`{text}`, which the field `{name}` does not take. Pass a value "
            "the field takes."
        )
        if isinstance(leaf, enum.Enum):
            how += f" An Enum field reads a member by its name: {leaf.name!r}."
        return how
    how = (
        f"{subject} would reach the task as {got!r}: run() writes a value that "
        "is not None, a bool, an int, a float or a str into Hydra's override "
        f"as its text (`{text}`), which its job reads back as it reads text, "
        "unless the field's type makes the value of it again. "
    )
    if isinstance(leaf, PurePath):
        return how + (
            "Pass the text (`str(path)`) and make the path in the task, or "
            f"type the field (`{name.rsplit('.', 1)[-1]}: Path` in a dataclass "
            "config), which reads the text back as a Path."
        )
    if isinstance(leaf, enum.Enum):
        return how + (
            "Pass the member's name (`member.name`) and look it up in the "
            f"task, or type the field (`{name.rsplit('.', 1)[-1]}: "
            f"{type(leaf).__name__}` in a dataclass config), which reads a "
            "member's name back as the member."
        )
    if isinstance(leaf, (bytes, bytearray)):
        return how + "Pass the text (`value.decode()`) or a list of its integers."
    if isinstance(leaf, Iterable):
        # A set, a generator, a dict view: a collection of values.
        listed = "sorted(value)" if isinstance(leaf, AbstractSet) else "list(value)"
        return (
            how + f"Pass its items as a list (`{listed}`), which run() writes as one."
        )
    return how + (
        "Pass a name for it (a str) and look the object up in the task, or "
        "make it a config group whose options build it."
    )


def _override_value(value: Any) -> str:
    """``value`` as run() writes a keyword's value into its override: a
    `multirun` as the sweep that hands each job its element (`_sweep_text`),
    any other value as one element (a string quoted, a list in brackets)."""
    if isinstance(value, multirun):
        return _sweep_text([_to_override_element(item) for item in value])
    return _to_override_element(value)


def _sweep_text(written: list[str]) -> str:
    """A sweep of the elements ``written`` (`_to_override_element`'s) that
    hands each job its element as written, as an untyped key reads it:
    ``choice(...)``, as run() wrote every axis before, where that does, else
    a comma sweep (`_comma_sweep`) keeping the quotes of each string
    ``choice()`` would not hand over, where the axis can be one
    (`_writes_choice`).

    Hydra's ``choice()`` drops a top-level element's quotes, and the basic
    sweeper writes each job's value as that bare text, which the job parses
    again (#319): ``'true'`` reaches the task as True, ``'1'`` as 1, and
    ``"it's"`` or a non-ASCII string does not parse; and it takes no null.
    A comma sweep keeps a quoted element's quotes in its job's override and
    takes a null. run() writes a keyword axis as ``choice(...)`` but for one
    holding None, and turns it into a comma sweep only where its check of
    the swept strings, which asks the field's type, finds one misread. This
    is the sweep for an untyped key, which a run() keyword's advice is
    (`_own_keyword_override`), and an axis holding None's own until that
    check."""
    if not _writes_choice(written):
        quoted = [i for i, text in enumerate(written) if text.startswith("'")]
        reads = _swept_strings_read([written[i] for i in quoted]) if quoted else []
        keep = {
            i
            for i, (text, read) in zip(quoted, reads, strict=True)
            if not (isinstance(read, str) and read == text)
        }
        if keep or "null" in written:
            return _comma_sweep(written, keep)
    return f"choice({','.join(written)})"


def _comma_sweep(written: list[str], keep: set[int]) -> str:
    """A comma sweep of the elements ``written`` whose jobs get what those
    of ``choice(...)`` get, but for the elements at ``keep``, each of which
    keeps its text as written, quotes and all, so its job gets the string
    itself. Every other quoted element is written as the job text
    ``choice()`` gives it, so its job's override is that text, and the empty
    string keeps its quotes, as an empty element does not parse. Any other
    element is written as it is: its job text is the same in either sweep.
    A None element is ``null``, which ``choice()`` does not take."""
    elements = list(written)
    bare = [
        i for i, text in enumerate(written) if text.startswith("'") and i not in keep
    ]
    if bare:
        jobs = _choice_job_texts([written[i] for i in bare])
        for i, (_, job) in zip(bare, jobs, strict=True):
            if job:
                elements[i] = job
    return ",".join(elements)


def _writes_choice(written: list[str]) -> bool:
    """Whether the axis of elements ``written`` can only be swept through
    Hydra's ``choice(...)``, so that a string misread there is refused and a
    None fails to parse, where another axis is written as a comma sweep
    (`_sweep_text`, `_comma_sweep`): an axis of one value, which a comma
    sweep cannot hold (a lone value is a fixed override, no longer an axis),
    and an axis holding ``${``. That one keeps its text, interpolation
    escapes and all, where every reader of the sweep finds the ``${`` and
    keys its cells by element (`_axis_coordinates`); a comma sweep would
    write such an element's bare job text, ``$\\{...\\}``, in its place."""
    return len(written) < 2 or any("${" in text for text in written)


def _as_written(item: Any) -> Any:
    """``item``, but an OmegaConf ``ListConfig`` or ``DictConfig`` as the
    list or dict it holds as written: an interpolation in it (``${a}``)
    unresolved, which its job resolves against its own config, as it does
    one in a plain list or dict, and a missing value as ``'???'``. Iterating
    the node would resolve the interpolation against the node itself, in
    the driver: one naming a key of the task's config failed run() with
    OmegaConf's own error, and one naming a sibling resolved against the
    node, not the job's config."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(item):
        return OmegaConf.to_container(item, resolve=False)
    return item


@functools.lru_cache(maxsize=1)
def _override_parser():
    return OverridesParser.create()


def _is_nan(x: Any) -> bool:
    try:
        return math.isnan(x)
    except TypeError:
        return False


def _dict_key_written(key: Any) -> tuple[str | None, str]:
    """``(refusal, text)`` for a dict key written for Hydra's override
    grammar: ``refusal`` is None when the key reads back as itself through
    both readers, else what it would become. Hydra has no quoted key, so a
    key is read back as its text parses (``'1'`` as ``1``; a leading or
    trailing space is stripped, an inner one stays), and one holding ``=`` or
    ``:`` does not parse; OmegaConf's merge takes no ``None`` key. A str key
    is written as its value, as ``_quoted`` writes a str subclass (an Enum
    mixing in str). Equal keys of different types (``0.5`` and ``Fraction(1,
    2)``) are written as different text, so judged apart.

    The key's text is written here, each time, and only its reading is
    cached (`_dict_key_read`): a cache keyed by the key itself took ``0.0``
    and ``-0.0`` for one key (they are equal, and of one type), so whichever
    a process wrote first gave the other its text."""
    text = str.__str__(key) if isinstance(key, str) else _to_override_element(key)
    refusal, read = _dict_key_read(text)
    if refusal is not None:
        return refusal, text
    # Equal is enough: a str never equals what reads back as a number, a bool
    # or null, and a NumPy integer key reads back as the int it equals; two
    # NaNs are the same key, though never equal.
    if read == key or (_is_nan(read) and _is_nan(key)):
        return None, text
    return repr(read), text


@functools.lru_cache(maxsize=4096)
def _dict_key_read(text: str) -> tuple[str | None, Any]:
    """``(refusal, read)`` for a dict key written as ``text``: what Hydra's
    override grammar reads it back as, with ``refusal`` None, or why it
    cannot be read back as a key. The probe must keep its shape (one dict of
    one key): a key holding ``:0,`` would otherwise rewrite it."""
    from hydra.errors import OverrideParseException
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    try:
        value = _override_parser().parse_overrides([f"k={{{text}:0}}"])[0].value()
    except OverrideParseException:
        return "an override Hydra cannot parse", None
    if not isinstance(value, dict) or len(value) != 1:
        return "a different override", None
    (read,) = value
    try:
        OmegaConf.create({read: 0})
    except OmegaConfBaseException:
        return f"{read!r}, a key OmegaConf does not take", None
    return None, read


def _dict_key(key: Any) -> str:
    """A dict key as Hydra's override grammar reads it back as itself, or a
    ``ValueError`` before launch naming it (#321): it would reach the task
    changed, or fail inside the launch (``_dict_key_written``)."""
    refusal, text = _dict_key_written(key)
    if refusal is not None:
        raise ValueError(
            f"the dict key {key!r} cannot be written as a Hydra override: Hydra "
            f"has no quoted dict keys, so it would become {refusal}. Use a key "
            "Hydra writes as itself (a name, a number, a bool), or pass the "
            "values as scalar parameters and build the dict in the task."
        )
    return text


#: What ``_swept_strings_read`` gives for a job override that does not parse.
_UNPARSED = object()
#: What ``_job_value`` gives for a value the job's config does not take.
_NOT_TAKEN = object()


def _swept_strings_read(written: list[str]) -> list[tuple[str, Any]]:
    """For each value of a ``choice(...)`` sweep written as a quoted string,
    ``(text, read)``: the string a fixed value of it gives, and what its
    job's override reads back as (``_UNPARSED`` when it does not parse).

    Hydra's ``choice()`` drops a top-level element's quotes, and the basic
    sweeper writes each job's value as that bare text, which the job parses
    again (#319): ``'true'`` reads back as ``True``, ``'1'`` as ``1``,
    ``"''"`` as ``''``, and ``"it's"`` or a non-ASCII string does not parse.
    This asks Hydra's own sweeper and parser rather than a copy of the
    grammar (`_choice_job_texts`). ``text`` is the element's text, not the
    Python one: a ``${`` string keeps main's escapes in both. One parse for
    the axis, then one per job text not read before."""
    return [(text, _job_read(job)) for text, job in _choice_job_texts(written)]


def _choice_job_texts(written: list[str]) -> list[tuple[str, str]]:
    """For each element of a ``choice(...)`` sweep of the quoted strings
    ``written``, ``(text, job)``: the string a fixed value of it gives, and
    the text the basic sweeper writes into its job's override, which is
    what ``sweep_string_iterator`` gives it."""
    sweep = _override_parser().parse_overrides([f"x=choice({','.join(written)})"])[0]
    return list(zip(sweep.value().list, sweep.sweep_string_iterator(), strict=True))


def _job_read(job: str) -> Any:
    """What a job's override value ``job`` reads back as, or ``_UNPARSED``:
    a str, a number, a bool or None, or a list or dict for container text,
    which is a copy, so a caller that changes it cannot change what the
    cache gives the next one."""
    read = _job_read_cached(job)
    return copy.deepcopy(read) if isinstance(read, (list, dict)) else read


@functools.lru_cache(maxsize=4096)
def _job_read_cached(job: str) -> Any:
    """`_job_read`, parsed once per text: one parse per job text not read
    before, over every axis of every run."""
    from hydra.errors import OverrideParseException

    try:
        return _override_parser().parse_overrides([f"x={job}"])[0].value()
    except OverrideParseException:
        return _UNPARSED


def _sweep_job_texts(overrides: list[str]) -> dict[str, tuple[str, list[str]]]:
    """``{swept name: (its key, the value text Hydra's basic sweeper writes
    into each element's job)}`` of the grid axes among ``overrides`` (a
    sweep's override strings, unresolved), in the order the elements were
    written. Hydra's own reading, as its sweeper takes it (``key=`` and each
    element's text from ``sweep_string_iterator``), so a job is matched to
    its element by what it ran with, never by the type it read its value
    back as. Unshuffled: ``shuffle()`` only reorders the jobs, and the
    grid's coordinates follow the order the elements were written in
    (`BaseWorkflow._parse_overrides`)."""
    texts: dict[str, tuple[str, list[str]]] = {}
    for raw in overrides:
        override = _override_parser().parse_overrides([raw])[0]
        sweep = override.value()
        if not isinstance(sweep, (ChoiceSweep, RangeSweep)):
            continue  # not swept, or no grid axis (`_parse_overrides`)
        sweep.shuffle = False  # this parse's own object: none else sees it
        key = override.get_key_element()
        texts[key.split("+")[-1]] = (key, list(override.sweep_string_iterator()))
    return texts


def _grid_job_texts(task_overrides: Any) -> dict[str, list[str]]:
    """``{swept name: the override its sweeper wrote for each element}`` of
    a sweep's ``hydra.overrides.task`` (its multirun.yaml's), in the grid's
    order (`_sweep_job_texts`): what a job's own overrides are matched
    against, as text (`_grid_elements`), by a reload and by `mushin.show`."""
    return {
        name: [f"{key}={text}" for text in texts]
        for name, (key, texts) in _sweep_job_texts(
            _raw_override_texts(task_overrides)
        ).items()
    }


def _grid_elements(
    own: Sequence[str], written: Mapping[str, Sequence[str]], names: Iterable[str]
) -> dict[str, int] | None:
    """``{name: the element whose override its sweeper wrote is among a
    job's ``own``}`` for each of ``names``, by `_grid_job_texts`'s
    ``written``; None where, for one of them, none is, or two are (two
    elements written as one text): the job names no cell of the grid. The
    one rule a reload (`_own_grid_keys`) and `mushin.show` key a dir by
    when no record of its cell stands."""
    elements: dict[str, int] = {}
    for name in names:
        hits = [j for j, text in enumerate(written.get(name, ())) if text in own]
        if len(hits) != 1:
            return None
        elements[name] = hits[0]
    return elements


def _dict_swept_onto_a_group(
    cfg: Any,
    overrides: list[str],
    groups: Collection[str],
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> str | None:
    """Why `run()` refuses the sweep ``overrides``, its override strings,
    where one sweeps a dict onto a config group's key (one of ``groups``,
    `_config_groups`), from a keyword or a raw sweep (`_sweep_job_texts`,
    each element as its job reads it), and the dict's job chooses an option
    of that group; else None.

    A dict on a group's key is a value, not an option: Hydra merges it into
    the node the key names and chooses nothing by it. Where its job chooses
    an option of the group, the dict merges into that option, and every
    reader names the cell by the option (`_swept_combo`, from the job's
    ``runtime.choices``), so two such dicts, or one beside that option, are
    one cell, one job's result lost. Where its job chooses none, the cell
    is named by the value its job received, and the sweep runs (#449).

    An option is chosen by the task config's defaults list, by another
    option's defaults (an `experiment` choosing `/model`) or by another
    override, fixed or swept (`+model=small`, `+experiment=e1`): refusing
    only the first let the others collapse silently (round 18), and none of
    them can be read off the overrides. So each dict's jobs are composed
    as Hydra composes them, and their ``hydra.runtime.choices`` read
    (`_composed_choices`): the sweep's own config, which leaves every swept
    override out, with each of its other config-group axes set in turn to
    each option it sweeps, as each job has one. Only a sweep that gives a
    group's key a dict composes anything. A config that does not compose
    is not refused: `launch` composes it from the same overrides and fails
    there, saying why, and a dry run previews it, as the duplicate guard
    leaves it; a combination of options that does not compose fails in its
    jobs, so no dict runs in it."""
    import itertools

    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    # Each grid axis: where it is in `overrides`, its key as written
    # (`+experiment`), its name, and each element's text in its job.
    axes = [
        (at, key, name, texts)
        for at, raw in enumerate(overrides)
        for name, (key, texts) in _sweep_job_texts([raw]).items()
    ]

    def group_of(name: str) -> str:
        return name.split("@")[0]  # `model@pkg` is `model`

    dicts = [
        (at, name, given)
        for at, _, name, texts in axes
        if group_of(name) in groups
        and (given := [r for r in map(_job_read, texts) if isinstance(r, dict)])
    ]
    if not dicts:
        return None
    try:
        with _composed_choices(
            cfg,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            version_base=version_base,
        ) as choices_of:
            for at, name, given in dicts:
                # What each other group axis sets in a dict's jobs: each
                # option it sweeps, and nothing where it sweeps a dict too
                # (its override left a sweep, which the compose skips).
                picks = []
                for other, key, other_name, texts in axes:
                    if other == at or group_of(other_name) not in groups:
                        continue
                    reads = [_job_read(text) for text in texts]
                    options = [
                        (other, f"{key}={text}")
                        for text, read in zip(texts, reads, strict=True)
                        if not isinstance(read, dict)
                    ]
                    if len(options) < len(texts):
                        options.append(None)
                    picks.append(options)
                for combo in itertools.product(*picks):
                    job = list(overrides)
                    for other, text in filter(None, combo):
                        job[other] = text
                    chosen = (choices_of(job) or {}).get(name)
                    if chosen is not None:
                        return _dict_on_a_chosen_group(
                            group_of(name),
                            given,
                            chosen,
                            [text for _, text in filter(None, combo)],
                        )
    except (HydraException, OmegaConfBaseException):
        # Hydra cannot be set up for the config (one OmegaConf cannot hold),
        # which `launch` stores alike, and fails on.
        return None
    return None


def _dict_on_a_chosen_group(
    group: str, given: list[dict], chosen: Any, where: list[str]
) -> str:
    """The refusal of `_dict_swept_onto_a_group`: the dicts ``given`` swept
    onto the config group ``group``, whose option ``chosen`` their job
    chooses, in the jobs that the other axes' overrides ``where`` set (in
    every job, where there are none)."""
    field = next((str(f) for d in given for f in d), "width")
    within = ", ".join(f"`{text}`" for text in where)
    return (
        f"`{group}` is a config group, and its sweep gives it a dict "
        f"({given[0]!r}), which merges into the option {chosen!r} that its "
        "job chooses of the group (by the defaults list, by another option's "
        "defaults or by another override"
        + (f"; in the jobs of {within}" if within else "")
        + "): every reader names the cell by that option, so two such "
        "dicts, or one beside that option, would be one cell. Sweep the "
        f"option's fields instead (`{group}.{field}=multirun([...])`), store "
        "each dict as an option of the group (`ConfigStore.instance().store("
        f"group={group!r}, name=..., node=...)`) and sweep their names, or "
        "choose no option of the group, where each dict's cell is named by "
        "the dict."
    )


@contextlib.contextmanager
def _composed_choices(
    cfg: Any,
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> Iterator[Callable[[list[str]], Mapping[str, Any] | None]]:
    """A function giving the ``hydra.runtime.choices`` of the config Hydra
    composes from overrides (`_composed_configs`), or None where it does
    not compose."""
    from omegaconf import OmegaConf

    with _composed_configs(
        cfg,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
    ) as compose:

        def choices_of(overrides: list[str]) -> Mapping[str, Any] | None:
            composed = compose(overrides)
            if composed is None:
                return None
            return OmegaConf.to_container(composed.hydra.runtime.choices)

        yield choices_of


@contextlib.contextmanager
def _composed_configs(
    cfg: Any,
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> Iterator[Callable[[list[str]], Any | None]]:
    """A function giving the config Hydra composes from overrides, as
    `launch` composes a sweep's (`_composed_for_launch`), which leaves each
    swept override out, or None where it does not compose; Hydra set up
    once for every compose (`mushin._hydra.initialized`), and the caller's
    state put back after.

    Composed without the launcher first, which chooses no task config's
    option, so a launcher whose plugin is not installed here fails in
    `launch` with its install hint, and a dry run previews (round 14, M6);
    then, where that fails, with the call's launcher routed to mushin's
    (`_route_to_mushin_launchers`), as `launch` composes it, whose config
    holds fields the submitit plugin's does not (`cells_per_job`): a
    config whose defaults list names a launcher not installed here composes
    only with the one the call picks (round 15, N1). Only Hydra's and
    OmegaConf's errors mean it does not compose: a bug of mushin's own
    raises."""
    from hydra.errors import HydraException
    from hydra.types import RunMode
    from omegaconf.errors import OmegaConfBaseException

    with initialized(
        cfg,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
    ) as hydra:

        def compose(overrides: list[str]) -> Any | None:
            attempts = [_without_launcher(overrides)]
            if _route_to_mushin_launchers(overrides) != attempts[0]:
                attempts.append(_route_to_mushin_launchers(overrides))
            for tried in attempts:
                try:
                    return hydra.hydra.compose_config(
                        config_name=config_name,
                        overrides=tried,
                        run_mode=RunMode.MULTIRUN,
                        from_shell=False,
                        with_log_configuration=False,
                    )
                except (HydraException, OmegaConfBaseException):
                    continue
            return None

        yield compose


#: The most combinations of a sweep's config-group options whose configs
#: `_held_once_composed` composes, one each, to find whether each job's
#: config holds a task parameter. Each compose is Hydra's whole compose
#: (about 50 ms), which `launch` pays again for each job; above this many,
#: none is composed and run() refuses the parameter, saying why, rather than
#: launch a sweep whose unchecked jobs may lack it.
_HELD_COMPOSES = 256


class _HeldByGroups(NamedTuple):
    """What `_held_once_composed` finds."""

    #: The parameters every job's config holds.
    held: set[str]
    #: For each parameter some job's config holds and another's does not,
    #: the config-group choices of the first job that lacks it.
    lacking: dict[str, str]
    #: The combinations of the sweep's config-group options, which is more
    #: than `_HELD_COMPOSES` where none was composed.
    combinations: int


def _held_once_composed(
    cfg: Any,
    overrides: list[str],
    names: Iterable[str],
    groups: Iterable[str],
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> _HeldByGroups:
    """Which of ``names``, task parameters that neither a field of ``cfg``
    nor an override's key gives, every job's config holds at its top level
    once Hydra composes it from ``overrides`` (a sweep's, as `launch` takes
    them); and, for each that some job's config holds but another's does
    not, the config-group choices of the first job that lacks it
    (``experiment=e2``).

    An option of a config group puts a parameter there: one the defaults
    list of ``cfg`` chooses (``{"model": "big"}`` in a dict's), or one an
    override does (``+experiment=e1``), whose ``@package _global_`` places
    its keys at the top, fixed or swept. These are read off neither the
    config nor the overrides, so run() refused them as unprovided, though
    each job held them.

    Each job's config is composed as `launch` composes the sweep
    (`_composed_configs`), with each swept override that names one of
    ``groups`` set to the option that job's sweeper sets it to: once for
    each combination of their options, in the sweep's order, so that a
    parameter is held only where no job's config lacks it. Options
    interact (one's defaults list may choose another group's option, or
    delete it), so no smaller set of composes shows that. Above
    `_HELD_COMPOSES` combinations none is composed and none held. Composed
    with a swept group left out, the config takes the option its defaults
    list names, which no job of an axis that replaces it takes. The
    sweep's other swept overrides are left out: each sets a value, at a key
    it names, which run() counts as given already. A job whose config does
    not compose is skipped: it fails in `launch`, which says why. ``hydra``
    is never held: Hydra takes that node out of each job's config
    (`_HYDRA_TOP_LEVEL`). Where Hydra cannot be set up for the config, or
    an override cannot be read, none is held, and run() refuses as before
    it composed anything: `launch` fails on the same inputs."""
    import itertools

    wanted = set(names)
    everywhere, somewhere, lacking = set(wanted), set(), {}
    combinations = 1
    try:
        axes = [
            [(at, f"{key}={text}") for text in texts]
            for at, raw in enumerate(overrides)
            for name, (key, texts) in _sweep_job_texts([raw]).items()
            if name.split("@")[0] in groups and texts  # `model@pkg` is `model`
        ]
        combinations = math.prod(len(axis) for axis in axes)
        if combinations > _HELD_COMPOSES:
            return _HeldByGroups(set(), {}, combinations)
        with _composed_configs(
            cfg,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            version_base=version_base,
        ) as compose:
            for job in itertools.product(*axes):
                tried = list(overrides)
                for at, text in job:
                    tried[at] = text
                composed = compose(tried)
                if composed is None:
                    continue
                keys = {str(key) for key in composed} - _HYDRA_TOP_LEVEL
                somewhere |= wanted & keys
                for name in everywhere - keys:
                    lacking[name] = ", ".join(text.lstrip("+") for _, text in job)
                everywhere &= keys
                # Done once none is held everywhere and each is known held
                # somewhere or not: stopping at the first, the refusal's
                # advice hung on which option the sweep listed first.
                if not everywhere and somewhere == wanted:
                    break
    except Exception:  # noqa: BLE001 - none held: run() refuses, as `launch` fails
        # An override no sweeper can expand (`range(0,1,0)`), a
        # `version_base` Hydra cannot read, an option file that is not
        # YAML: `launch` fails on each, saying why.
        return _HeldByGroups(set(), {}, combinations)
    held = everywhere & somewhere
    return _HeldByGroups(
        held, {name: lacking[name] for name in somewhere - held}, combinations
    )


def _held_composed_as_dict(
    cfg: Any,
    overrides: list[str],
    names: Iterable[str],
    *,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> set[str]:
    """Which of ``names`` the config Hydra composes from ``overrides`` holds
    at its top level with ``cfg`` made a dict (``to_dictconfig=True``):
    whether declaring each as a field of a dataclass ``cfg`` would let
    Hydra place there the option its defaults list chooses
    (`_undeclared_group_field`). Not where the option's ``@package`` puts
    its keys elsewhere (``_global_``): declaring the field fails there too.
    None where the config does not compose."""
    try:
        with _composed_configs(
            cfg,
            to_dictconfig=True,
            config_name=config_name,
            job_name=job_name,
            version_base=version_base,
        ) as compose:
            composed = compose(list(overrides))
    except Exception:  # noqa: BLE001 - unreadable: the refusal says no more
        return set()
    if composed is None:
        return set()
    return set(names) & ({str(key) for key in composed} - _HYDRA_TOP_LEVEL)


@dataclasses.dataclass
class _ChdirField:
    """Hydra's own type for ``hydra.job.chdir`` (``Optional[bool]``), which
    `_job_chdir` reads a caller's value through, so it takes a value as the
    job's config does (``true``, ``1``, ``'yes'``)."""

    chdir: bool | None = None


def _job_chdir(overrides: Sequence[str]) -> tuple[bool, str | None]:
    """``(given, refusal)`` for ``hydra.job.chdir`` among a sweep's
    ``overrides``: whether one of them sets it, and why `run()` refuses the
    sweep (None when it does not).

    Each cell's job writes its record and metrics in its working directory,
    which is the cell's own only under Hydra's chdir: from ``version_base``
    1.2 Hydra leaves it off, so `run()` sets it, and refuses an override
    that would leave a job in the launch directory, where every cell would
    write over the others' files. Each override is read as Hydra's parser
    reads it, so ``+``, ``++`` and ``~`` name the key too, and its value as
    the job's config takes it; one that does not parse is left to
    ``launch``, which raises Hydra's own error for it."""
    from hydra.errors import HydraException
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    given = False
    for raw in overrides:
        try:
            (override,) = _override_parser().parse_overrides([raw])
        except HydraException:
            continue
        if override.key_or_group != "hydra.job.chdir":
            continue
        given = True
        if override.is_delete():
            what = "deletes it"
        elif override.is_sweep_override():
            what = "sweeps it"
        else:
            try:
                node = OmegaConf.merge(
                    OmegaConf.structured(_ChdirField), {"chdir": override.value()}
                )
                if OmegaConf.is_interpolation(node, "chdir"):
                    what = "leaves it to an interpolation, unknown before launch"
                elif node.chdir is not True:
                    what = f"sets it to {node.chdir}"
                else:
                    continue
            except OmegaConfBaseException:
                what = "gives it a value that is no bool"
        return given, (
            f"run() refuses the override {raw!r}, which {what}: each cell's "
            "job writes its record and metrics in its working directory, "
            "which is the cell's own only under hydra.job.chdir=true; "
            "without it every cell would write into the directory the sweep "
            "was launched from, over the others' files. Leave the override "
            "out (run() sets hydra.job.chdir=true itself); a task that needs "
            "the launch directory reads it with mushin.original_cwd()."
        )
    return given, None


def _composed_for_launch(
    cfg: Any,
    overrides: list[str],
    names: list[str],
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> tuple[Any, set[str], set[str]]:
    """The config Hydra composes for this sweep before its sweeper writes the
    jobs, composed as `launch` composes it; which of ``names`` are config
    groups; and the config paths of the groups the sweep sweeps (#319).

    The config is where a job's override lands: it holds the fields' types
    (a ``str`` field from a defaults-list group's config included, and none
    under ``to_dictconfig``) and names the sweeper. A config group's
    override names an option, not a value, and a swept group picks each
    job's schema for what lies under it, while this config holds only its
    default's. ``cfg`` is stored and Hydra initialized as `launch` does it
    (`mushin._hydra.initialized`), which puts the caller's Hydra state back
    on its way out, what the store held under ``config_name`` included
    (`launch` stores ``cfg`` again, after this). A compose that fails here
    with the overrides ``launch`` takes fails in ``launch`` too: the check
    on swept strings lets it raise, and the guard on values that reach the
    task as one, which composes without the launcher and then, if that
    fails, as ``launch`` does, leaves it to ``launch``."""
    from hydra.types import RunMode

    with initialized(
        cfg,
        to_dictconfig=to_dictconfig,
        config_name=config_name,
        job_name=job_name,
        version_base=version_base,
    ) as hydra:
        master = hydra.hydra.compose_config(
            config_name=config_name,
            overrides=list(overrides),
            run_mode=RunMode.MULTIRUN,
            from_shell=False,
            with_log_configuration=False,
        )
        # The run's search path searched too (#448).
        is_group = functools.partial(
            names_group,
            hydra.config_loader(),
            config_name=config_name,
            overrides=overrides,
        )
        groups = {name for name in names if is_group(name)}
        swept_groups = {
            o.key_or_group.replace("/", ".")
            for o in _override_parser().parse_overrides(list(overrides))
            if o.is_sweep_override() and is_group(o.key_or_group)
        }
    return master, groups, swept_groups


def _job_value(cfg: Any, key: str, value: Any) -> Any:
    """``value`` as the job's config holds it at ``key``, or ``_NOT_TAKEN``.

    The job's config is the second reader (#319): a typed field converts what
    it is given (a ``str`` field turns ``1`` into ``'1'``, an ``int`` field
    ``'1'`` into ``1``), and a key the config lacks takes it as it is.
    Written as Hydra applies an override, into ``cfg``. A write OmegaConf
    refuses fails in the job too, where Hydra writes it so, in `launch`,
    which says why, as before run() wrote each value (round 14, M6): what
    OmegaConf raises for it, and the errors outside its own that the cases
    below raise. Nothing else is caught, so a bug of mushin's own raises
    rather than switching the guard off unseen."""
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    try:
        OmegaConf.update(cfg, key, value, merge=True, force_add=True)
        return OmegaConf.select(cfg, key)
    except (
        OmegaConfBaseException,
        # OmegaConf 2.3 merging a dict (a swept string that reads as one, in
        # the check on swept strings) into an `Optional[dict]` or optional
        # structured field holding None (2.4 merges it); OmegaConf 2.4
        # writing a key under a structured field whose value is missing.
        AttributeError,
        # OmegaConf 2.3 writing a key under an optional structured field
        # holding None: `OmegaConf.update` asserts it reached a container.
        AssertionError,
    ):
        return _NOT_TAKEN


def _key_apart(cfg: Any, key: str) -> tuple[Any, str]:
    """The part of ``cfg`` a write at ``key`` can change, and ``key`` as
    that part holds it: what the guard copies, once per axis, to write a
    swept scalar into (`_job_value`), apart from ``cfg`` and from the other
    axes, at the cost of the swept key's parent node, not of the whole
    config (round 14, M7). Never written itself: only its copies are.

    The parent is the node `OmegaConf.update` writes into, reached as it
    reaches it, through each container on the key's path. A step it would
    replace with an empty dict (a value, None, a key the node lacks) or that
    is missing ends the walk at the node holding it: the write starts there
    and makes the rest of the path itself. A step through an interpolation,
    or a key that holds one, could lead the write elsewhere in ``cfg``, so
    the part is then the whole config. A nested node's copy keeps its link
    to ``cfg`` (OmegaConf's deepcopy keeps a node's parent), so it inherits
    the flags it has there; for a top-level key, the part is a copy of the
    config's root holding that key alone. A scalar replaces what the key
    held, so what it held, interpolations included, does not change how the
    scalar reads; a list or dict would merge into it, and the guard leaves
    such an axis to the check of values as written (round 16)."""
    from omegaconf import DictConfig, ListConfig, OmegaConf, open_dict

    parts = key.split(".")
    node, depth = cfg, 0
    for i, part in enumerate(parts):
        if isinstance(node, ListConfig):
            if not (part.isdigit() and int(part) < len(node)):
                break
            at: Any = int(part)
        elif part in node.keys():
            at = part
        else:
            break
        if OmegaConf.is_interpolation(node, at):
            return cfg, key
        if i == len(parts) - 1 or OmegaConf.is_missing(node, at):
            break
        child = node[at]
        if not isinstance(child, (DictConfig, ListConfig)):
            break
        node, depth = child, i + 1
    rest = ".".join(parts[depth:])
    if depth:
        return node, rest
    root = copy.deepcopy(cfg)
    with open_dict(root):
        for other in [k for k in root.keys() if k != parts[0]]:
            del root[other]
    return root, rest


def _as_jobs_take(cfg: Any, key: str, values: list[Any]) -> list[Any]:
    """Each of ``values``, scalars swept at ``key``, as its job's config
    holds it (`_job_value`), written in turn apart from ``cfg``, into one
    copy of the key's parent node (`_key_apart`): each replaces what the
    last left, as it replaces the key's default in its job. Never a list or
    a dict, which would merge into what the last left (round 16)."""
    base, at = _key_apart(cfg, key)
    job_cfg = copy.deepcopy(base)
    return [_job_value(job_cfg, at, v) for v in values]


def _same(held: Any, value: Any) -> bool:
    """Whether ``held``, what a job's config holds, is ``value``, by ``==``.
    A user's ``__eq__`` may raise for an operand it does not expect (a str
    where it reads an attribute), and an array gives no plain answer: either
    is not the value."""
    try:
        return bool(held == value)
    except Exception:  # noqa: BLE001 - a user's `__eq__`: not the value
        return False


def _held_at(value: Any, path: tuple) -> Any:
    """`_at`, or ``_NOT_TAKEN`` where ``value`` has no ``path`` (a key or an
    index it lacks, a scalar where the path goes on)."""
    if value is _NOT_TAKEN:
        return _NOT_TAKEN
    try:
        return _at(value, path)
    except (KeyError, IndexError, TypeError):
        return _NOT_TAKEN


def _without_plugins(overrides: list[str]) -> list[str]:
    """``overrides`` without the launcher's (`_without_launcher`) and the
    sweeper's (its choice, ``sweeper=`` or a raw ``hydra/sweeper=``, and its
    fields, ``hydra.sweeper.*``): neither types a task field, and either may
    name a plugin that is not installed here, where a dry run previews."""
    kept = []
    for o in _without_launcher(overrides):
        key, _ = _override_choice(o)
        if key in ("hydra/sweeper", "hydra.sweeper") or key.startswith(
            "hydra.sweeper."
        ):
            continue
        kept.append(o)
    return kept


def _refuse_values_as_text(
    cfg: Any,
    as_text: dict[str, tuple[int, list[Any], bool]],
    launch_overrides: list[str],
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> None:
    """Refuse, before launch, a keyword's value that holds a leaf run()
    writes as its text (`_text_leaves`: a ``Path``, an ``Enum``, any object
    but None, a bool, an int, a float or a str) where its job would not
    receive what the value is. ``as_text`` is run()'s (``{name: (its
    override's index in launch_overrides, the values its jobs are given,
    swept or not)}``).

    The job's config is the reader: a ``Path`` or an ``Enum`` field
    (``p: Path``) makes the value of the text again, as the task receives
    it, where an untyped key (every `mushin.sweep` config's) keeps the text,
    so a swept ``Path`` reached its task as a str and an object as its
    ``str()``, unseen, and a coordinate named a value no cell ran with. Each
    value's text is written over its key as its job writes it
    (`_job_value`), and a leaf passes where the config then holds the value,
    or what its field makes of the value itself, as a ``str`` field makes
    ``'/data/a'`` of a ``Path`` (and ``'1'`` of an int): the field's type,
    not run()'s text, decides that.

    A config group's override names an option, and a swept group picks what
    lies under it in each job, which the config composed here does not
    hold: a leaf there passes only where its text reads back as the value
    on its own (a ``StrEnum``, written as its str, an ``IntEnum``, as its
    int, which are that str's or int's override), and is refused otherwise.

    The config is composed without these keys' overrides, and first without
    the launcher's and the sweeper's, which type no task field and may name
    a plugin not installed here, then as `launch` composes it. One that
    composes neither way fails in `launch` too, from the same inputs, so
    nothing is judged: `launch` raises Hydra's own error, and a dry run
    previews, as `run()`'s guard on values that reach the task as one
    leaves it (round 14, M6; round 15, N1)."""
    from hydra.errors import HydraException
    from omegaconf import DictConfig, ListConfig, OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    def compose(left_out: set[int]) -> Any:
        kept = [o for i, o in enumerate(launch_overrides) if i not in left_out]
        attempts = [_without_plugins(kept)]
        # Routed to mushin's launchers, as `launch` is: their config holds
        # fields the submitit plugin's does not (`cells_per_job`).
        if _route_to_mushin_launchers(kept) != attempts[0]:
            attempts.append(_route_to_mushin_launchers(kept))
        for tried in attempts:
            try:
                return _composed_for_launch(
                    cfg,
                    tried,
                    list(as_text),
                    to_dictconfig=to_dictconfig,
                    config_name=config_name,
                    job_name=job_name,
                    version_base=version_base,
                )
            except (HydraException, OmegaConfBaseException):
                continue
        return None

    written_at = {at for at, _, _ in as_text.values()}
    composed = compose(written_at)
    if composed is None:
        return
    master, groups, swept_groups = composed
    # A group one of these keys chooses, fixed (`model=Size.BIG`, a StrEnum
    # written as its str), types what lies under it in every job, as the
    # option a str names does: composed again with its choice, so a key
    # under it is judged by the option's field. Where that fails, the text
    # names no option (a plain Enum's): `launch` fails on it, so nothing
    # under the group is judged, and the group's own value is, below.
    chosen = {
        name: at
        for name, (at, _, swept) in as_text.items()
        if not swept and name in groups
    }
    unchosen: set[str] = set()
    if chosen:
        again = compose(written_at - set(chosen.values()))
        if again is None:
            unchosen = set(chosen)
        else:
            master, groups, swept_groups = again
    # A group these keys sweep, whose override the compose left out.
    swept_groups = swept_groups | {
        name for name, (_, _, swept) in as_text.items() if swept and name in groups
    }

    def as_held(value: Any) -> Any:
        if isinstance(value, (DictConfig, ListConfig)):
            return OmegaConf.to_container(value, resolve=False)
        return value

    for name, (_, values, swept) in as_text.items():
        if any(name.startswith(f"{g}.") for g in unchosen):
            continue
        group = next(
            (g for g in sorted(swept_groups) if name.startswith(f"{g}.")), None
        )
        for value in values:
            leaves = list(_text_leaves(value))
            if not leaves:
                continue
            text = _to_override_element(value)
            read = _job_read(text)
            if name in groups or group is not None:
                # Judged by its text alone: no config here types it.
                unread = [
                    (path, leaf)
                    for path, leaf in leaves
                    if not _same(_held_at(read, path), leaf)
                ]
                if unread and name in groups:
                    raise TypeError(
                        f"`{name}` is a config group, whose override names one "
                        "of its options: pass the option's name as a str, not "
                        f"{value!r}."
                    )
                if unread:
                    raise TypeError(
                        f"`{name}` lies under the config group `{group}`, which "
                        "this run sweeps, so run() cannot tell what its job "
                        f"makes of {unread[0][1]!r}, written as its text "
                        f"`{text}`: each job's option types what lies under the "
                        "group. Pass the text: a typed field reads it back as "
                        "the value."
                    )
                continue
            # The key's own part of the config, copied for each write: a list
            # or a dict merges into what the key holds, as in its job.
            base, at = _key_apart(master, name)
            got = (
                _NOT_TAKEN
                if read is _UNPARSED
                else as_held(_job_value(copy.deepcopy(base), at, read))
            )
            given = as_held(_job_value(copy.deepcopy(base), at, value))
            for path, leaf in leaves:
                held = _held_at(got, path)
                if held is not _NOT_TAKEN and (
                    _same(held, leaf) or _same(_held_at(given, path), held)
                ):
                    continue
                raise TypeError(
                    _as_text_refusal(name, value, swept, path, leaf, text, held)
                )


class _TargetDirs(multirun):
    """The job directories ``target_job_dirs=`` sweeps: an axis mushin builds
    itself, so the check on swept strings words its refusal for a directory
    (#319)."""


#: How the refusal of swept strings says a string fails in its job however
#: it is swept: it does not parse bare, and its field does not take it quoted.
_NOT_TAKEN_HOW = "would fail in its job, quoted or not: its field does not take it"


def _swept_strings_refusal(
    misread: list[tuple[str, str, list[str], bool, list[tuple[Any, str, bool]]]],
    sweeper: str | None = None,
) -> str:
    """The refusal for swept strings that would not reach the task as
    written (#319): on an axis run() can only write as Hydra's ``choice()``
    (`_writes_choice`), one of a single value or one holding ``${``, and on
    any other, a string that does not parse bare, which its field does not
    take as written either (`_NOT_TAKEN_HOW`); under ``sweeper``, the
    ``_target_`` of a sweeper other than Hydra's basic one, any string its
    job would read otherwise than as written, as that sweeper may write it
    bare.
    ``misread`` holds, per axis, its name, its override key, every value as
    written, whether ``target_job_dirs=`` built it, and each misread value
    with how it would arrive and whether it would arrive as a number, a bool
    or None.

    It names each axis with its first such values, then the ways out: the
    type a value reads as, when the task would get one; for a one-value
    axis, a fixed value, which keeps its quotes, or a second value, which
    makes the axis a comma sweep; for an axis holding ``${``, the other
    strings swept apart from it; under another sweeper, the basic one, or
    values that reach the task as written. A target job directory is told
    to move or be renamed, or to be targeted beside another."""
    shown = 5

    def listed(entries: list[str]) -> str:
        more = len(entries) - shown
        return ", ".join(entries[:shown]) + (f", and {more} more" if more > 0 else "")

    axes = [m for m in misread if not m[3]]
    parts = []
    if axes:
        named = " ".join(
            f"`{name}`: " + listed([f"{item!r} {how}" for item, how, _ in found]) + "."
            for name, _, _, _, found in axes
        )
        parts.append(
            f"these swept strings would not reach the task as written. {named}"
        )
        if sweeper is not None:
            parts.append(
                f"The sweep runs under a sweeper other than Hydra's basic one "
                f"({sweeper}), which writes each job's value its own way: "
                "Hydra's own sweeper plugins write it without its quotes, and "
                "run() keeps a string's quotes only in the jobs the basic "
                "sweeper writes. Sweep such strings under the basic sweeper "
                "(`sweeper=None`), or sweep values that reach the task as "
                "written and map them to the strings in the task."
            )
        elif any(_writes_choice(written) for _, _, written, _, _ in axes):
            parts.append(
                "multirun() sweeps a single value, and an axis holding `${`, "
                "through Hydra's choice(), which writes each job's value "
                "without its quotes; it sweeps any other axis so that each job "
                "gets its string as written."
            )
        # The other ways out are the basic sweeper's: under another, its
        # jobs get a comma sweep's strings, or a second value's, bare too.
        rejecting = [
            f"`{name}`"
            for name, _, written, _, _ in axes
            if sweeper is None and not _writes_choice(written)
        ]
        if rejecting:
            parts.append(
                f"A field that does not take such a string ({', '.join(rejecting)}) "
                "fails in its job however it is swept, as it does passed fixed: "
                "sweep values the field takes."
            )
        if any(typed for *_, found in axes for _, _, typed in found):
            parts.append(
                "A value meant as a number, a bool or null can be passed as that type."
            )
        single = [
            f"`{name}`"
            for name, _, written, _, _ in axes
            if sweeper is None and len(written) == 1
        ]
        if single:
            parts.append(
                f"A one-value sweep ({', '.join(single)}) can pass its value "
                "fixed, which keeps its quotes (it is then not swept), or sweep "
                "it with a second value."
            )
        mixed = [
            f"`{name}`"
            for name, _, written, _, _ in axes
            if sweeper is None and len(written) > 1 and _writes_choice(written)
        ]
        if mixed:
            parts.append(
                f"An axis holding `${{` ({', '.join(mixed)}) keeps its other "
                "strings as written once they are swept on an axis of their own, "
                "mapped to the interpolated value in the task."
            )
    for *_, targets, found in misread:
        if targets:
            parts.extend(
                f"The target job directory {item!r} {how}: Hydra writes a lone "
                "target's directory into its job's override without quotes. "
                "Target it beside another directory, or move or rename it so "
                "its path holds no character Hydra cannot write unquoted (such "
                "as '#', a quote or a non-ASCII letter)."
                for item, how, _ in found
            )
    return " ".join(parts)


def _hydra_quoted(text: str) -> str:
    """``text`` as Hydra's own writer quotes a string for an override: it
    escapes a quote and the backslashes before one, which is all Hydra's
    grammar unescapes."""
    return QuotedString(text=text, quote=Quote.single).with_quotes()


def _working_dir_text(working_dir) -> str:
    """``working_dir`` as OmegaConf reads it in the launch: with its
    backslashes doubled, as `_quoted` writes a string holding ``${`` into
    the override Hydra reads."""
    return str(working_dir).replace("\\", "\\\\")


def _pinned_working_dir(
    working_dir, overrides: list[str], *, launcher, **compose: Any
) -> str:
    """The dir a ``working_dir`` holding ``${`` names, resolved once, before
    the launch, against the config the launch composes from ``overrides``
    (which write it as ``hydra.sweep.dir``; `mushin._hydra.sweep_dir`).

    run() reads the sweep dir before the launch: to resume from its cells,
    to refuse a second driver on a sweep whose submitit jobs still run
    (#345), for the lineage a detached run records. Each read takes this
    dir, and the launch takes it as a literal ``hydra.sweep.dir``, so the
    dir run() reads and the one Hydra writes are the same string whatever
    the spelling: a resolver of the caller's own, an ``${oc.select:...}``
    of a key under ``hydra``, a ``${now:...}``. Read as its text (#441),
    or resolved apart from the sweep's config (the HydraConfig an app or
    an earlier launch left, or none), such a dir was not the one the
    launch wrote, and a resume re-ran every cell.

    Refused, naming why: one that reads what only each job's config holds
    (``${hydra:runtime.output_dir}``, ``${hydra:job.num}``, a swept
    parameter or config group, the job's overrides) as it is, since every
    cell is written under the one dir (one written out changed, a hash,
    names one dir by its placeholder; `mushin._hydra.sweep_dir`);
    one the
    sweep's config cannot resolve otherwise (an environment variable may be
    unset); one OmegaConf cannot parse; and one whose dir holds ``${``
    itself, which Hydra would resolve again. A compose that fails raises as
    the launch would (`_with_launcher_hint`)."""
    from omegaconf import grammar_parser

    text = str(working_dir)
    try:
        grammar_parser.parse(_working_dir_text(text))
    except Exception as e:  # its message is the reason
        raise ValueError(_working_dir_refusal(text, e)) from e
    try:
        pinned = sweep_dir(overrides=_route_to_mushin_launchers(overrides), **compose)
    except UnresolvedSweepDir as e:
        raise ValueError(
            _working_dir_refusal(text, e.__cause__, e.per_job, unplaced=e.unplaced)
        ) from e
    except Exception as e:
        amended = _with_launcher_hint(e, launcher)
        if amended is not None:
            raise amended from e
        raise
    if "${" in pinned:
        raise ValueError(
            f"`working_dir` {text!r} resolves to {pinned!r}, which holds `${{`: "
            "Hydra would read the dir it names as an interpolation again. Pass "
            "a dir whose path holds no `${`."
        )
    return pinned


#: Why run() resolves a `working_dir` before the launch, for its refusals.
_WHY_PINNED = (
    "run() writes every cell under the one dir it names, resolved once against "
    "the sweep's config before the launch (to resume, and to refuse a second "
    "driver on a running sweep)"
)


def _working_dir_refusal(
    text: str, error: Any, per_job: Sequence[str] = (), *, unplaced: bool = False
) -> str:
    """Why run() refuses ``working_dir`` ``text``: ``error`` stopped it from
    resolving against the sweep's config (`_pinned_working_dir`), or it
    reads ``per_job``, what only each job's config holds, or both; or, with
    ``unplaced``, it reads the sweep's config while ``per_job`` is swept,
    which takes no placeholder there."""
    if unplaced:
        read = ", ".join(f"`{key}`" for key in per_job)
        one = len(per_job) == 1
        return (
            f"`working_dir` {text!r} reads the sweep's config while {read} "
            + ("is swept, whose type" if one else "are swept, whose types")
            + " mushin cannot place a placeholder in (a frozen dataclass in "
            "it, or an empty dict keyed by int or an Enum, for instance), so "
            "whether the dir is the same for every cell cannot be told, but "
            f"{_WHY_PINNED}. Sweep "
            + ("its" if one else "their")
            + f" fields instead (`{per_job[0]}.name=a,b` for a field `name`), "
            "or pass a dir that reads only `${oc.env:...}`, `${now:...}` and "
            "`${hydra:...}`."
        )
    failed = (
        ""
        if error is None
        else "cannot be resolved against the sweep's config "
        f"({type(error).__name__}: {error})"
    )
    if per_job:
        read = ", ".join(f"`{key}`" for key in per_job)
        # Where resolving it failed too, the error comes first: it may come
        # of the per-job read (a resolver that takes a dict, given a
        # placeholder's text) or not (an unset environment variable beside
        # it).
        return (
            f"`working_dir` {text!r} "
            + (f"{failed}, and it " if failed else "")
            + f"reads {read}, which only each job's config holds"
            + (" (a placeholder there)" if failed else "")
            + f", but {_WHY_PINNED}. Pass the dir itself, or one the sweep's "
            "config names: `${hydra:runtime.cwd}` is `os.getcwd()`, and "
            "`${hydra:job.name}` the sweep's job name, while "
            "`${hydra:runtime.output_dir}`, `${hydra:job.num}`, the job's "
            "overrides and the swept parameters and config groups are each "
            "job's own."
        )
    return (
        f"`working_dir` {text!r} {failed}, but {_WHY_PINNED}. Pass the dir "
        "itself, or set what it reads."
    )


def _quoted(text: str) -> str:
    """``text`` as a single-quoted Hydra string for an override.

    Hydra's grammar unescapes a backslash only where it precedes a quote, so
    doubling every backslash (as this did) reached the task doubled (#319):
    ``C:\\data`` arrived as ``C:\\\\data``. Hydra's own writer escapes the
    quotes and only the backslashes that precede one.

    A string holding ``${`` is an interpolation, which OmegaConf parses again
    with backslash escapes of its own: a backslash before ``${`` escapes it,
    and inside one a backslash escapes the next character. The doubling undid
    most of those, so a Windows
    ``outputs\\${now:%Y}`` or a ``${oc.env:X,\\\\server\\share}`` default
    resolved as written. Such a string keeps that form, exactly as before; the
    task gets what it always did.

    So in such a string, a backslash that is neither right before the ``${``
    nor inside the interpolation may arrive doubled (#321): write such a
    path with ``/``, or put the value in the config. Writing only where
    OmegaConf unescapes would be a third imitation of its escapes, the
    kind #320 found wrong twice."""
    if "${" in text:
        return "'" + text.replace("\\", "\\\\").replace("'", "\\'") + "'"
    return _hydra_quoted(text)


def _refuse_unreadable_interpolation(name: str, item: Any, text: str) -> None:
    """Refuse a value given to ``run()`` (``item``, written as ``text``,
    `_to_override_element`) that holds a ``${`` OmegaConf's grammar cannot
    read (`interpolation_error`). Hydra keeps each job's override in the
    job's config, which reads it so: such a value failed the whole sweep,
    before any cell ran, with a ConfigCompositionException whose message
    was empty and named neither the key nor the value, and a dry run
    previewed it."""
    why = interpolation_error(text) if "${" in text else None
    if why is None:
        return
    # The value's own error where it has one: the written text's names the
    # quotes run() wrote around it ("token recognition error at: '''").
    if isinstance(item, str):
        why = interpolation_error(item) or why
    raise ValueError(
        f"`{name}`'s value {item!r} holds a `${{` that OmegaConf cannot read "
        f"as an interpolation ({why}), as run() writes it for Hydra: Hydra "
        "keeps each job's override in its config, which reads it so, and "
        "would fail the sweep before any cell runs. Close the interpolation "
        "(`${key}`). To pass the text itself, pass it without the `$` and "
        "add the `$` in the task."
    )


def _scalar_repr(item: Any) -> Any:
    """A stable, type-aware key for detecting duplicate sweep-axis values.

    Unwraps 0-d numpy/torch scalars (as ``_to_override_element`` does) and
    tags the value with its type so ``1`` and ``"1"`` do not compare equal
    while ``1`` and ``1`` do. Those two still key one cell; the check over the
    parsed grid in ``run`` refuses them. A dict is keyed by its items in key
    order (`_in_key_order`), so one dict written in two key orders is one
    value; anything else as written, so ``[1]`` and ``[1.0]`` are two.
    """
    if array_scalar(item):
        item = item.item()
    # repr keeps the key hashable (list-valued elements) and type-aware; a
    # ListConfig or DictConfig keyed by what it holds as written, as its job
    # is handed it (`_as_written`).
    return (type(item).__name__, repr(_in_key_order(_as_written(item))))


def _labels_are_text(values: Sequence[Any]) -> bool:
    """Whether the coordinate of an axis of ``values`` holds text: numpy
    writes an axis mixing a string with numbers or bools as text
    (``[True, 1, "auto"]`` as ``['True', '1', 'auto']``), a list as its
    text (`_sanitize_coordinate_for_xarray`), so no two of its labels are
    equal in Python. Not where it holds objects (a dict, None), whose
    labels are compared by ``==``."""
    try:
        labels = np.asarray([str(v) if _non_str_sequence(v) else v for v in values])
    except (TypeError, ValueError):  # not one array: no coordinate either
        return False
    return labels.dtype.kind == "U"


def _equal_in_python(values: Sequence[Any]) -> list[Any]:
    """The first group of ``values`` that are numbers or bools equal in
    Python though written differently (``True``, ``1`` and ``1.0``; ``0``,
    ``-0.0`` and ``False``), else ``[]``. Each keys a cell of its own
    (`combo_key` holds its text), but a coordinate takes them as one label:
    numpy writes ``[True, 1]`` as ``[1, 1]``, and a label of an object
    coordinate is found by ``==``, so the dataset gave two cells one label,
    ``ds.sel`` found neither, and the run's duplicate-value guard, which
    compares text, let them through. NaN equals nothing, so never one. Never
    a group on an axis whose coordinate holds text (`_labels_are_text`),
    where each is a label of its own (``'True'``, ``'1'``)."""
    if _labels_are_text(values):
        return []
    groups: dict[Any, list[Any]] = {}
    for value in values:
        if isinstance(value, (bool, int, float)) and not (
            isinstance(value, float) and math.isnan(value)
        ):
            groups.setdefault(value, []).append(value)  # True, 1, 1.0: one key
    return next((group for group in groups.values() if len(group) > 1), [])


def _refuse_equal_in_python(key: str, shown: Sequence[str]) -> NoReturn:
    """Refuse axis ``key`` for values its cells receive equal in Python
    (`_equal_in_python`), each ``shown`` as written (and as received)."""
    raise ValueError(
        f"`{key}` sweeps values that are equal in Python though written "
        f"differently: {', '.join(shown)}. Each would run as a cell of its own, "
        "but a coordinate holds them as one label, so the dataset would give "
        "two cells one label and `ds.sel` could not tell them apart. Use "
        "distinct values."
    )


def _in_key_order(value: Any) -> Any:
    """``value`` with every dict in it, inside a list or a tuple too, rebuilt
    with its items sorted by their keys' repr (which sorts keys of mixed
    types); a list keeps its order. Two dicts equal in Python, written in
    two key orders (``{"lr": 0.2, "momentum": 0.5}`` and ``{"momentum": 0.5,
    "lr": 0.2}``), are one value written twice, which `run()`'s duplicate
    checks key so, and refuse as a repeated value (round 17, Q4). Only
    those checks: `combo_key`, which names a cell in its record and the
    manifest, keeps the order written, so the cells of a sweep written
    before keep their keys, and a resume of it reuses them. Only a plain
    list or tuple is rebuilt: a subclass's constructor need not take one
    iterable (a namedtuple's takes its fields), so one is kept as given,
    keyed by its own repr."""
    if isinstance(value, Mapping):
        items = sorted(value.items(), key=lambda kv: repr(kv[0]))
        return {k: _in_key_order(v) for k, v in items}
    if type(value) in (list, tuple):
        return type(value)(_in_key_order(v) for v in value)
    return value


def _unquote(value: Any) -> Any:
    """``value`` with every Hydra ``QuotedString`` in it replaced by its text.

    A sweep keeps the quoted strings it holds: ``choice(['x'])`` gives
    ``[QuotedString('x')]``, and a comma sweep ``'x','y'`` quotes even its
    top-level values. The grid's coordinates come from those values while each
    cell's config holds the plain strings, so no cell matched its grid key
    (#308). ``Override.value()`` does the same conversion for a value that is
    not a sweep; its helper, ``Override._convert_value``, is private, hence
    this copy of it.
    """
    if isinstance(value, QuotedString):
        return value.text
    if isinstance(value, list):
        return [_unquote(v) for v in value]
    if isinstance(value, dict):
        return {_unquote(k): _unquote(v) for k, v in value.items()}
    return value


def _cfg_missing_or_none(cfg, key: str, groups: Collection[str] | None = None) -> bool:
    """True if ``key`` (possibly a dotted path) is absent from ``cfg`` or None.

    Drives the Hydra ``+`` append prefix. A dotted path like ``model.width``
    must be resolved as a config *path*, not a literal attribute: a plain
    ``hasattr(cfg, "model.width")`` is always False, which would wrongly
    ``+``-append onto an existing nested field and make Hydra raise.

    A top-level key of a mapping (a ``DictConfig``, a dict) is looked up
    among its keys, which are not its attributes: ``hasattr`` missed every
    key of a dict (``+x=...`` onto the ``x`` it holds, which Hydra refuses
    to append), and found a ``DictConfig``'s own method for a key named
    like one (``items``, ``keys``, ``get``, ...) that it lacks (``items=...``,
    which Hydra refuses to override). A key holding ``???`` or an
    interpolation counts as present and not None without being read, as
    on a dataclass config, whose field default holds that text: a present
    key needs no ``+``, and reading would raise for a ``???``, and for an
    interpolation of a key that only another override adds.

    A top-level key of a dataclass config (a type, as ``make_config`` and
    ``builds`` make, or an instance) is looked up among its fields
    (`_dataclass_missing_or_none`), not its attributes.

    A top-level key that names a config group (one of ``groups``, the run's
    groups, `_config_groups`; else one the ConfigStore holds,
    `_names_config_group`) is the override of a group, not of a field,
    whatever field of its name the config declares or key it holds: `+`
    appends the group to the primary config's defaults list, and without it
    Hydra overrides the group's entry there, which it refuses when the list
    names no such group ("Could not override 'model'. No match in the
    defaults list"). So a group the defaults list names is overridden (`+`
    there would add it a second time: "appears more than once"), and any
    other appended, as it was before the field and key look-ups above,
    which took the `+` away from a group named like a required field, a
    default_factory or a dict's key.

    A group at a package (``opt@_global_``, ``opt@model.optim``) is looked
    up by its group, and overridden only where the defaults list names the
    group at that same package, the one entry Hydra's override matches:
    looked up whole, the key named no group (or, at a dotted package, was
    read as a config path), so it took `+` over the list's ``opt@_global_:
    sgd``, which Hydra refuses ("Multiple values for opt@_global_"), and
    run() refused a parameter its options give, as none composed.
    """
    group, at, package = key.partition("@")
    # A group's name has no dot (a nested group's is `model/encoder`), its
    # package may (`opt@model.optim`).
    if "." not in group and (
        group in groups if groups is not None else _names_config_group(group)
    ):
        return not _defaults_name_group(cfg, group, package if at else None)
    if "." not in key:
        if isinstance(cfg, Mapping):
            return key not in cfg.keys() or _holds_none(cfg, key)
        if dataclasses.is_dataclass(cfg):
            return _dataclass_missing_or_none(cfg, key)
        return not hasattr(cfg, key) or getattr(cfg, key) is None
    from omegaconf import OmegaConf

    _missing = object()
    try:
        node = OmegaConf.structured(cfg) if not OmegaConf.is_config(cfg) else cfg
        val = OmegaConf.select(node, key, default=_missing)
    except Exception:  # noqa: BLE001 - unresolvable path -> treat as append
        return True
    return val is _missing or val is None


def _names_config_group(key: str) -> bool:
    """Whether ``key`` names a config group in Hydra's ConfigStore, where a
    sweep's groups are mostly stored (``ConfigStore.instance().store(group=
    ...)``). A run asks `_config_groups`, which also knows a group only on
    the run's search path."""
    from hydra.core.config_store import ConfigStore
    from hydra.core.object_type import ObjectType

    return ConfigStore.instance().get_type(key) is ObjectType.GROUP


def _config_groups(
    cfg: Any,
    names: Iterable[str],
    overrides: Sequence[str],
    *,
    to_dictconfig: bool,
    config_name: str,
    job_name: str,
    version_base: Any,
) -> frozenset[str]:
    """Which of ``names``, top-level keys of a run's overrides, name a config
    group, as Hydra finds its groups for the run (#448): those in its
    ConfigStore (`_names_config_group`), and those in a config dir on the
    run's search path, which a ``hydra.searchpath`` override among
    ``overrides`` (a run's own, as the caller wrote them), the task config
    ``cfg`` (its ``hydra`` node) or an installed ``SearchPathPlugin`` (#464)
    extends. Asked only the ConfigStore, a group
    only on a search path was taken for a field: its `+` was decided by the
    config's field (`_cfg_missing_or_none`), so the override failed where
    the defaults list names the group and the field holds None, and a dict
    swept onto it ran where an option of it was chosen, every such cell
    named by that option (`_dict_swept_onto_a_group`).

    Hydra is set up to ask (`mushin._hydra.initialized`) only where the
    search path is extended so and a name is not the ConfigStore's: a run
    whose search path is Hydra's own sets up nothing here. Where Hydra cannot be set up for the config
    or the search path it is given (a config OmegaConf cannot hold, an
    override Hydra cannot parse), the ConfigStore's are the groups known:
    `launch` fails on the same inputs, with Hydra's error."""
    from hydra.errors import HydraException
    from omegaconf.errors import OmegaConfBaseException

    names = list(dict.fromkeys(names))
    found = {name for name in names if _names_config_group(name)}
    rest = [name for name in names if name not in found]
    # Hydra reads the search path from one override keyed exactly so (with
    # a `+` before it, it is another override, which Hydra does not read).
    searchpath = any(
        o.partition("=")[0].strip() == "hydra.searchpath" for o in overrides
    )
    if not rest or not (
        searchpath or "hydra" in _config_field_names(cfg) or search_path_plugins()
    ):
        return frozenset(found)
    try:
        with initialized(
            cfg,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            version_base=version_base,
        ) as hydra:
            loader = hydra.config_loader()
            found.update(
                name
                for name in rest
                if names_group(
                    loader, name, config_name=config_name, overrides=overrides
                )
            )
    except (HydraException, OmegaConfBaseException):
        pass
    return frozenset(found)


def _primary_defaults(cfg: Any) -> list[Any]:
    """The defaults list of the primary config ``cfg`` (its ``defaults``:
    ``make_config(hydra_defaults=[...])``'s, a dict's), as written, or
    ``[]`` for none. A config whose defaults cannot be read has none: its
    launch then says why it cannot be read."""
    from omegaconf import OmegaConf

    try:
        if OmegaConf.is_config(cfg) or not isinstance(cfg, Mapping):
            node = cfg
            if not OmegaConf.is_config(node):
                node = OmegaConf.structured(node, flags={"allow_objects": True})
            held = node["defaults"] if "defaults" in node.keys() else None
            defaults = OmegaConf.to_container(held, resolve=False) if held else None
        else:
            defaults = cfg.get("defaults")
    except Exception:  # noqa: BLE001 - unreadable: names none, the launch says why
        return []
    if not isinstance(defaults, Sequence) or isinstance(defaults, str):
        return []
    return list(defaults)


def _defaults_name_group(cfg: Any, group: str, package: str | None = None) -> bool:
    """Whether the defaults list of the primary config ``cfg``
    (`_primary_defaults`) names the config group ``group``: whether a dict
    entry's key is the group (``{"model": "small"}``, ``{"model": None}``),
    without Hydra's ``override`` and ``optional`` keywords, a leading ``/``
    (an absolute group) or an ``@package``. A string entry names no group:
    Hydra loads ``"model/small"`` as a config, which ``model=big`` does not
    override ("No match in the defaults list") and ``+model=big`` adds the
    group beside. A nested group's key (``"model/encoder"``) is not
    ``model``.

    Given a ``package`` (an override's ``model@foo``), only an entry at that
    package counts (``{"model@foo": ...}``): Hydra's ``model@foo=big``
    overrides that entry and no other ("Could not override 'model@foo'"
    over ``{"model": ...}``), and ``+model@foo=big`` adds the group at
    ``foo`` beside any other."""
    for entry in _primary_defaults(cfg):
        for key in entry if isinstance(entry, Mapping) else ():
            text = str(key).strip()
            while text.startswith(("override ", "optional ")):
                text = text.split(" ", 1)[1].lstrip()
            name, at, at_package = text.lstrip("/").partition("@")
            if name == group and (package is None or (at and at_package == package)):
                return True
    return False


def _defaults_name_any(cfg: Any) -> bool:
    """Whether the defaults list of the primary config ``cfg``
    (`_primary_defaults`) names anything but the config itself
    (``_self_``): an option of a group, or a config it loads, either of
    which may hold a key the config lacks."""
    return any(entry != "_self_" for entry in _primary_defaults(cfg))


def _undeclared_group_field(cfg: Any, name: str) -> bool:
    """Whether ``cfg`` is a dataclass config (one ``make_config`` or
    ``builds`` made, or the user's own) that declares no ``name`` field but
    whose defaults list chooses an option of the config group ``name`` at
    its own package (``{"model": "small"}``; not ``{"model": None}``, which
    chooses none, nor ``{"model@foo": "small"}``, placed at ``foo``):
    Hydra adds no field a dataclass does not declare, so its compose fails
    ("Key 'model' not in ...") and no job's config holds the option, which
    the refusal of the parameter then says, where the config composed as a
    dict holds it (`_held_composed_as_dict`). Under ``to_dictconfig`` the
    config is a dict, which takes the field: not asked there."""
    from omegaconf import OmegaConf

    try:
        node = cfg if OmegaConf.is_config(cfg) else OmegaConf.structured(cfg)
        if not dataclasses.is_dataclass(OmegaConf.get_type(node)) or name in node:
            return False
        held = node["defaults"] if "defaults" in node else None
        defaults = OmegaConf.to_container(held, resolve=False) if held else []
    except Exception:  # noqa: BLE001 - unreadable: the refusal says no more
        return False
    for entry in defaults if isinstance(defaults, list) else ():
        for key, option in entry.items() if isinstance(entry, dict) else ():
            text = str(key).strip()
            while text.startswith(("override ", "optional ")):
                text = text.split(" ", 1)[1].lstrip()
            if text.lstrip("/") == name and option is not None:
                return True
    return False


def _undeclared_group_advice(name: str) -> str:
    """What the refusal of a parameter `_undeclared_group_field` finds, and
    `_held_composed_as_dict` confirms, adds."""
    return (
        f"The config's defaults list names the config group `{name}`, but a "
        "dataclass config takes no field it does not declare, so Hydra "
        f"cannot place the option: declare the field (`make_config({name}="
        f"None, ...)`, or `{name}: Any = None` on your dataclass), or pass "
        "`to_dictconfig=True` to run()."
    )


def _too_many_to_compose_advice(name: str, combinations: int) -> str:
    """What the refusal of a parameter adds where `_held_once_composed`
    composed none, the sweep choosing too many config-group options."""
    return (
        f"run() checks that each job's config holds `{name}` by composing it "
        "once for each combination of the swept config groups' options, but "
        f"this sweep has {combinations:,}, more than the "
        f"{_HELD_COMPOSES} it composes: give `{name}` a default in the task's "
        "signature, which a job's config overrides where it holds the "
        "parameter, or sweep fewer config-group options per run."
    )


def _holds_none(cfg: Mapping, key: str) -> bool:
    """Whether the mapping ``cfg`` holds None at its key ``key``, as
    written: a ``DictConfig``'s ``???`` or interpolation is not None, and
    is not read (`_cfg_missing_or_none`)."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(cfg) and (
        OmegaConf.is_missing(cfg, key) or OmegaConf.is_interpolation(cfg, key)
    ):
        return False
    return cfg[key] is None


def _dataclass_missing_or_none(cfg: Any, key: str) -> bool:
    """`_cfg_missing_or_none` of a top-level key of a dataclass config (a
    type, or an instance): whether it declares no field ``key``, or one
    that holds None (a type's default; an instance's value). Every field it
    declares is present, whatever its default. One with a
    ``default_factory`` (``make_config(widths=[64, 64])``'s list, any
    mutable default) or with none (``make_config("depth")``, a required
    parameter of ``builds(..., populate_full_signature=True)``: OmegaConf's
    ``???``) has no class attribute, so ``hasattr`` took it for absent, and
    its override got a ``+``. Hydra refuses that onto a factory's value
    unless the value given is a list or a dict ("Could not append to
    config. An item is already at"), and takes it onto a ``???`` as for a
    key the config lacks, so the override of a declared field was written
    as one that adds it. A factory is not called: what it makes is taken
    for not None."""
    field = next((f for f in dataclasses.fields(cfg) if f.name == key), None)
    if field is None:
        return True
    if isinstance(cfg, type):
        return field.default is None
    # An instance's value; a field with `init=False` and no default is
    # unset on it, which OmegaConf reads as `???`: not None.
    return getattr(cfg, key, dataclasses.MISSING) is None


def _format_dry_run(summary: Mapping[str, Any]) -> str:
    """Render a `dry_run=True` summary as a human-readable preview: the cell
    count, each swept axis with its values (a range typo shows up here as an
    unexpectedly wide axis), and the fixed parameters."""
    axes = summary.get("axes", {})
    fixed = summary.get("fixed", {})
    n = summary.get("num_cells", 0)
    lines = [f"Dry run: {n} cell{'s' if n != 1 else ''}, no jobs launched."]
    wd = summary.get("working_dir")
    lines.append(f"  working_dir: {wd or '(Hydra default)'}")
    if "sample" in summary:
        lines.append(f"  sample: only {summary['sample']} cell(s) would compute")
    if axes:
        shape = " x ".join(str(len(v)) for v in axes.values())
        width = max(len(k) for k in axes)
        lines.append(f"  swept axes ({shape}):")
        for k, v in axes.items():
            lines.append(f"    {k:<{width}} = {list(v)!r}")
    else:
        lines.append("  swept axes: none (a single cell)")
    if fixed:
        width = max(len(k) for k in fixed)
        lines.append("  fixed:")
        for k, v in fixed.items():
            lines.append(f"    {k:<{width}} = {v!r}")
    return "\n".join(lines)


def _required_params(fn, *, resume_injected: bool = True) -> set[str]:
    """Named parameters of ``fn`` that have no default: the ones a run must
    supply. Ignores ``*args``/``**kwargs``, and ``mushin_resume`` where
    run() passes it (``resume_injected``: the task's, never pre_task's)."""
    import inspect

    try:
        params = _task_signature(fn)[0].parameters
    except (TypeError, ValueError):
        return set()
    empty = inspect.Parameter.empty
    skip = {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
    return {
        name
        for name, p in params.items()
        if p.kind not in skip
        and p.default is empty
        and not (resume_injected and name == "mushin_resume")
    }


def _zen_of(wrapper, fn, prepare) -> Any:
    """``fn`` as ``wrapper`` wraps it, when that makes a ``Zen`` of it,
    mushin's or hydra-zen's; else None (no wrapper, or any other, which
    calls ``fn`` as it likes). ``fn`` is wrapped as ``run()`` wraps it
    (``prepare``: `_prepare_task` for the task, `_signed` for pre_task)."""
    if wrapper is None or fn is None:
        return None
    prepared = prepare(fn)
    if isinstance(prepared, tuple):  # `_prepare_task` says whether it wants resume
        prepared = prepared[0]
    wrapped = wrapper(prepared)
    theirs = getattr(sys.modules.get("hydra_zen.wrapper"), "Zen", None)
    if isinstance(wrapped, Zen) or (
        isinstance(theirs, type) and isinstance(wrapped, theirs)
    ):
        return wrapped
    return None


def _refuse_unwrapped_call(label: str, fn, keyword: str) -> None:
    """Refuse ``fn`` (``label``: the task, or pre_task) run with no wrapper
    (``keyword``, its ``task_fn_wrapper`` or ``pre_task_fn_wrapper``, None)
    when its signature cannot take the one call each cell makes of it: with
    the job's config alone, ``fn(cfg)`` (and ``mushin_resume``, which run()
    passes a task that takes it, and never pre_task). Every cell would fail
    so, after launch."""
    try:
        sig = _task_signature(fn)[0]
    except (TypeError, ValueError):  # no signature to read: let the call say
        return
    injected = "mushin_resume" if keyword == "task_fn_wrapper" else None
    params = [p for name, p in sig.parameters.items() if name != injected]
    try:
        sig.replace(parameters=params).bind(None)
    except TypeError as error:
        raise ValueError(
            f"with `{keyword}=None`, {label} is called with the job's config "
            f"alone (`{label.removeprefix('the ')}(cfg)`), which its signature "
            f"does not take: {error}. Give it one parameter for the config, or "
            f"leave `{keyword}` at its default (`zen`), which passes the "
            "config's fields by name."
        ) from None


def _positional_only_params(fn) -> dict[str, bool]:
    """``{name: whether it has no default}`` for each positional-only
    parameter of ``fn`` (one before a ``/``)."""
    import inspect

    try:
        params = _task_signature(fn)[0].parameters
    except (TypeError, ValueError):
        return {}
    return {
        name: p.default is inspect.Parameter.empty
        for name, p in params.items()
        if p.kind is inspect.Parameter.POSITIONAL_ONLY
    }


def _refuse_positional_only(
    label: str,
    positional: Mapping[str, bool],
    *,
    overridden: set[str],
    taken_by_name: set[str],
    args_given: bool,
) -> None:
    """Refuse a sweep whose ``zen``-wrapped ``label`` (the task, or
    pre_task) has positional-only parameters (``positional``,
    `_positional_only_params`) that no cell could fill: ``zen`` passes such
    a parameter only from the config's ``_args_``, never a field of its
    name, so an override named like it (``overridden``) reached no cell,
    and a required one with no ``_args_`` (``args_given``) failed every
    cell, both after launch. An override the other function takes by name
    (``taken_by_name``) is that one's."""
    by_name = sorted(n for n in positional if n in overridden - taken_by_name)
    unfilled = [] if args_given else sorted(n for n, req in positional.items() if req)
    names = by_name or unfilled
    if not names:
        return
    which = ", ".join(repr(n) for n in names)
    consequence = (
        "no cell would receive the value given for it"
        if by_name
        else "every cell would fail for want of it"
    )
    raise ValueError(
        f"{label}'s parameter {which} is positional-only (before its `/`), and "
        "the wrapper (`zen`) fills a positional-only parameter only from the "
        "config's `_args_`, never from an override of its name, so "
        f"{consequence}. Make it a regular parameter (drop the `/`), or pass "
        "the positional values as `_args_`."
    )


def _has_pre_call(wrapped: Any) -> bool:
    """Whether a `Zen` (`_zen_of`) calls a ``pre_call`` with the config
    before it reads ``_args_``: one may write ``_args_`` from a field
    (``cfg._args_ = [cfg.x]``), so which positional-only parameters a cell
    fills cannot be told before launch. mushin's keeps them in
    ``_pre_calls``; hydra-zen's ``pre_call`` is public, None for none."""
    if isinstance(wrapped, Zen):
        return bool(wrapped._pre_calls)
    return getattr(wrapped, "pre_call", None) is not None


def _reads_any_field(wrapper, fn, prepare) -> bool:
    """Whether ``fn``, called as ``wrapper`` calls it, can read or write any
    field of the job's config, not only those its signature names: under a
    `zen` (`_zen_of`), when ``fn`` takes the whole config (``zen_cfg``,
    the zen's ``CFG_NAME``) or the zen has a ``pre_call``
    (`_has_pre_call`); under no wrapper or any other, always, since it calls
    ``fn`` as it likes. A cell runs ``pre_task`` on the config the task then
    reads, so one that can write any field may hand the task an override
    (``cfg.lr = cfg.lrate``) or its ``_args_`` (``cfg._args_ = [cfg.x]``)."""
    if fn is None:
        return False
    return _zen_reads_any_field(_zen_of(wrapper, fn, prepare), fn)


def _zen_reads_any_field(wrapped, fn) -> bool:
    """`_reads_any_field` of ``fn`` as ``wrapped`` (its `_zen_of`) calls it.
    Under hydra-zen's `zen`, also when ``fn`` takes ``**kwargs``, which its
    ``unpack_kwargs=True`` fills with every field (kept on the wrapper
    privately, so not asked: as for a task's ``**kwargs``, it may)."""
    if wrapped is None:
        return True
    name = getattr(wrapped, "CFG_NAME", None)
    return (
        _has_pre_call(wrapped)
        or (name is not None and _takes_param(fn, name))
        or (not isinstance(wrapped, Zen) and _takes_var_keyword(fn))
    )


def _takes_var_keyword(fn) -> bool:
    """Whether ``fn`` has a ``**kwargs`` parameter."""
    import inspect

    try:
        params = _task_signature(fn)[0].parameters
    except (TypeError, ValueError):
        return False
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _args_read_config(
    cfg: Any, workflow_overrides: Mapping[str, Any], overrides: Sequence[str]
) -> bool:
    """Whether the config's ``_args_``, as the base config (``cfg``), a
    ``run()`` keyword or a raw override gives it, reads the config
    (`reads_config`): ``_args_=["${x}"]`` hands a positional-only ``x`` the
    value of an ``x=`` override, so such an override reaches the task."""
    from omegaconf import OmegaConf

    given: list[Any] = []
    try:
        base = OmegaConf.to_container(OmegaConf.structured(cfg), resolve=False)
    except Exception:  # noqa: BLE001 - unreadable, as `_config_field_names`
        base = {}
    if isinstance(base, dict) and "_args_" in base:
        given.append(base["_args_"])
    given.extend(v for k, v in workflow_overrides.items() if k == "_args_")
    given.extend(
        o.split("=", 1)[1]
        for o in overrides
        if "=" in o and o.split("=", 1)[0].lstrip("+~") == "_args_"
    )
    return any(reads_config(value) for value in given)


def _fields_read_key(
    cfg: Any,
    workflow_overrides: Mapping[str, Any],
    overrides: Sequence[str],
    key: str,
    groups: Iterable[str],
) -> bool:
    """Whether a field of the job's config other than ``key`` may read
    ``key``, so that an override of it reaches the task through that field
    (``y: ${x}`` hands a task's ``y`` the value of ``x=``, though not its
    positional-only ``x``): one of the base config (``cfg``), a ``run()``
    keyword or a raw override that interpolates it (`reads_key`), or one of
    a config group's option an override chooses (``groups``,
    `_config_groups`; `_option_reads_key`), or one the base config's
    defaults list may, which cannot be read before the job composes."""
    from omegaconf import OmegaConf

    if any(
        _option_reads_key(group, workflow_overrides, overrides, key) for group in groups
    ):
        return True
    try:
        base = OmegaConf.to_container(OmegaConf.structured(cfg), resolve=False)
    except Exception:  # noqa: BLE001 - unreadable, as `_config_field_names`
        base = {}
    if not isinstance(base, dict):
        base = {}
    if "defaults" in base:
        return True

    def unresolved(value: Any) -> Any:
        # A dataclass (a `builds`), or a list of them, as the config holds it.
        try:
            return OmegaConf.to_container(
                OmegaConf.create({"value": value}), resolve=False
            )["value"]
        except Exception:  # noqa: BLE001 - not a config value: as given
            return value

    given = [v for k, v in base.items() if k != key]
    given.extend(
        unresolved(v)
        for k, v in workflow_overrides.items()
        if k.split(".", 1)[0] != key
    )
    given.extend(
        o.split("=", 1)[1]
        for o in overrides
        if "=" in o and o.split("=", 1)[0].lstrip("+~").split(".", 1)[0] != key
    )
    return any(reads_key(value, key) for value in given)


def _option_reads_key(
    group: str,
    workflow_overrides: Mapping[str, Any],
    overrides: Sequence[str],
    key: str,
) -> bool:
    """Whether an option of config group ``group`` that the run chooses
    may read ``key`` (`reads_key`), its own defaults list too
    (`_chosen_options`)."""
    stored = _chosen_options(group, workflow_overrides, overrides)
    return stored is None or any(reads_key(option, key) for option in stored)


def _args_may_be_given(
    cfg: Any,
    workflow_overrides: Mapping[str, Any],
    overrides: Sequence[str],
    groups: Iterable[str],
) -> bool:
    """Whether the job's config may get its ``_args_`` from a config group:
    from an option the run chooses (``groups``, `_config_groups`) that
    stores one, or may (`_chosen_options`), or from the base config's
    defaults list, which cannot be read before the job composes. An option
    stored in the ``_global_`` package puts its ``_args_`` at the top; one
    in another package is counted too, as an override may give it the
    ``_global_`` one (``+args@_global_=fixed``)."""
    from omegaconf import OmegaConf

    try:
        base = OmegaConf.to_container(OmegaConf.structured(cfg), resolve=False)
    except Exception:  # noqa: BLE001 - unreadable, as `_config_field_names`
        base = {}
    if isinstance(base, dict) and "defaults" in base:
        return True
    for group in groups:
        stored = _chosen_options(group, workflow_overrides, overrides)
        if stored is None or any("_args_" in option for option in stored):
            return True
    return False


def _chosen_options(
    group: str,
    workflow_overrides: Mapping[str, Any],
    overrides: Sequence[str],
) -> list[dict] | None:
    """The options of config group ``group`` the run chooses, as stored,
    unresolved; None when one may hold anything: read from Hydra's
    ConfigStore, where a run's groups are mostly stored, so one it does not
    hold (a YAML file on the search path), one with a defaults list of its
    own, or a choice that is not a plain list of names (``glob(*)``),
    cannot be read before the job composes."""
    from hydra.core.config_store import ConfigStore
    from omegaconf import OmegaConf

    chosen: list[Any] = []
    if group in workflow_overrides:
        value = workflow_overrides[group]
        chosen.extend(value if _non_str_sequence(value) else [value])
    for o in overrides:
        name, value = _override_choice(o)
        if name == group and value:
            if "(" in value or "[" in value:
                return None
            chosen.extend(v.strip() for v in value.split(","))
    stored_options = []
    for option in chosen:
        if not isinstance(option, str):
            return None
        try:
            node = ConfigStore.instance().load(f"{group}/{option}.yaml").node
            stored = OmegaConf.to_container(node, resolve=False)
        except Exception:  # noqa: BLE001 - not stored there: may hold anything
            return None
        if not isinstance(stored, dict) or "defaults" in stored:
            return None
        stored_options.append(stored)
    return stored_options


def _named_params(fn) -> set[str]:
    """The parameters of ``fn`` that ``zen`` fills from config fields of
    their names: neither positional-only nor ``*args``/``**kwargs``."""
    import inspect

    try:
        params = _task_signature(fn)[0].parameters
    except (TypeError, ValueError):
        return set()
    by_name = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return {name for name, p in params.items() if p.kind in by_name}


def _config_field_names(cfg) -> set[str]:
    """Top-level field names of a config (a ``make_config`` dataclass type, an
    instance, or a ``DictConfig``), or an empty set if it can't be read."""
    try:
        from omegaconf import OmegaConf

        return {str(k) for k in OmegaConf.structured(cfg).keys()}
    except Exception:  # noqa: BLE001 - unreadable cfg -> no fields known
        import dataclasses

        if dataclasses.is_dataclass(cfg):
            return {f.name for f in dataclasses.fields(cfg)}
        return set()


def _override_name_targets(task_fn, *, open_kwargs: bool = True) -> set[str] | None:
    """The top-level override names a task's signature accepts, or ``None`` to
    allow any name (the task declares ``**kwargs``, or its signature can't be
    read). ``*args`` is ignored; every explicitly-named parameter is a target.
    With ``open_kwargs=False``, ``**kwargs`` is ignored too: mushin's `zen`
    hands it no field, so a name only it would take reaches no cell.

    Drives up-front override validation: a name that is neither a task parameter
    nor already in the base config is almost always a typo (``lrate=`` for an
    ``lr`` parameter), which Hydra would otherwise ``+``-append as a bogus config
    key and mushin would surface as a phantom constant sweep dimension.
    """
    import inspect

    try:
        params = _task_signature(task_fn)[0].parameters
    except (TypeError, ValueError):
        return None
    names: set[str] = set()
    for name, p in params.items():
        if p.kind is inspect.Parameter.VAR_KEYWORD:
            if not open_kwargs:
                continue
            return None  # **kwargs -> any override name is valid
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            continue
        names.add(name)
    return names


#: `run()`'s ``wait`` when the call does not pass it: True, but told apart
#: from a ``wait=`` the caller wrote, which may have been meant for the
#: task's own ``wait`` (#345).
_WAIT_DEFAULT: Any = object()


def _takes_param(fn, name: str) -> bool:
    """Whether ``fn`` has a named parameter ``name``."""
    import inspect

    try:
        params = _task_signature(fn)[0].parameters
    except (TypeError, ValueError):
        return False
    param = params.get(name)
    return param is not None and param.kind not in (
        inspect.Parameter.VAR_POSITIONAL,
        inspect.Parameter.VAR_KEYWORD,
    )


def _own_keyword_override(name: str, value: Any) -> tuple[str | None, str | None]:
    """How ``value``, given to run()'s own keyword ``name``, reaches a task
    that takes a ``name`` of its own: ``(override, None)``, the override
    run() writes for it (``++name=...``, a `multirun` as its sweep
    (`_sweep_text`), any other value as one element), which Hydra hands each
    job as exactly ``value``, or each of its elements; or ``(None, why)``
    where none of run()'s overrides would.

    Asked of Hydra's own parser and sweeper, as run() asks them of a swept
    string (#319): a sweep is a comma sweep where ``choice(...)`` would not
    hand a string over, but a one-value sweep can only be ``choice(...)``,
    which drops a string's quotes, so ``'INF'`` would reach its job as
    ``inf`` and ``'true'`` as True (run() refuses such a sweep for any task
    parameter), and which takes no null. run()'s other refusals of a
    sweep's values hold here too: a repeated value (two cells would share
    one key) and ``'???'``, which OmegaConf reads as a missing value."""
    from hydra.errors import OverrideParseException

    from ._sweep_io import combo_key

    swept = isinstance(value, multirun)
    intended = [_plain_value(v) for v in value] if swept else [_plain_value(value)]
    if any(next(_missing_marks(v), None) is not None for v in intended):
        return None, "OmegaConf reads the string '???' as a missing value"
    if swept and len({combo_key({name: v}) for v in intended}) < len(intended):
        return None, "it repeats a value, which would collapse two cells into one"
    # run() refuses such a sweep under any key (`_refuse_equal_in_python`),
    # so the override advised for one would be refused once pasted.
    alike = _equal_in_python(intended) if swept else []
    if alike:
        return None, (
            f"{', '.join(map(repr, alike))} are equal in Python though written "
            "differently, which a coordinate holds as one label"
        )
    if (
        swept
        and any(v is None for v in intended)
        and _writes_choice([_to_override_element(v) for v in value])
    ):
        return None, "Hydra's choice(), the sweep run() writes here, takes no null"
    try:
        override = f"++{name}={_override_value(value)}"
    except ValueError as error:  # a dict key Hydra cannot write
        return None, str(error)
    try:
        parsed = _override_parser().parse_overrides([override])[0]
    except OverrideParseException:
        return None, f"Hydra cannot parse {override!r}"
    if swept:
        reads = [_job_read(job) for job in parsed.sweep_string_iterator()]
    else:
        reads = [parsed.value()]
    for item, read in zip(intended, reads, strict=True):
        if read is _UNPARSED:
            return None, f"{item!r} would not parse in its job"
        if not _same_element(read, item):
            return None, (
                "Hydra's choice(), the sweep run() writes here, writes its "
                f"job's value without its quotes, so {item!r} would reach "
                f"the task as {read!r}"
                if swept
                else f"{item!r} would reach the task as {read!r}"
            )
    return override, None


def _written_as_literal(value: Any) -> bool:
    """Whether ``value`` is built only of None, bool, int, float, str, list,
    tuple and dict (each of that exact type, a dict's keys included): a
    value a caller can write in code, so one equal to a run() keyword's
    default, of its type, that run() takes as no value
    (`BaseWorkflow._own_run_keywords`). A subclass's own ``run(tags=())``
    has such a default too; a marker object, or a ``str`` subclass, does
    not."""
    if type(value) in (type(None), bool, int, float, str):
        return True
    if type(value) in (list, tuple):
        return all(_written_as_literal(item) for item in value)
    if type(value) is dict:
        return all(
            _written_as_literal(key) and _written_as_literal(item)
            for key, item in value.items()
        )
    return False


def _plain_value(item: Any) -> Any:
    """``item`` as a job reads it back when run() writes it
    (`_to_override_element`): a NumPy scalar as its Python scalar, an array,
    tuple, range or ListConfig as a list, a mapping (a DictConfig too) as a
    dict, each OmegaConf node as written (`_as_written`)."""
    if array_scalar(item):
        return item.item()
    if array_like(item) and getattr(item, "ndim", 0) >= 1:
        return _plain_value(item.tolist())
    item = _as_written(item)
    if isinstance(item, _LIST_TYPES):
        return [_plain_value(x) for x in item]
    if isinstance(item, Mapping):
        return {k: _plain_value(v) for k, v in item.items()}
    return item


def _check_count(name: str, value: Any, unit: str, *, positive: bool) -> None:
    """Refuse ``value`` for run()'s keyword ``name`` unless it is None or a
    number of ``unit`` as run() takes one: above 0 with ``positive``, else 0
    or more. A value that is no number (it does not compare with one: a
    string, a sweep) raises a TypeError naming the keyword, in place of the
    comparison's own; one out of range, a ValueError."""
    if value is None:
        return
    try:
        in_range = bool(value > 0 if positive else value >= 0)
    except (TypeError, ValueError) as error:  # an array's truth is ambiguous
        raise TypeError(
            f"`{name}` must be a number of {unit}, got {value!r}."
        ) from error
    if not in_range:
        kind = "a positive number" if positive else "a number (0 or more)"
        raise ValueError(f"`{name}` must be {kind} of {unit}, got {value!r}.")


def _with_advice(error: Exception, advice: list[str]) -> Exception:
    """``error``'s refusal of a run() keyword with ``advice`` after it: a
    ValueError for one (of any ValueError subclass), else a TypeError (an
    AttributeError a value of the wrong type raised included)."""
    kind = ValueError if isinstance(error, ValueError) else TypeError
    return kind(" ".join([str(error), *advice]))


def _max_cells_from_env() -> int | None:
    """The cell-count ceiling ``MUSHIN_MAX_CELLS`` sets, or None where it is
    unset or empty. A value that is not a whole number of cells (``1e4``,
    ``10,000``, ``5k``, a negative one) raises a ValueError: it is the gate a
    shared cluster or CI profile sets against an accidental blow-up, and
    reading a malformed one as no gate would leave a sweep the profile meant
    to stop free to launch."""
    env = os.environ.get("MUSHIN_MAX_CELLS", "").strip()
    if not env:
        return None
    try:
        limit = int(env)
    except ValueError:
        limit = -1
    if limit < 0:
        raise ValueError(
            f"MUSHIN_MAX_CELLS={os.environ['MUSHIN_MAX_CELLS']!r} is not a "
            "number of cells: set it to a whole number (such as 10000), or "
            "unset it for no ceiling."
        )
    return limit


def _detach_refusal(launcher, sweeper, overrides, working_dir) -> str | None:
    """Why ``run(wait=False)`` cannot leave its jobs for `mushin.collect`,
    or None when it can: only mushin's submitit launchers leave their jobs
    running (any other would run every cell before returning, so nothing
    would be left to collect); collect finds the sweep in ``working_dir``
    (Hydra's default dir holds a time stamp); and only Hydra's basic sweeper
    submits every cell at once (another chooses its next cells from the
    last ones' results). Read from ``launcher=``/``sweeper=`` and raw
    ``hydra/launcher=``/``hydra/sweeper=`` overrides; a sweeper a config's
    defaults list chooses is refused by the launcher itself."""
    chosen, raw_sweeper = launcher, None
    for text in overrides or []:
        key, sep, name = text.partition("=")
        key = key.strip().lstrip("+")
        if not sep:
            continue
        if key == "hydra/launcher" and launcher is None:
            chosen = name.strip()
        elif key == "hydra/sweeper":
            raw_sweeper = name.strip()
    if chosen not in {*_MUSHIN_SUBMITIT, *_MUSHIN_SUBMITIT.values()}:
        return (
            '`wait=False` needs `launcher="submitit_slurm"` (or '
            '`launcher="submitit_local"`), whose jobs run on after run() '
            f"returns; with launcher={chosen!r}, every cell would run before it "
            "returned, leaving nothing to collect."
        )
    if not _mushin_launchers_available():
        return (
            "`wait=False` needs mushin's submitit launchers, which come with the "
            "`slurm` extra: pip install 'mushin-py[slurm]'."
        )
    if working_dir is None:
        return (
            "`wait=False` needs `working_dir=`: `mushin.collect(working_dir)` finds "
            "the sweep there, and Hydra's default dir holds a time stamp."
        )
    # One that names its dir only through what each job resolves
    # (`${hydra:runtime.output_dir}`) is refused for every run, when run()
    # resolves it (`_pinned_working_dir`).
    if sweeper not in (None, "basic") or raw_sweeper not in (None, "basic"):
        return (
            "`wait=False` needs Hydra's basic sweeper (`sweeper=None` or "
            '`"basic"`): it submits every cell at once, while another sweeper '
            "chooses its next cells from the results of the last, which are not "
            "there until the jobs end."
        )
    return None


class _FailedRun:
    """Sentinel returned by a fail-soft task wrapper in place of a raised
    exception. Hydra's basic sweeper re-raises the first FAILED job's exception
    from inside ``launch`` (``BasicSweeper.sweep`` accesses ``r.return_value``),
    so a failed job never reaches ``jobs_post_process``. Under ``on_error='nan'``
    we instead catch the exception and return this sentinel: the Hydra job then
    completes normally and ``jobs_post_process`` can detect the failure and
    NaN-fill its grid cell."""

    __slots__ = ("exception",)

    def __init__(self, exception: BaseException) -> None:
        self.exception = exception


class _DeadJob(_FailedRun):
    """A cell whose launcher job ended without a result: killed out of
    memory, on a failed node, by ``scancel`` or at a time limit before Python
    could act, exited outside Python, or raised outside the task's own error
    handling, as when it cannot import the task (#345).
    Under ``on_error="nan"`` mushin's submitit launchers return it in place of
    the result the job never sent, so ``jobs_post_process`` takes the cell as
    failed (under ``"raise"`` they return the job's error as a FAILED job, and
    a cell ``sample=`` left out is skipped; see
    ``_TaskRunner.record_dead_cell``). ``summary`` is the one line the
    manifest and the failures list keep; the exception carries submitit's
    message, with the job's error stream (its start and end when long),
    which goes to the cell's mushin_error.txt. ``keepable`` says a completed
    record the job's runner wrote can stand for the job's result: the job
    had one task, and gave no result rather than an error it pickled in its
    place (it could not save its result, say). A completed record that
    cannot stand for it is recorded failed, as the run reports the cell
    (#406)."""

    __slots__ = ("job", "keepable", "summary", "unstarted_summary")

    def __init__(
        self,
        exception: BaseException,
        summary: str,
        keepable: bool = False,
        job: dict | None = None,
        unstarted_summary: str | None = None,
    ) -> None:
        super().__init__(exception)
        self.summary = summary
        self.keepable = keepable
        # The job's id and log folder, as the launcher saw it (#345).
        self.job = job
        # The summary for a job whose runner never started (it wrote no
        # record of its own), which `record_dead_cell` alone can tell.
        self.unstarted_summary = unstarted_summary

    def unstarted(self) -> "_DeadJob":
        """This dead job, summarized as one whose runner never started."""
        if self.unstarted_summary is None:
            return self
        return _DeadJob(self.exception, self.unstarted_summary, self.keepable, self.job)


#: What `_TaskRunner._settle` returns for a cell that must compute.
_COMPUTE = object()


class _SkippedRun:
    """Sentinel returned in place of a cell that was intentionally not run: the
    wall-clock budget (``max_total_seconds``) was exhausted, or the cell was not
    in a ``sample=`` subset. Like ``_FailedRun`` it lets the Hydra job complete
    normally, so ``jobs_post_process`` can NaN-fill and record the skipped cell;
    unlike it, no exception occurred: the cell simply never ran."""

    __slots__ = ("reason",)

    def __init__(self, reason: str = "budget") -> None:
        self.reason = reason


class _Pending:
    """The return mushin's submitit launcher gives a cell whose job it left
    running for `mushin.collect`, under ``run(..., wait=False)`` (#345):
    ``job_id`` is the scheduler's. `run()` returns once it sees one."""

    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


class _PriorCells:
    """What a resuming `_TaskRunner` needs from the prior sweep, and nothing
    more: the sweep root, the swept param names, the completed
    {combo_key: dir} map (each cell's newest completed record), and, for a
    cell recorded completed more than once, its older records
    ({combo_key: (dir, ...)}, newest first; see
    `Manifest.from_cell_status`). It is picklable and small: failed/pending
    cells and their error strings never ship to workers."""

    __slots__ = ("root", "params", "completed", "others")

    def __init__(
        self, root: str, params: tuple, completed: dict, others: dict | None = None
    ):
        self.root = root
        self.params = params
        self.completed = completed
        self.others = others or {}

    @classmethod
    def from_manifest(cls, m) -> "_PriorCells":
        completed, others = {}, {}
        for k, v in m.cells.items():
            if v.get("status") != "completed" or not v.get("dir"):
                continue
            completed[k] = v["dir"]
            more = v.get("others")
            if isinstance(more, list) and more:
                others[k] = tuple(str(d) for d in more)
        return cls(str(m.root), tuple(m.params), completed, others)

    def candidates(self, key: str) -> tuple[str, ...]:
        """The dirs cell ``key`` was recorded completed in, newest first."""
        first = self.completed.get(key)
        if first is None:
            return ()
        # A runner pickled before `others` existed has none.
        return (first, *getattr(self, "others", {}).get(key, ()))

    @classmethod
    def for_resume(cls, root: Path, params: list[str]) -> "_PriorCells":
        """The prior sweep a resume in sweep root ``root`` reuses cells
        from, every completed cell set aside first (`_sweep_io.set_aside`),
        so the resume reads each from its own entry: no job of the resume
        reads a reused result from a dir another job of it writes, whatever
        order they run in and wherever the grid moved the cell. No entry
        goes while the run is under way (`_sweep_io.clear_displaced`, once
        it has saved its manifest), so every task of a job of several, and
        every cell that reads one, decides from the same entries whenever it
        starts. A cell that cannot be set aside is not reused (it runs
        again), with a warning: its dir may be rewritten before its job
        reads it. Neither is one the prior run completed whose record is
        gone (`_sweep_io.lost_records`), with a warning naming it, unless
        another record names it completed (an earlier run's dir in a reused
        working_dir): it is reused from that one."""
        from ._console import warn_best_effort
        from ._sweep_io import Manifest, is_displaced, lost_records_text, set_aside

        lost: list[tuple[str, str]] = []
        prior = cls.from_manifest(Manifest.from_cell_status(root, params, lost=lost))
        if lost:
            warn_best_effort(
                "resume: "
                + lost_records_text(root, lost)
                + ", so none is reused: each runs again.",
                UserWarning,
                stacklevel=4,  # as the warning below: at run()'s caller
            )
        failed: list[tuple[str, OSError]] = []
        for key in list(prior.completed):
            kept = []
            for where in prior.candidates(key):
                if not is_displaced(where):
                    try:
                        where = set_aside(root, key, where)
                    except OSError as error:
                        failed.append((key, error))
                        continue
                # A dir whose record an earlier resume set aside, and which
                # holds it still, gives that entry again: once is enough.
                if where not in kept:
                    kept.append(where)
            prior.others.pop(key, None)
            if not kept:
                del prior.completed[key]
                continue
            prior.completed[key] = kept[0]
            if len(kept) > 1:
                prior.others[key] = tuple(kept[1:])
        if failed:
            key, error = failed[0]
            warn_best_effort(
                f"resume: {len(failed)} completed cell record(s) could not be set "
                f"aside before the launch (cell {key!r}: {error}), so they are not "
                "reused, and a cell left with none runs again: a job that takes "
                "their dir could rewrite it before theirs reads it.",
                UserWarning,
                stacklevel=4,
            )
        return prior


_MISSING_SWEPT = object()

#: A run() keyword the caller did not pass (`BaseWorkflow._own_run_keywords`).
_NOT_GIVEN = object()

#: The keys Hydra puts at the top of every config it composes: its own
#: `hydra` node. An override `hydra=...` selects that node's options (Hydra
#: reads `hydra` as its config group), so no override sets a task parameter
#: of that name (tests/test_regressions_overrides.py derives this set from a
#: config Hydra composes, so a key a later Hydra adds fails it).
_HYDRA_TOP_LEVEL = frozenset({"hydra"})


def _hydra_top_level_refusal(name: str) -> str:
    """Why a task parameter named ``name``, one of `_HYDRA_TOP_LEVEL`, can
    be given no value."""
    return (
        f"`{name}` is Hydra's own config node, at the top of every config "
        f"Hydra composes: an override `{name}=...` selects its options, so no "
        f"value reaches a task parameter named `{name}`. Rename the task's "
        "parameter."
    )


def _override_texts(overrides, root: Any = None) -> list[str]:
    """A sweep's override strings, read back from its YAML (#351).

    Each is read as before, its interpolations resolved, but for two kinds,
    read as written, unresolved, as the file holds them. One whose
    resolution would call Hydra's ``hydra`` resolver
    (``+out='${hydra:runtime.output_dir}'``, swept or fixed): that resolver
    reads the HydraConfig of the process reading, not the sweep's (a
    ``@hydra.main`` app's own, one an earlier launch left, or none, in a new
    process), so a reading of it would depend on who reads, not on the
    sweep dir (`_reaches_hydra_resolver`, which also follows the values of
    ``root``, the loaded YAML ``overrides`` sits in, that its text reads).
    And a fixed value whose resolution fails: it stopped ``run()`` after
    every cell had completed, and stopped a reload. A sweep's own values (a
    ``choice`` in its ``multirun.yaml``) key the grid's cells, which each
    job resolved for itself, so one that cannot be resolved still raises
    here; a MultiRunMetricsWorkflow reads such a value from its cells
    instead (`_overrides_from_cells`, #353)."""
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError

    raw = OmegaConf.to_container(overrides, resolve=False)
    raw_root = None if root is None else OmegaConf.to_container(root, resolve=False)
    texts = []
    for i, text in enumerate(raw):
        if _reaches_hydra_resolver(str(text), raw_root):
            texts.append(text)
            continue
        try:
            texts.append(overrides[i])
        except InterpolationResolutionError:
            try:
                swept = _override_parser().parse_override(text).is_sweep_override()
            except Exception:  # noqa: BLE001 - one Hydra cannot parse fails as before
                swept = True
            if swept:
                raise
            texts.append(text)
    return texts


def _reaches_hydra_resolver(
    text: str, raw_root: Any = None, _seen: set | None = None
) -> bool:
    """Whether resolving ``text`` would call Hydra's ``hydra`` resolver
    (``${hydra:...}``), which reads the HydraConfig of the process resolving
    it: in ``text`` itself, inside another interpolation's arguments
    (``${oc.select:${hydra:job.num},0}``), or, given ``raw_root`` (a loaded
    YAML's container, unresolved), in a value of it that an interpolation
    of ``text`` reads (``${out}`` where ``out: ${hydra:runtime.output_dir}``),
    however deep. Asked of OmegaConf's own grammar, so an escaped one
    (``\\${hydra:x}``) is text. A resolver or key named by an interpolation
    (``${${x}:y}``), or a relative key (``${.x}``), may lead anywhere, so it
    counts as one. Text the grammar cannot parse holds no interpolation
    OmegaConf resolves."""
    from omegaconf import grammar_parser

    try:
        tree = grammar_parser.parse(text)
    except Exception:  # noqa: BLE001 - not an interpolation OmegaConf resolves
        return False
    seen = set() if _seen is None else _seen
    stack = [tree]
    while stack:
        node = stack.pop()
        kind = type(node).__name__
        if kind == "InterpolationResolverContext":
            name = node.resolverName()
            if name.getText() == "hydra" or "${" in name.getText():
                return True
        elif kind == "InterpolationNodeContext" and raw_root is not None:
            key = node.getText()[2:-1]
            if "${" in key or key.startswith("."):
                return True
            if key not in seen:
                seen.add(key)
                if any(
                    _reaches_hydra_resolver(value, raw_root, seen)
                    for value in _strings_in(_raw_at(raw_root, key))
                ):
                    return True
        stack.extend(getattr(node, "children", None) or [])
    return False


def _raw_at(raw_root: Any, key: str) -> Any:
    """The value at an interpolation's key (``a.b``, ``a[0]``) in a loaded
    YAML's container, as written; None where there is none."""
    node = raw_root
    for part in re.findall(r"[^.\[\]]+", key):
        if isinstance(node, Mapping):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _strings_in(value: Any) -> Iterable[str]:
    """Every string in a container as written: its keys and its values."""
    stack = [value]
    while stack:
        node = stack.pop()
        if isinstance(node, str):
            yield node
        elif isinstance(node, Mapping):
            stack.extend(str(k) for k in node)
            stack.extend(node.values())
        elif isinstance(node, list):
            stack.extend(node)


def _raw_override_texts(overrides) -> list[str]:
    """A sweep's override strings as its YAML holds them, unresolved."""
    from omegaconf import OmegaConf

    return [str(t) for t in OmegaConf.to_container(overrides, resolve=False)]  # type: ignore[union-attr]


def _holds_interpolation(text: str) -> bool:
    """Whether an override's text holds an interpolation, which each job
    resolves for itself (#353)."""
    return "${" in text


_RESOLVER = re.compile(r"\$\{[^{}]*:")


def _holds_resolver(text: str) -> bool:
    """Whether ``text`` holds a resolver interpolation (``${name:...}``, such
    as ``${oc.env:X}``), as distinct from a plain one (``${key}``)."""
    return bool(_RESOLVER.search(text))


def _sets_interpolation(overrides: Any) -> bool:
    """Whether one of a job's own overrides sets a value holding an
    interpolation, which the job resolved for itself (#386). Hydra's sweeper
    escapes one in a job's override text (``+x=$\\{hydra\\:job.num\\}``),
    so each is read through Hydra's parser, as the job reads it; one that
    cannot be read counts as one."""
    for text in overrides or ():
        try:
            value = _override_parser().parse_override(str(text)).value()
        except Exception:  # noqa: BLE001 - not readable: as if it did
            return True
        if _holds_interpolation(str(value)):
            return True
    return False


def _value_key(value: Any) -> str:
    """How a coordinate keys a cell (`combo_key`), for one value."""
    from ._sweep_io import combo_key

    return combo_key({"_": value})


# The value of an interpolated swept param that cannot be keyed (`_unkeyed_value`):
# no grid coordinate equals it, so its dir falls outside the grid.
_UNKEYED = "\x00mushin-unkeyed"


def _restore_tags(value: Any) -> Any:
    """A value as a record or manifest stores it, its tagged NaN or
    infinity restored (a null stays None: a swept None)."""
    from ._sweep_io import _NONFINITE_TAG

    tags = {"inf": float("inf"), "-inf": -float("inf"), "nan": float("nan")}
    if isinstance(value, dict):
        tag = value.get(_NONFINITE_TAG)
        # Only a tag mushin writes (a string): any other value there is a
        # value of the user's, and may not be hashable (#382).
        if set(value) == {_NONFINITE_TAG} and isinstance(tag, str) and tag in tags:
            return tags[tag]
        return {k: _restore_tags(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_restore_tags(v) for v in value]
    return value


def _record_combo(record: Any) -> dict | None:
    """A status record's combo with each value as its job received it, or
    None where the record holds none: its exact form where it keeps one
    (``combo_exact``, `exact_json`: a dict keyed by numbers, whose keys its
    JSON combo holds only as text, so ``{0: 'cat'}`` read ``{'0': 'cat'}``),
    else its combo, NaN and infinities restored either way. An exact form
    that is not the combo's (a record edited by hand) is not taken: the
    combo is what every reader keys the cell by."""
    from ._sweep_io import _json_normalize, restore_exact

    combo = record.get("combo") if isinstance(record, dict) else None
    if not isinstance(combo, dict):
        return None
    exact = record.get("combo_exact")
    if isinstance(exact, dict):
        restored = restore_exact(exact)
        if _json_normalize(restored, tag_nan=True) == combo:
            return restored
    return {k: _restore_tags(v) for k, v in combo.items()}


def _as_recorded_value(value: Any) -> Any:
    """A swept value a job received as its status record gives it back
    (`_record_combo` of what `write_cell_status` writes): a value JSON holds
    as itself unchanged, any other as its JSON form (an Enum's member as
    its text, ``'Color.RED'``, an ``IntEnum``'s as its int), which is all a
    reload has of it. ``_NOT_TAKEN`` as it is."""
    from ._sweep_io import exact_json, restore_exact

    if value is _NOT_TAKEN:
        return value
    return restore_exact(json.loads(json.dumps(exact_json(value))))


def _tag_nan(value: Any) -> Any:
    """A coordinate or fixed value as the manifest keeps it: each NaN in it
    tagged, inside a list or dict too, as a null would read back as None
    (`_restore_tags`)."""
    from ._sweep_io import _NONFINITE_TAG

    if isinstance(value, float) and value != value:
        return {_NONFINITE_TAG: "nan"}
    if isinstance(value, dict):
        return {k: _tag_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_tag_nan(v) for v in value]
    return value


def _interpolation_spans(text: str) -> list[str]:
    """The top-level interpolations in an override's text (a nested
    ``${a:${b}}`` is one)."""
    try:
        from omegaconf import grammar_parser

        tree = grammar_parser.parse(text)
    except Exception:  # noqa: BLE001 - none found
        return []
    spans: list[str] = []

    def walk(node) -> None:
        if type(node).__name__ == "InterpolationContext":
            spans.append(node.getText())
            return
        for child in getattr(node, "children", None) or []:
            walk(child)

    walk(tree)
    return spans


def _read_override(loaded, i: int, text: str, parse, name: str, raw_root: Any):
    """The driver's reading of override ``i`` of a sweep's YAML (as main
    reads it: resolved there, then parsed). Where it cannot be read whole,
    each interpolation that cannot be resolved there is read as written, so
    its siblings read as main would read them; an element that still holds
    an interpolation reads as None (a swept override: a list, an element
    None where unread; a fixed one: its value or None). An interpolation
    that would call the ``hydra`` resolver is never resolved here
    (`_reaches_hydra_resolver`, with ``raw_root``, ``loaded``'s container
    unresolved): it reads the reader's HydraConfig, not the sweep's."""
    import copy

    task = loaded.hydra.overrides.task
    try:
        if _reaches_hydra_resolver(text, raw_root):
            raise _ReadBySpan
        value = parse([task[i]])[name]
    except Exception:  # noqa: BLE001 - read it span by span
        escaped = text
        for span in dict.fromkeys(_interpolation_spans(text)):
            if _reaches_hydra_resolver(span, raw_root):
                escaped = escaped.replace(span, "\\" + span)
                continue
            probe = copy.deepcopy(loaded)
            probe.hydra.overrides.task[i] = span
            try:
                probe.hydra.overrides.task[i]  # resolves it
            except Exception:  # noqa: BLE001 - read as written
                escaped = escaped.replace(span, "\\" + span)
        probe = copy.deepcopy(loaded)
        probe.hydra.overrides.task[i] = escaped
        try:
            value = parse([probe.hydra.overrides.task[i]])[name]
        except Exception:  # noqa: BLE001 - not readable here at all
            return None
    if isinstance(value, multirun):
        return [None if _holds_interpolation(str(v)) else v for v in value]
    return None if _holds_interpolation(str(value)) else value


class _ReadBySpan(Exception):
    """`_read_override`'s signal to read an override span by span."""


def _same_element(a: Any, b: Any) -> bool:
    """Whether two parsed override values are the same element: equal and
    of one type throughout (``1`` is not ``True``), a NaN equal to a NaN,
    inside a list or dict too."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float) and a != a:
        return b != b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(map(_same_element, a, b))
    if isinstance(a, dict):
        # Each key matched by this rule too: ``True`` and ``1`` are one key
        # to a dict, and two NaN keys are two.
        if len(a) != len(b):
            return False
        rest = list(b.items())
        for key, value in a.items():
            for j, (other, its) in enumerate(rest):
                if _same_element(key, other):
                    if not _same_element(value, its):
                        return False
                    del rest[j]
                    break
            else:
                return False
        return True
    return a == b


def _round_trips(value: Any) -> bool:
    """Whether ``value`` reads back from the manifest as itself. JSON keeps
    a dict's keys only as text, so ``{1: "a"}`` would read back as
    ``{"1": "a"}``: such a value is not saved, and is read again instead
    (a NaN is tagged, `_tag_nan`)."""
    import json

    from ._sweep_io import _json_normalize

    try:
        text = json.dumps(_json_normalize(_tag_nan(value)))
        return _same_element(_restore_tags(json.loads(text)), value)
    except Exception:  # noqa: BLE001 - not saved: read again instead
        return False


def _index_of(elements: list, value: Any) -> int | None:
    """The index of the element of an axis that a job's own override gave
    it, or None."""
    for j, element in enumerate(elements):
        if _same_element(element, value):
            return j
    return None


def _not_metrics(result: Any) -> str:
    """Why ``result``, which a task returned, is not its metrics: a task
    returns a Mapping of metric names to values, or None for none."""
    shown = repr(result)
    if len(shown) > 80:
        shown = shown[:77] + "..."
    return (
        f"The task returned a {type(result).__name__} ({shown}), which run() "
        "cannot record: a task returns a dict of metric names to numbers, "
        "such as {'score': 0.9}, or None when it records none. Return one "
        "number as {'score': value}, and convert a pandas Series with "
        ".to_dict()."
    )


def _as_metrics(result: Mapping) -> dict:
    """A task's Mapping result as the dict its metrics file holds: a
    DictConfig with its interpolations resolved, any other Mapping by its
    items (a nested one is written as a dict too, `_json_normalize`)."""
    from omegaconf import OmegaConf

    if OmegaConf.is_config(result):
        return OmegaConf.to_container(result, resolve=True)  # type: ignore[return-value]
    return dict(result)


def _tasks_per_cell(launcher_config) -> int:
    """How many tasks a submitit launcher config gives each cell's job:
    ``tasks_per_node`` times ``nodes``, each 1 when absent or unreadable."""

    def count(name: str) -> int:
        try:
            return max(int(launcher_config.get(name, 1)), 1)
        except (TypeError, ValueError):
            return 1

    return count("tasks_per_node") * count("nodes")


def _read_swept_value(cfg, name: str):
    """Read swept param ``name`` from a job config. A literal flat key wins;
    otherwise ``name`` is treated as a nested config *path* (``model.width``),
    which a plain ``cfg[name]`` subscription would reject."""
    try:
        return cfg[name]
    except Exception:  # noqa: BLE001 - fall through to path lookup
        from omegaconf import OmegaConf

        val = OmegaConf.select(cfg, name, default=_MISSING_SWEPT)
        if val is _MISSING_SWEPT:
            raise KeyError(
                f"swept override {name!r} not found in the job config, neither "
                "as a literal key nor as a nested path"
            ) from None
        return val


def _current_group_choice(name: str) -> str | None:
    """The Hydra config-group option chosen for ``name`` in the current job
    (from ``runtime.choices``), or None when ``name`` is not a group axis or
    no Hydra context is active."""
    job = job_context()
    choices = None if job is None else job.choices
    if choices is not None and choices.get(name) is not None:
        return str(choices[name])
    return None


def _swept_combo(
    cfg,
    names,
    choice_of: Callable[[str], str | None],
    sanitize: Callable[[Any], Any],
    as_written: set[str] | None = None,
    job_hydra: Any = None,
) -> dict:
    """The sanitized swept-parameter combination of the job config ``cfg``.

    Values are unwrapped (0-d scalars), converted out of OmegaConf containers,
    and passed through ``sanitize`` (a workflow's
    `_sanitize_coordinate_for_xarray`), so they key identically to the
    (already-sanitized) coordinate values `to_xarray` builds the grid from.
    Swept names may be nested config paths
    (``model.width``). A config-GROUP axis (model=small,big) keys by its
    chosen option name, ``choice_of(name)``, not by what the config holds at
    the group's key: inside a job Hydra records the choice in
    runtime.choices, and a job loaded from disk records it in its sidecar or
    hydra.yaml. Whatever the key holds: the composed option, nothing at all
    (an option stored in another package, ``_global_`` or ``opt``, which
    raised KeyError inside every job, so no cell ran), or a value an option
    or the task config wrote there, the same for every option (the base
    config's ``speed: 0``), which keyed every cell alike, one result kept.
    Any other node is read with its interpolations resolved. Given
    ``as_written``, a set, a reader outside the job (the driver, a reload)
    reads a node it cannot resolve as written instead, and adds its name to
    the set (`_node_as_read`), against the job's own HydraConfig as its
    snapshot records it (``job_hydra``), else against none."""
    from omegaconf import OmegaConf

    combo = {}
    for n in names:
        # Only a config group has a choice: Hydra reads an override of a
        # group's name as choosing one of its options, never as a value.
        choice = choice_of(n)
        if choice is not None:
            combo[n] = sanitize(choice)
            continue
        val = _read_swept_value(cfg, n)
        if OmegaConf.is_config(val):
            if as_written is None:
                val = OmegaConf.to_container(val, resolve=True)
            else:
                val, unresolved = _node_as_read(cfg, n, job_hydra)
                if unresolved:
                    as_written.add(n)
        combo[n] = sanitize(_unwrap_scalar(val))
    return combo


def _node_as_read(cfg, name: str, job_hydra: Any = None) -> tuple[Any, bool]:
    """Node ``name`` of the job config ``cfg`` (`_read_swept_value`), as a
    container, its interpolations resolved, and False; but as written,
    unresolved, and True, where resolving it raises OmegaConf's
    InterpolationResolutionError. The
    driver cannot resolve what reads Hydra's ``hydra`` resolver (``root_dir:
    ${hydra:runtime.output_dir}`` in the default a swept dict merges into,
    directly or through ``${oc.select:paths.out,/tmp}``), which reads the
    HydraConfig of the process reading, not the job's: there is none in the
    driver, which reads such a node of a cell `sample=` left out or a resume
    reused (its task, which resolves its config in place, never ran here),
    or of any cell of a reload, and resolving it raised "HydraConfig was not
    set" out of `run()` and `to_xarray`. The job itself resolves it, under
    its own HydraConfig, and records the value it received, which such a
    reader then takes from the job's record. Tried rather than predicted:
    a prediction missed a route through a resolver's argument and read a
    relative ``${.x}`` as written, which the driver resolves (round 18, R2,
    R6). Tried as the job reads it (`_hydra.read_as_job`), never against
    the HydraConfig the process holds, which is not the job's (a
    ``@hydra.main`` app's own, inside its body), and resolving against it
    named such a cell by the app's output dir (#450): against none, so a
    ``${hydra:...}`` fails to resolve; given ``job_hydra``, the job's
    ``hydra.yaml`` as its snapshot records it
    (`_hydra_yaml.load_hydra_record`), against the job's own, so the node
    reads as the job received it: for a reload of a job whose record of
    the value is lost, which only its snapshot can then say (#465); a
    string of it that writes a container out as its text, as the job wrote
    it (`_hydra.as_job_wrote`). As written, it is read from ``cfg`` itself,
    whose text names Hydra's resolver."""
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError

    with read_as_job(cfg, job_hydra) as job:
        try:
            value = OmegaConf.to_container(_read_swept_value(job, name), resolve=True)
            return as_job_wrote(value), False
        except InterpolationResolutionError:
            pass
    return OmegaConf.to_container(_read_swept_value(cfg, name), resolve=False), True


def _current_job_fields() -> tuple[int | None, dict | None]:
    """The current Hydra job's number and ``runtime.choices``, as its
    hydra.yaml records them, each None when unknown: outside a Hydra job (a
    task called directly), in a single run (whose job has no number), or when
    Hydra records no choices. The number alone still drives ``sample=``; the
    status sidecar records the two only together."""
    job = job_context()
    num = None if job is None else job.num
    if num is None:
        return None, None
    return num, job.choices


def _names_a_cell(record: Any) -> bool:
    """Whether a cell's status ``record`` names its cell (a combo)."""
    return isinstance(record, dict) and isinstance(record.get("combo"), dict)


def _holds_a_cell(cell_dir, output_subdir: Any) -> bool:
    """Whether a reload reads a cell from ``cell_dir`` (one of
    `_sweep_io.cell_dirs`): it holds a Hydra snapshot (``output_subdir``),
    or a status record that names a cell, read by that record where the
    snapshot is lost or was never written (#465)."""
    from ._resume import read_cell_status

    if output_subdir is not None and (Path(cell_dir) / str(output_subdir)).is_dir():
        return True
    return _names_a_cell(read_cell_status(cell_dir))


def _read_by_record(cell_dir, hydra_yaml, latest_run: str | None = None) -> bool:
    """Whether a reload reads ``cell_dir``'s cell by its status record for
    want of its snapshot (#465): the record names a cell and stands
    (`_sweep_io.judge_record`) beside the dir's ``hydra_yaml``, or alone
    where that file is not there (None: ``hydra.output_subdir=null``).
    ``latest_run`` is the run the sweep's multirun.yaml names. A dir whose
    config is lost with no such record names no cell it can be read by."""
    from ._sweep_io import judge_record

    snapshot = None
    if hydra_yaml is not None and Path(hydra_yaml).is_file():
        snapshot = Path(hydra_yaml)
    judged = judge_record(cell_dir, snapshot, latest_run=latest_run)
    return judged.stands and _names_a_cell(judged.record)


def _current_job_overrides() -> list[str] | None:
    """The current Hydra job's own overrides (`JobContext.overrides`), or
    None outside a Hydra job: its records carry them (`write_cell_status`)."""
    job = job_context()
    return None if job is None else job.overrides


def _current_job_id() -> str | None:
    """The current Hydra job's ``job.id``, or None outside a Hydra job. A
    submitit launcher sets it to the scheduler's job id (an array task's is
    ``<array>_<task>``); other launchers set an id of their own."""
    job = job_context()
    return None if job is None else job.id


def _submitit_job_record(job_id: str | None) -> dict | None:
    """The submitit job this process runs, for its cell's records (#345):
    its id, its log folder (each task's ``<id>_<task>_log.out`` and
    ``.err``), its host and, on SLURM, its partition. None outside a
    submitit job, and in one whose id is not ``job_id``, Hydra's
    ``job.id``: a driver started inside an sbatch job sees that job's
    environment, which is not a cell's. submitit is read from
    ``sys.modules``, never imported: a submitit job has it loaded."""
    if job_id is None or not os.environ.get("SUBMITIT_EXECUTOR"):
        return None
    submitit = sys.modules.get("submitit")
    if submitit is None:
        return None
    try:
        env = submitit.JobEnvironment()
        if str(env.job_id) != job_id:
            return None
        entry = {
            "job_id": job_id,
            "logs": str(env.paths.folder),
            "host": str(env.hostname),
        }
    except Exception:  # noqa: BLE001 - the record names no job
        return None
    partition = os.environ.get("SLURM_JOB_PARTITION")
    if partition:
        entry["partition"] = partition
    return entry


# What to `pip install` per Hydra launcher name, for the missing-plugin install
# hint. The submitit launchers come with mushin's `slurm` extra, which also
# holds the plugin's floor (#344); quoted, as a shell needs `[...]` to be.
_LAUNCHER_PLUGINS: dict[str, str] = {
    "joblib": "hydra-joblib-launcher",
    "submitit_slurm": '"mushin-py[slurm]"',
    "submitit_local": '"mushin-py[slurm]"',
    "ray": "hydra-ray-launcher",
    "ray_aws": "hydra-ray-launcher",
    "rq": "hydra-rq-launcher",
}


def _with_launcher_hint(error: Exception, launcher: str | None) -> Exception | None:
    """``error`` amended with the pip install hint when it is Hydra's error
    for a ``launcher`` plugin that is not installed, else None.

    A missing launcher plugin is the FIRST error every cluster user hits;
    Hydra's raw message lists options but never names the pip package. Both
    places Hydra composes the sweep's config raise it: ``launch``, and the
    check on swept strings before it (#319)."""
    from hydra.errors import MissingConfigException

    if not (
        isinstance(error, MissingConfigException)
        and launcher is not None
        and f"hydra/launcher/{launcher}" in str(error)
    ):
        return None
    # mushin's own submitit launchers come with the plugin's extra.
    plain = {v: k for k, v in _MUSHIN_SUBMITIT.items()}.get(launcher, launcher)
    pkg = _LAUNCHER_PLUGINS.get(plain)
    hint = (
        f"pip install {pkg}"
        if pkg
        else f"install the Hydra launcher plugin providing {launcher!r}"
    )
    return MissingConfigException(
        f"{error}\n\nThe {launcher!r} launcher comes from a Hydra "
        f"plugin that is not installed here: `{hint}` and re-run.",
        getattr(error, "missing_cfg_file", None),
    )


def _kept_fingerprint(cell_dir, combo) -> dict:
    """For the record of a cell that runs no attempt (one ``sample=`` leaves
    out, or past the wall-clock budget): the prior record's fingerprint, when
    that record is this cell's, so a later run under the config that left its
    checkpoints is still handed them (#391); else nothing, and the record
    takes this run's. The fingerprint includes whether the prior record has
    a format (``legacy`` when it has none, `_resume.write_cell_status`): one
    that has none may be from before mushin took fingerprints, and the
    checkpoints it left go on to a later run as they would have from it."""
    from ._resume import read_cell_status, record_format, same_cell

    prior = read_cell_status(cell_dir) or {}
    if not same_cell(prior.get("combo"), combo):
        return {}
    return {
        "config_hash": prior.get("config_hash"),
        "code_hash": prior.get("code_hash"),
        "legacy": record_format(prior) is None,
    }


def _group_choices_of_job(job) -> dict | None:
    """``runtime.choices`` recorded in a job's hydra config, or None."""
    from ._hydra_yaml import hydra_choices

    try:
        hydra = job.hydra_cfg.hydra
    except Exception:  # noqa: BLE001 - jobs loaded without hydra_cfg
        return None
    return hydra_choices(hydra)


# The submitit plugin's launcher names, and mushin's launchers that run in
# their place (`hydra_plugins/mushin_submitit/launcher.py`, #345).
_MUSHIN_SUBMITIT = {
    "submitit_slurm": "mushin_submitit_slurm",
    "submitit_local": "mushin_submitit_local",
}


def _launcher_config_overrides(launcher_config: Mapping[str, Any]) -> list[str]:
    """The ``hydra.launcher.*`` overrides for ``run()``'s ``launcher_config``,
    so callers never hand-roll them: values serialized like sweep elements
    (numbers and booleans bare, strings quoted so a ``,`` or ``=`` inside one
    cannot re-split it)."""
    overrides = []
    for k, v in launcher_config.items():
        value = _to_override_element(v)
        if not isinstance(v, Mapping):
            overrides.append(f"hydra.launcher.{k}={value}")
            continue
        # A plain override merges a mapping into the field's node, which is
        # struct, so a key the node lacks failed the launch: each of
        # `additional_parameters`' (its default is empty). `++` merges any
        # key, but would also add a field the launcher lacks, which some
        # launchers ignore (joblib's): the plain override of an empty mapping
        # first merges nothing and refuses such a field with Hydra's error.
        overrides.append(f"hydra.launcher.{k}={{}}")
        overrides.append(f"++hydra.launcher.{k}={value}")
    return overrides


def _route_to_mushin_launchers(overrides: list[str]) -> list[str]:
    """``overrides`` with the submitit plugin's launcher choice swapped for
    mushin's launcher of the same kind, which waits on every job and returns a
    job that ended without a result as a failed cell (#345). ``launcher=``
    and a raw ``hydra/launcher=`` override are routed alike. A launcher a
    config's defaults list chooses is not: seeing it would take composing
    the config for every sweep. Unchanged when mushin's launchers are not
    there to run (no `slurm` extra), so Hydra reports the name the user
    wrote, with the install hint."""
    routed = []
    for o in overrides:
        key, sep, name = o.partition("=")
        name = name.strip()  # Hydra reads `hydra/launcher= submitit_slurm` too
        if sep and key.lstrip("+") == "hydra/launcher" and name in _MUSHIN_SUBMITIT:
            if not _mushin_launchers_available():
                return overrides
            o = f"{key}={_MUSHIN_SUBMITIT[name]}"
        routed.append(o)
    return routed


def _override_choice(override: str) -> tuple[str, str]:
    """An override's key, without its ``+``/``~`` prefix and its
    ``@package``, and the value it is given, as written (empty for a
    deletion)."""
    key, _, value = override.partition("=")
    return key.strip().lstrip("+~").partition("@")[0], value.strip()


def _without_launcher(overrides: list[str]) -> list[str]:
    """``overrides`` without the launcher's: its choice (``launcher=`` or a
    raw ``hydra/launcher=``) and its fields (``hydra.launcher.*``,
    ``launcher_config=``'s). A launcher's config sits under
    ``hydra.launcher`` and types no task field, so the duplicate guard
    composes without it, and a dry run previews where the launcher's
    plugin is not installed, as a launch run there fails with Hydra's
    install hint (round 14, M6)."""
    kept = []
    for o in overrides:
        key, _ = _override_choice(o)
        if key in ("hydra/launcher", "hydra.launcher") or key.startswith(
            "hydra.launcher."
        ):
            continue
        kept.append(o)
    return kept


def _record_dead_cell(
    ret: JobReturn,
    dead: _DeadJob,
    *,
    combo: dict | None,
    status: str,
    on_error: str,
    prior: dict,
    run_id: str | None,
    launched: dict,
    keep_metrics: bool = False,
) -> None:
    """Record in its cell that the cell's job ended without a result (#345).

    ``ret`` is the job as mushin's submitit launcher composed it in the
    driver, and ``prior`` the cell's record as the runner found it:
    'running', or none (the job died before the runner wrote anything,
    perhaps before Hydra made the cell's dir), or the job's own completed
    record when it cannot stand for the job's result (#406).
    ``launched`` is the record's ``attempt``, ``config_hash`` and
    ``code_hash``, and for a skipped cell ``legacy``
    (`_TaskRunner._launched_attempt`): those the job's runner would have
    written for the attempt the run launched, whatever it got to write
    before it died.

    The cell gets the ``status`` the runner would have recorded: 'skipped'
    for a cell ``sample=`` left out, else 'failed', as for a task that
    raised, with this run's ``run_id`` and the job's id. A cell without
    Hydra's ``.hydra/`` snapshot of this run's job (none, or an earlier
    run's in a reused dir, which names another run or none) gets the one
    ``run_job`` would have written, so a reload finds this job's config
    beside its record. A metrics file a prior attempt left is removed,
    unless ``keep_metrics`` (another job's, in a dir two cells share), as
    is a provenance record where ``prior`` is not this run's (the job never
    started, so the record is an earlier run's). A failed cell under
    ``on_error="nan"`` gets mushin_error.txt: the line naming this run
    (`_sweep_io.error_file_text`), the one-line summary, which names the
    job's log, then submitit's message (under ``"raise"`` the raised error
    carries submitit's message alone).

    The record is written first: it is what a reload, a resume and a later
    run read, and over the job's own completed record (#406) it must say
    failed even when what follows fails, or a kill stops it. The snapshot,
    the metrics file's removal and the error file follow. A record older than
    the snapshot still stands, since both name this run
    (`record_of_another_run`). The run records the failure through the job's
    return whatever happens here; what could not be written or removed is
    warned about (`_warn_unrecorded_failure`), naming the files to delete
    before resuming. Never raises."""
    from omegaconf import OmegaConf

    from ._resume import STATUS_FILE, write_cell_status
    from ._sweep_io import METRICS_FILE, PROVENANCE_FILE, remove_sidecar

    try:
        cell_dir = _job_dir(ret)
    except Exception as error:  # noqa: BLE001 - no dir to record in; warned
        _warn_unrecorded_failure(None, [], error)
        return
    try:
        hydra = ret.hydra_cfg.hydra
        job_id = _job_id_or_none(OmegaConf.select(hydra, "job.id"))
        num = hydra.job.num
    except Exception:  # noqa: BLE001 - a record without them is judged by its combo
        job_id = num = None
    # The job's own overrides, which place its cell when its snapshot is
    # lost (#465); a record without them is placed by its combo.
    overrides = getattr(ret, "overrides", None)
    overrides = None if overrides is None else list(overrides)
    stays: list[Path] = []
    errors: list[BaseException] = []
    try:
        # The job's id and log folder, from the launcher; its host and
        # partition only from the cell's own record of this job, written
        # once its runner started, whose entry is this job's: a cell the job
        # reused names the job that computed it (#345).
        entry = dict(dead.job) if isinstance(dead.job, dict) else {}
        carried = prior.get("submitit")
        if (
            isinstance(carried, dict)
            and run_id is not None
            and prior.get("run_id") == run_id
            and prior.get("job_id") == job_id
            and carried.get("job_id") == job_id
        ):
            entry.update({k: carried[k] for k in ("host", "partition") if k in carried})
        # Creates the cell's dir if Hydra had not (no `output_subdir`, or
        # the job died before Hydra made it).
        write_cell_status(
            cell_dir,
            status=status,
            # This sweep's combo (None: it could not be computed); a prior
            # record's may be an earlier sweep's.
            combo=prior.get("combo", {}) if combo is None else combo,
            attempt=launched["attempt"],
            config_hash=launched["config_hash"],
            code_hash=launched["code_hash"],
            legacy=launched.get("legacy", False),
            job_num=num,
            choices=_group_choices_of_job(ret),
            run_id=run_id,
            job_id=job_id,
            submitit=entry or None,
            overrides=overrides,
        )
    except Exception as error:  # noqa: BLE001 - the job's return fails the cell; warned
        errors.append(error)
        # Whatever record is there (an earlier run's, a 'running' one, or
        # the job's own completed one) stands.
        stays.append(cell_dir / STATUS_FILE)
    notes: list[str] = []
    try:
        _write_run_snapshot(ret, cell_dir, run_id)
    except Exception as error:  # noqa: BLE001 - the record says the end; warned
        errors.append(error)
        notes.append(
            "this run's .hydra snapshot was not written, so a reload may not "
            "find the cell, or read it under an earlier run's config"
        )
    # Whatever happened above: a metrics file that stays beside a record
    # that is not this job's success reads as one.
    if not keep_metrics and not remove_sidecar(cell_dir / METRICS_FILE):
        stays.append(cell_dir / METRICS_FILE)
    # A provenance record is this job's once its runner wrote this run's
    # 'running' (which removed an earlier run's, `_TaskRunner.__call__`);
    # one in a dir the job never recorded in is an earlier run's, which
    # `wf.provenance` would take for this run's. Nothing reads it as the
    # cell's result, so one that cannot be removed is not warned about.
    if not keep_metrics and run_id is not None and prior.get("run_id") != run_id:
        remove_sidecar(cell_dir / PROVENANCE_FILE)
    if status == "failed" and on_error == "nan":
        try:
            # UTF-8 whatever the locale: the error stream is the job's output.
            from ._sweep_io import ERROR_FILE, error_file_text

            # Its first line names the run: a late job of another run can
            # write the file too, and only its own word says whose it is.
            (cell_dir / ERROR_FILE).write_text(
                error_file_text(run_id, f"{dead.summary}\n\n{dead.exception}\n"),
                encoding="utf-8",
                errors="backslashreplace",
                # Written as it is: the same bytes on every platform, and a
                # message's own "\n" or "\r" kept (text mode wrote "\r\n"
                # for each "\n" on Windows, the message's included).
                newline="",
            )
        except Exception as error:  # noqa: BLE001 - the error's text only; warned
            errors.append(error)
            notes.append("its error file (mushin_error.txt) was not written")
    if stays or notes:
        _warn_unrecorded_failure(cell_dir, stays, errors[0] if errors else None, notes)


def _warn_unrecorded_failure(
    cell_dir: Path | None,
    stays: list[Path],
    error: BaseException | None,
    notes: list[str] | tuple = (),
) -> None:
    """Warn that the end the run gave a cell whose job failed or died could
    not all be recorded in its dir: ``stays`` are the files left that a
    reload, a resume or a later run with the same ``cache_dir`` would read
    as the cell's success (to delete), ``notes`` what else was not written,
    and ``error`` the first failure. ``cell_dir`` None: the dir could not be
    found, so nothing was written. The run fails the cell either way; a
    filter that turns this into an error must not fail the launch that is
    gathering its jobs' results, so `warn_best_effort` logs it then."""
    from ._console import warn_best_effort

    why = "" if error is None else f" ({type(error).__name__}: {error})"
    if cell_dir is None:
        warn_best_effort(
            f"mushin could not find the dir of a cell whose job failed{why}, "
            "so it recorded nothing there; the run fails the cell, but a "
            "reload or a resume reads whatever record an earlier run left in "
            "that dir.",
            UserWarning,
            stacklevel=3,
        )
        return
    parts = list(notes)
    if stays:
        listed = ", ".join(repr(str(p)) for p in stays)
        parts.insert(
            0,
            f"its dir keeps {listed}, which a reload, a resume or a later run "
            "with this cache_dir may take for the cell's result: delete them "
            "before reloading or resuming",
        )
    warn_best_effort(
        f"mushin could not record the failure of cell {str(cell_dir)!r}{why}; "
        f"the run fails the cell, but {'; '.join(parts)}.",
        UserWarning,
        stacklevel=3,
    )


def _covers(deps: Any, prior: Any) -> bool:
    """Whether a project-code record ``deps`` names every file ``prior``
    does: the driver's can lack one only the jobs can import (#345). A
    record of another shape names none (`changed_project_code` then finds
    the two incomparable)."""

    def files(record: Any) -> set:
        code = record.get("code") if isinstance(record, dict) else None
        return set(code) if isinstance(code, dict) else set()

    return files(prior) <= files(deps)


# An interpolation that reads the environment: ``${oc.env:...}``, OmegaConf's
# older ``${env:...}``, spaced as OmegaConf allows.
_ENV_READ = re.compile(r"\$\{\s*(?:oc\.)?env\s*:")


def _reads_environment(ret: JobReturn) -> bool:
    """Whether a job's config may resolve differently in its own process:
    it, or a variable ``hydra.job.env_set`` sets for the job, reads the
    environment (``${oc.env:...}``, OmegaConf's older ``${env:...}``,
    spaced as OmegaConf allows), which the job's may hold differently (a
    scheduler's variables). Setting variables to fixed values changes
    nothing the driver cannot apply itself (`settle_in_driver`). A custom
    resolver that reads ``os.environ`` is not seen."""
    from omegaconf import OmegaConf

    def reads(node: Any) -> bool:
        if isinstance(node, str):
            return _ENV_READ.search(node) is not None
        if isinstance(node, Mapping):
            return any(reads(v) for v in node.values())
        if isinstance(node, (list, tuple)):
            return any(reads(v) for v in node)
        return False

    try:
        hydra_cfg = getattr(ret, "hydra_cfg", None)
        env_set = (
            OmegaConf.select(hydra_cfg, "hydra.job.env_set")
            if hydra_cfg is not None
            else None
        )
        return reads(OmegaConf.to_container(ret.cfg, resolve=False)) or (
            env_set is not None
            and reads(OmegaConf.to_container(env_set, resolve=False))
        )
    except Exception:  # noqa: BLE001 - not examinable: as if it did
        return True


def _task_rank() -> int:
    """This process's rank among the tasks of an external multi-rank launch
    (`_TaskRunner._multi_rank_world`): ``SLURM_PROCID`` (SLURM), submitit's
    local ``SUBMITIT_LOCAL_GLOBALID``, or torchrun's ``RANK``; 0 when it is
    not one of several. Raises ValueError for a rank variable of such a
    launch that is not an integer >= 0, as `seed_everything_per_rank` does:
    every task would take itself for the first, or none would."""
    import os

    def count(name: str) -> int:
        try:
            return int(os.environ.get(name, ""))
        except ValueError:
            return 0

    if count("SLURM_NTASKS") > 1 and "SLURM_PROCID" in os.environ:
        name = "SLURM_PROCID"
    elif count("SUBMITIT_LOCAL_NTASKS") > 1 and "SUBMITIT_LOCAL_GLOBALID" in os.environ:
        name = "SUBMITIT_LOCAL_GLOBALID"
    elif count("WORLD_SIZE") > 1 and "RANK" in os.environ:
        name = "RANK"
    elif count("WORLD_SIZE") > 1 and "SLURM_PROCID" in os.environ:
        name = "SLURM_PROCID"
    else:
        return 0
    raw = os.environ[name]
    try:
        rank = int(raw)
    except ValueError:
        rank = -1
    if rank < 0:
        raise ValueError(
            f"{name}={raw!r} is not an integer rank: in a job of several tasks, "
            "mushin's runner reads it to know which task records the cell"
        )
    return rank


def _no_record(*args: Any, **kwargs: Any) -> None:
    """The status writer of a task other than its job's first: in a job of
    several tasks only the first records the cell (`_TaskRunner.__call__`)."""


def _config_hash_in_driver(ret: JobReturn) -> str | None:
    """The fingerprint a job computes for its config, computed in the driver
    from the config mushin's launcher composed for it, under the variables
    Hydra sets for the job (``hydra.job.env_set``), as `settle_in_driver`
    computes it; called, as that is, with HydraConfig set to the job's
    config. None when the driver cannot compute it as the job would: the
    config reads the environment (`_reads_environment`), its variables do not
    resolve or cannot be set here, or the config does not resolve."""
    from hydra.core.utils import env_override
    from omegaconf import OmegaConf
    from omegaconf.errors import OmegaConfBaseException

    from ._resume import resolved_config, resolved_config_hash

    if _reads_environment(ret):
        return None
    try:
        env_set = OmegaConf.select(ret.hydra_cfg, "hydra.job.env_set", default=None)
        with env_override(dict(env_set or {})):
            return resolved_config_hash(resolved_config(ret.cfg))
    # A variable that does not resolve (OmegaConf's errors), or a value the
    # environment refuses (not a string, or one holding a NUL): the job is
    # where such a config resolves.
    except (OmegaConfBaseException, TypeError, ValueError):
        return None


def _write_run_snapshot(ret: JobReturn, cell_dir: Path, run_id: str | None) -> None:
    """Write Hydra's ``.hydra/`` snapshot of a job mushin composed in the
    driver into ``cell_dir``, unless the one there already names this run
    (``run_id``): an earlier run's, in a reused dir, names another run (or
    none, from before runs were named), and a reload judges the dir's record
    by the run its snapshot names. Raises; each caller keeps its own guard."""
    from ._resume import snapshot_run_stamp

    existing = snapshot_path(
        cell_dir, SNAPSHOT_HYDRA, ret.hydra_cfg.hydra.output_subdir
    )
    if existing is None:
        return
    _write_hydra_snapshot(ret, cell_dir, replace=snapshot_run_stamp(existing) != run_id)


def _write_hydra_snapshot(ret: JobReturn, cell_dir: Path, *, replace: bool) -> None:
    """The ``.hydra/`` snapshot Hydra's ``run_job`` writes for a job (its
    config, its Hydra config and its overrides, unresolved), for a job mushin
    composed in the driver; none when the run keeps none. An existing one is
    kept unless ``replace``."""
    from omegaconf import OmegaConf

    snapshot = snapshot_path(cell_dir, output_subdir=ret.hydra_cfg.hydra.output_subdir)
    if snapshot is None:
        return
    if not replace and (snapshot / SNAPSHOT_HYDRA).exists():
        return
    snapshot.mkdir(parents=True, exist_ok=True)
    for name, node in (
        (SNAPSHOT_CONFIG, ret.cfg),
        (SNAPSHOT_HYDRA, ret.hydra_cfg),
        (SNAPSHOT_OVERRIDES, OmegaConf.create(list(ret.overrides))),
    ):
        (snapshot / name).write_text(OmegaConf.to_yaml(node), encoding="utf-8")


def _job_id_or_none(value: Any) -> str | None:
    """A Hydra ``job.id`` worth recording: a non-empty string."""
    return value if isinstance(value, str) and value else None


def _mushin_launchers_available() -> bool:
    try:
        from hydra_plugins.mushin_submitit import launcher
    except ImportError:
        return False
    return getattr(launcher, "MushinSlurmLauncher", None) is not None


# Prefix of the file, in the sweep root, through which a parallel launcher's
# workers share a run's `max_total_seconds` start; the run's
# `_TaskRunner.budget_id` completes the name. Hidden: it means nothing once its
# run is over.
_BUDGET_START_PREFIX = ".mushin_budget_start."

# The start record is self-validating: its creator writes `repr(start)` and a
# newline in one write, so a record that ends with the newline is complete.
# The file is named by the run's uuid, so only this run wrote it, and a
# complete record is trusted when it parses as finite and falls inside this
# range: after 2020-01-01 UTC and no more than a day ahead of the reader's
# clock, which only rejects a value no clock could have produced. The file's
# mtime is no check on it: on NFS the mtime comes from the server's clock, and
# the server's skew would become a budget error. (Publishing the record with
# `os.link` from a temp file would close the incomplete-read window instead,
# but hard links fail on FAT and many SMB shares, and an NFS link whose reply
# is lost can report EEXIST to the process that made it.)
_BUDGET_START_FLOOR = 1577836800.0
_BUDGET_START_LEAD_S = 86400.0

# How many times a reader reads an incomplete start record (its creator
# between the create and the write), 2 ms apart, before the mtime stands in.
_BUDGET_START_READS = 5

# This process's monotonic deadline per run (`budget_id`), for the runner
# run() built and for every copy a parallel launcher unpickles: joblib
# unpickles a fresh copy for every job inside the same worker process, so a
# deadline kept on the copy would restart with each job. loky keeps its
# workers across run() calls, so only the `_BUDGET_DEADLINES_KEPT` most recent
# runs are kept, far more than a process runs cells of at once.
_BUDGET_DEADLINES: dict[str, float] = {}
_BUDGET_DEADLINES_KEPT = 64


def _remember_deadline(budget_id: str, deadline: float) -> None:
    """Record this process's deadline for a run, as its most recent entry."""
    _BUDGET_DEADLINES.pop(budget_id, None)
    _BUDGET_DEADLINES[budget_id] = deadline
    while len(_BUDGET_DEADLINES) > _BUDGET_DEADLINES_KEPT:
        del _BUDGET_DEADLINES[next(iter(_BUDGET_DEADLINES))]


def _job_dir(job) -> Path:
    """A launched job's dir: the `working_dir` Hydra reports for it, resolved
    against the original cwd, each ``..`` folded away as the file system
    folds it. Hydra joins the subdir as it resolves it, so a swept value
    holding ``..`` under ``${hydra:job.override_dirname}`` left one in the
    path, and the manifest named the cell by a dir no reader finds."""
    return Path(
        os.path.normpath(Path(job.hydra_cfg.hydra.runtime.cwd) / job.working_dir)
    )


def _sweep_root(jobs: Sequence[Any], dirs: Sequence[Path]) -> Path:
    """The sweep root of launched ``jobs``, whose dirs are ``dirs``: for
    each job, the nearest dir above its own that holds a multirun.yaml
    naming its run (``hydra.job.mushin_run_id``; any multirun.yaml, for a
    job that names none), and the jobs must agree on it.

    A job that names its run climbs from its dir's parent: only its sweep
    root holds a multirun.yaml naming the run. One that names none (a
    runner pickled by an earlier mushin) climbs from as many levels up as
    its ``hydra.sweep.subdir``'s text has parts (`subdir_depth`), since a
    launched job's config cannot resolve it, so a multirun.yaml between
    them (of an earlier sweep into a cell's parent) is not taken for its
    root: a swept value holding ``/`` under ``${hydra:job.override_dirname}``
    puts the job deeper than counted, and one holding ``..`` shallower
    (``a_${a}/${b}`` with b=``../c`` is one level down), where that climb
    passed the root by. A nested subdir (``a_${a}/b_${b}``) puts the root
    more than one level up: it was taken as the first job dir's parent,
    which held no multirun.yaml, and run() raised once every cell had run.

    Raises FileNotFoundError, naming ``hydra.sweep.subdir``, where a job
    finds no such dir or the jobs find different ones."""
    from ._hydra import YamlReadError
    from ._hydra_yaml import hydra_run_stamp

    stamps: dict[Path, str | None] = {}

    def names(root: Path, run: str | None) -> bool:
        record = multirun_path(root)
        if not record.is_file():
            return False
        if run is None:
            return True
        if root not in stamps:
            try:
                stamps[root] = hydra_run_stamp(load_from_yaml(record))
            except (OSError, YamlReadError):
                stamps[root] = None  # not known to name it
        return stamps[root] == run

    found: dict[Path | None, list[Path]] = {}
    for job, d in zip(jobs, dirs, strict=True):
        run = hydra_run_stamp(job.hydra_cfg)
        parents = d.parents
        start = (
            0
            if run is not None
            else max(min(subdir_depth(job.hydra_cfg.hydra), len(parents)) - 1, 0)
        )
        root = next((p for p in parents[start:] if names(p, run)), None)
        found.setdefault(root, []).append(d)
    if len(found) == 1 and None not in found:
        return next(iter(found))
    subdir = _subdir_text(jobs[0])
    if None in found:
        why = (
            f"no dir above the job dir {str(found[None][0])!r} holds a "
            "multirun.yaml of its run"
        )
    else:
        why = "its jobs find it in different dirs: " + "; ".join(
            f"{str(root)!r} (job dir {str(ds[0])!r})" for root, ds in found.items()
        )
    raise FileNotFoundError(
        "The sweep's root, the dir holding its multirun.yaml, cannot be found "
        f"from its job dirs under hydra.sweep.subdir={subdir}: {why}. Was the "
        "file moved or removed while the sweep ran?"
    )


def _subdir_text(job) -> str:
    """``hydra.sweep.subdir`` of a launched ``job``, as written, for a message."""
    try:
        from omegaconf import OmegaConf

        return repr(
            OmegaConf.to_container(job.hydra_cfg.hydra.sweep, resolve=False)["subdir"]
        )
    except Exception:  # noqa: BLE001 - only for a message
        return "unreadable"


def _rewritten_while_read(cell_dir: Path) -> str:
    """`MultiRunMetricsWorkflow.load_metrics`'s reason for a completed cell
    whose metrics file changed while a `metric_load_fn` of the workflow's
    own read it (`_load_vouched`)."""
    return (
        f"the metrics file beside its record in {str(cell_dir)!r} was rewritten "
        "while it was read, so what was read is not the one the record wrote, "
        "and is not the cell's result"
    )


def _cells_inside_cells(dirs: Sequence[Path]) -> list[tuple[Path, Path]]:
    """``(inner, outer)`` for each of a sweep's job ``dirs`` that lies
    inside another's: one swept value a path prefix of another under
    ``${hydra:job.override_dirname}`` (``data=/x`` and ``data=/x/y``) does
    it. No reader of the sweep looks inside a cell's dir (`cell_dirs`)."""
    own = set(dirs)
    return [(d, p) for d in dirs for p in d.parents if p in own]


def _folds_case(where: str) -> bool:
    """Whether the file system that holds, or will hold, the dir ``where``
    takes two names that differ only in case for one name (macOS's and
    Windows' do by default; Linux's mostly do not): told by a file of its
    own, made in the nearest dir of ``where`` that exists and removed at
    once. False where that cannot be told (no such dir can be written in),
    so names are then compared as written."""
    d = Path(where)
    while not d.is_dir():
        if d.parent == d:
            return False
        d = d.parent
    probe = d / f".mushin-case-probe-{uuid.uuid4().hex}-A"
    try:
        os.close(os.open(probe, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
    except OSError:
        return False
    try:
        return (d / probe.name.lower()).exists()
    finally:
        try:
            probe.unlink()
        except OSError:
            pass


def _refuse_cells_sharing_a_dir(dirs: JobDirs) -> None:
    """Refuse a sweep whose ``hydra.sweep.subdir`` gives two of its cells
    one dir, or a cell a dir that is not below the sweep's own, before any
    of its jobs runs: ``dirs`` is where each will run (`mushin._hydra.
    job_dirs`), which `launch` reads once it has composed the sweep's
    config.

    Each cell's job writes Hydra's snapshot, its records and its results
    in its dir, and every reader of the sweep (a reload, a resume, `show`)
    finds a cell by its dir below the sweep's. In a dir several cells
    shared, the last to write left its files: the run returned every
    result, said nothing, and its sweep held one cell for them on disk (a
    subdir leaving a swept key out, as Hydra's
    ``hydra.job.config.override_dirname.exclude_keys`` does, or two values
    naming one path, ``data`` and ``data/``). A cell in the sweep's own
    dir, or outside it, no reader found. Dirs are compared as
    the file system resolves them: each ``..`` and doubled ``/`` folded
    away (`job_dirs`), and case too where the file system ignores it
    (`_folds_case`, asked only when two dirs differ only in case)."""
    root = dirs.root
    # Each dir below the root, by its path from it as compared: as written,
    # and the jobs that run there.
    below: dict[str, tuple[str, list[list[str]]]] = {}
    astray: list[tuple[list[str], str]] = []
    for overrides, where in dirs.jobs:
        try:
            path = os.path.relpath(where, root)
        except ValueError:  # on another drive (Windows)
            path = os.pardir
        if path in (os.curdir, os.pardir) or path.startswith(os.pardir + os.sep):
            astray.append((overrides, where))
        else:
            below.setdefault(path, (path, []))[1].append(overrides)
    if len({path.lower() for path in below}) < len(below) and _folds_case(root):
        folded: dict[str, tuple[str, list[list[str]]]] = {}
        for path, jobs in below.values():
            folded.setdefault(path.lower(), (path, []))[1].extend(jobs)
        below = folded
    shared = [(path, jobs) for path, jobs in below.values() if len(jobs) > 1]
    if not shared and not astray:
        return

    def cells(jobs: list[list[str]]) -> str:
        named = [repr(" ".join(job)) for job in jobs[:3]]
        if len(jobs) > 3:
            named.append(f"{len(jobs) - 3} more")
        return " and ".join([", ".join(named[:-1]), named[-1]] if named[1:] else named)

    why = [f"the cells {cells(jobs)} share the dir {path!r}" for path, jobs in shared]
    why += [
        f"the cell {cells([job])} runs in "
        + ("the sweep's own dir" if where == root else f"{where!r}, outside it")
        for job, where in astray
    ]
    raise ValueError(
        f"hydra.sweep.subdir={dirs.subdir!r} lays out the cells of this "
        f"sweep, in {root!r}, so that {'; '.join(why[:3])}"
        + (f"; and {len(why) - 3} more so" if len(why) > 3 else "")
        + ". Paths are compared as the file system resolves them: each '..' "
        "and doubled '/' folded away, and case where it ignores case. Each "
        "cell's job writes Hydra's snapshot, its records and its results in "
        "its own dir, where every reader of the sweep (a reload, a resume, "
        "show) finds the cell: cells sharing a dir would write over one "
        "another's, and a cell outside the sweep's dir is found by none. "
        "Give each cell a dir of its own below it: a subdir that names every "
        "swept parameter (one that hydra.job.config.override_dirname."
        "exclude_keys leaves out names no dir) by values that are not "
        "paths, or Hydra's default, ${hydra.job.num}."
    )


#: The prefix of the file by which a job claims its cell's dir for its run
#: (`_claim_cell_dir`); the run's id completes the name.
_CLAIM_PREFIX = ".mushin_claim."

# How many times a job reads a claim whose creator is between its create
# and its write, before it takes the claim for one it cannot read: 2 ms
# apart at first, then longer, about a second in all. The tasks of one job
# (a multi-node DDP job) claim their cell's dir together, and on a network
# file system one may see another's claim made but not yet written: read
# too soon, a task would refuse the cell its job's other tasks run.
_CLAIM_READS = 30


def _read_claim(path: Path) -> dict | None:
    """The claim at ``path`` (`_claim_cell_dir`), or None where it cannot be
    read whole: its creator writes it, newline last, in one write right
    after creating it, so an incomplete one is read again
    (`_CLAIM_READS`)."""
    import time

    for attempt in range(_CLAIM_READS):
        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, ValueError):
            text = ""
        if text.endswith("\n"):
            try:
                claim = json.loads(text)
            except ValueError:
                return None
            return claim if isinstance(claim, dict) else None
        if attempt < _CLAIM_READS - 1:
            time.sleep(min(0.002 * (attempt + 1), 0.05))
    return None


def _job_snapshot_files(cfg: Any) -> dict[str, str]:
    """The snapshot Hydra's ``run_job`` wrote for the job this process runs,
    whose task config is ``cfg`` (`mushin._hydra.job_snapshot`): each
    file's path, from the job's dir, and its text; none outside a job or
    where it wrote none. From the job's dir, so a job that writes another
    job's snapshot back writes it into its own dir, where the two jobs
    share it, however each spells its path (a scheduler's nodes may mount
    the dir at different paths)."""
    from ._hydra import job_snapshot

    try:
        made = job_snapshot(cfg)
    except Exception:  # noqa: BLE001 - the user's config may not serialize; the snapshot then stays as Hydra wrote it
        return {}
    if made is None:
        return {}
    output_subdir, texts = made
    return {
        str(snapshot_path("", name, output_subdir)): texts[kind]
        for name, kind in (
            (SNAPSHOT_CONFIG, "config"),
            (SNAPSHOT_HYDRA, "hydra"),
            (SNAPSHOT_OVERRIDES, "overrides"),
        )
    }


def _write_snapshot(cell_dir: Path, files: Any) -> None:
    """Write each of ``files`` (a path from ``cell_dir`` and its text,
    `_job_snapshot_files`) whole: into a file of its own beside it, made as
    Hydra's ``_save_config`` makes the file (text mode, UTF-8, the umask's
    mode), then moved over it (``os.replace``, atomic), so a reader, or a
    job writing the same file, never meets half of one. Best effort: a file
    that cannot be written is left as it is."""
    if not isinstance(files, dict):
        return
    for name, text in files.items():
        if not (isinstance(name, str) and isinstance(text, str)):
            continue
        path = cell_dir / name
        temp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        try:
            fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.replace(temp, path)
        except OSError:
            with contextlib.suppress(OSError):
                temp.unlink()


def _remove_snapshot(cell_dir: Path, files: dict[str, str]) -> None:
    """Remove each of ``files`` (`_job_snapshot_files`) from ``cell_dir``
    that still holds its text, then its folder if that leaves it empty: the
    snapshot a refused job's ``run_job`` wrote in the sweep's own dir, where
    no cell's belongs. A file another job wrote since holds other text, and
    stays. Best effort."""
    paths = [cell_dir / name for name in files]
    for path, text in zip(paths, files.values(), strict=True):
        with contextlib.suppress(OSError, ValueError):
            if path.read_text(encoding="utf-8") == text:
                path.unlink()
    for folder in {path.parent for path in paths}:
        with contextlib.suppress(OSError):
            folder.rmdir()


def _claim_cell_dir(
    cell_dir: Path,
    run_id: str,
    num: int,
    overrides: list[str] | None,
    snapshot: dict[str, str] | None = None,
) -> str | None:
    """Claim ``cell_dir`` for job ``num`` of run ``run_id``, whose overrides
    are ``overrides`` and whose snapshot Hydra wrote as ``snapshot``
    (`_job_snapshot_files`): None where the job may run its cell there,
    else why it may not.

    run() refuses a sweep that would give two cells one dir before it
    launches (`_refuse_cells_sharing_a_dir`), where it can tell where each
    job will run: under Hydra's basic sweeper, from a subdir that resolves
    alike there and in the job. This is for the rest (a sweeper that picks
    its jobs as it runs; a subdir read from a clock; a launcher that runs
    each job in a process of its own, where a subdir may read that process:
    the scheduler's job id, which the cells of one job share under
    ``cells_per_job``, or its environment; a file system that takes two
    names for one beyond case), before anything of the cell is written in
    the dir. The records and results of the cell that claimed the dir first
    stay whole, and the job that comes second is not run, saying which
    cells share the dir.

    Hydra's ``run_job`` writes each job's snapshot (``.hydra/``) into its
    dir before the job's task runs, so before any claim: the second job's
    over the first's. So the claim holds its job's snapshot, the job that
    holds it writes that snapshot again once it has claimed the dir, and a
    job refused it writes the holder's snapshot back, from the claim,
    before it returns. Each of these writes replaces a whole file
    (`_write_snapshot`), and Hydra writes a job's snapshot before the job
    claims, so in every order the jobs can run in, the last snapshot
    written is the holder's.

    The claim is a file named after the run, made only where none is
    (``O_EXCL``, atomic on a local file system and on NFS from v3), holding
    the job's number: a requeued job, or another task of a job of several,
    finds its own number in it and runs, while a later run (a resume) has
    another id, and removes the earlier runs' claims once it holds its own.
    A claim that cannot be read whole is taken for another job's. One that
    cannot be made (a dir that takes no new file) is not: the job runs, as
    before claims were made.

    The dir must not be the sweep's own either: a subdir that resolves to
    nothing, or to ``a/..``, put the cell there, where a multirun.yaml
    naming the run is. The snapshot the job wrote there is removed."""
    from ._hydra import YamlReadError
    from ._hydra_yaml import hydra_run_stamp

    snapshot = snapshot or {}
    record = multirun_path(cell_dir)
    if record.is_file():
        try:
            stamp = hydra_run_stamp(load_from_yaml(record))
        except (OSError, YamlReadError):
            stamp = None  # names no run it can be told by
        if stamp == run_id:
            _remove_snapshot(cell_dir, snapshot)
            return (
                f"job {num} ({' '.join(overrides or [])}) would run its cell in "
                f"the sweep's own dir {str(cell_dir)!r}: hydra.sweep.subdir "
                "resolves to no dir below it for this job. Its cell was not run. "
                "Give each cell a dir of its own below the sweep's."
            )
    path = cell_dir / f"{_CLAIM_PREFIX}{run_id}"
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        claim = _read_claim(path)
        if claim is None or claim.get("num") != num:
            if claim is not None:
                _write_snapshot(cell_dir, claim.get("snapshot"))
            other = (
                f"job {claim.get('num')} ({' '.join(claim.get('overrides') or [])})"
                if claim is not None
                else f"another job, whose claim {str(path)!r} cannot be read"
            )
            return (
                f"job {num} ({' '.join(overrides or [])}) would run its cell in "
                f"{str(cell_dir)!r}, which {other} of the same run claimed "
                "first: hydra.sweep.subdir gives the two cells one dir, and "
                "this one would write over the other's records and results. "
                "Its cell was not run. Give each cell a dir of its own (run() "
                "refuses such a sweep before it launches where it can tell "
                "where each job runs, and could not tell for this one)."
            )
    except OSError:
        return None
    else:
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(
                    json.dumps(
                        {"num": num, "overrides": overrides, "snapshot": snapshot}
                    )
                    + "\n"
                )
        except OSError:
            # A claim left half written would refuse this job's own
            # requeue: none, rather.
            with contextlib.suppress(OSError):
                path.unlink()
            return None
    # This job holds the dir (its requeue, or another task of its job, as
    # well): its snapshot over any other job's of the run, written since.
    _write_snapshot(cell_dir, snapshot)
    try:
        with os.scandir(cell_dir) as entries:
            stale = [
                Path(entry.path)
                for entry in entries
                if entry.name.startswith(_CLAIM_PREFIX) and entry.name != path.name
            ]
    except OSError:
        stale = []
    for earlier in stale:  # earlier runs' claims
        with contextlib.suppress(OSError):
            earlier.unlink()
    return None


def _warn_jobs_received_one_cell(
    jobs: Sequence[Any], keyed: dict[str, tuple[dict, list[int]]]
) -> None:
    """Warn that jobs of a run received the same swept values, so ran one
    cell, which the run's results and every reader hold once: ``keyed``
    maps each cell's key to its swept values and the indices in ``jobs`` of
    the jobs that ran it.

    run() refuses two values that reach the task as one before it launches
    (its duplicate-value guard), but for two lists or dicts that each job
    merges into its key's default (``{"lr": 0.1}`` and ``{"mom": 0.9}``
    onto ``{"lr": 0.1, "mom": 0.9}``): only each job's compose makes that
    merge. The cell's result is right, its jobs having run one config, but
    the axis holds fewer values than the sweep gave it, and a job's work
    was spent again; nothing said so."""
    shared = [(combo, nums) for combo, nums in keyed.values() if len(nums) > 1]
    if not shared:
        return
    import warnings

    combo, nums = shared[0]
    named = " and ".join(
        repr(" ".join(getattr(jobs[i], "overrides", None) or [])) for i in nums[:3]
    )
    values = ", ".join(f"{name}={value!r}" for name, value in combo.items())
    more = f", and {len(shared) - 1} more cell(s) so" if len(shared) > 1 else ""
    warnings.warn(
        f"{sum(len(n) for _, n in shared)} jobs of this sweep ran "
        f"{len(shared)} cell(s), each held once in the results: {named} each "
        f"received {values}{more}. Two swept lists or dicts that each job "
        "merges into its key's default can reach the task as one value, which "
        "run() cannot tell before the launch. Sweep values that differ once "
        "merged (each written in full).",
        UserWarning,
        stacklevel=3,
    )


def _cell_sweep_root() -> Path:
    """The sweep root of the cell running in this process: its dir, the cwd
    (Hydra chdirs into it, and every sidecar write in the runner relies on
    that), climbed `JobContext.subdir_depth` levels. Outside a Hydra job (a
    runner called directly), the cwd's parent."""
    job = job_context()
    depth = 1 if job is None else job.subdir_depth
    cwd = Path.cwd()
    parents = cwd.parents
    return parents[min(depth, len(parents)) - 1] if parents else cwd


def _read_budget_start(path: Path) -> float | None:
    """The start recorded in the budget start file ``path``, as a
    ``time.time()`` value, or None when the file is gone.

    A complete record (it ends with the newline its creator writes) is
    trusted when it parses as a finite float in the range `_BUDGET_START_FLOOR`
    describes. The creator may be between its create and its write, so an
    incomplete read is retried for a few milliseconds; a file that stays
    incomplete or unparsable stands for its creation time, its mtime, which,
    kept at 1 s resolution, would shorten a sub-second budget.
    """
    import math
    import time

    text = ""
    for attempt in range(_BUDGET_START_READS):
        try:
            text = path.read_text(encoding="ascii")
        except FileNotFoundError:
            return None  # gone: no retry brings it back
        except ValueError:
            text = ""
            break  # undecodable, so not a record: the mtime stands in
        except OSError:
            text = ""
        if text.endswith("\n") or attempt == _BUDGET_START_READS - 1:
            break
        time.sleep(0.002)
    value = math.nan
    if text.endswith("\n"):
        try:
            value = float(text)
        except ValueError:
            pass
    if (
        math.isfinite(value)
        and _BUDGET_START_FLOOR <= value <= time.time() + _BUDGET_START_LEAD_S
    ):
        return value
    mtime = _mtime(path)  # infinity when the file is gone
    return mtime if math.isfinite(mtime) else None


def _remove_budget_start(runner, jobs, working_dir) -> None:
    """Delete the start file of the run that ``runner`` dispatched, and this
    process's deadline for it, once its launch has returned normally.

    Only a runner a launcher pickled has workers that write the file, so the
    sequential launcher's run looks for none. The file sits in the sweep root,
    `subdir_depth` levels above every job dir; it is looked for by climbing
    from each distinct job-dir parent, at most one level further than that
    depth and never past ``working_dir``, rather than at a derived root, and
    the search stops at the first file found: its name holds the run's uuid,
    so no other file can match. Best-effort."""
    if runner.budget_id is None:
        return
    _BUDGET_DEADLINES.pop(runner.budget_id, None)
    if not runner._shipped:
        return
    import os

    stop = None if working_dir is None else Path(os.getcwd(), working_dir)
    from ._sweep_io import remove_sidecar

    name = f"{_BUDGET_START_PREFIX}{runner.budget_id}"
    seen: set[Path] = set()
    for job in jobs:
        try:
            parent = _job_dir(job).parent
            depth = subdir_depth(job.hydra_cfg.hydra)
        except Exception:  # noqa: BLE001 - a job without a hydra config
            continue
        if parent in seen:
            continue
        seen.add(parent)
        d = parent
        for _ in range(depth + 1):
            try:
                if (d / name).exists():
                    remove_sidecar(d / name)
                    return
            except OSError:
                pass
            if d == stop or d.parent == d:
                break
            d = d.parent


def _config_failure(resolved: Any) -> str:
    """Why a cell's config has no fingerprint, completing "its config could
    not be ...": what resolving it raised (`resolved_config`'s `Unresolved`),
    or what serializing its resolved form raised."""
    from ._resume import Unresolved, resolved_config_error

    if isinstance(resolved, Unresolved):
        return f"resolved ({_error_line(resolved.error)})"
    error = resolved_config_error(resolved)
    return "fingerprinted" if error is None else f"fingerprinted ({_error_line(error)})"


def _earlier_lacked(lacked: list[str]) -> str:
    """Why a record cannot be checked against this run: the run that wrote
    it had no fingerprint of its ``lacked`` (`_resume.lacked_fingerprints`),
    completing "resume: cell ...: "."""
    causes = {
        "config": "a config holding a value mushin cannot compare, such as an "
        "object a resolver returns, or one that did not resolve",
        "task code": "a task whose source could not be read",
    }
    return (
        f"the run that recorded it had no fingerprint of its "
        f"{' or '.join(lacked)} ({'; '.join(causes[w] for w in lacked)})"
    )


def _checkpoint_refused(combo, refused, resolved) -> str:
    """The warning for a resumed cell that trains from scratch because this
    run, or the earlier one, has no fingerprint to show that the checkpoint
    the earlier run left in its dir is of this config and task code
    (``refused``, from `checkpoint_refused`)."""
    from ._sweep_io import combo_key

    checkpoint, lacks = refused
    why = []
    if "config" in lacks:
        why.append(f"its config could not be {_config_failure(resolved)}")
    if "task code" in lacks:
        why.append("no source of the task can be read")
    earlier = [what[len("earlier ") :] for what in lacks if what.startswith("earlier ")]
    if earlier:
        why.append(_earlier_lacked(earlier))
    return (
        f"resume: cell {combo_key(combo)!r}: {' and '.join(why)}, so the "
        f"checkpoint an earlier run left in its dir ({checkpoint.name}) cannot "
        "be shown to be of this config and task code; it is not resumed "
        "from, and the cell trains from scratch."
    )


def _error_line(error: BaseException) -> str:
    """``Type: first line of the message``: OmegaConf's errors go on to
    list the key and the object's type on lines of their own."""
    lines = str(error).splitlines()
    return f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__


class _TaskRunner:
    """Picklable per-cell dispatch. Collapses the old closure chain
    (_task_calls / _instrument_task / _fail_soft / _resume_short_circuit) into one
    object so out-of-process launchers (joblib/submitit) can pickle it. Holds only
    picklable state; imports module-level helpers inside __call__ (never captures
    the _CURRENT_RESUME contextvar). Behavior mirrors the previous chain
    exactly; see the spec's Semantics Mapping."""

    # mushin's submitit launchers turn a job that ended without a result into a
    # `_DeadJob` only for a task function that says it handles one (#345); any
    # other Hydra application on those launchers sees the plugin's error.
    _mushin_collects_dead_jobs = True

    def __init__(
        self,
        *,
        task,
        pre_task,
        swept_names,
        base_provenance,
        on_error,
        inject_resume,
        prior_manifest,
        code_hash=None,
        max_total_seconds=None,
        sampled_indices=None,
        cache_dir=None,
        code_roots=(),
        code_body_roots=(),
        cache_ok=True,
        script_entries=None,
        detached=False,
        lineage=None,
        returns_metrics=False,
    ):
        self.task = task  # zen(_ResumeInjector(fn)) or zen(fn)
        self.pre_task = pre_task  # zen(self.pre_task)
        self.swept_names = tuple(swept_names)
        self.base_provenance = base_provenance
        self.on_error = on_error
        self.inject_resume = inject_resume
        self.prior_manifest = prior_manifest
        self.code_hash = code_hash  # hash of the task source (resume guard)
        # Whether the run takes each result as the cell's metrics (a
        # MultiRunMetricsWorkflow's does), so a result that is neither a
        # Mapping nor None fails its cell (`_not_metrics`). A BaseWorkflow
        # subclass's own jobs_post_process reads whatever its task returns.
        self.returns_metrics = returns_metrics
        # The roots of the project-code record (the task, Study's training
        # functions, pre_task): the project files their modules import. The
        # record is taken in each cell's own process (cell_project_record),
        # since a parallel worker imports the code it runs from disk, and the
        # code the driver loaded may not be what ran. The token keys the
        # per-process cache of the roots' record and is shared by pickled
        # copies.
        self.code_roots = tuple(code_roots)
        self.code_body_roots = tuple(code_body_roots)
        self._code_token = uuid.uuid4().hex
        # False for a partial task: never cached, as on main, since a key
        # cannot see into the data it binds (see partial_task_cacheable).
        self.cache_ok = cache_ok
        # The driver script's entries, taken by the driver when the run
        # started (driver_script_entries): a worker runs the driver's pickled
        # script functions, so this, not the file as it is when the worker
        # starts, is what its cells run.
        self.script_entries = dict(script_entries or {})
        # Grid subsampling: the set of Hydra job numbers to actually run (None =
        # run every cell). A cell whose job.num is not selected is skipped
        # (NaN), keyed on the deterministic job index so it's launcher- and
        # axis-type-agnostic and the same on every run of the grid.
        self.sampled_indices = sampled_indices
        # Content-addressed cross-working_dir cache: a directory keyed on
        # (config fingerprint, code fingerprint, project-code fingerprints). A
        # cell whose config, task source AND the project code the task reaches
        # match a cached entry reuses it instead of recomputing.
        self.cache_dir = cache_dir
        # Wall-clock budget: one deadline for the whole sweep, however many
        # processes run its cells. It starts at the first COMPUTED cell in any
        # process (`_start_budget`), so launch/import overhead and resume cache
        # hits don't consume it. Each process keeps its deadline for the run in
        # `_BUDGET_DEADLINES`, keyed by `budget_id`. The runner run() built,
        # which the default sequential launcher calls directly, times the
        # budget there on its own and writes no file. A parallel launcher
        # pickles the runner to its workers (joblib once per job), so the
        # copies share the start through a file in the sweep root that the
        # first computing cell creates; `budget_id` names it. Every copy
        # carries the same id, so they share one start; the next run() (a
        # resume) builds a new runner with a new id, so a start that an
        # earlier run left behind is never read.
        self.max_total_seconds = max_total_seconds
        self.budget_id = uuid.uuid4().hex if max_total_seconds is not None else None
        # Names this run in every status record its cells write, and is the
        # same in every pickled copy: a job that ended without a result is
        # judged by whether its cell's record is this run's (#345).
        self.run_id = uuid.uuid4().hex
        # `run(wait=False)`: mushin's submitit launcher records its jobs for
        # `mushin.collect` and returns without waiting on them (#345). The
        # launcher holds no state of its own, so it reads this here.
        self.detached = detached
        # The run's notes and tags as `jobs_post_process` would resolve them
        # ({"notes", "tags"}), for collect to record in the manifest: taken
        # at submission, when the prior manifest a resume falls back to is
        # the one the driver would have read. None for a waited run.
        self.lineage = lineage
        # True only in an unpickled copy (`__setstate__`).
        self._shared_budget = False
        # True once a launcher has pickled this runner (`__getstate__`): only
        # then can a worker have written a start file for run() to remove.
        self._shipped = False
        self._budget_rank_warned = False

    def __getstate__(self):
        self._shipped = True
        return self.__dict__.copy()

    def __setstate__(self, state):
        # Being unpickled means a launcher shipped this runner to a worker, so
        # the deadline comes from the sweep's shared start. A runner pickled by
        # an earlier mushin (a submitit array queued before an upgrade) has no
        # `budget_id` to share a start by, and an old per-copy `_deadline`
        # that means nothing here: it gets an id of its own and times a budget
        # of its own, as that version did. The budget fields are normalized
        # here, once, so every later read can trust them.
        self.__dict__.update(state)
        self.__dict__.pop("_deadline", None)
        self._shared_budget = "budget_id" in state
        if not self._shared_budget:
            self.budget_id = (
                uuid.uuid4().hex if state.get("max_total_seconds") is not None else None
            )
        self.__dict__.setdefault("_shipped", False)
        # Such a runner has no code roots either: it records no project code
        # and its cells are compared as that version compared them.
        self.__dict__.setdefault("code_roots", ())
        self.__dict__.setdefault("code_body_roots", ())
        self.__dict__.setdefault("_code_token", "")
        self.__dict__.setdefault("cache_ok", True)
        self.__dict__.setdefault("script_entries", {})
        # Such a runner names no run: its records never count as this run's.
        self.__dict__.setdefault("run_id", None)
        # Nor did its run leave its jobs to collect (#345).
        self.__dict__.setdefault("detached", False)
        self.__dict__.setdefault("lineage", None)
        # Nor did it check what its task returned: its cells take the result
        # as that version took it, rather than fail after the task has run.
        self.__dict__.setdefault("returns_metrics", False)

    def budget_start_path(self, root) -> Path:
        """The file in sweep root ``root`` that holds this run's budget start."""
        return Path(root) / f"{_BUDGET_START_PREFIX}{self.budget_id}"

    def _known_deadline(self) -> float | None:
        """This process's monotonic deadline for the run, or None before
        `_start_budget` has fixed it."""
        return _BUDGET_DEADLINES.get(self.budget_id)

    def _start_budget(self) -> bool:
        """Fix this process's deadline for the cell about to compute: the one
        place the clock starts. Returns True when this cell fixed it, so it
        runs whatever the clock says: it started the sweep's clock, or, when no
        start can be shared, this process's own. A no-op returning False once
        the deadline is known.

        The runner run() built times the budget from this cell on the
        monotonic clock, so a wall-clock step (NTP) mid-sweep cannot move it.
        An unpickled copy takes the sweep's start from the start file in the
        sweep root, creating the file, and so starting the clock, if no cell
        has, and turns that start into a deadline on its own process's
        monotonic clock. When no start can be shared, the process times the
        budget from this cell, with a warning (`_budget_fallback`).
        """
        import time

        if self._known_deadline() is not None:
            return False
        if not self._shared_budget:
            _remember_deadline(
                self.budget_id, time.monotonic() + self.max_total_seconds
            )
            return True
        shared = self._shared_budget_start(_cell_sweep_root())
        if shared is None:
            return True  # `_budget_fallback` started this process's clock here
        start, created = shared
        # Both clocks are read after the file I/O (the read's retries, a slow
        # NFS stat), so its time is not taken off the budget.
        wall, now = time.time(), time.monotonic()
        _remember_deadline(self.budget_id, now + start + self.max_total_seconds - wall)
        return created

    def _budget_expired(self) -> bool:
        """Whether this process's deadline for the run has passed. Pure: False
        before `_start_budget` has fixed a deadline, so a stray call cannot
        start the clock."""
        import time

        deadline = self._known_deadline()
        return deadline is not None and time.monotonic() >= deadline

    def _budget_fallback(self, reason: str, *, stacklevel: int) -> None:
        """Time the budget from this process's first cell when the sweep's
        start cannot be shared, and warn that it may not hold across
        processes. ``stacklevel`` is the one `warnings.warn` would take at the
        call site, counted so the warning names the caller of `__call__`.
        """
        import time

        # The deadline first, so the process has one before anything is
        # reported about it.
        if self._known_deadline() is None:
            _remember_deadline(
                self.budget_id, time.monotonic() + self.max_total_seconds
            )
        # Raised in the worker process that runs this cell, so it reaches that
        # process's stderr (the console under joblib, the job's log under
        # submitit), never the warning filters of the process that called
        # run(); the deadline above makes it once per process and run. A
        # filter that turns it into an error (PYTHONWARNINGS=error, which the
        # workers inherit) must not fail the cell over a degraded budget:
        # `warn_best_effort` logs it then instead.
        warn_best_effort(
            f"`max_total_seconds`: {reason}; this worker process times the "
            "budget from its own first cell, so the budget may not hold "
            "across worker processes.",
            UserWarning,
            stacklevel=stacklevel + 1,
        )

    def _shared_budget_start(self, root: Path) -> tuple[float, bool] | None:
        """``(start, created)``: the sweep's budget start as a ``time.time()``
        value, and whether this call started the clock by creating the start
        file (the first cell to compute in any process). None when no start
        can be shared: `_budget_fallback` has then fixed this process's own.

        ``os.O_EXCL`` makes the creation first-writer-wins across processes
        (and across nodes on a shared filesystem, as submitit needs anyway).
        The start is a ``time.time()`` value because ``time.monotonic`` is per
        process; the wall clock is the only clock that worker processes, and
        nodes, share.
        """
        import os
        import time

        path = self.budget_start_path(root)
        start = time.time()
        try:
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
        except FileExistsError:
            read = _read_budget_start(path)  # another cell started the clock
            if read is None:
                # warn <- here <- _start_budget <- __call__ <- its caller
                self._budget_fallback(
                    f"the budget start file {str(path)!r} vanished before it "
                    "could be read",
                    stacklevel=4,
                )
                return None
            return read, False
        except OSError as exc:
            self._budget_fallback(
                f"could not create the budget start file {str(path)!r} ({exc})",
                stacklevel=4,
            )
            return None
        # One write of the whole record: its newline tells a reader it is
        # complete (`_read_budget_start`). A failed write or close leaves an
        # incomplete record, and readers fall back to the file's mtime.
        try:
            os.write(fd, f"{start!r}\n".encode("ascii"))
        except OSError:
            pass
        try:
            os.close(fd)
        except OSError:
            pass
        return start, True

    def _began_under_this_budget(self, cell_dir) -> bool:
        """Whether this cell already started under this run's budget: its own
        status sidecar says 'running' with this run's `budget_id`, or is an
        end this run recorded ('completed' or 'failed' with its `run_id`). A
        cell that a scheduler preempted and requeued (SLURM `requeue`) enters
        again in a new process, possibly after the deadline; it started before
        the deadline, and a running cell is never cut short, so it runs on.
        One preempted after its 'completed' write, before its job ended, would
        otherwise be recorded skipped, and its metrics file removed."""
        from ._resume import read_cell_status

        status = read_cell_status(cell_dir) or {}
        if status.get("status") == "running":
            return status.get("budget_id") == self.budget_id
        return (
            status.get("status") in ("completed", "failed")
            and self.run_id is not None
            and status.get("run_id") == self.run_id
        )

    def _cache_key(self, config_hash, deps) -> str | None:
        """The content-address for this cell: a hash of its resolved-config and
        task-source fingerprints and of the project code the cell reaches
        (``deps``, its project-code record), or None if the first two are
        unavailable (so an unresolvable cell is simply never cached). A cell
        that reaches no project code keeps the two-part key, so its entries
        from before the third part are still found."""
        if (
            not self.cache_dir
            or not self.cache_ok
            or config_hash is None
            or self.code_hash is None
        ):
            return None
        if deps is None:
            if self.code_roots:
                # The project code could not be fingerprinted: no key would
                # tell this code era from another, so the cache is not used.
                return None
            # A runner pickled by an earlier mushin walks nothing: its key is
            # the two-part one that version used.
            deps = {}
        import hashlib

        payload = f"{config_hash}:{self.code_hash}"
        if deps.get("code"):
            # The code only: its digests read alike on every Python version
            # (for one exception, see `changed_project_code`).
            payload += ":" + json.dumps(deps["code"], sort_keys=True)
        return hashlib.sha256(payload.encode()).hexdigest()[:32]

    @staticmethod
    def _multi_rank_world() -> bool:
        """True when this process is one rank of an EXTERNAL multi-rank launch
        (SLURM/submitit set SLURM_NTASKS; submitit's local executor sets
        SUBMITIT_LOCAL_NTASKS; torchrun sets WORLD_SIZE + RANK, all before the
        process starts). Requires a per-rank marker alongside WORLD_SIZE
        (RANK or SLURM_PROCID), so mushin's own single-node launcher (which
        exports WORLD_SIZE and LOCAL_RANK, never RANK/SLURM_PROCID) is not
        mistaken for an external rank; a local job counts only in its tasks,
        which each have SUBMITIT_LOCAL_GLOBALID."""
        import os

        def _gt1(name: str) -> bool:
            v = os.environ.get(name)
            try:
                return v is not None and int(v) > 1
            except ValueError:
                return False

        if _gt1("SLURM_NTASKS") and "SLURM_PROCID" in os.environ:
            # SLURM_NTASKS is allocation-wide; SLURM_PROCID is set per task by
            # srun — a sequential driver inside an salloc shell has no PROCID
            # and is NOT a rank.
            return True
        if _gt1("SUBMITIT_LOCAL_NTASKS") and "SUBMITIT_LOCAL_GLOBALID" in os.environ:
            # submitit's local tasks set no SLURM variable (#365).
            return True
        return _gt1("WORLD_SIZE") and (
            "RANK" in os.environ or "SLURM_PROCID" in os.environ
        )

    @staticmethod
    def _combo(cfg, names):
        return _swept_combo(
            cfg,
            names,
            _current_group_choice,
            MultiRunMetricsWorkflow._sanitize_coordinate_for_xarray,
        )

    def _settle(
        self,
        cfg,
        cwd,
        resolved,
        chash,
        job_num,
        write_status,
        *,
        strict=False,
    ):
        """The steps that can settle a cell without computing it: a cell
        ``sample=`` left out, a completed cell a resume reuses, and a
        ``cache_dir`` hit. Returns ``(value, deps, record)``: the value the
        cell's job returns, or `_COMPUTE` for a cell that must compute; the
        cell's project-code record (None for an unsampled cell, which never
        takes one); and, for a settled cell, the function that records it in
        ``cwd``, its dir, which the job calls at once and the driver once it
        has decided every cell. One copy of these rules for the job that runs
        the cell and for the driver that decides, before submitting it,
        whether it needs a job (#345).

        A resume reuses a completed cell from one of the records its prior
        sweep holds of it (`_reuse_prior`): the newest of its own records
        (`_prior_record`) whose fingerprints match, else the newest with none
        to compare; never when the cell's config has no fingerprint (the job
        runs it, with a warning: a result cannot be checked against a config
        that cannot be resolved).

        ``strict`` is the driver's. A resume does not reuse a cell whose
        prior record has a fingerprint this process cannot take (a config it
        cannot resolve, a project-code record it cannot compare), as the job
        does for a sweep from before the fingerprint, nor one whose
        fingerprint changed, which the job warns about; such a cell may still
        be a cache hit, judged as the job judges it. A cell whose
        project-code record lacks a file the prior one names (a module only
        the jobs' path imports) is not judged at all: its cache key may be
        another code's. A reused cell whose prior record has no project-code
        record takes the driver's, as it takes the job's: it guards every file
        the driver sees, though not one only the jobs import."""
        from pathlib import Path

        from ._resume import cell_project_record
        from ._sweep_io import (
            METRICS_FILE,
            PROVENANCE_FILE,
            combo_key,
            place_provenance,
            read_cache_entry,
            remove_sidecar,
            write_metrics_sidecar,
        )

        # (0) sampling skip — BEFORE resume/budget/compute. A cell whose Hydra
        # job number is not in the selected sample never runs (NaN); keying on
        # the job index (not the combo) makes the selection launcher- and
        # axis-type-agnostic, and the same on every run of the grid. An
        # un-sampled cell is recorded 'skipped', so a later resume WITHOUT
        # `sample` fills it in.
        # No job number -> don't skip.
        if self.sampled_indices is not None:
            if job_num is not None and job_num not in self.sampled_indices:
                combo = self._combo(cfg, self.swept_names)

                def skipped():
                    # No attempt ran (`_kept_fingerprint`). In the driver, a
                    # config that reads the environment may also hash
                    # differently from the job's.
                    write_status(
                        cwd,
                        status="skipped",
                        combo=combo,
                        attempt=1,
                        **_kept_fingerprint(cwd, combo),
                    )
                    # A skipped cell has no valid metrics; drop any sidecar a
                    # prior sweep left in this reused dir so show/export don't
                    # list old metrics on a 'skipped' row while to_xarray
                    # NaN-fills it. Nor a provenance record: one there is the
                    # prior sweep's, which `wf.provenance` and the dataset's
                    # attrs took for this run's.
                    remove_sidecar(cwd / METRICS_FILE)
                    remove_sidecar(cwd / PROVENANCE_FILE)

                return _SkippedRun("not sampled"), None, skipped

        # This cell's project-code record, taken here, in the process that will
        # run (or reuse) it (see cell_project_record), and only by a cell that
        # can compare or store it: an unsampled cell above never does.
        deps = cell_project_record(
            self._code_token,
            self.code_roots,
            self.code_body_roots,
            resolved,
            scripts=self.script_entries,
        )

        # (1) resume short-circuit — before pre_task/instrument, only when resuming
        if self.prior_manifest is not None:
            # Key the lookup on the CURRENT swept names, not the prior sweep's:
            # if the grid shape changed (an axis added/removed), the current
            # cell's key won't match any completed cell, so it re-runs instead
            # of projecting onto the old params and reusing the wrong cell.
            sc = self._combo(cfg, self.swept_names)
            key = combo_key(sc)
            reused = self._reuse_prior(
                sc, key, chash, deps, resolved, strict, cwd, write_status
            )
            if reused is _COMPUTE:
                return _COMPUTE, deps, None
            if reused is not None:
                return reused[0], deps, reused[1]

        # (1.4) content-addressed cache: reuse a cell computed under the same
        # resolved config, task source AND project code in ANY working_dir. Keyed on the
        # fingerprints (not the combo/dir), so it survives a fresh working_dir.
        # The cache hit refreshes this job dir (metrics + completed status) so
        # the manifest and an offline load see a normal completed cell.
        cache_key = self._cache_key(chash, deps)
        if cache_key is not None:
            entry = read_cache_entry(Path(self.cache_dir) / cache_key)
            if entry is not None:
                cached, record = entry
                combo = self._combo(cfg, self.swept_names)

                def cache_hit(cached=cached, record=record, combo=combo):
                    # 'running' first, as for a reuse (`_reuse`): the dir may
                    # hold another cell's completed record, which a kill
                    # between the two files must not leave beside this
                    # cell's result.
                    write_status(cwd, status="running", combo=combo, attempt=1)
                    # The record of the run that computed the result, read
                    # from the entry with its metrics; an entry from before
                    # entries held one has none, and the dir then keeps none
                    # either, rather than an earlier computation's.
                    place_provenance(cwd, record)
                    written = write_metrics_sidecar(cwd, cached)
                    write_status(
                        cwd,
                        status="completed",
                        combo=combo,
                        attempt=1,
                        code_deps=deps,
                        metrics=written,
                        # Computed by another cell's job, not this one's.
                        submitit=None,
                        reused="cache",
                    )

                return cached, deps, cache_hit

        return _COMPUTE, deps, None

    def _reuse_prior(self, sc, key, chash, deps, resolved, strict, cwd, write_status):
        """The resume step of `_settle` for cell ``sc`` (key ``key``): its
        completed prior records (`_PriorCells.candidates`, newest first) are
        tried in turn, and the first that is the cell's own
        (`_prior_record`) and passes the guard below is reused: its value
        and the function that records the reuse in this cell's dir. The
        newest record whose fingerprints all match is reused. One with no
        config fingerprint to compare (a sweep from before them) is reused
        only when it is all the cell has: when any of the cell's records has
        one, the sweep is no longer one from before fingerprints, and a
        result that cannot be checked is not taken over one that was
        refused (its refusal is warned about, and the cell runs). None when
        none is reused (the first refusal is warned about, in the job);
        `_COMPUTE` for a cell the driver must not judge (strict, a
        project-code record that lacks a file the prior names).

        A record is reused only if the resolved config, the task source AND
        the project code the task reaches all match its own. A hash the
        record lacks (a pre-fingerprint sweep) cannot be checked, so it is
        no reason to re-run: legacy sweeps still resume. A record of a
        format (`RECORD_FORMAT`) lacks one only where the run that wrote it
        had none (`lacked_fingerprints`: a config holding a value mushin
        cannot compare, a task with no source where this run's has one), and
        is not reused: the cell runs, with a warning. A config this run
        has no fingerprint of (one that cannot be resolved) cannot be shown
        to match any record, and a task with no source cannot be shown to
        match a record that has its code's: the cell runs, with a warning
        (the job defines the config); the driver (``strict``) leaves it to
        the job. A task with no source under a record with none is reused,
        as a run of it warns (`code_fingerprint`). A record whose config
        fingerprint is the one mushin 0.22.1 and earlier took
        (`config_hash_from_before_types`), which does not tell this config
        from another, is not reused either: the cell runs once, with a
        warning saying why."""
        import warnings

        from ._resume import (
            changed_project_code,
            config_hash_from_before_types,
            lacked_fingerprints,
        )

        root = Path(self.prior_manifest.root)
        refusal = None  # what kept the newest record from reuse, if none is
        unchecked_ones = []  # records with no config fingerprint: legacy
        # Whether a record of the cell's own has a config fingerprint: then
        # the legacy ones are not reused (see the docstring).
        fingerprinted = False
        for where in self.prior_manifest.candidates(key):
            cell_dir = root / where
            prior = self._prior_record(cell_dir, sc)
            if prior is None:
                continue
            prior_config = prior.get("config_hash")
            # Fingerprints the record's run had none of (a record of a
            # format holds each one its run had): its result cannot be
            # checked against this run's, and it is no record from before
            # fingerprints, reused unchecked (`lacked_fingerprints`).
            lacked = lacked_fingerprints(prior, self.code_hash)
            fingerprinted = fingerprinted or prior_config is not None or bool(lacked)
            prior_code = prior.get("code_hash")
            prior_deps = prior.get("code_deps")
            config_changed = (
                prior_config is not None and chash is not None and prior_config != chash
            )
            code_changed = (
                prior_code is not None
                and self.code_hash is not None
                and prior_code != self.code_hash
            )
            # Judged on the files both records have, on any Python version
            # (for one exception, see its docstring); None when they cannot
            # be compared (a sidecar from before the field, an unknown
            # record).
            changed_deps = changed_project_code(prior_deps, deps)
            deps_changed = bool(changed_deps)
            if strict and prior_deps is not None and not _covers(deps, prior_deps):
                return _COMPUTE
            # No prior result can be shown to be this config's when this one
            # has no fingerprint (it cannot be resolved, or holds a value
            # with no faithful text), whether or not the record has one: the
            # cell runs, as the job defines it, rather than return a result
            # its config cannot be checked against.
            unchecked = chash is None
            # Nor one computed under a fingerprint of the task's code when
            # this run has none (its source cannot be read).
            code_unchecked = prior_code is not None and self.code_hash is None
            # A fingerprint taken as mushin 0.22.1 and earlier took it, which
            # wrote this config's keys and values that JSON lacks as text, or
            # took none: it does not tell this config from another.
            earlier = (
                not unchecked
                and prior_config != chash
                and config_hash_from_before_types(prior_config, resolved)
            )
            if strict and (
                unchecked
                or code_unchecked
                or earlier
                or lacked
                or (prior_deps is not None and changed_deps is None)
                or config_changed
                or code_changed
                or deps_changed
            ):
                continue  # not reused here; the job, or the cache, may
            if unchecked:
                refusal = refusal or (
                    f"resume: cell {key!r}: its config could not be "
                    f"{_config_failure(resolved)}; its prior result cannot be "
                    "checked against it, so it runs instead of being reused."
                )
                continue
            if code_unchecked:
                refusal = refusal or (
                    f"resume: cell {key!r}: no source of the task can be read "
                    "in this run, so its prior result, recorded under a "
                    "fingerprint of the task's code, cannot be checked against "
                    "it; it runs instead of being reused."
                )
                continue
            if earlier:
                refusal = refusal or (
                    f"resume: cell {key!r} was recorded by mushin 0.22.1 or "
                    "earlier, whose config fingerprint did not tell this config "
                    "from others (it wrote a key or value of a type JSON lacks, "
                    "an int or enum key, a path, as text, or took none); it "
                    "runs again, once, instead of being reused."
                )
                continue
            if lacked:
                refusal = refusal or (
                    f"resume: cell {key!r}: {_earlier_lacked(lacked)}, so its "
                    "prior result cannot be checked against this run's; it runs "
                    "instead of being reused."
                )
                continue
            if config_changed or code_changed or deps_changed:
                parts = []
                if config_changed:
                    parts.append("config")
                if code_changed:
                    parts.append("task code")
                if deps_changed:
                    # Name where the change is, so the user sees which
                    # helper or constant the edit was in.
                    parts.append(f"code the task reaches ({', '.join(changed_deps)})")
                refusal = refusal or (
                    f"resume: cell {key!r} was completed under a different "
                    f"{' and '.join(parts)} (fingerprint mismatch); re-running it "
                    "instead of reusing the cached result."
                )
                continue
            if prior_config is None:
                # No config fingerprint to compare: a record from before
                # them, reused only if no record of this cell has one.
                unchecked_ones.append((cell_dir, prior))
                continue
            reuse = self._reuse(
                cell_dir, key, prior, sc, chash, deps, cwd, write_status
            )
            if isinstance(reuse, str):
                refusal = refusal or reuse
            elif reuse is not None:
                return reuse
        for cell_dir, prior in [] if fingerprinted else unchecked_ones:
            reuse = self._reuse(
                cell_dir, key, prior, sc, chash, deps, cwd, write_status
            )
            if isinstance(reuse, str):
                refusal = refusal or reuse
            elif reuse is not None:
                return reuse
        if refusal is not None:
            # warn <- here <- _settle <- __call__ <- its caller
            warnings.warn(refusal, UserWarning, stacklevel=4)
        return None

    def _reuse(self, cell_dir, key, prior, sc, chash, deps, cwd, write_status):
        """``(value, record)`` reusing the completed ``prior`` record in
        ``cell_dir`` for cell ``sc`` (key ``key``); None when it holds no
        result: no metrics file, and no record that its task returned None;
        or a refusal (a string) when its metrics file is not the one the
        record wrote (`_sweep_io.metrics_not_recorded`, the rule every
        reader of a result takes), which is then no result of the record's.
        ``cwd`` is the cell's dir and ``write_status`` its record's writer,
        as `_settle` has them.

        The function that records the reuse writes this cell's 'running'
        record first, as the compute path does, then the metrics file, then
        the completed record: ``cwd`` may hold another cell's completed
        record (the grid moved the cells), and a kill between the two files
        must not leave it beside this cell's result, which the next resume
        would then reuse for that cell."""
        from ._resume import merge_project_records, wrote_no_metrics
        from ._sweep_io import (
            METRICS_FILE,
            carry_provenance,
            read_recorded_metrics,
            remove_sidecar,
            write_metrics_sidecar,
        )

        # A record's fingerprints are those its result was accepted under:
        # computed there, or taken on at a reuse. A config without one is
        # never reused, nor a task without one over a prior with one
        # (`_reuse_prior`), so each is the prior's where the prior has it
        # (#396). Where the prior has none (a record from before
        # fingerprints, reused unchecked), the cell takes this run's, so a
        # later resume under another config or code runs it rather than
        # reusing it unchecked again; `taken_on` names them for the warning
        # below, since the result was never checked against them.
        kept = {
            "config_hash": chash,
            "code_hash": (
                self.code_hash if self.code_hash is not None else prior.get("code_hash")
            ),
        }
        merged = merge_project_records(prior.get("code_deps"), deps)
        taken_on = [
            what
            for what, taken in (
                (
                    "config",
                    prior.get("config_hash") is None
                    and kept["config_hash"] is not None,
                ),
                (
                    "task code",
                    prior.get("code_hash") is None and kept["code_hash"] is not None,
                ),
                # `merge_project_records` keeps the prior's record when it
                # has one, the very object, so any other is this run's.
                (
                    "project code",
                    merged is not None and merged is not prior.get("code_deps"),
                ),
            )
            if taken
        ]

        def say_taken_on():
            """Warn, once the reuse is taken, of the fingerprints it takes
            on: its result was never checked against them. Silent before, so
            the user did not learn that a result was reused unchecked."""
            if not taken_on:
                return
            from ._console import warn_best_effort

            what = (
                taken_on[0]
                if len(taken_on) == 1
                else f"{', '.join(taken_on[:-1])} and {taken_on[-1]}"
            )
            # warn <- here <- _reuse <- _reuse_prior <- _settle <- __call__
            # <- its caller
            warn_best_effort(
                f"resume: cell {key!r} has a result recorded before mushin "
                f"fingerprinted its {what}; it is reused unchecked, and "
                "recorded under this run's from now on, so a later resume "
                "under another runs it.",
                stacklevel=6,
            )

        # Only the file the record wrote: another one beside it (written
        # since by something else, or left by a write cut short) may be
        # another cell's result, or another attempt's. A record with no
        # digest to check (from before the field, or a result with a value
        # written as its text) is read as it was.
        cached, not_its = read_recorded_metrics(cell_dir, prior)
        if not_its is not None and not_its.refused:
            return (
                f"resume: cell {key!r}: {not_its.why}; the cell runs instead of "
                "being reused."
            )
        if not_its is not None:
            # Beside a record of one writer per attempt whose task returned
            # None: no task of that attempt wrote the file. The cell is
            # reused with no metrics, and the file is not carried over.
            from ._console import warn_best_effort

            # warn <- here <- _reuse_prior <- _settle <- __call__ <- its caller
            warn_best_effort(
                f"resume: cell {key!r}: {not_its.why}; the cell is reused as "
                "completed with no metrics.",
                stacklevel=5,
            )

        def running():
            write_status(cwd, status="running", combo=sc, attempt=1, **kept)
            # The provenance record of the run that computed the result, from
            # where it was reused: ``cwd`` may hold another cell's (the grid
            # moved the cells) or none. A no-op when it is ``cell_dir``.
            carry_provenance(cell_dir, cwd)

        if cached is not None:
            # Refresh THIS job dir so its metrics/status match the config
            # Hydra just wrote here: a reused cell's dir is another (or an
            # entry set aside), and a dir a prior sweep filled with a
            # DIFFERENT cell keeps stale metrics otherwise, which the
            # manifest and an offline load_from_dir would mis-key.

            def reused():
                running()
                written = write_metrics_sidecar(cwd, cached)
                # Keep the reused cell's prior record (see
                # merge_project_records): writing this run's keys would
                # declare it checked against code it was not compared with,
                # and dropping the record would let a later resume reuse the
                # cell unchecked.
                write_status(
                    cwd,
                    status="completed",
                    combo=sc,
                    attempt=1,
                    code_deps=merged,
                    metrics=written,
                    **kept,
                    # The job that computed it, whose log holds that
                    # computation (#345).
                    submitit=prior.get("submitit"),
                    reused="resume",
                )

            say_taken_on()
            return cached, reused
        if wrote_no_metrics(prior):
            # Its task returned None, so it wrote no metrics file, and its
            # record says so (#364): reused as completed with no metrics,
            # rather than run again (#373). A metrics file in this dir is
            # not its result.

            def reused_none():
                running()
                remove_sidecar(cwd / METRICS_FILE)
                write_status(
                    cwd,
                    status="completed",
                    combo=sc,
                    attempt=1,
                    code_deps=merged,
                    no_metrics=True,
                    **kept,
                    submitit=prior.get("submitit"),
                    reused="resume",
                )

            say_taken_on()
            return None, reused_none
        return None

    @staticmethod
    def _prior_record(cell_dir: Path, combo: dict) -> dict | None:
        """The record a resume may reuse cell ``combo`` from, in
        ``cell_dir`` (where the prior sweep's map says it completed): its
        status record, when it is this cell's (`same_cell`); an empty one
        when there is none, as in a sweep from before records, whose
        manifest alone says the cell completed there; else None. The map is
        built from records, but a later run that raised, or was killed,
        saves no manifest, so the one an earlier run left can name a dir
        another cell's job has since rewritten: that cell's record and
        metrics are not this cell's, whatever fingerprints they hold (or
        lack), and a record that cannot be read cannot be shown to be this
        cell's either."""
        from ._resume import STATUS_FILE, read_cell_status, same_cell

        record = read_cell_status(cell_dir)
        if record is None:
            return None if (cell_dir / STATUS_FILE).exists() else {}
        return record if same_cell(record.get("combo"), combo) else None

    def _left_out(self, job_num: int | None) -> bool:
        """Whether ``sample=`` leaves job ``job_num``'s cell out."""
        return (
            self.sampled_indices is not None
            and job_num is not None
            and job_num not in self.sampled_indices
        )

    def _reuses(self) -> bool:
        """Whether a cell may be reused: a resume whose prior sweep has
        completed cells over the same swept names (a cell's key holds them
        all, so another grid shape matches none), or a ``cache_dir`` this
        task can use that holds an entry."""
        import os

        prior = self.prior_manifest
        resumed = (
            prior is not None
            and bool(prior.completed)
            and set(prior.params) == set(self.swept_names)
        )
        if resumed:
            return True
        if self.cache_dir is None or not getattr(self, "cache_ok", True):
            return False
        try:
            with os.scandir(self.cache_dir) as entries:
                return any(True for _ in entries)
        except OSError:  # none yet, or unreadable: the jobs judge it
            return False

    def settles_in_driver(self) -> bool:
        """Whether a cell of this run may need no job: ``sample=`` leaves
        cells out, a resume reuses completed ones, a ``cache_dir`` holds
        others. Otherwise mushin's submitit launcher composes nothing in the
        driver before it submits (#345)."""
        return self.sampled_indices is not None or self._reuses()

    def may_settle(self, job_num: int, reuses: bool | None = None) -> bool:
        """Whether job ``job_num``'s cell may need no job, so is worth
        composing in the driver. ``reuses`` is `_reuses`, taken once per
        launch (it lists the cache dir)."""
        reuses = self._reuses() if reuses is None else reuses
        return self._left_out(job_num) or reuses

    @staticmethod
    def reads_environment(ret: JobReturn) -> bool:
        """`_reads_environment`, for mushin's submitit launcher."""
        return _reads_environment(ret)

    def submitted_combos(self, job_overrides) -> list[dict]:
        """Each submitted cell's swept params as its overrides give them, for
        the launch file `mushin.show` lists queued cells from (#345). Read
        from the override texts, not a composed config: composing every cell
        in the driver would cost what the jobs are sent off to spend.

        Named as `_parse_overrides` names them (``+``/``++`` dropped), so
        they match ``swept_names``, and sanitized as a record's combo is, so
        a value matches a record's but where the job's config converts it: a
        typed float field given ``1`` holds 1.0, and an interpolation holds
        what it resolves to. A ``~key`` deletion names no value. Each
        distinct text is parsed once (an axis's values repeat across cells).
        """
        parser = _override_parser()
        swept = set(self.swept_names)
        sanitize = MultiRunMetricsWorkflow._sanitize_coordinate_for_xarray
        parsed: dict[str, tuple[str, Any] | None] = {}
        combos = []
        for overrides in job_overrides:
            combo = {}
            for text in overrides:
                if text not in parsed:
                    (override,) = parser.parse_overrides([text])
                    name = override.get_key_element().split("+")[-1]
                    keep = name in swept and not override.is_delete()
                    parsed[text] = (name, sanitize(override.value())) if keep else None
                if parsed[text] is not None:
                    name, value = parsed[text]
                    combo[name] = value  # the last override of a name wins
            combos.append(combo)
        return combos

    def _status_writer(self, chash, job_num, choices, job_id, submitit=None, restart=0):
        """`write_cell_status` with what every record of this cell carries,
        the job's own overrides among them (read here: the runner and the
        driver both call this with HydraConfig set to the job's config)."""
        from ._resume import write_cell_status

        return functools.partial(
            write_cell_status,
            config_hash=chash,
            code_hash=self.code_hash,
            job_num=job_num,
            choices=choices,
            run_id=self.run_id,
            job_id=job_id,
            submitit=submitit,
            restart=restart,
            overrides=_current_job_overrides(),
        )

    def settle_in_driver(self, ret: JobReturn) -> tuple[Any, Any, list] | None:
        """For mushin's submitit launcher, before it submits the cell's job
        (#345): the status and value of a cell that needs no compute, and the
        writes that record it in its dir as its job would (the ``.hydra/``
        snapshot ``run_job`` writes, then its record), for the launcher to do
        once every cell is decided; or None for a cell to submit. Called in
        the driver, with HydraConfig set to the job's config.

        The rules are the job's own (`_settle`), applied strictly: whatever
        the driver cannot judge as the job would is left to the job. That
        includes reusing a cell whose config reads the environment
        (`_reads_environment`), which the job's may hold differently: only
        ``sample=`` may settle such a cell here."""
        from hydra.core.utils import env_override

        from ._resume import resolved_config, resolved_config_hash

        job_num, choices = _current_job_fields()
        left_out = self._left_out(job_num)
        if _reads_environment(ret) and not left_out:
            return None
        cell_dir = _job_dir(ret)
        # Under the variables Hydra sets for the job (`hydra.job.env_set`),
        # as `run_job` runs it: a resolver that reads them (a custom one,
        # which `_reads_environment` does not see) resolves as in the job. A
        # cell ``sample=`` leaves out resolves nothing it needs, and one whose
        # variables cannot be resolved here is left to its job.
        env: dict = {}
        if not left_out:
            try:
                env = dict(ret.hydra_cfg.hydra.job.env_set or {})
            except Exception:  # noqa: BLE001 - its job resolves them
                return None
        with env_override(env):
            resolved = resolved_config(ret.cfg)
            chash = resolved_config_hash(resolved)
            value, _, record = self._settle(
                ret.cfg,
                cell_dir,
                resolved,
                chash,
                job_num,
                self._status_writer(chash, job_num, choices, None),
                strict=True,
            )
        if value is _COMPUTE:
            return None
        writes = [lambda: _write_hydra_snapshot(ret, cell_dir, replace=True), record]
        return JobStatus.COMPLETED, value, writes

    def record_a_failed_task(self, ret: JobReturn, job_id: str) -> None:
        """Record failed the cell of a job of several tasks one of which
        failed, when the cell's record is a completed one of this run's job
        (``job_id``, the scheduler's): another task finished after the failing
        one recorded its failure (#365). ``ret`` is a task's return. The
        cell's metrics file goes with the record, and the entry its completing
        task wrote to ``cache_dir``, which a later run would otherwise reuse;
        the failing task's own error file stays.

        The record is rewritten first, so a failure or a kill past it leaves
        the cell failed; the files go after it. The run fails the cell
        whatever happens here, but what stays on disk is what a reload, a
        resume and a later run with this ``cache_dir`` read: whatever of
        this could not be done is warned about (`_warn_unrecorded_failure`),
        naming the files to delete before resuming. Never raises: the
        launcher calls it while it gathers the jobs' results."""
        from ._resume import (
            STATUS_FILE,
            attempt_of,
            read_cell_status,
            write_cell_status,
        )
        from ._sweep_io import METRICS_FILE, remove_sidecar

        try:
            cell_dir = _job_dir(ret)
        except Exception as error:  # noqa: BLE001 - no dir to rewrite; warned
            _warn_unrecorded_failure(None, [], error)
            return
        prior = read_cell_status(cell_dir) or {}
        own = (
            prior.get("status") == "completed"
            and self.run_id is not None
            and prior.get("run_id") == self.run_id
            and prior.get("job_id") == job_id
        )
        if not own:
            return
        try:
            write_cell_status(
                cell_dir,
                status="failed",
                combo=prior.get("combo", {}),
                attempt=max(attempt_of(prior.get("attempt")), 1),
                config_hash=prior.get("config_hash"),
                code_hash=prior.get("code_hash"),
                job_num=prior.get("job_num"),
                choices=prior.get("choices"),
                run_id=self.run_id,
                job_id=job_id,
                submitit=prior.get("submitit"),
                overrides=prior.get("overrides"),
                # Still this attempt's record: what names the attempt, and
                # the context its first task decided, stay.
                restart=attempt_of(prior.get("restart")),
                is_resume=(
                    prior["is_resume"]
                    if isinstance(prior.get("is_resume"), bool)
                    else None
                ),
                last_ckpt=(
                    prior["last_ckpt"]
                    if isinstance(prior.get("last_ckpt"), str)
                    else None
                ),
            )
            failure, stays = None, []
        except Exception as error:  # noqa: BLE001 - the run fails the cell; warned
            # The completed record stands: its metrics file and cache entry
            # are what make it a result, so they still go below.
            failure, stays = error, [cell_dir / STATUS_FILE]
        if not remove_sidecar(cell_dir / METRICS_FILE):
            stays.append(cell_dir / METRICS_FILE)
        stays.extend(self._remove_cache_entry(prior))
        if stays:
            _warn_unrecorded_failure(cell_dir, stays, failure)

    def _remove_cache_entry(self, record: dict) -> list[Path]:
        """Remove the ``cache_dir`` entry a completed ``record`` of this run
        wrote, keyed from the record (a failed record keeps no project-code
        record); return what could not be removed (the entry's file, or the
        cache dir when the key cannot be taken). A record of a result the
        attempt took rather than computed (its ``reused``: a resume's earlier
        record, or a cache entry another run wrote) wrote no entry, and the
        one its key names is another computation's, which the failure of
        this job says nothing of: it stays."""
        from ._sweep_io import METRICS_FILE, remove_sidecar

        # A runner built without one (a stand-in) has no cache to clean.
        if not getattr(self, "cache_dir", None) or record.get("reused") is not None:
            return []
        try:
            key = self._cache_key(record.get("config_hash"), record.get("code_deps"))
        except Exception:  # noqa: BLE001 - the whole cache dir is then named
            return [Path(self.cache_dir)]
        if key is None:
            return []
        entry = Path(self.cache_dir) / key / METRICS_FILE
        return [] if remove_sidecar(entry) else [entry]

    def _launched_attempt(
        self, ret: JobReturn, verdict: str, prior: dict, own: bool, cell_dir, combo
    ) -> dict:
        """The ``attempt``, ``config_hash`` and ``code_hash`` of a dead
        cell's record: those the job's runner would have written for the
        attempt the run launched, so the record says the same whether the job
        died before its tasks wrote anything or after one or both of them
        wrote 'running' or more, and whichever of them, or the driver, wrote
        last. ``prior`` is the cell's record as the driver read it, and
        ``own`` whether it is this run's record of this cell.

        A skipped cell's are those of the runner's skipped record: attempt 1,
        and the fingerprints of an earlier record of this cell
        (`_kept_fingerprint`), else this run's. Otherwise, this run's: the
        code's is the runner's own (each task records it); the config's and
        the attempt are those of ``prior`` when it is this run's (the job
        computed them; a config_hash absent there, the job could not), else
        the config's is the one the driver computes from the config it
        composed for the job (`_config_hash_in_driver`) and the attempt is
        counted over ``prior`` as the job's runner counts it
        (`build_resume_context`). Never an earlier run's fingerprint, which a
        'running' record that run left holds."""
        from ._resume import attempt_of, same_cell

        if verdict == "skipped":
            kept = (
                _kept_fingerprint(cell_dir, combo)
                if cell_dir is not None and combo is not None
                else {}
            )
            if kept:
                return {"attempt": 1, **kept}
        if own:
            return {
                "attempt": max(attempt_of(prior.get("attempt")), 1),
                "config_hash": prior.get("config_hash"),
                "code_hash": self.code_hash,
            }
        this_cell = combo is not None and same_cell(prior.get("combo"), combo)
        return {
            "attempt": attempt_of(prior.get("attempt")) + 1 if this_cell else 1,
            "config_hash": _config_hash_in_driver(ret),
            "code_hash": self.code_hash,
        }

    def record_dead_cell(self, ret: JobReturn, dead: _DeadJob) -> tuple[Any, Any]:
        """Record a cell whose job ended without a result (#345), and return
        the status and value of the JobReturn mushin's submitit launcher
        sends for it. Called in the driver, with HydraConfig set to the
        job's config, from which the combo reads config-group choices.

        The cell's record says how far the job got. It is the job's own when
        this run wrote it for this cell (its ``run_id`` and combo), or for
        this job and this cell's job number (its ``job_id`` and ``job_num``):
        a job that runs several cells in turn gives them one job id, so the
        id alone would take another cell's record in a dir they share for
        this one's. A record with no job number (one whose config-group
        choices could not be recorded, `write_cell_status`) is still judged
        by its job id alone, so in a dir cells of one job share, such a
        record can still be taken for another cell's. A completed one whose
        attempt wrote a metrics file holding the result
        whole (its ``metrics``, that file's digest) gives the cell's result
        from that file, while the file is still that one, as a resume would,
        and one whose task returned None (its ``no_metrics``) gives None,
        when the job had one task and did not pickle an error
        in place of its result (`_DeadJob.keepable`): it finished, but its
        result did not reach the driver, as when it came after submitit
        stopped waiting. A skipped one is skipped. A completed one that
        cannot stand for the result (a job of several tasks, a result
        submitit could not save) is recorded with the run's verdict, as
        `record_a_failed_task` records a job one of whose tasks raised: its
        metrics file goes, unless it is another job's in a dir two cells
        share, and so does the entry its attempt wrote to ``cache_dir``, so
        a reload, a resume and a later run with that cache see the cell as
        the run did (#406). Any other terminal record of the job's own is
        kept as it is, and the cell fails.

        Otherwise, over a 'running' record, none, or any record another
        run left (an earlier end of this cell, or another cell's in a reused
        dir; a result a resume could have reused stays set aside for a
        later one, `_sweep_io.clear_displaced`), the job died before its
        runner recorded an end, and
        `_record_dead_cell` records this run's attempt over it, with the
        attempt and fingerprints the run launched (`_launched_attempt`),
        whatever the job got to write first; a job that wrote no record of
        its own is summarized as one whose runner never started
        (`_DeadJob.unstarted`). This run's end of another cell, in a dir the
        cells of one job share (#411), is left as it is, and the cell fails
        for this run; this run's ``.hydra/`` snapshot goes beside it, so a
        reload sets that record aside (#406), unless the record is this
        cell's, already says what the run says, and none of the job's
        overrides sets an interpolation (`_sets_interpolation`).

        A cell ``sample=`` left out is skipped, as this runner skips it. A
        failed cell is, under ``on_error="raise"``, a FAILED return with the
        job's error, as ``run_job`` returns a task that raised (so the
        sweeper raises it after the batch); under ``"nan"`` a COMPLETED
        return with the `_DeadJob`, which ``jobs_post_process`` takes as a
        failed cell (a FAILED return is raised whatever ``on_error`` says)."""
        from omegaconf import OmegaConf

        from ._resume import read_cell_status, same_cell, wrote_no_metrics
        from ._sweep_io import (
            metrics_sidecar_differs,
            read_metrics_sidecar_written,
        )

        num = ret.hydra_cfg.hydra.job.num
        sampled = getattr(self, "sampled_indices", None)
        skipped = sampled is not None and num is not None and num not in sampled
        try:
            combo = self._combo(ret.cfg, self.swept_names)
        except Exception:  # noqa: BLE001 - the combo itself may not compute
            combo = None
        try:
            cell_dir = _job_dir(ret)
            prior = read_cell_status(cell_dir) or {}
        except Exception:  # noqa: BLE001 - no record to read
            cell_dir, prior = None, {}
        status = prior.get("status")
        this_cell = combo is not None and same_cell(prior.get("combo"), combo)
        # This run's record of this job: by its combo, or by the job's id,
        # which the job recorded, since a swept value that resolves anew (a
        # clock) does not give, here, the value the job recorded (#384). With
        # the job's number too, where the record has one: a job of several
        # cells gives each the same id, and two of them can share a dir.
        try:
            job_id = _job_id_or_none(OmegaConf.select(ret.hydra_cfg.hydra, "job.id"))
        except Exception:  # noqa: BLE001 - judged by its combo alone
            job_id = None
        own = (
            self.run_id is not None
            and prior.get("run_id") == self.run_id
            and (
                this_cell
                or (
                    job_id is not None
                    and prior.get("job_id") == job_id
                    and prior.get("job_num") in (None, num)
                )
            )
        )
        written = prior.get("metrics")
        if own and status == "completed" and dead.keepable and wrote_no_metrics(prior):
            # Its task returned None and wrote no metrics (#364): that is the
            # result, as the run would have had it.
            return JobStatus.COMPLETED, None
        if own and status == "completed" and dead.keepable and isinstance(written, str):
            # Only the file this record names: another job in a shared dir
            # may have written its own since.
            metrics = read_metrics_sidecar_written(cell_dir, written)
            if metrics is not None:
                return JobStatus.COMPLETED, metrics
        if own and status == "skipped":
            return JobStatus.COMPLETED, _SkippedRun("recorded by its job")
        verdict = "skipped" if skipped else "failed"
        if not own:
            # The job's runner wrote nothing of its own: it never started.
            dead = dead.unstarted()
        # A completed record of the job's own that the branches above could
        # not take: the run fails the cell, so the record must say so too, or
        # a reload, a resume and a later run with the same cache_dir take the
        # value the run failed (#406).
        unkept = own and status == "completed"
        # A record another run left (a resume's dir, or a reused one): this
        # run's attempt replaces it, whatever it says, so a reload, `show`
        # and the manifest see this run's failure, not that record beside
        # this run's snapshot. A result there is not lost: a resume set every
        # completed cell aside before the launch, the cells whose jobs decide
        # whether to reuse them included (a config that reads the
        # environment), and they stay for a later resume while no dir
        # records the cell completed (`_sweep_io.clear_displaced`).
        this_run = self.run_id is not None and prior.get("run_id") == self.run_id
        if status in (None, "running") or unkept or not this_run:
            _record_dead_cell(
                ret,
                dead,
                # The job's own record keeps the combo the job resolved.
                combo=None if own else combo,
                status=verdict,
                on_error=self.on_error,
                prior=prior,
                run_id=self.run_id,
                launched=self._launched_attempt(
                    ret, verdict, prior, own, cell_dir, combo
                ),
                # Another job's file, in a dir two cells share, stays: that
                # job's coming record names it, and a reload raises over a
                # record whose file is gone.
                keep_metrics=unkept and metrics_sidecar_differs(cell_dir, written),
            )
            if unkept:
                # Keyed from the record as read: the failed one that replaced
                # it keeps no project-code record. As in `record_a_failed_task`.
                stays = self._remove_cache_entry(prior)
                if stays:
                    _warn_unrecorded_failure(cell_dir, stays, None)
        elif not own:
            # This run's end of another cell, in a dir the cells of one job
            # share (#411), stays: that cell's job wrote it. This run's
            # snapshot goes beside it, so a reload, which sets aside a record
            # older than a snapshot naming another run, takes the cell's end
            # from this run (#406). Not beside an end of this cell that already
            # says what the run says, which `show` lists as it is; unless a
            # swept value each job resolves for itself (#386) may key this
            # run's cell apart from the value the earlier record stored.
            try:
                if not (this_cell and status == verdict) or _sets_interpolation(
                    ret.overrides
                ):
                    _write_run_snapshot(ret, cell_dir, self.run_id)
            except Exception:  # noqa: BLE001 - this path never fails the run
                pass
        if skipped:
            return JobStatus.COMPLETED, _SkippedRun("not sampled")
        if self.on_error == "raise":
            return JobStatus.FAILED, dead.exception
        return JobStatus.COMPLETED, dead

    def __call__(self, cfg):
        from pathlib import Path

        from ._packing import _cell_started
        from ._provenance import (
            NOT_WRITTEN,
            authored_config,
            record_accelerator,
            write_provenance,
        )
        from ._resume import (
            _CURRENT_CONFIG,
            _CURRENT_RESUME,
            attempt_identity,
            checkpoint_refused,
            discover_last_ckpt,
            read_cell_status,
            recorded_checkpoint,
            resolved_config,
            resolved_config_hash,
            restart_count,
            resume_context_and_mark,
        )
        from ._sweep_io import (
            METRICS_FILE,
            PROVENANCE_FILE,
            as_recorded,
            publish_cache_entry,
            read_provenance_text,
            remove_sidecar,
            write_metrics_sidecar,
        )

        # The config is resolved once, for its fingerprint and for the
        # `_target_`s the project-code record follows.
        resolved = resolved_config(cfg)
        chash = resolved_config_hash(resolved)
        # Hydra's job number and config-group choices go into every status
        # write below, so a reload of this sweep sorts and keys its cells from
        # mushin's own sidecar instead of parsing hydra.yaml (`load_from_dir`).
        # The project-code record goes only into the 'completed' writes (each
        # passes it): a resume reads it from completed cells alone, and at a
        # project's file cap it is most of a sidecar's size.
        job_num, choices = _current_job_fields()
        job_id = _current_job_id()
        # The cell's dir is this job's alone in its run, claimed before
        # anything of the cell is written there (`_claim_cell_dir`). A job
        # refused it writes nothing of its own there, not even its failure,
        # and puts back the snapshot Hydra wrote its own over: the dir holds
        # the other cell's records. Its snapshot is made from `cfg` as
        # `run_job` passed it: nothing above changes it (`resolved_config`
        # only reads it).
        if job_num is not None and self.run_id is not None:
            taken = _claim_cell_dir(
                Path.cwd(),
                self.run_id,
                job_num,
                _current_job_overrides(),
                _job_snapshot_files(cfg),
            )
            if taken is not None:
                if self.on_error == "nan":
                    return _FailedRun(RuntimeError(taken))
                raise RuntimeError(taken)
        # In a job of several tasks (a multi-node DDP job, `tasks_per_node >
        # 1`) every task runs this cell, but only the first (global rank 0)
        # writes its records, its result and its cache entry: a task that
        # wrote too could replace the first's 'completed' record with its own
        # 'running' or 'failed' one, or leave a result beside the first's
        # 'failed' one, depending on which of them wrote last. The cell's
        # result is the first task's. The others still write the traceback of
        # a failure of their own (mushin_error.txt), and the job's verdict
        # takes every task's end (`record_a_failed_task`).
        several = self._multi_rank_world()
        first = not several or _task_rank() == 0
        restart = restart_count()
        job_record = _submitit_job_record(job_id)
        write_status = (
            self._status_writer(chash, job_num, choices, job_id, job_record, restart)
            if first
            else _no_record
        )

        settled, deps, record = self._settle(
            cfg, Path.cwd(), resolved, chash, job_num, write_status
        )
        if settled is not _COMPUTE:
            if first:
                record()
            return settled

        # (1.5) wall-clock budget: once the deadline passes, skip the remaining
        # cells (no compute) so a long sweep ends gracefully instead of running
        # to completion. The clock starts at the sweep's first computed cell, in
        # whichever process runs it (cache hits above returned before here), so
        # at least one cell always runs. A skipped cell is 'skipped', not
        # 'completed', so a later resume with more time finishes it. A cell
        # already running is never interrupted.
        if self.max_total_seconds is not None and self._multi_rank_world():
            # Under an external multi-rank launch (submitit DDP/FSDP, or a
            # submitit job of several tasks: every rank runs this task and
            # checks the deadline at its own moment), a budget that expires
            # on one rank but not its siblings would leave the training ranks
            # hanging at NCCL rendezvous, or let a late task record the cell
            # skipped over another's result (#365). Disable the budget rather
            # than risk either; the scheduler's own time limit still bounds
            # the job.
            if not self._budget_rank_warned:
                # A filter that turns this into an error must not fail the
                # cell over a disabled budget, as in `_budget_fallback`:
                # `warn_best_effort` logs it then instead.
                warn_best_effort(
                    "`max_total_seconds` is disabled for this cell: it runs "
                    "under a multi-rank launch, as one of several ranks or "
                    "tasks (SLURM_NTASKS, SUBMITIT_LOCAL_NTASKS or "
                    "WORLD_SIZE > 1), which check "
                    "the deadline at different moments and could diverge: "
                    "DDP could hang at rendezvous, or a late task record "
                    "the cell skipped. Use the scheduler's time limit "
                    "(e.g. submitit's `timeout_min`) to bound such jobs.",
                    UserWarning,
                    stacklevel=2,
                )
                self._budget_rank_warned = True
        elif self.max_total_seconds is not None:
            # Start the clock first (a no-op once this process knows the
            # deadline): the cell that starts it always runs. A cell that a
            # scheduler requeued after the deadline started before it, so it
            # runs on (its 'running' record below carries this run's id).
            try:
                skip = (
                    not self._start_budget()
                    and self._budget_expired()
                    and not self._began_under_this_budget(Path.cwd())
                )
            except Exception as exc:  # noqa: BLE001 - the budget never fails a cell
                # This step runs before the fail-soft guard below, so an
                # unexpected error here would escape on_error="nan": time the
                # budget per process instead, and run this cell.
                # warn <- here (__call__) <- its caller
                self._budget_fallback(
                    f"the shared budget failed ({exc!r})", stacklevel=2
                )
                skip = False
            if skip:
                cwd = Path.cwd()
                combo = self._combo(cfg, self.swept_names)
                write_status(
                    cwd,
                    status="skipped",
                    combo=combo,
                    attempt=1,
                    **_kept_fingerprint(cwd, combo),
                )
                # Same reused-dir hygiene as the sampling skip above.
                remove_sidecar(cwd / METRICS_FILE)
                remove_sidecar(cwd / PROVENANCE_FILE)
                return _SkippedRun()

        # (2) fail-soft wraps everything below, only when on_error == "nan"
        failed_recorded = False
        try:
            cwd = Path.cwd()
            combo = self._combo(cfg, self.swept_names)
            # The prior sidecar (attempt, is_resume) is read before the write
            # below replaces it. In a job of several tasks, the first decides
            # the attempt's context and records it with 'running'; the others
            # wait for that record and take the context from it, and the
            # mark its checkpoint was found under (kept for the look after
            # pre_task below): one that decided from the prior record could
            # be handed a checkpoint the first task's record marks foreign
            # (#391). Only the tasks of a submitit job share this runner, so
            # its run id: a sweep driver that torchrun or srun starts once
            # per rank has a run id of its own in each, and no record of its
            # attempt comes.
            rc, mark = resume_context_and_mark(
                cwd,
                combo,
                adopt=None
                if first or job_record is None
                else attempt_identity(
                    run_id=self.run_id, job_id=job_id, job_num=job_num, choices=choices
                ),
                fingerprint=(self.run_id, chash, self.code_hash),
            )
            if several:
                write_status = functools.partial(
                    write_status,
                    is_resume=rc.is_resume,
                    last_ckpt=recorded_checkpoint(cwd, rc.last_ckpt),
                )
            # A metrics file another run left here (an earlier sweep's cell in a
            # reused dir, #355) is not this cell's result: this attempt writes
            # its own or none, so a reload must not take that one for it. The
            # task that records the cell removes it, before its 'running'
            # write, and the provenance record beside it, which describes
            # that result: this attempt writes its own, and one that fails
            # before it can leaves none, not the earlier sweep's. A runner
            # pickled before `run_id` existed (an array queued before an
            # upgrade) has none, and leaves the files, as before this rule.
            earlier = read_cell_status(cwd) or {}
            if first and earlier.get("run_id") != self.run_id:
                remove_sidecar(cwd / METRICS_FILE)
                remove_sidecar(cwd / PROVENANCE_FILE)
            # A checkpoint another run left that the 'running' record below
            # takes as foreign only because this run has no fingerprint to
            # show it is of this config and task code (#391): said once the
            # cell is known to train from scratch, below.
            refused = (
                checkpoint_refused(cwd, combo, self.run_id, chash, self.code_hash)
                if first and rc.is_resume
                else None
            )
            # 'running' is written before the hooks that take time (pre_task,
            # provenance capture), so a job killed in them leaves its own record
            # in the dir, not a prior sweep's: a reload would take that one's
            # 'completed' status and metrics for this cell's, and its job
            # number and choices (`load_from_dir` checks their age against
            # hydra.yaml, but a record of this job is what makes it certain).
            # It names this run's budget, so a requeued cell started under it
            # is not skipped (`_began_under_this_budget`).
            write_status(
                cwd,
                status="running",
                combo=combo,
                attempt=rc.attempt,
                budget_id=self.budget_id,
            )
            # The record's config as written, taken before pre_task: `zen`
            # (the default wrapper of both hooks, mushin's or hydra-zen's)
            # resolves the job's config in place, and a config read after
            # that holds every resolved `${oc.env:...}` value (#383).
            authored = authored_config(cfg)
            written = NOT_WRITTEN
            # The first task's alone, as the status record is: every task
            # wrote one to the same file, so the record in the dir (and the
            # one a cache entry copies) was whichever task wrote last.
            # Written before pre_task, so a cell whose pre_task raises (a
            # seeding hook, a config its wrapper cannot resolve) leaves its
            # lineage too, as the task's failure does.
            if first:
                try:
                    written = write_provenance(cwd, authored, base=self.base_provenance)
                except Exception as error:  # noqa: BLE001 - the cell runs, and the warning says it has no record
                    _warn_no_provenance(error)
                    # A record already in the dir is an earlier computation's
                    # (a reused working_dir): the cell has none, as the
                    # warning says.
                    remove_sidecar(cwd / PROVENANCE_FILE)
            has_record = written is not NOT_WRITTEN
            # The cell's user code starts here, in this process: a later
            # cell's pin_gpu_round_robin in the same process (a reused
            # worker) cannot tell whether this one started CUDA's driver.
            _cell_started()
            self.pre_task(cfg)
            if rc.is_resume:
                # pre_task may stage a checkpoint into the cell dir (the
                # resilience guide's pattern), so the checkpoint is looked for
                # after it, as it was when the hook ran first.
                rc = dataclasses.replace(
                    rc, last_ckpt=discover_last_ckpt(cwd, mark=mark)
                )
                if refused is not None and rc.last_ckpt is None:
                    # warn <- here (__call__) <- its caller
                    warn_best_effort(
                        _checkpoint_refused(combo, refused, resolved), stacklevel=2
                    )
            # Set the contextvar AFTER the (fallible) status write, so a failed
            # write can't leave the token set with no matching reset -> a stale
            # ResumeContext leaking into later in-process cells.
            token = _CURRENT_RESUME.set(rc) if self.inject_resume else None
            config_token = _CURRENT_CONFIG.set(chash)
            try:
                result = self.task(cfg)
                if (
                    self.returns_metrics
                    and result is not None
                    and not isinstance(result, Mapping)
                ):
                    # Raised as the task's own failure, so the cell is
                    # recorded failed, with an error that says what to
                    # return, and the run raises it or records the cell NaN
                    # as on_error says. Taken as it was, such a result wrote
                    # no metrics file and recorded the cell completed: the
                    # run raised an AttributeError once every cell had run
                    # (a number, a list), or kept nothing of it and reported
                    # no failure (a pandas Series, whose `items` is read).
                    raise TypeError(_not_metrics(result))
            except Exception:  # durable failed status, then re-raise
                try:
                    write_status(cwd, status="failed", combo=combo, attempt=rc.attempt)
                except OSError:
                    pass  # best-effort: never mask the task's own failure
                # A metrics sidecar left by a prior successful attempt no longer
                # describes this cell — remove it so offline tools (show/best/
                # diff/load) cannot present stale metrics as current results.
                if first:
                    remove_sidecar(cwd / METRICS_FILE)
                failed_recorded = True
                raise
            finally:
                _CURRENT_CONFIG.reset(config_token)
                if token is not None:
                    _CURRENT_RESUME.reset(token)
                # The accelerator comes from this process, after the task that
                # may have imported torch or initialized CUDA has returned or
                # raised; the record written above carries this process's view
                # from before the task.
                record_accelerator(cwd, written)
            written = None
            # Any Mapping the run takes as metrics, written as a dict (#369):
            # a UserDict or DictConfig wrote no file, and a reload raised for
            # it.
            metrics = _as_metrics(result) if isinstance(result, Mapping) else None
            # The cell's result as run() holds it is what its metrics file
            # holds (`as_recorded`), as a reused or cached cell's and a
            # reload's are, taken now: the task's own object may be one it
            # goes on changing after the cell ends. A workflow that reads
            # its results itself gets them as returned.
            returned = (
                as_recorded(metrics)
                if self.returns_metrics and metrics is not None
                else result
            )
            if first and metrics is not None:
                written = write_metrics_sidecar(cwd, metrics)
                # Store the freshly-computed cell in the content-addressed cache
                # so a future sweep with the same config+code reuses it. Keyed on
                # the fingerprints; best-effort (a cache-write failure must never
                # fail the cell itself).
                cache_key = self._cache_key(chash, deps)
                if cache_key is not None:
                    try:
                        # With the record of the computation that made it,
                        # which a hit carries into its cell's dir: a cell's
                        # record describes its result, wherever it came from.
                        # A cell that wrote none leaves the entry none.
                        # Published whole, so no hit takes the metrics
                        # without their record, nor another computation's.
                        publish_cache_entry(
                            Path(self.cache_dir) / cache_key,
                            metrics,
                            read_provenance_text(cwd) if has_record else None,
                        )
                    except OSError:
                        pass
            write_status(
                cwd,
                status="completed",
                combo=combo,
                attempt=rc.attempt,
                code_deps=deps,
                # The digest of this attempt's metrics file, when it holds the
                # result whole: a launcher may take the file for the job's
                # result if the job's own return is lost, while it is still
                # this one (#345).
                metrics=written,
                # A task that returned None wrote no metrics file: a reload
                # reads that, not a lost file (#364).
                no_metrics=result is None,
            )
            return returned
        except Exception as exc:  # fail-soft sentinel or re-raise
            if not failed_recorded:
                # A SETUP-phase failure (combo extraction, the 'running' status
                # write, pre_task) never reached the task-body handler above, so
                # the cell dir carries this job's 'running' status, or still a
                # prior sweep's 'completed' status + metrics sidecar. Record the
                # failure and remove the stale sidecar so offline tools cannot
                # present the old metrics as this sweep's results. Best-effort:
                # the combo itself may be what failed to compute.
                cwd = Path.cwd()
                try:
                    write_status(
                        cwd,
                        status="failed",
                        combo=self._combo(cfg, self.swept_names),
                        attempt=1,
                    )
                except Exception:  # noqa: BLE001 - never mask the real failure
                    pass
                # Apart from the status write: a metrics file that cannot be
                # removed must not keep the failure from being recorded.
                if first:
                    remove_sidecar(cwd / METRICS_FILE)
            if self.on_error == "nan":
                # The sentinel keeps only repr(exc); persist the full stack in
                # the cell dir so a fail-soft sweep stays debuggable. (Hydra's
                # job cwd IS the cell dir here.)
                import traceback

                try:
                    # UTF-8, not the locale's encoding: under cp1252 a message
                    # with a character the code page lacks raised
                    # UnicodeEncodeError, which no OSError handler catches, and
                    # ended the fail-soft sweep. backslashreplace takes the one
                    # thing UTF-8 cannot encode, a lone surrogate.
                    from ._sweep_io import ERROR_FILE, error_file_text

                    # Its first line names this run: a late job of another
                    # run can write the file too (`split_error_file`).
                    Path(ERROR_FILE).write_text(
                        error_file_text(
                            getattr(self, "run_id", None), traceback.format_exc()
                        ),
                        encoding="utf-8",
                        errors="backslashreplace",
                        # As it is, on every platform: the message's own
                        # newlines kept (text mode made each "\r\n" on Windows).
                        newline="",
                    )
                except OSError:
                    pass  # a full disk must not break fail-soft itself
                return _FailedRun(exc)
            raise


def _task_signature(fn):
    """``(signature, as_text)``: ``inspect.signature(fn)``, or on Python 3.14+,
    when evaluating ``fn``'s annotations raises (a name imported only under
    ``TYPE_CHECKING``, which PEP 649 lets a definition name, raises
    ``NameError``; a submodule imported so, ``AttributeError``; a string
    stand-in in ``X | None``, ``TypeError``; #330), its signature with every
    annotation kept as its text, which never evaluates them. Text, not
    ``ForwardRef``: a wrapper such as hydra-zen's ``zen`` keeps the
    parameters (mushin's keeps their defaults alone), and a
    ``ForwardRef`` pickles its module's globals, which a parallel run cannot
    send when they hold a module. When the text cannot be read either, the
    evaluation's own error is raised (with the text read's as its context);
    an error that is no annotation's (no signature at all) is raised as it
    was, since the text read fails the same way."""
    import inspect
    import sys

    try:
        return inspect.signature(fn), False
    except Exception as error:
        if sys.version_info < (3, 14):
            raise
        import annotationlib

        try:
            text = annotationlib.Format.STRING
            return inspect.signature(fn, annotation_format=text), True
        except Exception:  # noqa: BLE001 - the evaluation's own error is the one to see
            raise error  # noqa: B904 - its context is the text read's failure


class _SignedTask:
    """A callable for a wrapper (``zen``) that reads its task's signature
    without evaluating its annotations (``_task_signature``): a task whose
    annotations name what is not defined when the run starts (3.14+, #330).
    It carries the task's names and docstring for a custom wrapper and for
    zen's messages, copied one by one: ``functools.update_wrapper`` would copy
    3.14's ``__annotate__`` too, and set ``__wrapped__``. It pickles whenever
    its task does: it pickles the task and not the ``Signature``, which is
    read from the task again where it is asked for."""

    def __init__(self, task, sig):
        import types

        self._task = task
        self._sig = self._shown(sig)
        # A function's own; another callable's would be its class's (a
        # partial's module is `functools`), so `__repr__` names it instead.
        if type(task) is types.FunctionType:
            for name in ("__name__", "__qualname__", "__module__", "__doc__"):
                setattr(self, name, getattr(task, name))

    def _shown(self, sig):
        """The signature a wrapper sees of a task whose own is ``sig``."""
        return sig

    @property
    def __signature__(self):  # inspect.signature / zen read this
        if self._sig is None:  # unpickled
            self._sig = self._shown(_task_signature(self._task)[0])
        return self._sig

    def __getstate__(self):
        # A Signature pickles each default by value: one that does not pickle
        # (a lock, a lambda) kept a task that pickles by reference (a
        # module's function) from reaching a parallel launcher's workers.
        return {**self.__dict__, "_sig": None}

    def __repr__(self) -> str:  # zen's messages name the task
        return repr(self._task)

    def __call__(self, /, *args, **kwargs):  # a task may take a `self`
        return self._task(*args, **kwargs)


class _ResumeInjector(_SignedTask):
    """Picklable replacement for the old `_bind_resume_kwarg` closure. Hides a
    task's `mushin_resume` parameter from its wrapper, `zen` (via a stripped
    __signature__, so zen never tries to resolve it from config) and injects the
    current cell's ResumeContext from a contextvar at call time. Unlike a closure,
    an instance holding a module-level task is stdlib-picklable."""

    def _shown(self, sig):
        return sig.replace(
            parameters=[p for n, p in sig.parameters.items() if n != "mushin_resume"]
        )

    def __call__(self, /, *args, **kwargs):
        from ._resume import current_resume

        return self._task(*args, **kwargs, mushin_resume=current_resume())


def _prepare_task(task):
    """If `task` declares a `mushin_resume` parameter, wrap it in a picklable
    `_ResumeInjector`; one whose annotations cannot be evaluated yet in a
    `_SignedTask` (`_signed`); otherwise return it unchanged. Returns
    `(prepared, wants)`."""
    sig, as_text = _task_signature(task)
    if "mushin_resume" in sig.parameters:
        return _ResumeInjector(task, sig), True
    return _signed(task, (sig, as_text)), False


def _check_sent_by_value(fns) -> None:
    """Raise before launch when a parallel launcher could not send one of
    ``fns`` (#330). On 3.14+, a function whose annotations do not evaluate
    (``_task_signature``) is sent by value when the launcher cannot import
    it by name (a script's or a notebook's), and cloudpickle, which joblib
    and submitit use, reads its annotations to send it, which raises inside
    the launch. Whether it is sent by value is cloudpickle's to say, so it is
    asked: the installed one (submitit and joblib 1.6 and later depend on
    it), or the copy an earlier joblib bundles; without either there is
    nothing to ask."""
    import sys

    if sys.version_info < (3, 14):
        return
    try:
        import cloudpickle
    except ImportError:
        try:
            from joblib.externals import cloudpickle
        except ImportError:
            return
    for fn in fns:
        try:
            as_text = _task_signature(fn)[1]
        except (TypeError, ValueError):
            continue
        if not as_text:
            continue
        try:
            cloudpickle.dumps(fn)
        except Exception as error:
            name = getattr(fn, "__qualname__", None) or repr(fn)
            raise ValueError(
                f"a parallel launcher cannot send {name!r}: its annotations name "
                "something that is not defined when it runs (an import made only "
                "under TYPE_CHECKING), and a function the launcher cannot import "
                "by name (one defined in a script or a notebook) is sent with its "
                "annotations evaluated. Define it in an importable module, add "
                "`from __future__ import annotations` to its file, or run without "
                "a parallel launcher."
            ) from error


def _signed(fn, read=None):
    """``fn``, or a `_SignedTask` of it when its annotations cannot be
    evaluated yet (3.14+, #330), for the task's wrapper (``zen``). ``read`` is
    ``_task_signature(fn)`` when the caller has it."""
    if read is None:
        try:
            read = _task_signature(fn)
        except (TypeError, ValueError):  # no signature to read: zen says so
            return fn
    sig, as_text = read
    return _SignedTask(fn, sig) if as_text else fn


#: The provenance failures this process has warned of (`_warn_no_provenance`).
_PROVENANCE_WARNED: set[str] = set()


def _warn_no_provenance(error: BaseException) -> None:
    """Warn that a cell's provenance record could not be written, once per
    process for each distinct failure. The cell runs without it: a record of
    where a result came from is not worth the result. But the dataset's
    ``provenance`` attr then lacks that cell, and a bug in the capture would
    take every cell's record, so the reason is said, once, not every cell."""
    reason = f"{type(error).__name__}: {error}"
    if reason in _PROVENANCE_WARNED:
        return
    _PROVENANCE_WARNED.add(reason)
    warn_best_effort(
        "mushin: a cell's provenance record (mushin_provenance.json) could "
        f"not be written ({reason}). The cell runs without it, so the "
        "dataset's 'provenance' attr lacks it; this process says so once "
        "for this failure.",
        stacklevel=3,
    )


def _capture_env_snapshot(working_dir: Path) -> None:
    """``run(capture_env=True)``'s snapshot (`_write_env_snapshot`), taken
    once the sweep's cells have run: one that cannot be written is warned of
    (`warn_best_effort`), naming why, not raised, since the sweep's results
    stand without it."""
    try:
        _write_env_snapshot(working_dir)
    except Exception as error:  # noqa: BLE001 - the results stand; the warning names the cause
        warn_best_effort(
            f"capture_env: no environment snapshot was written to "
            f"{str(working_dir)!r} ({type(error).__name__}: {error}). The "
            "sweep's results stand without it.",
            stacklevel=3,
        )


def _write_env_snapshot(working_dir: Path) -> None:
    """An environment snapshot written to <working_dir>/mushin_env.txt (beside
    a prior run's, never over it): the packages installed in the environment
    of the interpreter running the sweep (`sys.executable`), under a comment
    line naming that interpreter, its Python version and the tool that
    listed them.

    Tries ``uv pip freeze --python <sys.executable>``, then
    ``<sys.executable> -m pip freeze``; falls back to an importlib.metadata
    dump so a record lands with neither. Each names the interpreter, since
    left to itself uv describes whichever environment it finds
    (``VIRTUAL_ENV``, a ``.venv`` in or above the current directory, a
    Python it manages): one sweep run with a venv's interpreter, not
    activated, recorded one package (pip) of another environment, beside
    182 installed. ``uv export``, tried first until then, is not tried: it
    exports the lockfile of whatever project the current directory is in,
    which says what a sync would install, not what is installed (an extra
    not synced, another project's lock). Raises what keeps any snapshot
    from being written (`_capture_env_snapshot` warns of it).

    The user and password of every URL in the listing are removed
    (`redact_url_credentials`), whichever tool wrote it: ``pip freeze``
    lists an editable install from a clone by its remote's URL, which held
    a token for a clone made with one (``-e
    git+https://user:token@github.com/...``), and the snapshot lands beside
    results that are shared and archived."""
    import platform
    import subprocess

    from ._provenance import redact_url_credentials

    working_dir = Path(working_dir)
    working_dir.mkdir(parents=True, exist_ok=True)
    out = working_dir / "mushin_env.txt"
    # Never overwrite a prior run's snapshot: a resume may execute in a
    # different environment, and clobbering would misattribute the env the
    # already-completed cells actually ran in. Later runs land beside it.
    if out.exists():
        n = 2
        while (working_dir / f"mushin_env.{n}.txt").exists():
            n += 1
        out = working_dir / f"mushin_env.{n}.txt"

    # uv writes UTF-8, so its output is decoded as such ("replace" for any
    # byte that is not) and the snapshot is written in UTF-8. Earlier, it was
    # decoded and re-encoded in the locale's codec: where that decode worked
    # the file kept uv's bytes, but where it raised (any non-ASCII byte under
    # an ASCII locale; under cp1252 a UTF-8 byte the code page leaves
    # undefined, 0x81, 0x8D, 0x8F, 0x90 or 0x9D, as in "A" or "I" with an
    # acute accent and some CJK characters) the snapshot silently fell back
    # to the bare package list below.
    def header(tool: str) -> str:
        # A comment, so the file stays a requirements file pip and uv read.
        return (
            f"# Packages of {sys.executable} (Python "
            f"{platform.python_version()}), listed by {tool}.\n"
        )

    for tool, cmd in (
        ("uv pip freeze", ["uv", "pip", "freeze", "--python", sys.executable]),
        ("pip freeze", [sys.executable, "-m", "pip", "freeze"]),
    ):
        try:
            res = subprocess.run(
                cmd,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
            )
        except (OSError, subprocess.SubprocessError):
            # No uv here (FileNotFoundError), or it timed out. A venv uv
            # made holds no pip: that one exits non-zero, below.
            continue
        if res.returncode == 0 and res.stdout.strip():
            listing = redact_url_credentials(res.stdout, replacement="")
            out.write_text(header(tool) + listing, encoding="utf-8")
            return

    # Fallback: the distributions the running interpreter imports from.
    from importlib.metadata import distributions

    lines = sorted(
        f"{d.metadata['Name']}=={d.version}"
        for d in distributions()
        if d.metadata["Name"]
    )
    listing = redact_url_credentials("\n".join(lines) + "\n", replacement="")
    out.write_text(header("importlib.metadata") + listing, encoding="utf-8")


class BaseWorkflow:
    """Provides an interface for creating a reusable workflow: encapsulated
    "boilerplate" for running, aggregating, and analyzing one or more Hydra jobs.

    Attributes
    ----------
    cfgs : List[Any]
        List of configurations for each Hydra job. On a reload, None for a
        job whose saved config (``.hydra/config.yaml``) is lost, or was never
        written (``hydra.output_subdir=null``), while its status record
        stands: its cell is read from that record.

    metrics : Dict[str, List[Any]]
        Dictionary of metrics for across all jobs. In a
        `MultiRunMetricsWorkflow`, each metric's list holds one value per
        job, in job order (``jobs``, ``cfgs``): NaN for a job whose cell has
        no result (failed, skipped) or that did not log the metric.

    workflow_overrides : Dict[str, Any]
        Present for backward compatibility; not populated. The swept parameters
        of the last run are exposed by the ``multirun_task_overrides`` property.

    jobs : List[Any]
        List of jobs returned for each experiment within the workflow.

    working_dir: Optional[pathlib.Path]
        The working directory of the experiment defined by Hydra's sweep directory
        (`hydra.sweep.dir`).
    """

    _REQUIRED_STATIC_METHODS = ("task", "pre_task")

    # Whether run() takes each task's result as its cell's metrics, failing a
    # cell whose task returns neither a Mapping nor None (`_TaskRunner`): a
    # subclass's own `jobs_post_process` reads whatever its task returns.
    _task_returns_metrics = False

    cfgs: list[Any]
    metrics: dict[str, list[Any]]
    workflow_overrides: dict[str, Any]
    jobs: list[JobReturn] | list[Any] | JobReturn

    def __init__(self, eval_task_cfg=None) -> None:
        """Workflows and experiments using Hydra.

        Parameters
        ----------
        eval_task_cfg: Mapping | None (default: None)
            The workflow configuration object.

        """
        # we can do validation checks here
        self.eval_task_cfg = (
            eval_task_cfg if eval_task_cfg is not None else _EmptyConfig
        )

        # initialize attributes
        self.cfgs = []
        self.metrics = {}
        self.workflow_overrides = {}
        self._multirun_task_overrides = {}
        self._interpolated_cells = None
        self._interpolated_records = {}
        self._interpolated_decision = None
        self.jobs = []
        self._working_dir = None
        # combo_key(sanitized swept-param combo) -> that cell's metrics dict.
        # Populated for resilient, config-keyed grid assembly in `to_xarray`.
        self._metrics_by_combo: dict[str, Any] = {}

    @property
    def working_dir(self) -> Path:
        if self._working_dir is None:
            raise ValueError("`self.working_dir` must be set.")

        return self._working_dir

    @working_dir.setter
    def working_dir(self, path: str | Path):
        if isinstance(path, str):
            path = Path(path)
        value_check("path", path, type_=Path)
        path = path.resolve()

        if not path.is_dir():
            raise FileNotFoundError(
                f"`path` must point to an existing directory, got {path}"
            )

        self._working_dir = path

    @staticmethod
    def _parse_overrides(
        overrides,
    ) -> dict[str, LoadedValue | Sequence[LoadedValue]]:
        parser = OverridesParser.create()
        parsed_overrides = parser.parse_overrides(overrides=overrides)

        output = {}

        for override in parsed_overrides:
            param_name = override.get_key_element().split("+")[-1]
            val = override.value()
            if override.is_sweep_override():
                if isinstance(val, ChoiceSweep):
                    val = multirun(_unquote(val.list))
                elif isinstance(val, RangeSweep):  # discrete -> a grid axis
                    val = multirun(list(val.range()))
                else:
                    # An IntervalSweep (continuous, for Bayesian sweepers)
                    # cannot form the Cartesian grid to_xarray assembles, and
                    # a Glob picks config-group options this parser cannot see.
                    raise ValueError(
                        f"unsupported sweep override for {param_name!r}: "
                        f"{type(val).__name__}. mushin assembles a Cartesian "
                        "grid from the values an override lists: use "
                        "`param=a,b,c`, `choice(...)`, or `range(...)`; "
                        "`glob(...)`, `interval(...)` and adaptive-sweeper "
                        "syntax are not supported."
                    )

            output[param_name] = val

        return output

    @property
    def multirun_task_overrides(
        self,
    ) -> dict[str, LoadedValue | Sequence[LoadedValue]]:
        """Returns override param-name -> value.

        A sequence of overrides associated with a multirun will
        be stored in a `mushin.multirun` list. This
        enables one to distinguish this from an override whose sole
        value was a list of values.

        Returns
        -------
        multirun_task_overrides: Dict[str, LoadedValue | Sequence[LoadedValue]]

        Examples
        --------
        >>> from mushin import multirun, hydra_list
        >>>
        >>> class WorkFlow(MultiRunMetricsWorkflow):
        ...     @staticmethod
        ...     def task(*args, **kwargs):
        ...         return None
        >>>
        >>> wf = WorkFlow()
        >>> wf.run(foo=hydra_list(["val"]), bar=multirun(["a", "b"]), apple=1)
        >>> wf.multirun_task_overrides  # bar's value is a multirun
        {'foo': ['val'], 'bar': ['a', 'b'], 'apple': 1}
        >>> type(wf.multirun_task_overrides["bar"]).__name__  # a list's repr
        'multirun'
        """
        if not self._multirun_task_overrides:
            self._received_elements = {}
            loaded = read_multirun(self.working_dir)
            task = multirun_task(loaded, self.working_dir)
            raw = _raw_override_texts(task)
            # Only a sweep with an interpolated override, and only a workflow
            # that keeps its cells (one that judges their records), reads its
            # coordinates from them (#353).
            if not any(_holds_interpolation(t) for t in raw) or not hasattr(
                self, "_judged"
            ):
                output = self._parse_overrides(_override_texts(task, loaded))
            else:
                output, cells_known = self._overrides_from_cells(loaded, raw)
                if not cells_known:
                    # Read again once the sweep's cells are known.
                    return output
            if hasattr(self, "_judged"):
                # Each element as its job received it, once the cells are
                # known: until then, as written, and read again.
                output, cells_known = self._received_coordinates(output, raw)
                if not cells_known:
                    return output
            self._multirun_task_overrides = output

        return self._multirun_task_overrides

    def _overrides_from_cells(self, loaded, raw: list[str]) -> tuple[dict, bool]:
        """`multirun_task_overrides` for a sweep with an interpolated
        override (#353), and whether its cells were known. Each override is
        read on its own: a fixed one as before (resolved, else as written,
        #351); a swept one whose text holds an interpolation gets each
        element's coordinate from `_axis_coordinates`, since each job
        resolved it for itself."""
        from omegaconf import OmegaConf

        from ._hydra_yaml import hydra_run_stamp

        output: dict = {}
        axes: dict[str, tuple[list, list | None]] = {}
        fixed: dict[str, Any] = {}
        raw_root = OmegaConf.to_container(loaded, resolve=False)
        for i, text in enumerate(raw):
            ((name, written),) = self._parse_overrides([text]).items()
            if not _holds_interpolation(text):
                output[name] = written
                continue
            read = _read_override(
                loaded, i, text, self._parse_overrides, name, raw_root
            )
            if isinstance(written, multirun):
                if read is not None and len(read) != len(written):
                    read = None  # it split or merged elements: not theirs
                axes[name] = (list(written), read)
                output[name] = written
            else:
                fixed[name] = (written, read)
        run_id = hydra_run_stamp(loaded)
        coordinates, known = self._axis_coordinates(axes, run_id)
        for name, values in coordinates.items():
            output[name] = multirun(values)
        values = self._fixed_values(fixed, run_id, known)
        output.update(values)
        if known and (axes or fixed):
            decision: dict = {"run_id": run_id}
            # Coordinates are saved only when every one reads back as itself;
            # else a reload decides again from the records (`_round_trips`).
            if all(_round_trips(c) for v in coordinates.values() for c in v):
                decision["coords"] = {
                    name: [_tag_nan(c) for c in v] for name, v in coordinates.items()
                }
            # A fixed value is saved when it reads back as itself, and none
            # is when the run's config reads the environment anywhere: an
            # `${oc.env:API_TOKEN}`, read directly or through another key
            # (`token="${api_key}"`), would put a credential in the manifest.
            # Such a value is read again as before, by the reader (#392).
            reads_env = self._run_reads_environment(raw)
            decision["fixed"] = {
                name: _tag_nan(v)
                for name, v in values.items()
                if not reads_env and _round_trips(v)
            }
            self._interpolated_decision = decision
        return output, known

    def _run_reads_environment(self, raw: list[str]) -> bool:
        """Whether this run's config may read the environment anywhere: an
        override's text, the sweep's multirun.yaml, or the config snapshot
        (``config.yaml`` in ``hydra.output_subdir``, as composed, unresolved)
        of a job of each set of config-group choices. A job's config itself is no guide: its
        task's wrapper resolved it in place. What cannot be read counts as
        reading it (#392)."""
        if any(_ENV_READ.search(text) for text in raw):
            return True
        try:
            texts = [multirun_path(self.working_dir).read_text(encoding="utf-8")]
            seen: set = set()
            for i, cell in enumerate(self.multirun_working_dirs or []):
                choices = self._job_choices(i) or {}
                key = tuple(sorted((str(k), str(v)) for k, v in choices.items()))
                if key in seen:
                    continue
                seen.add(key)
                # Where the sweep keeps it (`hydra.output_subdir`); none
                # kept reads as unreadable, so as reading the environment.
                subdir = getattr(self, "output_subdir", None)
                snapshot = snapshot_path(cell, SNAPSHOT_CONFIG, subdir)
                if snapshot is None:
                    return True
                texts.append(snapshot.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - not readable: as if it did
            return True
        return any(_ENV_READ.search(text) for text in texts)

    def _fixed_values(self, fixed: dict, run_id, known: bool) -> dict:
        """The value of each fixed override that holds an interpolation:
        the run's, saved in its manifest; else, in the run, the value its
        jobs resolved, when they agree (``${now:%Y}``: the run's year, on any
        later read), and its text when they differ (``${hydra:...}``, each
        job's own); else as before, the reader's reading or its text
        (#353, #351)."""
        saved = self._saved_decision(run_id)
        saved_fixed = saved.get("fixed") if saved is not None else None
        values = {}
        for name, (written, read) in fixed.items():
            if isinstance(saved_fixed, dict) and name in saved_fixed:
                values[name] = _restore_tags(saved_fixed[name])
                continue
            resolved = self._resolved_by_jobs(name) if known else []
            keys = {_value_key(v) for v in resolved}
            if len(keys) == 1:
                # The reader's reading where it keys the same, as main has it
                # ("0.01" for a quoted ${base_lr}).
                same = read is not None and _value_key(read) in keys
                values[name] = read if same else resolved[0]
            elif len(keys) > 1:
                values[name] = written
            else:
                values[name] = written if read is None else read
        return values

    def _resolved_by_jobs(self, name: str) -> list:
        """``name``'s value in each job of this run that resolved it itself:
        a config group's option name from the job's choices (main reads the
        name, not the composed node); any other value from the job's config,
        when the task's wrapper resolved that config in place before the
        task ran (``zen``, mushin's or hydra-zen's) and it holds no
        interpolation there any more. A raw task gets the config itself and
        may change it, so its jobs' configs say nothing (#392)."""
        from omegaconf import OmegaConf

        jobs = getattr(self, "jobs", None)
        if not jobs or self.cfgs is None or len(jobs) != len(self.cfgs):
            return []
        resolves = getattr(self, "_task_resolves", False)
        parent_path, _, key = name.rpartition(".")
        values = []
        for i, cfg in enumerate(self.cfgs):
            choices = self._job_choices(i) or {}
            # A choice of None is no option (the defaults list's `optim:
            # null`): the job's value is its config's, read below.
            if choices.get(name) is not None:
                values.append(choices[name])
                continue
            if not resolves:
                continue
            try:
                parent = OmegaConf.select(cfg, parent_path) if parent_path else cfg
                if parent is None or OmegaConf.is_interpolation(parent, key):
                    continue
                value = parent[key]
                if OmegaConf.is_config(value):
                    # A job that resolved its config holds no interpolation
                    # inside a list or dict either; one that did not (a cell
                    # `sample=` left out) would be resolved now, here.
                    if _holds_interpolation(
                        str(OmegaConf.to_container(value, resolve=False))
                    ):
                        continue
                    value = OmegaConf.to_container(value, resolve=True)
            except Exception:  # noqa: BLE001 - not this job's to say
                continue
            values.append(value)
        return values

    def _axis_coordinates(self, axes, run_id) -> tuple[dict[str, list], bool]:
        """Each interpolated axis's coordinates, and whether the sweep's
        cells were known. The run decides them once and saves them in its
        manifest (`Manifest.interpolated`); a reload of this run reads them
        there. Otherwise, for each element: the value this run's records of
        its cells hold (its completed cells', else any of its cells', as a
        sampled-out or failed cell is recorded too), as the driver reads it
        where that keys the same; the element's text where they differ; and,
        with no record, the driver's reading, else the text. Records which
        element each of this run's cells got, for `_combo_of_cfg`."""
        dirs, cfgs = self.multirun_working_dirs, self.cfgs
        known = bool(dirs) and cfgs is not None and len(dirs) == len(cfgs)
        self._interpolated_cells, self._interpolated_records = None, {}
        if not axes:
            if known:
                self._interpolated_cells = {}
            return {}, known
        n = len(dirs) if known else 0
        elements_of: dict[str, list] = {name: [None] * n for name in axes}
        completed: dict[str, list[list]] = {
            name: [[] for _ in written] for name, (written, _) in axes.items()
        }
        any_status: dict[str, list[list]] = {
            name: [[] for _ in written] for name, (written, _) in axes.items()
        }
        for i in range(n):
            record = self._this_runs_record(i, run_id)
            if record is not None:
                self._interpolated_records[i] = record
            elif not self._is_this_runs_dir(i, run_id):
                continue  # an earlier sweep's, left in a reused working_dir
            own = self._cell_overrides(i)
            combo = (record or {}).get("combo")
            combo = combo if isinstance(combo, dict) else {}
            for name, (written, _) in axes.items():
                j = _index_of(written, own.get(name, _MISSING_SWEPT))
                elements_of[name][i] = j
                if j is None or name not in combo:
                    continue
                any_status[name][j].append(combo[name])
                if record.get("status") == "completed":
                    completed[name][j].append(combo[name])
        saved = self._saved_coordinates(run_id, axes)
        coordinates = {}
        for name, (written, read) in axes.items():
            if saved is not None:
                coordinates[name] = saved[name]
                continue
            values = []
            for j, text in enumerate(written):
                if not _holds_interpolation(str(text)):
                    values.append(text)  # written as itself: main's value
                    continue
                driver = None if read is None else read[j]
                voters = completed[name][j] or any_status[name][j]
                cast = [_value_key(v) for v in voters]
                if not cast:
                    values.append(text if driver is None else driver)
                elif len(set(cast)) == 1:
                    same = (
                        driver is not None
                        and _value_key(self._element_coord(driver)) == cast[0]
                    )
                    values.append(driver if same else voters[0])
                else:
                    values.append(text)
            # An element whose value keys as another element's coordinate
            # (job 0's `${hydra:job.num}` beside a written 0) would put two
            # elements' cells under one key, one result overwriting the
            # other: such an element keeps its text (#386).
            keys = [_value_key(self._element_coord(v)) for v in values]
            values = [
                text
                if keys.count(key) > 1 and _holds_interpolation(str(text))
                else value
                for value, key, text in zip(values, keys, written, strict=True)
            ]
            coordinates[name] = values
        if known:
            self._interpolated_cells = elements_of
        return coordinates, known

    def _saved_coordinates(self, run_id, axes) -> dict | None:
        """The coordinates this run saved in its manifest, when the manifest
        is this run's (its ``run_id``) and they fit the sweep's axes."""
        saved = self._saved_decision(run_id)
        if saved is None:
            return None
        coords = saved.get("coords")
        if not isinstance(coords, dict) or set(coords) != set(axes):
            return None
        if any(
            not isinstance(coords[name], list) or len(coords[name]) != len(written)
            for name, (written, _) in axes.items()
        ):
            return None
        return {name: [_restore_tags(v) for v in coords[name]] for name in axes}

    def _is_this_runs_dir(self, i: int, run_id) -> bool:
        """Whether job dir ``i`` is a cell of this run, whatever record it
        holds (a job may die before its first record over an earlier
        sweep's): every job of a run in this process; on a reload, a dir
        whose hydra.yaml names this run, or any dir of a sweep from before
        runs were named."""
        jobs = getattr(self, "jobs", None)
        if jobs and self.cfgs is not None and len(jobs) == len(self.cfgs):
            return True
        if run_id is None:
            return True
        stamps = self._run_stamps
        return bool(stamps) and i < len(stamps) and stamps[i] == run_id

    def _saved_decision(self, run_id) -> dict | None:
        """What this run (``run_id``) saved in its manifest about its
        interpolated overrides (`Manifest.interpolated`), else None."""
        from ._sweep_io import MANIFEST_FILE, Manifest

        if run_id is None or not (self.working_dir / MANIFEST_FILE).exists():
            return None
        saved = Manifest.load_or_new(self.working_dir, []).interpolated
        if not isinstance(saved, dict) or saved.get("run_id") != run_id:
            return None
        return saved

    def _this_runs_record(self, i: int, run_id) -> dict | None:
        """Job dir ``i``'s status record when this run (``run_id``) wrote
        it, or any record of a sweep from before runs were named (as
        `record_of_another_run` takes it), its combo's tagged values
        restored; else None."""
        from ._resume import read_cell_status

        record = read_cell_status(self.multirun_working_dirs[i])
        if not isinstance(record, dict):
            return None
        if run_id is not None and record.get("run_id") != run_id:
            return None
        combo = _record_combo(record)
        if combo is not None:
            record = dict(record, combo=combo)
        return record

    def _cell_overrides(self, i: int) -> dict:
        """Job ``i``'s own overrides, parsed as the sweep's are, its
        interpolations unresolved: what place its cell on an axis whose
        override holds an interpolation (#353). In a run, its JobReturn's;
        on a reload, its snapshot's (`_sweep_io.job_override_texts`:
        ``overrides.yaml``, else, when that file cannot be read or holds no
        list of overrides Hydra parses, the same list its ``hydra.yaml``
        holds, ``hydra.overrides.task``; else its standing record's, #465): a
        completed cell is not lost to one damaged file. Empty when none can
        be read, with a warning naming them: the cell then keys by its
        record's value, which an element each
        job resolved for itself (a clock, a counter) does not match: such a
        cell reloads without a result (listed as not run)."""
        from ._console import warn_best_effort

        own, errors = self._read_cell_overrides(i)
        if own is not None:
            return own
        warn_best_effort(
            f"reload: the overrides of cell {str(self.multirun_working_dirs[i])!r} could not be "
            f"read from overrides.yaml ({_error_line(errors[0])}) nor from "
            f"hydra.yaml ({_error_line(errors[1])}), and its status record holds "
            "none, so it is placed on an axis "
            "whose override holds an interpolation by the value its record holds: "
            "on an element each job resolved for itself, which that value does "
            "not match, it reloads without its result.",
            UserWarning,
            stacklevel=3,
        )
        return {}

    def _read_cell_overrides(self, i: int) -> tuple[dict | None, list]:
        """Job ``i``'s own overrides, parsed (`_cell_overrides`), and why
        not: ``(None, [one error per file])`` when its snapshot does not say
        them (`_sweep_io.job_override_texts`)."""
        texts, errors = self._cell_override_texts(i)
        if texts is None:
            return None, errors
        return self._parse_overrides(texts), []

    def _cell_override_texts(self, i: int) -> tuple[list[str] | None, list]:
        """Job ``i``'s own overrides as its sweeper wrote them, and why not
        (`_read_cell_overrides`): in a run, its JobReturn's; on a reload, its
        snapshot's (`_sweep_io.job_override_texts`), else, where the
        snapshot does not say them (lost, damaged, or never written:
        ``hydra.output_subdir=null``), its standing record's
        (`_sweep_io.recorded_override_texts`), which the job wrote too
        (#465). A record that does not stand is not the dir's job's."""
        from ._sweep_io import job_override_texts, recorded_override_texts

        jobs = getattr(self, "jobs", None)
        if jobs and len(jobs) == len(self.cfgs) and jobs[i].overrides is not None:
            return list(jobs[i].overrides), []
        texts, errors = job_override_texts(
            snapshot_path(
                self.multirun_working_dirs[i], output_subdir=self.output_subdir
            )
        )
        if texts is None:
            judged = self._judged(i)
            recorded = recorded_override_texts(judged.record) if judged.stands else None
            if recorded is not None:
                return recorded, []
        return texts, errors

    def _own_grid_keys(self, judged: list) -> dict[int, str | None]:
        """``{job index: grid key}`` of each job dir no record of which
        stands (``judged``, each dir's `_judged`): the cell its job's own
        overrides name in its snapshot (`_cell_override_texts`), each swept
        override matched, as text, to the one the sweeper wrote for an
        element (`_written_job_texts`), so the key holds under any order its
        sweeper ran the jobs in (``shuffle()``), on an axis each job resolved
        for itself (#353), and for a swept string its job reads back as
        another type (``'2017'`` as 2017, which a ``str`` field takes back).
        None for a dir whose snapshot does not say, or names no cell of the
        grid: it names no cell, never one guessed from its position or its
        config, and a warning names each such dir as unreadable."""
        from ._console import warn_best_effort
        from ._sweep_io import combo_key

        dirs = self.multirun_working_dirs or ()
        wanted = [
            i
            for i, judgement in enumerate(judged)
            if not judgement.stands or judgement.record is None
        ]
        if not wanted:
            return {}
        names = self._swept_param_names()
        written = self._written_job_texts()
        # Each element's coordinate, as its job received it
        # (`_received_coordinates`): an axis two elements of which received
        # one value has fewer coordinates than elements.
        received = self._received_elements or {}
        coords = {
            n: self._sanitize_coordinate_for_xarray(
                multirun(received[n])
                if n in received
                else self.multirun_task_overrides[n]
            )
            for n in names
        }
        keys: dict[int, str | None] = {}
        unread: list[str] = []
        for i in wanted:
            own, errors = self._cell_override_texts(i)
            elements = None if own is None else _grid_elements(own, written, names)
            combo = (
                None
                if elements is None
                or any(j >= len(coords[n]) for n, j in elements.items())
                else {n: coords[n][j] for n, j in elements.items()}
            )
            keys[i] = None if combo is None else combo_key(combo)
            if combo is None:
                why = (
                    f"its overrides name no cell of the grid: {own!r:.80}"
                    if own is not None
                    else f"overrides.yaml: {_error_line(errors[0])}; "
                    f"hydra.yaml: {_error_line(errors[1])}"
                )
                unread.append(f"{str(dirs[i])!r} ({why})")
        if unread:
            warn_best_effort(
                f"reload: {len(unread)} cell dir(s) hold no record of their cell "
                "that stands, and their Hydra snapshot does not say which cell they "
                "ran, so each names no cell, and its grid cell reloads as not run: "
                + "; ".join(unread[:5])
                + (" ..." if len(unread) > 5 else ""),
                UserWarning,
                stacklevel=4,
            )
        return keys

    def _written_job_texts(self) -> dict[str, list[str]]:
        """``{swept name: the override its sweeper wrote for each element}``,
        in the grid's order (`_sweep_job_texts`, of the sweep's
        multirun.yaml): what a job's own override is matched against, as
        text (`_own_grid_keys`, `_received_coordinates`)."""
        loaded = read_multirun(self.working_dir)
        return _grid_job_texts(multirun_task(loaded, self.working_dir))

    def _received_coordinates(self, output: dict, raw: list[str]) -> tuple[dict, bool]:
        """`multirun_task_overrides` (``output``) with each element of an
        axis whose override holds no interpolation (`_axis_coordinates`
        reads those) as its job received it, and whether the sweep's cells
        were known (until they are, ``output`` as it is). An element's
        coordinate is the swept value received by the job whose own
        override is the text the sweeper wrote for it (`_written_job_texts`;
        `_cell_override_texts`), where that keys otherwise than the element
        as written: a ``float`` field takes ``'1'`` as 1.0, and a raw
        ``choice(...)`` sweep (or a keyword sweep run before #341) writes a
        string bare, so there ``'1e3'`` reaches a ``str`` field as
        ``'1000.0'`` and ``'null'`` an ``Optional[str]`` field as None. The
        value is the one the job's record holds, whatever its
        type (an Enum's member as its record names it), else, for a job
        that died before its record, its config's. The cell is then the one
        its job, its record, the manifest and every view key it by. An
        element no job ran keeps its written value, which becomes the
        received one once its cell runs.
        Two elements that received one value are one cell, the first's:
        run() refuses such a pair of scalars, by its duplicate-value guard,
        but two lists or dicts their jobs merge into one value both run (an
        axis written with ``${...}`` is not read here: its cells key by
        element). Not saved in
        the manifest: the jobs' records and snapshots give it on every read.
        The per-element coordinates are kept for `_own_grid_keys`.

        A value is received as written only where both its text, as the
        cell's key holds it (`combo_key`, which keeps a dict's key order: a
        job merges a swept dict into its default's order), and its type
        (`combo_text`) are the element's: a ``str`` field takes ``1`` as
        ``'1'``, and an ``int`` field ``'1'`` as 1, values whose text is
        alike, so compared by text alone the coordinate kept the type
        written, and ``ds.sel`` by the value the task received raised
        KeyError."""
        from ._sweep_io import combo_key, combo_text

        def as_keyed(name: str, value: Any) -> tuple[str, str]:
            combo = {name: value}
            return combo_key(combo), combo_text(combo)

        dirs, cfgs = self.multirun_working_dirs, self.cfgs
        if not (dirs and cfgs is not None and len(dirs) == len(cfgs)):
            return output, False
        interpolated = {
            _override_parser().parse_overrides([t])[0].get_key_element().split("+")[-1]
            for t in raw
            if _holds_interpolation(t)
        }

        # In the run, each job's own config, as its job took it (a dir
        # several cells share holds one record); on a reload, as each job's
        # standing record names it, where it can (`_received_value`).
        jobs = getattr(self, "jobs", None)
        in_run = bool(jobs) and len(jobs) == len(cfgs)
        recorded: list[dict | None] = []
        for i in range(0 if in_run else len(cfgs)):
            judged = self._judged(i)
            record = judged.record if judged.stands else None
            recorded.append(_record_combo(record))

        def received(i: int, name: str) -> Any:
            known = self._job_choices(i)
            choices = known or {}

            def read(as_written: set[str], job_hydra: Any = None) -> Any:
                try:
                    return _swept_combo(
                        cfgs[i],
                        [name],
                        lambda n: None if choices.get(n) is None else str(choices[n]),
                        self._sanitize_coordinate_for_xarray,
                        as_written,
                        job_hydra,
                    )[name]
                except Exception:  # noqa: BLE001 - a config without it: no reading
                    return _NOT_TAKEN

            as_written: set[str] = set()
            value = read(as_written)
            if as_written and (in_run or name in (recorded[i] or {})):
                # A node the driver cannot resolve (`_node_as_read`): as the
                # job's record holds it, as `_combo_of_cfg` keys the cell,
                # even where its value as written would not round-trip (a
                # dict keyed by numbers), which kept the two apart on a
                # reload, every cell NaN (round 18, R2).
                return self._recorded_value(i, name)
            if in_run:
                # As the job's record holds it, which a reload reads: the
                # member an Enum field received labelled the run's cell,
                # and its text the reload's, so `ds.sel` by one raised
                # KeyError on the other.
                return _as_recorded_value(value)
            if recorded[i] is None or name not in recorded[i]:  # type: ignore[operator]
                # A job with no record (it died before its first, or the
                # record was lost): its config's value, as its snapshot
                # holds it. A swept dict reads merged into its key's
                # default, the value the job received, which `show` names
                # it by from the same snapshot (#447). A node that reads
                # Hydra's `hydra` resolver (`${hydra:runtime.output_dir}`)
                # resolves against the job's own HydraConfig, which the
                # snapshot records too (#465). Not a config group's
                # sub-config, which a dict may be where the job's choices
                # are unknown or name an option for ``name``, nor a dict
                # still read as written (`_node_as_read`), which its job
                # resolved otherwise. A choice of None names none: the
                # defaults list's `optim: null`, as the driver reads it
                # above.
                job_hydra = self._job_hydra(i) if as_written else None
                if job_hydra is not None:
                    as_written = set()
                    value = read(as_written, job_hydra)
                group = known is None or known.get(name) is not None
                if isinstance(value, Mapping) and (group or as_written):
                    return _NOT_TAKEN
                return value
            return self._received_value(value, recorded[i], name)

        written_texts: dict[str, list[str]] | None = None
        own: list | None = None
        output = dict(output)
        for name, elements in list(output.items()):
            if name in interpolated or not isinstance(elements, multirun):
                continue
            written = [as_keyed(name, self._element_coord(e)) for e in elements]
            values = [received(i, name) for i in range(len(cfgs))]
            got = {as_keyed(name, v) for v in values if v is not _NOT_TAKEN}
            if got <= set(written) and len(got) == len(written):
                continue  # every element ran, each received as written
            if written_texts is None:
                written_texts = self._written_job_texts()
                own = [self._cell_override_texts(i)[0] for i in range(len(cfgs))]
            texts = written_texts.get(name, [])
            if len(texts) != len(elements):
                continue
            coords = []
            for j, text in enumerate(texts):
                ran = {
                    as_keyed(name, values[i]): values[i]
                    for i in range(len(cfgs))
                    if own[i] is not None  # type: ignore[index]
                    and text in own[i]  # type: ignore[index]
                    and values[i] is not _NOT_TAKEN
                }
                coord = elements[j]
                if len(ran) == 1:
                    ((key, value),) = ran.items()
                    if key != written[j]:
                        coord = value
                coords.append(coord)
            self._received_elements[name] = coords
            kept: dict[str, Any] = {}
            for coord in coords:
                kept.setdefault(combo_key({name: self._element_coord(coord)}), coord)
            output[name] = multirun(list(kept.values()))
        return output, True

    def _interpolated_names(self) -> dict[str, list]:
        """{swept name: the element of each of this run's cells} for the
        swept overrides that hold an interpolation, once the cells are
        known; else {}."""
        self.multirun_task_overrides  # noqa: B018 - computes it
        return self._interpolated_cells or {}

    def _element_coord(self, value: Any) -> Any:
        """One element of a swept axis as the grid's coordinates hold it."""
        return self._sanitize_coordinate_for_xarray(multirun([value]))[0]

    @staticmethod
    def pre_task(*args: Any, **kwargs: Any) -> None:
        """Called prior to `task`

        This can be useful for doing things like setting random seeds,
        which must occur prior to instantiating objects for the evaluation
        task.

        Notes
        -----
        This function is automatically wrapped by `zen`, which is responsible
        for parsing the function's signature and then extracting and instantiating
        the corresponding fields from a Hydra config object – passing them to the
        function. This behavior can be modified by `self.run(pre_task_fn_wrapper=...)`
        """

    @staticmethod
    def task(*args: Any, **kwargs: Any) -> Any:
        """User-defined task that is run by the workflow. This should be
        a static method.

        Arguments will be instantiated configuration variables.  For example,
        if the the workflow configuration is structured as::

            ├── eval_task_cfg
            │    ├── trainer
            |    ├── module
            |    ├── another_config

        The inputs to `task` can be any of the three configurations:
        `trainer`, `module`, or `another_config` such as::

            @staticmethod
            def task(trainer: Trainer, module: LightningModule) -> None:
                trainer.fit(module)

        Notes
        -----
        This function is automatically wrapped by `zen`, which is responsible
        for parsing the function's signature and then extracting and instantiating
        the corresponding fields from a Hydra config object – passing them to the
        function. This behavior can be modified by `self.run(task_fn_wrapper=...)`
        """
        raise NotImplementedError()

    def validate(self, include_pre_task: bool = True):
        """Validates that the configuration will execute with the user-defined evaluation task

        Raises
        ------
        ConfigValidationError
            The config lacks a field that ``task`` (or ``pre_task``)
            requires, or a signature cannot be read. While hydra-zen is
            imported, it is also hydra-zen's ``HydraZenValidationError``,
            which this raised before mushin had a ``zen`` of its own.
        """
        if include_pre_task:
            zen(_signed(self.pre_task)).validate(self.eval_task_cfg)

        # As run() prepares it: `mushin_resume` is injected, never a field.
        try:
            task = _prepare_task(self.task)[0]
        except (TypeError, ValueError):  # no signature to read: zen says so
            task = self.task
        zen(task).validate(self.eval_task_cfg)

    def _takes_own_keyword(self, name: str) -> bool:
        """Whether this sweep's task, pre_task or config takes a parameter
        named ``name`` too, one of run()'s own keywords."""
        return (
            _takes_param(getattr(self, "task", None), name)
            or _takes_param(getattr(self, "pre_task", None), name)
            or name in _config_field_names(self.eval_task_cfg)
        )

    def _own_keyword_way(self, name: str, value: Any) -> str:
        """How to pass ``value``, given to run()'s keyword ``name``, to the
        task's ``name`` instead: the override, as a Python string literal so
        that it pastes as written (JSON's is one, always double-quoted), or
        why no override delivers it as written (`_own_keyword_override`).
        hydra-zen's markers are taken as mushin's (a sweep, not a list).

        For no value (`_NOT_GIVEN`), the override's form, with a placeholder
        that does not paste as an ``overrides=[...]`` list (pasted, a
        ``...`` reached the task as the string ``'...'``); then, where
        run()'s default for ``name`` is a value a caller writes, the exact
        override for it, labelled with that value: run() takes a value
        equal to its default as no value (`_own_run_keywords`), so
        ``resume=False`` meant for the task lands here, and is told the
        override that hands it False."""
        if value is _NOT_GIVEN:
            way = (
                f"Pass the task's value as an override, `++{name}=<value>` "
                "in `overrides`"
            )
            # A run() of a subclass's own may not take `name` at all.
            default = self._own_run_defaults().get(name, _NOT_GIVEN)
            override = None
            # Labelled only where the ambiguity is: `_own_run_keywords`
            # takes a caller's value equal to the default, of its exact
            # type, as none, so a default a caller can write (a literal,
            # `_written_as_literal`) that an override delivers. `wait`'s
            # default is a marker no caller writes (run() tells `wait=True`
            # from it), the version base's a str subclass no caller writes
            # either, and no override hands a task the `zen` wrapper.
            if _written_as_literal(default):
                override, _ = _own_keyword_override(name, default)
            if override is None:
                return f"{way}."
            return (
                f"{way}; for {default!r}, "
                f"`overrides=[{json.dumps(override, ensure_ascii=False)}]` "
                f"({default!r} is run()'s default for `{name}`, which run() "
                "cannot tell from no value given)."
            )
        value = as_mushin_marker(name, value)
        override, why = _own_keyword_override(name, value)
        if override is None:
            how = "swept" if isinstance(value, multirun) else "passed"
            return (
                f"{value!r} cannot be {how} to it as written: {why}. Pass "
                "values an override hands the task as written (a value fixed "
                "keeps a string's quotes)."
            )
        return (
            "Pass that one as an override: "
            f"`overrides=[{json.dumps(override, ensure_ascii=False)}]`."
        )

    def _own_keyword_advice(self, name: str, value: Any = _NOT_GIVEN) -> str | None:
        """For a refusal that concerns run()'s keyword ``name``: where this
        sweep's task, pre_task or config takes a ``name`` too, the sentences
        that say so and how to pass ``value`` to it (`_NOT_GIVEN` when the
        caller passed none); else None."""
        if not self._takes_own_keyword(name):
            return None
        return (
            f"`{name}` is run()'s own parameter, and this sweep's task, "
            f"pre_task or config also takes a `{name}`. "
            + self._own_keyword_way(name, value)
        )

    @contextlib.contextmanager
    def _checking_own(self, **given: Any) -> Iterator[None]:
        """run()'s check of its own keywords ``given`` (name: value as
        passed): a TypeError, ValueError or AttributeError it raises gains
        `_own_keyword_advice` for each that this sweep's task also takes, so
        a value meant for the task (``sample=multirun([1, 2])``) is told
        how to reach it, in place of a refusal that names only run()'s."""
        try:
            yield
        except (TypeError, ValueError, AttributeError) as error:
            advice = [
                a
                for name, value in given.items()
                if (a := self._own_keyword_advice(name, value)) is not None
            ]
            if not advice:
                raise
            raise _with_advice(error, advice) from error

    def _own_run_defaults(self) -> dict[str, Any]:
        """run()'s own keywords, for this workflow's run(), each with its
        default."""
        import inspect

        return {
            name: param.default
            for name, param in inspect.signature(type(self).run).parameters.items()
            if param.kind is inspect.Parameter.KEYWORD_ONLY
        }

    def _own_run_keywords(self, given: Mapping[str, Any]) -> dict[str, Any]:
        """run()'s own keywords, for this workflow's run(): each name with
        the value the caller passed, or `_NOT_GIVEN` where it passed none
        (its default stands). A value equal to the default, and of its
        exact type, counts as none: run() has no other way to tell it
        (`_own_keyword_way` says so where it matters)."""
        values = {}
        for name, default in self._own_run_defaults().items():
            value = given.get(name, _NOT_GIVEN)
            if value is default or (
                type(value) is type(default) and _same_element(value, default)
            ):
                value = _NOT_GIVEN
            values[name] = value
        return values

    def run(
        self,
        *,
        working_dir: str | None = None,
        sweeper: str | None = None,
        launcher: str | None = None,
        launcher_config: Mapping[str, Any] | None = None,
        overrides: list[str] | None = None,
        task_fn_wrapper: Callable[[Callable[..., T1]], Callable[[Any], T1]]
        | None = zen,
        pre_task_fn_wrapper: Callable[[Callable[..., None]], Callable[[Any], None]]
        | None = zen,
        version_base: str | type[Any] | None = _VERSION_BASE_DEFAULT,
        to_dictconfig: bool = False,
        config_name: str = "mushin_workflow",
        job_name: str = "mushin_workflow",
        with_log_configuration: bool = True,
        on_error: str = "raise",
        resume: bool = False,
        capture_env: bool = False,
        dry_run: bool = False,
        confirm_above: int | None = None,
        max_total_seconds: float | None = None,
        sample: int | None = None,
        sample_seed: int = 0,
        cache_dir: str | None = None,
        wait: bool = _WAIT_DEFAULT,
        **workflow_overrides: str | int | float | bool | multirun | hydra_list,
    ):
        """Run the experiment.

        Individual workflows can explicitly define `workflow_overrides` to improve
        readability and undstanding of what parameters are expected for a particular
        workflow.

        Parameters
        ----------
        task_fn_wrapper: Callable[[Callable[..., T1]], Callable[[Any], T1]] | None, optional (default=zen)
            A wrapper applied to `self.task` prior to launching the task.
            The default is mushin's own `zen`
            (``mushin.workflows.zen``), which behaves as hydra-zen's
            ``zen`` did as this default: it resolves the job's config in
            place, then calls the task with the config fields its
            signature names, each config among them instantiated. Unlike
            hydra-zen's, it hands the task an escaped interpolation
            (``\\${x}``) as the text ``${x}``, and a parameter named like
            one of ``DictConfig``'s methods (``items``, ``keys``, ``get``,
            ...) the config's value, not that method. hydra-zen's ``zen``
            may still be passed. Specify `None` for no wrapper to be
            applied: each cell then calls the task with the job's config
            alone (``task(cfg)``), which run() checks the task can take.
            Before launch, run() refuses a parameter of the task that no
            field or override provides only under a ``zen``; another
            wrapper calls the task as it likes.

        working_dir: str (default: None, the Hydra default will be used)
            The directory to run the experiment in.  This value is used for
            setting `hydra.sweep.dir`. One holding an interpolation
            (``${oc.env:SWEEP_ROOT}/exp``, ``${hydra:job.name}``, a resolver
            of your own) is resolved once, before the launch, against the
            sweep's own config, and every cell runs under the dir it names,
            which a resume, a dry run's summary and ``wait=False`` read too.
            One that writes out as it is what only each job's config holds
            (``${hydra:runtime.output_dir}``, ``${hydra:job.num}``, a swept
            parameter or config group, ``${hydra:overrides.task}``), or that
            cannot be resolved, raises a ``ValueError`` before anything is
            written; per-cell naming is ``hydra.sweep.subdir``'s. A run
            refuses, with a ``ValueError``, a ``working_dir`` another
            ``run()`` or `mushin.collect` is running in, from any process:
            it holds a lock there (``mushin_jobs/driver.lock``) until it
            returns, which the system releases when its process ends. And
            it refuses a ``working_dir`` whose
            earlier jobs, submitted by ``launcher="submitit_slurm"`` or
            ``"submitit_local"``, may still be queued or running, whatever
            launcher it uses: a ``ValueError``, or a ``RuntimeError`` when
            ``scontrol`` gives no answer it can read or the jobs were sent to
            other clusters (``--clusters``). Where those jobs cannot be
            checked (no ``scontrol``, or a ``"submitit_local"`` run of
            another host), it warns and runs, unless they are a ``wait=False``
            run's not yet collected: that is a ``RuntimeError``, since running
            would replace the ``multirun.yaml`` that `mushin.collect` reads.

        sweeper: str | None (default: None)
            The configuration name of the Hydra Sweeper to use (i.e., the override for
            `hydra/sweeper=sweeper`)

        launcher: str | None (default: None)
            The configuration name of the Hydra Launcher to use (i.e., the override for
            `hydra/launcher=launcher`)

        launcher_config: Mapping[str, Any] | None (default: None)
            Fields for the selected ``launcher``, applied as
            ``hydra.launcher.<key>=<value>`` overrides: no hand-rolled
            strings. A mapping value (``additional_parameters={"requeue":
            True}``) is merged into the field, whatever keys it has. Pair with `mushin.slurm` for cells that each run as
            one SLURM job, e.g. ``run(launcher="submitit_slurm",
            launcher_config=mushin.slurm(gpus=1, partition="gpu"))``, or
            with `mushin.submitit_slurm_config` for DDP cells, a task per GPU.
            ``cells_per_job`` (``mushin.slurm(..., cells_per_job=20)``) has
            each job run several cells, one after another, on
            ``"submitit_slurm"`` or ``"submitit_local"`` only. Requires
            ``launcher=``.

        overrides: List[str] | None (default: None)
            Parameter overrides not considered part of the swept workflow
            parameter set (which are exposed via `multirun_task_overrides`).

        version_base : Optional[str], optional (default="1.3")
            The Hydra compatibility version governing default behaviors.
            - An explicit version string like "1.3" selects the defaults of
              that Hydra version.
            - `None` selects the defaults of the installed Hydra version.
            On Hydra 1.4 and later, which deprecate the parameter, the
            default and `None` are not passed to Hydra (1.4 has only its own
            defaults); an explicit version is, so Hydra warns, and raises for
            one it no longer supports, such as "1.1".
            Regardless of `version_base`, each job runs in its own working
            directory, where it writes its cell's record and metrics: `run`
            sets ``hydra.job.chdir=True``, and refuses an override that sets
            it to anything else (false, null, a sweep, a delete) before
            launching. A task reads the launch directory with
            `mushin.original_cwd`.

        to_dictconfig: bool (default: False)
            If ``True``, convert a ``dataclasses.dataclass`` to a ``omegaconf.DictConfig``. Note, this
            will remove Hydra's capability for validation with structured configurations.

        config_name : str (default: "mushin_workflow")
            Name of the stored configuration in Hydra's ConfigStore API. It
            is stored there for the launch only: afterwards the store holds
            under this name what it held before (a config of the caller's
            own, or nothing).

        job_name : str (default: "mushin_workflow")
            Name of job for logging.

        with_log_configuration : bool (default: True)
            If ``True``, enables the configuration of the logging subsystem from the loaded config.
            Hydra configures logging for the launch and each job
            (``hydra.hydra_logging``, ``hydra.job_logging``); once run()
            returns, the caller's logging is as it was, in a script or a
            ``@hydra.main`` app alike: each logger's handlers, filters,
            level, ``propagate`` and ``disabled``, its handlers kept open
            through the launch, so a log file opened in mode ``"w"``
            (``logging.basicConfig(filename=..., filemode="w")``) keeps
            getting its lines. Hydra's own handlers (its console one, a job's
            log file) are not left on the caller's loggers.

        **workflow_overrides: str | int | float | bool | multirun | hydra_list
            These parameters represent the values for configurations to use for the
            experiment.

            Passing `param=multirun([1, 2, 3])` will perform a multirun over those
            three param values, whereas passing `param=hydra_list([1, 2, 3])` will
            pass the entire list as a single input. Both are mushin's own
            (`mushin.multirun`, `mushin.hydra_list`); hydra-zen's are
            taken as mushin's, with a ``DeprecationWarning``.

            A value of another type than None, a bool, an int, a float or a
            str (a ``Path``, an ``Enum``), fixed, swept or inside a list or
            dict, is written into the override as its text, which run()
            checks its job's config reads back as the value before launch: a
            field typed as it (``p: Path`` in a dataclass config) does, and
            the task receives the value; an untyped key (every
            ``mushin.sweep`` config's) would hand it the text, and run()
            refuses the value then. A NumPy or torch scalar
            (``np.int64(3)``, a 0-d tensor), fixed or swept, is the Python
            number it holds; an OmegaConf ``ListConfig`` or ``DictConfig``
            is the list or dict it holds as written, each interpolation in
            it (``${lr}``) resolved by each job, as a plain one's is.

            run() refuses before launch the string ``'???'``, anywhere in a
            value, swept or fixed: OmegaConf reads it as a missing value
            wherever a config holds it. It refuses a string the sweep's
            YAML files would not give back as itself on the installed
            OmegaConf (2.3 writes U+0085, NEXT LINE, as a line break, which
            reads back as a space): the run's dataset, a reload and
            `mushin.show` would hold the string it reads back as.

            These values will be appended to the `overrides` for the Hydra job.
            A task parameter named like one of run()'s own keywords cannot be
            passed this way: pass it as an override, ``++name=<value>`` in
            ``overrides``. run()'s error gives the exact override when it
            refuses such a value; when it finds the task's parameter
            unprovided, it gives that form, and the exact override for
            run()'s default, a value it cannot tell from none given
            (``resume=False``).

        dry_run : bool (default: False)
            Preview the grid (cell count + per-axis values) and return a summary
            dict without launching any job.

        confirm_above : int | None (default: None)
            Refuse to launch a sweep with more than this many cells (raising a
            ``ValueError``). ``MUSHIN_MAX_CELLS`` supplies a default ceiling;
            one that is not a whole number of cells (``1e4``, ``10,000``)
            raises a ``ValueError`` instead of turning the gate off, and an
            empty one means unset.

        max_total_seconds : float | None (default: None)
            Graceful wall-clock budget: once exhausted, remaining cells are
            skipped (NaN, ``self.skipped``) and a later ``resume=True`` finishes
            them. One deadline for the whole sweep, timed from its first
            computed cell: under a parallel launcher (joblib, submitit) every
            worker stops starting cells once it passes. Disabled (with a
            warning in the cell's own process) for a cell run as one of
            several ranks or tasks (a multi-rank DDP launch, or a submitit job
            with ``tasks_per_node > 1``, ``submitit_local`` included), because
            each checks it at its own moment: DDP could hang, or a late task
            record the cell skipped. When ``launcher_config`` gives each cell
            several tasks, ``run()`` also warns before it submits anything.

        sample : int | None (default: None)
            Run a random ``sample``-cell subset of the grid (rest NaN) for fast
            exploration; deterministic (``sample_seed`` varies the subset). It
            cannot be combined with ``resume=True``: a later resume without
            ``sample`` keeps the sampled cells and runs the rest.

        cache_dir : str | None (default: None)
            Content-addressed cache of completed cells shared across
            ``working_dir``\\ s: a cell whose config, task source and the
            project code the task can run match a cached entry reuses it
            instead of recomputing.

        on_error : str (default: "raise")
            Failure policy for the sweep. Hydra's launchers run each job of
            a batch to its end, and a sweep is one batch unless
            ``hydra.sweeper.max_batch_size`` splits it. ``"raise"`` (the
            default) raises the first failing cell's exception once its
            batch has run, so the batches after it do not run (a resume
            runs them). ``"nan"`` enables fail-soft: a failing job is recorded (in
            ``self.failures`` and the on-disk sweep manifest), its grid cell
            becomes NaN, a ``UserWarning`` is emitted, and the sweep returns.

        wait : bool (default: True)
            ``False`` submits the sweep's jobs and returns without waiting on
            them, a summary dict in place of the result; once they have
            ended, `mushin.collect` (or ``collect()``) builds the result.
            Needs ``launcher="submitit_slurm"`` or ``"submitit_local"``, a
            ``working_dir``, and Hydra's basic sweeper. See
            `MultiRunMetricsWorkflow.run`.
        """
        # run()'s own keywords as the caller passed them (a subclass's run()
        # hands on the ones it takes itself), for the advice on one the task
        # takes too.
        own_given = {
            **self.__dict__.pop("_own_run_keywords_given", {}),
            **{
                k: v
                for k, v in locals().items()
                if k not in ("self", "workflow_overrides")
            },
        }
        # hydra-zen's `multirun` and `hydra_list`, which mushin's were until
        # mushin had its own, are taken as mushin's, with a warning; every
        # check below reads mushin's. A NumPy or torch 0-d scalar given as a
        # fixed value is the Python scalar it holds, as one swept is
        # (`_to_override_element`): that is what its job receives, so the
        # type check below takes `np.int64(3)` as it takes the same value in
        # a sweep, where it refused it.
        workflow_overrides = {
            k: _unwrap_scalar(as_mushin_marker(k, v))
            for k, v in workflow_overrides.items()
        }
        # `hydra=` (not a dotted `hydra.job.chdir=`, which sets Hydra's own
        # config) names Hydra's node, never a task parameter: the grid below
        # leaves Hydra's keys out, so it was dropped from a dry run's axes,
        # and the launch failed on it as a config-group override.
        for k in workflow_overrides:
            if k in _HYDRA_TOP_LEVEL:
                raise ValueError(_hydra_top_level_refusal(k))
        # A value run() refuses for one of its own keywords, where the task
        # (or pre_task, or config) takes a parameter of that name too, was
        # most likely meant for the task: each such refusal says how to pass
        # it there (`_checking_own`). `wait` is refused whatever its value
        # (below).
        with self._checking_own(on_error=on_error):
            if on_error not in ("raise", "nan"):
                raise ValueError(
                    f"`on_error` must be one of {{'raise', 'nan'}}, got {on_error!r}."
                )
        self._on_error = on_error

        # `wait` became run()'s own parameter (#345); before, `wait=` reached
        # the task. A value written for a task, pre_task or config `wait` is
        # refused, not taken for run()'s, whatever the value: the task would
        # silently stop receiving it.
        if wait is not _WAIT_DEFAULT and self._takes_own_keyword("wait"):
            raise ValueError(
                "`wait` is run()'s own parameter (it leaves the jobs running for "
                "`mushin.collect` when False), and this sweep's task, pre_task "
                f"or config also has a `wait`. {self._own_keyword_way('wait', wait)}"
            )
        detach = wait is False
        if wait is not _WAIT_DEFAULT and not isinstance(wait, bool):
            raise TypeError(f"`wait` must be True or False, got {wait!r}")
        if detach:
            why = _detach_refusal(launcher, sweeper, overrides, working_dir)
            if why is not None:
                raise ValueError(why)

        with self._checking_own(resume=resume):
            if resume and working_dir is None:
                raise ValueError("`resume=True` requires `working_dir` to be provided.")
        if working_dir is not None and not isinstance(working_dir, (str, os.PathLike)):
            with self._checking_own(working_dir=working_dir):
                raise TypeError(f"`working_dir` must be a path, got {working_dir!r}.")

        with self._checking_own(max_total_seconds=max_total_seconds):
            _check_count(
                "max_total_seconds", max_total_seconds, "seconds", positive=True
            )
        with self._checking_own(sample=sample):
            _check_count("sample", sample, "cells", positive=True)
        with self._checking_own(confirm_above=confirm_above):
            _check_count("confirm_above", confirm_above, "cells", positive=False)

        with self._checking_own(resume=resume, sample=sample):
            if resume and sample is not None:
                raise ValueError(
                    "`resume` and `sample` cannot be combined: sampling skips "
                    "cells by job index, which would overwrite already-completed "
                    "cells on a resume. Run WITHOUT `sample` and `resume=True` to "
                    "fill in the remaining cells."
                )

        # Normalize cache_dir to an absolute path NOW (before Hydra chdirs each
        # job into its own numeric dir). A relative/`~` cache_dir would otherwise
        # be dereferenced inside every cell's job dir, so cross-cell reuse would
        # silently never hit.
        if cache_dir is not None:
            with self._checking_own(cache_dir=cache_dir):
                cache_dir = str(Path(cache_dir).expanduser().resolve())

        launch_overrides = []
        # Each multirun axis: its name, its override key, its values, how each
        # is written, and whether `target_job_dirs=` built it, for the check
        # on swept strings below (#319).
        swept: list[tuple[str, str, list[Any], list[str], bool]] = []
        # Where each keyword axis's override is in `launch_overrides`, for the
        # check of swept strings to rewrite it.
        axis_at: dict[str, int] = {}
        # Each keyword whose value holds a leaf run() writes as its text
        # (`_text_leaves`): where its override is in `launch_overrides`, the
        # values its jobs are given (an axis's elements, or the one value),
        # and whether it is swept, for the check that its job reads the
        # text back as the value.
        as_text: dict[str, tuple[int, list[Any], bool]] = {}

        if overrides is not None:
            launch_overrides.extend(overrides)

        # Where `hydra.sweep.dir` sits in them, for the dir it names once
        # resolved (`_pinned_working_dir`, below).
        sweep_dir_at = len(launch_overrides)
        if working_dir is not None:
            # Quote the path: dirs named after params (`lr=0.1`) or containing
            # commas would otherwise be re-split by Hydra's override parser.
            launch_overrides.append(
                f"hydra.sweep.dir={_to_override_element(str(working_dir))}"
            )

        if sweeper is not None:
            launch_overrides.append(f"hydra/sweeper={sweeper}")

        if launcher is not None:
            launch_overrides.append(f"hydra/launcher={launcher}")

        if launcher_config is not None and not isinstance(launcher_config, Mapping):
            with self._checking_own(launcher_config=launcher_config):
                raise TypeError(
                    "`launcher_config` must be a mapping of the launcher's "
                    f"fields, got {launcher_config!r}."
                )
        if launcher_config is not None:
            if launcher is None:
                raise ValueError(
                    "`launcher_config` requires `launcher=`: its fields "
                    "configure that launcher (e.g. launcher='submitit_slurm' "
                    "with mushin.slurm(...), or mushin.submitit_slurm_config(...) "
                    "for DDP)."
                )
            if "cells_per_job" in launcher_config and launcher not in (
                *_MUSHIN_SUBMITIT,
                *_MUSHIN_SUBMITIT.values(),
            ):
                # Hydra's own error for a key the launcher's config lacks
                # says to append it with `+`, which would only fail later
                # (#348): name the launchers that have the field instead.
                raise ValueError(
                    "`cells_per_job` is a field of mushin's submitit launchers: "
                    "use launcher='submitit_slurm' (or 'submitit_local') to run "
                    f"several cells per job; launcher={launcher!r} has no such "
                    "field."
                )
            launch_overrides.extend(_launcher_config_overrides(launcher_config))
            tasks = _tasks_per_cell(launcher_config)
            if max_total_seconds is not None and tasks > 1:
                # Each task disables the budget for itself and says so in its
                # job's log (`_TaskRunner._multi_rank_world`); say it here
                # too, where the caller sees it (#370).
                import warnings

                warnings.warn(
                    "`max_total_seconds` is disabled for this sweep's cells: "
                    f"`launcher_config` gives each cell {tasks} tasks "
                    "(`tasks_per_node` x `nodes`), which would check the "
                    "deadline at different moments. Bound the jobs with the "
                    "launcher's time limit (e.g. `timeout_min`) instead.",
                    UserWarning,
                    stacklevel=2,
                )

        # Each job writes its record and metrics in its working directory,
        # the cell's own only under Hydra's chdir, which version_base >= 1.2
        # leaves off: set it, and refuse (a dry run too) an override that
        # would turn it off, delete it or sweep it (`_job_chdir`). A caller's
        # own `hydra.job.chdir=true` is kept as given.
        chdir_given, chdir_refusal = _job_chdir(launch_overrides)
        if chdir_refusal is not None:
            raise ValueError(chdir_refusal)
        if not chdir_given:
            launch_overrides.append("hydra.job.chdir=True")

        # Catch a typo'd override name BEFORE launching. mushin deliberately
        # allows overrides beyond the task's own parameters (values consumed by
        # `pre_task`, config-group choices, interpolations), so an unknown name is
        # not by itself an error. But a name that is a near-miss of a real target
        # (`lrate` for `lr`) is almost always a typo — left unchecked it is
        # `+`-appended as a config key nothing reads and surfaces as a phantom
        # constant sweep dimension. Only the head of a dotted path is checked
        # (`model.width` -> `model`). A task with `**kwargs` opts out, unless
        # mushin's `zen` wraps it: that hands `**kwargs` no field (it passes a
        # task the fields its signature names), so a typo there still reached
        # no cell. hydra-zen's may fill it (`unpack_kwargs=True`), and any
        # other wrapper calls the task as it likes: those keep the opt-out,
        # as does a task that can read any field another way (`zen_cfg`), or
        # after a `pre_call` or a pre_task that can (`_reads_any_field`),
        # which may consume any (`cfg.lr = cfg.lrate`).
        @functools.cache
        def run_groups() -> frozenset[str]:
            # The top-level keys of the overrides that name a config group,
            # as Hydra finds its groups for this run, on its search path too
            # (#448). Asked by the typo check only for a near miss.
            return _config_groups(
                self.eval_task_cfg,
                [
                    key
                    for key in (
                        # A keyword's `@package` off, as `_override_choice`
                        # takes a raw override's (`**{"opt@_global_": ...}`
                        # chooses an option of `opt`).
                        *(k.partition("@")[0] for k in workflow_overrides),
                        *(_override_choice(o)[0] for o in overrides or []),
                    )
                    if "." not in key
                    and key != "hydra"
                    and not key.startswith("hydra/")
                ],
                overrides or [],
                to_dictconfig=to_dictconfig,
                config_name=config_name,
                job_name=job_name,
                version_base=version_base,
            )

        jobdir = getattr(self, "_JOBDIR_NAME", None)
        task = getattr(self, "task", None)
        task_targets = _override_name_targets(task)
        closed = _override_name_targets(task, open_kwargs=False)
        wrapped_task = (
            _zen_of(task_fn_wrapper, task, _prepare_task)
            if task_targets is None and closed is not None
            else None
        )
        pre_task = getattr(self, "pre_task", None)
        # Not when the task can read any field another way: its zen's
        # `pre_call`, or `zen_cfg`, which hands it the whole config; nor
        # after a pre_task other than the default no-op that can.
        kwargs_unfilled = type(wrapped_task) is Zen and not (
            _zen_reads_any_field(wrapped_task, task)
            or (
                pre_task is not BaseWorkflow.pre_task
                and _reads_any_field(pre_task_fn_wrapper, pre_task, _signed)
            )
        )
        if kwargs_unfilled:
            task_targets = closed

        def reads_any_field() -> bool:
            # Whether the task, its zen's `pre_call`, or a pre_task before
            # it can read any field of the config (`_reads_any_field`).
            # Asked only for a near miss.
            return _reads_any_field(task_fn_wrapper, task, _prepare_task) or (
                pre_task is not BaseWorkflow.pre_task
                and _reads_any_field(pre_task_fn_wrapper, pre_task, _signed)
            )

        if task_targets is not None:
            # Explicit pre_task params are valid targets too; the default
            # `pre_task(**kwargs)` contributes nothing (targets is None -> set()).
            pre_targets = _override_name_targets(pre_task)
            # The base config's fields, of a dataclass (`make_config`'s) as of
            # a mapping: read as a mapping alone, a dataclass config named
            # none, so an override of one of its fields that a parameter's
            # name is near (`lrate` beside `lr`) was refused as a typo.
            cfg_names = _config_field_names(self.eval_task_cfg)
            real_targets = (
                task_targets
                | (pre_targets or set())
                | cfg_names
                | ({jobdir} if jobdir else set())
            )
            import difflib

            for k in workflow_overrides:
                # A group at a package is its group (`opt@model.optim` is
                # `opt`, not `opt@model`): its package may hold a dot.
                group, at, _ = k.partition("@")
                head = group if at else k.split(".", 1)[0]
                if head in real_targets:
                    continue
                # cutoff 0.5 fires on typos (`lrate`~`lr` .57, `epsilonn`~`epsilon`
                # .93) but clears deliberate extra names (`list_vals`~`epsilon` .13).
                near = difflib.get_close_matches(
                    head, sorted(real_targets), n=1, cutoff=0.5
                )
                # A config group's name is no typo, near a parameter's or
                # not (`speed` for `seed`): Hydra reads it as choosing one of
                # the group's options, wherever their package puts them.
                if (
                    near
                    and head not in run_groups()
                    and not _fields_read_key(
                        # Read by another field (`lr: ${lrate}`): no typo.
                        self.eval_task_cfg,
                        workflow_overrides,
                        overrides or [],
                        head,
                        run_groups(),
                    )
                ):
                    raise ValueError(
                        f"override `{head}` does not match any task parameter; "
                        f"did you mean {near[0]!r}? A mismatched name is appended "
                        "as a config key nothing reads and would appear as a "
                        "phantom constant sweep dimension. Rename it, or use "
                        f"`{near[0]}=` if that was intended."
                        + (
                            " The task's `**kwargs` would not take it: the "
                            "wrapper (`zen`) passes a task only the config "
                            "fields its signature names."
                            if kwargs_unfilled
                            else ""
                        )
                        + (
                            # A near miss of a closed signature's parameter
                            # stays refused under a function that can read
                            # any field: a typo would run every cell at the
                            # parameter's default, silently. Where one is
                            # meant to read it, these say how to keep it.
                            f" If `{head}` is meant to be read from the whole "
                            "config (by a pre_task or pre_call: "
                            f"`cfg.{near[0]} = cfg.{head}`), declare `{head}` "
                            "in the workflow's eval_task_cfg, or pass "
                            f'`{near[0]}="${{{head}}}"` beside it, which reads it.'
                            if reads_any_field()
                            else ""
                        )
                    )

        # The config groups the overrides name (`run_groups`): a group's
        # override takes `+` by the defaults list, not by a field
        # (`_cfg_missing_or_none`), a dict swept onto its key is refused
        # where its job chooses an option (`_dict_swept_onto_a_group`), and
        # its name is never taken for a typo'd parameter's (above).
        groups = run_groups()
        # Whether each job's config takes in more than the task config and
        # the overrides: an option of a config group an override chooses
        # (a keyword's or a raw one's), or what the defaults list names.
        composes_more = any(
            key.partition("@")[0] in groups
            for key in (
                *workflow_overrides,
                *(_override_choice(o)[0] for o in overrides or []),
            )
        ) or _defaults_name_any(self.eval_task_cfg)
        # A key given both as a keyword and in `overrides`: Hydra applies
        # one and drops the other, or, written with different prefixes
        # (`+model.depth=5,6` beside run()'s `++model.depth=3`), keeps both
        # and runs a job per value of the raw sweep, each set to the
        # keyword's value, while the grid counts one. Neither is what was
        # meant, and neither said so.
        raw_keys = {
            o.partition("=")[0].strip().lstrip("+"): o
            for o in overrides or []
            if "=" in o and not o.lstrip().startswith("~")
        }
        for k in workflow_overrides:
            raw = raw_keys.get(k)
            if raw is None:
                continue
            # A keyword naming a config group chooses its option, and a raw
            # `++model={width:8}` sets a value on the node that option
            # fills, merging into each job's option: two things, and Hydra
            # applies both. A raw `model=big` or `+model=big` chooses too.
            if k.partition("@")[0] in groups and raw.lstrip().startswith("++"):
                continue
            raise ValueError(
                f"`{k}` is given twice: as run()'s keyword and in "
                f"`overrides` ({raw!r}). Hydra would apply one "
                "and drop the other, or run the raw override's values "
                "each set to the keyword's. Give it once."
            )
        for k, v in workflow_overrides.items():
            # A bare list/tuple is the most common new-user slip (forgetting to
            # wrap sweep values). Give an actionable error instead of the generic
            # type-list one — `multirun`/`hydra_list` are UserList, not list/tuple,
            # so a real sweep argument is not caught here.
            if isinstance(v, (list, tuple)):
                raise TypeError(
                    f"`{k}` was given a bare {type(v).__name__}, {list(v)!r}. To "
                    f"sweep over these values, wrap them: "
                    f"`{k}=mushin.multirun({list(v)!r})`. To pass the list as a "
                    f"single (non-swept) argument value, use "
                    f"`mushin.hydra_list({list(v)!r})`."
                )
            if not _judged_by_its_text(v):
                value_check(k, v, type_=(int, float, bool, str, multirun, hydra_list))

            prefix = "+" if _cfg_missing_or_none(self.eval_task_cfg, k, groups) else ""
            if (
                prefix
                and k.partition("@")[0] not in groups
                # A path (`model/encoder`, `hydra/launcher`) names a group,
                # found among the run's groups or not.
                and "/" not in k.partition("@")[0]
                and k.split(".", 1)[0] != "hydra"
                and composes_more
            ):
                # A key the task config lacks, where the job's config takes
                # in more than it and the overrides (`composes_more`): an
                # option a config group's override chooses, or what the
                # defaults list names, may hold the key, wherever its
                # package puts it (under the group's key, `_global_`, at
                # `@foo`). `+` appends, which Hydra refuses onto a key that
                # one holds ("Could not append to config. An item is
                # already at 'model.width'"), so a field of a chosen option
                # (`model.width=3` beside `model=multirun([...])`), or one
                # an `_global_` experiment config sets, failed in every
                # job; with no prefix, Hydra refuses a key none holds. `++`
                # adds the key or overrides what holds it, as Hydra's
                # message advises. Never a group's own key, which Hydra
                # does not force-add (`++model=big`), nor `hydra.*`.
                prefix = "++"
            if (
                not prefix
                and isinstance(v, multirun)
                and len(v) > 0
                and all(isinstance(item, Mapping) for item in v)
            ):
                # A dict merges into the value the key holds, in its job.
                # Hydra's `key=` merges it under struct mode, which refuses a
                # key that value lacks, anywhere in it ("Could not override",
                # a dict an interpolation there names included); `++` merges
                # it with struct mode off, adding such a key, as `+` does
                # onto a key that holds a value. So each job takes a dict as
                # run() wrote it onto a field whose default a factory makes,
                # while it took that field for absent and wrote `+` (9331d5a).
                # Only where every value is a dict: Hydra refuses `++` for a
                # config group's option name ("force-add of config groups is
                # not supported: '++model=big'"), which an axis holding
                # anything else may be: an option beside a dict, where the
                # defaults list names the group but chooses none of its
                # options (`{"model": None}`; where one is chosen, a dict
                # on the group's key is refused below).
                prefix = "++"

            if isinstance(v, multirun) and not v:
                # Hydra's `choice()` takes no empty sweep: the run failed with
                # a parse error of an override run() wrote (`+v=choice()`),
                # the user never did, a dry run too.
                raise ValueError(
                    f"`{k}` sweeps no value (`multirun([])`): a sweep needs at "
                    "least one. Give it the values to sweep, or leave the key out."
                )
            if isinstance(v, multirun):
                # A repeated axis value cannot form a well-defined coordinate:
                # two cells would share a combo key (silently collapsing to the
                # last, and making `.sel` ambiguous). Repeat trials belong on a
                # distinct axis (e.g. seed), not as duplicate values.
                keys = [_scalar_repr(item) for item in v]
                if len(set(keys)) != len(keys):
                    dupes = sorted(
                        {
                            repr(item)
                            for item, kk in zip(v, keys, strict=True)
                            if keys.count(kk) > 1
                        }
                    )
                    raise ValueError(
                        f"`{k}` has duplicate sweep values {', '.join(dupes)}; a "
                        "repeated axis value collapses to a single cell. Use "
                        "distinct values, or add a separate axis (e.g. seed) for "
                        "repeat trials."
                    )
                # A Hydra `choice(...)` sweep rather than a comma-joined
                # string: `choice(...)` always yields a sweep, even of one
                # element (so a length-1 multirun stays a swept dimension),
                # and each element is serialized and quoted so that a value
                # holding a comma, a space or '=' is not re-split by Hydra's
                # override parser. The check of swept strings below turns an
                # axis into a comma sweep where `choice()` would not hand a
                # string to its job as written (#319).
                written = [_to_override_element(item) for item in v]
                for item, text in zip(v, written, strict=True):
                    _refuse_unreadable_interpolation(k, item, text)
                # Hydra's `choice()` takes no null element (its arguments are
                # typed), so an axis holding None failed with Hydra's parse
                # error, in a dry run too, out of the grid count below. It is
                # written as a comma sweep (`_sweep_text`), which writes None
                # as `null`, as it is written inside a list or dict element;
                # the check below then writes its strings as `choice()`
                # would, but those it would not hand over. One that can only
                # be `choice()` (`_writes_choice`) is refused.
                none = any(item is None for item in v)
                if none and _writes_choice(written):
                    raw = ",".join(written)
                    which = (
                        "a raw comma sweep"
                        if len(v) > 1
                        # A keyword None is refused by the type check above.
                        else "a raw override (a one-value axis is then fixed)"
                    )
                    where = (
                        "for an axis holding `${`" if len(v) > 1 else "for one value"
                    )
                    raise ValueError(
                        f"`{k}` sweeps None, which Hydra's choice(), the sweep "
                        f"`multirun` writes {where}, does not accept. Pass it "
                        f"with {which} in place of `{k}=multirun(...)`: "
                        f"`overrides=[{f'{prefix}{k}={raw}'!r}]`. Each value "
                        "then reaches its job as Hydra reads it there; a "
                        "quoted string keeps its quotes."
                    )
                launch_overrides.append(
                    f"{prefix}{k}="
                    + (_sweep_text(written) if none else f"choice({','.join(written)})")
                )
                axis_at[k] = len(launch_overrides) - 1
                swept.append(
                    (k, f"{prefix}{k}", list(v), written, isinstance(v, _TargetDirs))
                )
                if any(True for _ in _text_leaves(v)):
                    as_text[k] = (len(launch_overrides) - 1, list(v), True)
            elif isinstance(v, hydra_list):
                # A single non-swept list value passed to one job, each element
                # written as a sweep element is (#321): its own str is Python's
                # list repr, which doubled a backslash and wrote None as 'None'.
                text = _to_override_element(list(v))
                _refuse_unreadable_interpolation(k, v, text)
                launch_overrides.append(f"{prefix}{k}={text}")
                if any(True for _ in _text_leaves(v)):
                    as_text[k] = (len(launch_overrides) - 1, [list(v)], False)
            else:
                # Scalar value: serialize like a multirun element so a fixed
                # string containing ',' / '=' stays a single string (not an
                # accidental sweep) and a string like "true"/"1" is not coerced
                # to a bool/int.
                text = _to_override_element(v)
                _refuse_unreadable_interpolation(k, v, text)
                launch_overrides.append(f"{prefix}{k}={text}")
                if any(True for _ in _text_leaves(v)):
                    as_text[k] = (len(launch_overrides) - 1, [v], False)

        for _name in self._REQUIRED_STATIC_METHODS:
            if not isinstance(getattr_static(self, _name), staticmethod):
                raise TypeError(
                    f"{type(self).__name__}.{_name} must be a static method"
                )

        # Validate up front that every required task/pre_task parameter is
        # satisfied — by the base config or an override — BEFORE launching. A
        # genuinely missing parameter otherwise surfaces as an opaque per-job
        # Hydra error (ConfigAttributeError) after the sweep has started, once
        # per cell. Only the head of a dotted override counts (`model.width`
        # satisfies a `model` parameter). A parameter supplied via override is
        # valid even when the base config is empty (the common decorator case).
        provided = _config_field_names(self.eval_task_cfg) | {
            k.split(".", 1)[0] for k in workflow_overrides
        }
        # Raw Hydra override strings (`overrides=["+seed=0,1,2"]`) are another way
        # to supply a parameter; strip any leading +/~/++ and dotted tail.
        for o in overrides or []:
            provided.add(o.split("=", 1)[0].lstrip("+~").split(".", 1)[0])
        if jobdir:
            provided.add(jobdir)
        # Each parameter no field or override provides, with the functions
        # (the task, pre_task) that require it.
        unprovided: dict[str, list[str]] = {}
        # The heads of the overrides, without the base config's fields.
        overridden = {k.split(".", 1)[0] for k in workflow_overrides} | {
            o.split("=", 1)[0].lstrip("+~").split(".", 1)[0] for o in overrides or []
        }
        args_read_config = "_args_" in provided and _args_read_config(
            self.eval_task_cfg, workflow_overrides, overrides or []
        )
        task, pre_task = getattr(self, "task", None), getattr(self, "pre_task", None)

        def pre_task_writes() -> bool:
            # A cell runs pre_task on the config the task then reads: one
            # that can write any field may write the task's `_args_`
            # (`_reads_any_field`). Asked only where it decides a refusal:
            # wrapping is the launch's.
            return pre_task is not BaseWorkflow.pre_task and _reads_any_field(
                pre_task_fn_wrapper, pre_task, _signed
            )

        def task_reads() -> bool:
            # The task reads the config pre_task ran on: one that can read
            # any field may read an override named like pre_task's
            # positional-only parameter (`zen_cfg.x`).
            return _reads_any_field(task_fn_wrapper, task, _prepare_task)

        for fn, wrapper, prepare, label, other, before, other_reads in (
            (
                task,
                task_fn_wrapper,
                _prepare_task,
                "the task",
                pre_task,
                pre_task_writes,
                pre_task_writes,
            ),
            (
                pre_task,
                pre_task_fn_wrapper,
                _signed,
                "pre_task",
                task,
                lambda: False,
                task_reads,
            ),
        ):
            if wrapper is None and fn is not None:
                _refuse_unwrapped_call(
                    label,
                    fn,
                    "task_fn_wrapper" if label == "the task" else "pre_task_fn_wrapper",
                )
            needed = (
                _required_params(fn, resume_injected=label == "the task") - provided
            )
            positional = _positional_only_params(fn)
            wrapped = _zen_of(wrapper, fn, prepare) if positional else None
            if wrapped is not None:
                # Judged here, not by name below: `zen` fills them from
                # `_args_` alone, so an override of a name counted as one,
                # and `_args_` never did. Not refused under a `pre_call`,
                # which runs before `_args_` is read and may write it from
                # a field (`_has_pre_call`), after a pre_task that may
                # (`before`), nor where `_args_` reads the config
                # (`["${x}"]`), which hands it an override's value.
                if not (_has_pre_call(wrapped) or args_read_config or before()):
                    # An override of the name may be read through the whole
                    # config (`zen_cfg.x`), by this function or the other
                    # (`_reads_any_field`): only a required one with no
                    # `_args_` is refused then, as zen fails the call before
                    # it reads anything. The other is asked only when an
                    # override would be refused: wrapping is the launch's.
                    # So may another field that interpolates it (`y: ${x}`,
                    # `_fields_read_key`): only the names none may read.
                    taken = _named_params(other)
                    named = overridden
                    at_risk = set(positional) & (overridden - taken)
                    if at_risk and (_zen_reads_any_field(wrapped, fn) or other_reads()):
                        named = set()
                    elif at_risk:
                        named = overridden - {
                            n
                            for n in at_risk
                            if _fields_read_key(
                                self.eval_task_cfg,
                                workflow_overrides,
                                overrides or [],
                                n,
                                groups,
                            )
                        }
                    _refuse_positional_only(
                        label,
                        positional,
                        # A config group's name chooses one of its options,
                        # which may set other fields: no value of the
                        # parameter's.
                        overridden=named - groups,
                        taken_by_name=taken,
                        # A config group may give `_args_` as the job
                        # composes (`_args_may_be_given`).
                        args_given="_args_" in provided
                        or _args_may_be_given(
                            self.eval_task_cfg,
                            workflow_overrides,
                            overrides or [],
                            groups,
                        ),
                    )
                needed -= set(positional)
            if needed:
                # Asked of the wrapper only for a parameter otherwise
                # unprovided: wrapping is the launch's, and a dry run's
                # preview does not wrap.
                zen_of = _zen_of(wrapper, fn, prepare)
                if zen_of is None:
                    # No wrapper, or another than `zen`, calls the function
                    # as it likes (with no wrapper, with the job's config:
                    # `task(cfg)`), so its parameters are not the config's
                    # fields, and none is missing for want of one. They
                    # were all refused as missing, though the run was sound.
                    needed = set()
                elif _has_pre_call(zen_of) or before():
                    # A `pre_call`, which runs on the config before zen
                    # reads a field, or a pre_task that can write any field
                    # (`before`), which runs on it before the task, may
                    # write any of them (`cfg.lr = cfg.lrate`), as it may
                    # `_args_` (above): none is missing for want of a field
                    # or an override. They were refused, though the run was
                    # sound; where none writes one, each cell fails with
                    # zen's error naming it.
                    needed = set()
                else:
                    # zen's `zen_cfg` receives the whole config, not a field.
                    needed.discard(getattr(zen_of, "CFG_NAME", None))
            for name in needed:
                unprovided.setdefault(name, []).append(label)
        # Each parameter some job's config holds but another's does not,
        # with the config-group choices of one that lacks it; and the
        # combinations of the sweep's config-group options, where too many
        # to compose.
        lacking: dict[str, str] = {}
        uncomposed = 0
        if unprovided and (
            groups or "defaults" in _config_field_names(self.eval_task_cfg)
        ):
            # A config group's option may give them, chosen by the config's
            # defaults list or by an override, which only Hydra's compose
            # reads (`_held_once_composed`). Composed only for a parameter
            # otherwise refused.
            found = _held_once_composed(
                self.eval_task_cfg,
                launch_overrides,
                unprovided,
                groups,
                to_dictconfig=to_dictconfig,
                config_name=config_name,
                job_name=job_name,
                version_base=version_base,
            )
            for name in found.held:
                del unprovided[name]
            lacking = found.lacking
            if found.combinations > _HELD_COMPOSES:
                uncomposed = found.combinations
        missing = sorted(unprovided)
        if missing:
            names = ", ".join(repr(m) for m in missing)
            # One that is also run()'s own keyword went to run(), given or
            # not: `sample=` cannot reach the task, so each says how to.
            own = self._own_run_keywords(own_given)
            plain = [m for m in missing if m not in own and m not in _HYDRA_TOP_LEVEL]
            advice = [self._own_keyword_advice(m, own[m]) for m in missing if m in own]
            advice += [
                _hydra_top_level_refusal(m) for m in missing if m in _HYDRA_TOP_LEVEL
            ]
            advice += [
                f"A config group's option gives `{m}` in some cells, but not in "
                f"the cell where {lacking[m]}, which would fail."
                for m in plain
                if m in lacking
            ]
            advice += [
                _too_many_to_compose_advice(m, uncomposed) for m in plain if uncomposed
            ]
            # Said only where making the config a dict would place the
            # option at the parameter's key: not where its `@package` puts
            # its keys elsewhere, where declaring the field fails too.
            undeclared = [
                m
                for m in plain
                if not to_dictconfig and _undeclared_group_field(self.eval_task_cfg, m)
            ]
            if undeclared:
                placed = _held_composed_as_dict(
                    self.eval_task_cfg,
                    launch_overrides,
                    undeclared,
                    config_name=config_name,
                    job_name=job_name,
                    version_base=version_base,
                )
                advice += [
                    _undeclared_group_advice(m) for m in undeclared if m in placed
                ]
            how = (
                f"Pass them to run() (e.g. `{plain[0]}=...` or "
                f"`{plain[0]}=multirun([...])`), or set them in the workflow's "
                "eval_task_cfg."
                if plain
                else ""
            )
            # The function that requires them, as the user wrote it: a
            # pre_task's own was refused as "the task"'s.
            labels = {label for m in missing for label in unprovided[m]}
            who = (
                "the task and pre_task require"
                if len(labels) > 1
                else f"{labels.pop()} requires"
            )
            raise ValueError(
                f"{who} parameter(s) {names} that are not provided "
                f"by the base config or any override. {how}".rstrip()
                + "".join(f" {a}" for a in advice if a)
            )

        # On 3.14+, a parallel launcher must be able to send what the runner
        # holds before anything launches (#330).
        launcher_set = (launcher is not None and launcher != "basic") or any(
            o.lstrip("+~").startswith("hydra/launcher=")
            and o.split("=", 1)[1] != "basic"
            for o in overrides or []
        )
        if launcher_set:
            _check_sent_by_value(
                (self.task, *getattr(self, "_mushin_code_roots", ()), self.pre_task)
            )

        # The grid axes and cell count drive the dry-run preview, the pre-launch
        # gate, and `sample=`. Derived from the FULLY parsed launch overrides so a
        # sweep axis counts whether it came through a `param=` kwarg OR the raw
        # `overrides=[...]` list; the `hydra.*` plumbing is excluded.
        parsed = self._parse_overrides(launch_overrides)
        _grid = {
            k: v
            for k, v in parsed.items()
            # Exclude only real Hydra plumbing (`hydra.sweep.dir`, `hydra/launcher`)
            # — a USER axis merely named with that prefix (`hydraulic`) counts.
            if not (k == "hydra" or k.startswith(("hydra.", "hydra/")))
        }
        axes = {k: list(v) for k, v in _grid.items() if isinstance(v, multirun)}
        fixed = {k: v for k, v in _grid.items() if not isinstance(v, multirun)}
        # Its dataset keeps a fixed value in its attrs, under its name, and
        # labels each swept value in a coordinate.
        _refuse_own_attr_names(fixed, getattr(self, "_DATASET_ATTRS", {}))
        for k, vals in axes.items():
            _refuse_trailing_nul(k, vals)
        num_cells = 1
        for v in axes.values():
            num_cells *= len(v)

        # Duplicate-value guard over the PARSED grid, so a sweep supplied via raw
        # `overrides=["+a=1,1"]` is rejected like a duplicate multirun kwarg is
        # (two cells sharing a combo key silently collapse to the last). Values
        # are keyed by `combo_key`, which holds their text, so two that differ
        # only in type, such as '1' and 1, are caught too, a dict in key order
        # (`_in_key_order`), so one written in two orders too. On parsed values it
        # gives the key of the base `_sanitize_coordinate_for_xarray`; that is
        # not called here, as `BaseWorkflow` does not define it.
        from ._sweep_io import combo_key

        equal_as_written: dict[str, list[str]] = {}
        for k, vals in axes.items():
            keys = [combo_key({k: _in_key_order(v)}) for v in vals]
            if len(set(keys)) != len(keys):
                dupes = sorted(
                    {
                        repr(item)
                        for item, kk in zip(vals, keys, strict=True)
                        if keys.count(kk) > 1
                    }
                )
                raise ValueError(
                    f"`{k}` has duplicate sweep values {', '.join(dupes)}; a "
                    "repeated axis value collapses to a single cell. Use "
                    "distinct values, or add a separate axis (e.g. seed) for "
                    "repeat trials."
                )
            alike = _equal_in_python(vals)
            if alike:
                # Refused below: by the values its jobs receive, where they
                # can be read (a `str` field takes 1 and 1.0 as '1' and
                # '1.0', two labels), else as written.
                equal_as_written[k] = [repr(v) for v in alike]

        # `sample=` bounds what actually COMPUTES; the dry-run preview reports
        # that. The gate below still fires on the full grid: Hydra enumerates
        # and composes every cell regardless of sampling, and launches each
        # (a job dir and, but under mushin's submitit launchers, which usually
        # submit only the sampled cells, a launch per cell), so the typo'd-grid
        # rail must cap that cost, not just compute.
        effective_cells = num_cells if sample is None else min(sample, num_cells)

        # Pre-launch cell-count gate: refuse an over-large sweep before it
        # launches. `confirm_above=` is the per-call ceiling; the MUSHIN_MAX_CELLS
        # environment variable is the default used when the call doesn't set one
        # (so a shared cluster/CI profile can cap everything). Preview an
        # over-limit sweep with dry_run=True (the gate is skipped on a dry run),
        # or raise the ceiling to proceed. Before every check that composes
        # the config: the refusal of a dict on a config group below composes
        # once per combination of the options other swept group axes choose,
        # and the guard on values reaches every element, so a blown-up grid
        # is refused at the cost of counting it (round 14, M7).
        limit = confirm_above
        limit_src = "confirm_above"
        if limit is None and not dry_run:
            limit = _max_cells_from_env()
            limit_src = "MUSHIN_MAX_CELLS"
        if not dry_run and limit is not None and num_cells > limit:
            sample_note = (
                ""
                if sample is None
                else f" `sample={sample}` limits compute but not the grid: all "
                f"{num_cells} cells are still composed (and, except usually on "
                "mushin's submitit launchers, launched)."
            )
            raise ValueError(
                f"this sweep has {num_cells} cells, above the {limit_src} limit "
                f"of {limit}.{sample_note} Preview it with `dry_run=True`, or raise "
                f"the ceiling (e.g. `confirm_above={num_cells}`) to run it."
            )

        # A dict swept onto a config group's key merges into the option its
        # job chooses of the group, if any, which its job's `runtime.choices`
        # names, as every reader names a group axis's cell: so each such
        # cell is named by that option, and two are one cell, one job's
        # result lost. Refused where a dict's job chooses one, by the task
        # config's defaults list, by another option's defaults (an
        # `experiment` choosing `/model`) or by another override, fixed or
        # swept, which only the composed config tells apart (#449): refusing
        # only where the defaults list chose one let the others collapse
        # silently (round 18), and refusing every group's key refused a
        # sweep where none is chosen (`make_config(model=None)`), whose
        # cells are named by their dicts. Naming a chosen option's cells by
        # the merged value instead made the job's reading depend on its
        # other overrides (a fixed `++model={...}` beside a sweep of
        # options) and on what the driver can resolve (round 17, Q1, Q5).
        # Refused, from a keyword or a raw sweep, under any sweeper, after
        # the cell-count gate and before any other check that reads the
        # sweep (a `working_dir` reading the group's choice among them,
        # which a sweep of dicts alone does not change). A group only on the
        # run's search path is known (#448).
        refusal = _dict_swept_onto_a_group(
            self.eval_task_cfg,
            launch_overrides,
            groups,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            version_base=version_base,
        )
        if refusal is not None:
            raise ValueError(refusal)

        # A string swept through `choice(...)` reaches its job without its
        # quotes: one that reads as another value ('true', '1', 'null')
        # reached the task as that value, and one Hydra cannot write unquoted
        # ("it's", a non-ASCII name) failed inside the launch (#319). An axis
        # holding such a string is written as a comma sweep, which keeps its
        # quotes (`_comma_sweep`), and its other elements as `choice()` writes
        # them, so its every other job's override is what it was; only an
        # axis that can only be `choice()` (`_writes_choice`: one value, or
        # one holding `${`) is refused. Both after the duplicate checks
        # (whose message names a value two cells share) and before the
        # dry-run preview or any write, which read the sweep as rewritten.
        # Only a value written quoted can be misread, so an axis of numbers
        # parses nothing, and most sweeps stop at Hydra's parser. What reads
        # back differently is then asked of the config Hydra composes for the
        # sweep, as `launch` composes it: whether the basic sweeper writes the
        # jobs (another writes them its own way), whether the key is a config
        # group (whose override must name an option), and what its field
        # makes of the value beside the string a fixed value gives (a `str`
        # field turns 1 back into '1', so a `choice()` sweep that ran is kept
        # as it was). A raw `overrides=[...]` sweep is the user's own Hydra
        # syntax and is left to Hydra.
        # Hydra 1.4 substitutes only another group's choice (`${group}`, for a
        # group the defaults list chooses: one an override adds, `+group=x`,
        # is not there to read, on 1.3 either) in a config-group choice, and
        # raises on a resolver (`${oc.env:X}`), which
        # 1.3 resolved (#392). Swept, the sweeper's check of the batch raised
        # out of run() after multirun.yaml was written, under on_error="nan"
        # too (and after earlier batches ran, with `max_batch_size`); so it
        # is refused here, fixed or swept, before anything is written. Composed
        # without the overrides that hold a resolver, which would fail the
        # composition itself; and only when some value holds one.
        if hydra_at_least_14():
            resolving = {
                k: found
                for k, v in workflow_overrides.items()
                if not isinstance(v, hydra_list)
                and (
                    found := [
                        s
                        for s in (v if isinstance(v, multirun) else [v])
                        if isinstance(s, str) and _holds_resolver(s)
                    ]
                )
            }
            if resolving:
                try:
                    # Routed to mushin's launchers, as `launch` is: their
                    # config holds fields the submitit plugin's does not
                    # (`cells_per_job`).
                    _, groups, _ = _composed_for_launch(
                        self.eval_task_cfg,
                        [
                            o
                            for o in _route_to_mushin_launchers(launch_overrides)
                            if not _holds_resolver(o)
                        ],
                        list(resolving),
                        to_dictconfig=to_dictconfig,
                        config_name=config_name,
                        job_name=job_name,
                        version_base=version_base,
                    )
                except Exception as e:
                    amended = _with_launcher_hint(e, launcher)
                    if amended is not None:
                        raise amended from e
                    raise
                for k, found in resolving.items():
                    if k in groups:
                        raise ValueError(
                            f"`{k}` is a config group, chosen through "
                            f"{found[0]!r}: Hydra 1.4 resolves no resolver "
                            "(`${name:...}`) in a config-group choice, only "
                            "another group's choice (`${group}`, for a group "
                            "the config's defaults list chooses), so its job "
                            "would fail to compose. Pass the option's name "
                            "itself, resolved in Python (for example from "
                            "`os.environ`)."
                        )
        # OmegaConf reads the string '???' as its marker for a missing value
        # wherever a config holds it, however it is quoted and however deep in
        # a list or a dict: a cell swept to it ran with the key missing, and
        # the run raised a KeyError naming the swept key once the cells were
        # launched; one in a list failed each cell with OmegaConf's "Missing
        # value at index 1", naming neither the keyword nor the value, and a
        # dry run previewed both. Refused here, before the dry-run preview or
        # any write, under every sweeper, swept or fixed.
        for name, value in workflow_overrides.items():
            _refuse_missing_marks(name, value)
        # And a string the sweep's YAML files would not give back as itself,
        # which every reader of the sweep would read changed, the run's own
        # dataset included (`_refuse_unkept_text`).
        _refuse_unkept_text(workflow_overrides, launch_overrides)
        if as_text:
            _refuse_values_as_text(
                self.eval_task_cfg,
                as_text,
                launch_overrides,
                to_dictconfig=to_dictconfig,
                config_name=config_name,
                job_name=job_name,
                version_base=version_base,
            )
        odd = []
        for name, key, items, written, targets in swept:
            quoted = [
                (i, item, text)
                for i, (item, text) in enumerate(zip(items, written, strict=True))
                if text.startswith("'")
            ]
            if not quoted:
                continue
            reads = _swept_strings_read([text for _, _, text in quoted])
            values = [
                (i, item, text, read)
                for (i, item, _), (text, read) in zip(quoted, reads, strict=True)
                if read is _UNPARSED or read != text
            ]
            if values:
                odd.append((name, key, written, targets, values))
        misread = []
        other_sweeper = None
        if odd:
            try:
                # Routed to mushin's launchers, as `launch` is: their config
                # holds fields the submitit plugin's does not
                # (`cells_per_job`), which composed unrouted failed here,
                # for a sweep `launch` runs.
                master, groups, swept_groups = _composed_for_launch(
                    self.eval_task_cfg,
                    _route_to_mushin_launchers(launch_overrides),
                    [name for name, *_ in odd],
                    to_dictconfig=to_dictconfig,
                    config_name=config_name,
                    job_name=job_name,
                    version_base=version_base,
                )
            except Exception as e:
                # It fails where `launch` would, and says so as launch does.
                amended = _with_launcher_hint(e, launcher)
                if amended is not None:
                    raise amended from e
                raise
            if master.hydra.sweeper._target_ != _BASIC_SWEEPER:
                # Another sweeper writes each job's override its own way,
                # which run() cannot vouch for: Hydra's Optuna sweeper
                # writes the parsed value bare (``f"{key}={value}"``),
                # quotes dropped, from a comma sweep as from `choice()`,
                # so 'true' reached the task as True there, and a sweeper
                # built on the basic one writes `choice()`'s bare text. A
                # string such a writer would hand over as another value is
                # refused rather than rewritten, but first a sweeper run()
                # cannot take at all, whose refusal says more.
                refuse_adaptive_sweeper(master)
                other_sweeper = str(master.hydra.sweeper._target_)
        for name, key, written, targets, values in odd:
            # A copy per axis: a key's value written here must not reach
            # another axis's key below it (`model` and `model.width`).
            job_cfg = copy.deepcopy(master)
            found, rejected = [], []
            for i, item, text, read in values:
                if read is _UNPARSED:
                    # A comma sweep keeps its quotes, unless its field does
                    # not take the string either: then it fails in its job
                    # however it is written, so it is refused here, before
                    # anything is written, not inside the launch. Not on a
                    # config group's own axis, whose option Hydra checks at
                    # launch as it does a mistyped option name, nor for a key
                    # under a swept group, which each job's option types
                    # rather than the config composed here.
                    if (
                        other_sweeper is None
                        and not _writes_choice(written)
                        and name not in groups
                        and not any(
                            name.startswith(f"{group}.") for group in swept_groups
                        )
                        and _job_value(job_cfg, name, text) is _NOT_TAKEN
                    ):
                        rejected.append((item, _NOT_TAKEN_HOW, False))
                    found.append((i, item, "would not parse in its job", False))
                    continue
                if name in groups:
                    found.append((i, item, "would fail in its job", False))
                    continue
                if any(name.startswith(f"{group}.") for group in swept_groups):
                    # Each job's option types what lies under a swept group,
                    # and the composed config holds only its default's: the
                    # field is not judged, so nothing that ran is changed.
                    continue
                as_swept = _job_value(job_cfg, name, read)
                as_fixed = _job_value(job_cfg, name, text)
                # A string the field does not take fails fixed too: the sweep
                # is not what changes it, and its job gets what `choice()`
                # gave it (an `Optional[int]` field's 'null' is None there,
                # where the string itself would fail).
                if (
                    as_fixed is _NOT_TAKEN
                    or as_swept == as_fixed
                    or (_is_nan(as_swept) and _is_nan(as_fixed))
                ):
                    continue
                if as_swept is _NOT_TAKEN:
                    found.append((i, item, "would fail in its job", False))
                else:
                    found.append(
                        (
                            i,
                            item,
                            f"would reach the task as {as_swept!r}",
                            not isinstance(as_swept, str),
                        )
                    )
            if other_sweeper is not None or _writes_choice(written):
                if found:
                    misread.append(
                        (name, key, written, targets, [f[1:] for f in found])
                    )
            elif rejected:
                misread.append((name, key, written, targets, rejected))
            elif found or "null" in written:
                # The strings found keep their quotes; every other element is
                # written as `choice()` wrote it, so an axis holding None
                # gives its strings what `choice()` would have.
                launch_overrides[axis_at[name]] = (
                    f"{key}={_comma_sweep(written, {f[0] for f in found})}"
                )
        if misread:
            raise ValueError(_swept_strings_refusal(misread, other_sweeper))

        # run() reads the sweep dir before the launch: to resume from its
        # cells, to refuse a second driver on a sweep whose submitit jobs
        # still run (#345), and for a detached run's lineage. A `working_dir`
        # holding an interpolation is resolved once here, against the config
        # the launch composes from these overrides, and every read and the
        # launch take what it names, so they are the same dir by
        # construction. One only each job resolves is refused, a dry run's
        # included, before anything is written.
        if working_dir is not None and "${" in str(working_dir):
            working_dir = _pinned_working_dir(
                working_dir,
                launch_overrides,
                launcher=launcher,
                config=self.eval_task_cfg,
                version_base=version_base,
                to_dictconfig=to_dictconfig,
                config_name=config_name,
                job_name=job_name,
            )
            launch_overrides[sweep_dir_at] = (
                f"hydra.sweep.dir={_to_override_element(working_dir)}"
            )

        # The duplicate guard again, by the value each element reaches the
        # task as, which is its cell's coordinate (`_received_coordinates`),
        # after the cell-count gate, so a blown-up grid is refused before a
        # value is read (round 14, M7). A typed field takes its own way what
        # it is given (a `float` field '1' and '1.0' as 1.0), and a raw
        # `choice(...)` sweep writes a string bare, so '1.5' and '1.50' both
        # reach a `str` field as '1.5': two cells, one value, so one cell's
        # result would be lost. Read as run() reads a swept string: its
        # job's text read back (`_job_read`), then what the field makes of it
        # (`_job_value`) in the config Hydra composes for the sweep, under the
        # basic sweeper, which writes the jobs so: every element of every axis
        # of two or more, as its job takes it, whatever its field (a `bool`
        # field takes 'true' and 'yes' as True, and 2 as True). Two values
        # are one when they key one cell (`combo_key`), as the manifest and
        # every reader key a cell: None and 'None' are one cell, x=None. An
        # axis holding an interpolation, which each job resolves for itself,
        # or a value its job cannot parse or its field does not take (which
        # fail in their jobs), is left as is. So is an axis holding a list or
        # a dict, compared only as written (the check over the parsed grid,
        # above): its job merges each into what the key holds, its type's
        # defaults and their interpolations included, and reading what that
        # merge makes took a copy of the config per value (round 14, M7) and
        # the config's whole context, which only the job's compose has (round
        # 15, N6; round 16, P1, P4, P5). Two that their jobs merge into one
        # value read as one cell, the last of its jobs, in every reader, as a
        # sweep that ran with two such values does.
        # After run()'s refusals of a swept '???' and of a swept string that
        # a `choice()` axis would not hand over, whose messages say more, and
        # after an axis holding such a string is written as a comma sweep, so
        # each value is read as its job gets it (a 'null' beside 'None' then
        # reaches the task as 'null', a cell of its own); and never comparing
        # a '???', OmegaConf's marker of a
        # missing value, which a config reads as no value (None), not a value
        # two cells could share. Under any sweeper: another one writes its
        # jobs its own way, but every string it could hand over as another
        # value is refused above, so what is left reaches its job as the
        # basic sweeper writes it, bare from `choice()` as Hydra's Optuna
        # sweeper writes it too. Skipped there, it ran '1' and '1.0' on a
        # `float` field as two jobs and kept one cell. One whose plugin is
        # not installed here composes nothing, so nothing is compared, and a
        # dry run previews.
        reached = {
            k: [
                (item, read)
                for item, read in zip(axes[k], map(_job_read, texts), strict=True)
                if not (isinstance(read, str) and read == "???")
            ]
            for k, (_, texts) in _sweep_job_texts(launch_overrides).items()
            if k in axes and len(texts) == len(axes[k])
        }
        suspects = {
            k: pairs
            for k, pairs in reached.items()
            if not any(
                r is _UNPARSED
                or (isinstance(r, str) and _holds_interpolation(r))
                or isinstance(r, (list, dict))
                for _, r in pairs
            )
            and len(pairs) > 1
        }
        if suspects:
            # Without the launcher, which types no task field: a launcher
            # whose plugin is not installed here fails in `launch`, with
            # Hydra's error and the install hint, and a dry run previews
            # (round 14, M6). Where that compose fails, once more as `launch`
            # composes, with the call's launcher: a config whose defaults
            # list names a launcher not installed here composes only with
            # the one the call picks in its place (`launcher="basic"`), and
            # the launch then runs (round 15, N1). A config that composes
            # neither way (a `version_base` Hydra no longer takes, an
            # override of a key the config lacks) fails in `launch` too, from
            # the same inputs, so the guard compares nothing and is never the
            # first to fail for another reason: `launch` raises Hydra's own
            # error, as it did before run() compared values, and a dry run
            # previews. Only Hydra's and OmegaConf's errors: a bug of
            # mushin's own raises, never switching the guard off unseen,
            # since `launch` would not fail on it.
            from hydra.errors import HydraException
            from omegaconf.errors import OmegaConfBaseException

            attempts = [_without_launcher(launch_overrides)]
            if _route_to_mushin_launchers(launch_overrides) != attempts[0]:
                attempts.append(_route_to_mushin_launchers(launch_overrides))
            composed = None
            for tried in attempts:
                try:
                    composed = _composed_for_launch(
                        self.eval_task_cfg,
                        tried,
                        list(suspects),
                        to_dictconfig=to_dictconfig,
                        config_name=config_name,
                        job_name=job_name,
                        version_base=version_base,
                    )
                    break
                except (
                    # A `version_base` Hydra 1.4 no longer takes ("1.1"), an
                    # override of a key the config lacks, a launcher or
                    # sweeper whose plugin is not installed: Hydra's errors.
                    HydraException,
                    # A config OmegaConf cannot hold (a field of a type it
                    # does not take), stored for the compose as `launch`
                    # stores it.
                    OmegaConfBaseException,
                ):
                    continue
            if composed is None:
                suspects = {}
            else:
                master, groups, swept_groups = composed
        for k, pairs in suspects.items():
            elements = [item for item, _ in pairs]
            reads = [r for _, r in pairs]
            # A config group's override names an option, and a key under a
            # swept group takes each job's option's type: as read back.
            if k not in groups and not any(k.startswith(f"{g}.") for g in swept_groups):
                reads = _as_jobs_take(master, k, reads)
            if any(r is _NOT_TAKEN for r in reads):
                continue
            # Judged by the values received, not as written.
            equal_as_written.pop(k, None)
            keys = [combo_key({k: r}) for r in reads]
            if len(set(keys)) == len(keys):
                alike = _equal_in_python(reads)
                if alike:
                    _refuse_equal_in_python(
                        k,
                        [
                            repr(item)
                            if repr(item) == repr(r)
                            else f"{item!r} (as {r!r})"
                            for item, r in zip(elements, reads, strict=True)
                            if any(r is a for a in alike)
                        ],
                    )
                continue
            dupes = sorted(
                f"{item!r} (as {r!r})"
                for item, r, kk in zip(elements, reads, keys, strict=True)
                if keys.count(kk) > 1
            )
            raise ValueError(
                f"`{k}` has duplicate sweep values {', '.join(dupes)}: each "
                "reaches the task as the same value, so a repeated axis value "
                "collapses to a single cell. Use distinct values, or add a "
                "separate axis (e.g. seed) for repeat trials."
            )

        for k, shown in equal_as_written.items():
            _refuse_equal_in_python(k, shown)

        if dry_run:
            # Preview the grid and return WITHOUT launching (also the intended
            # escape hatch for previewing an over-limit sweep — the gate above is
            # skipped on a dry run).
            summary = {
                "num_cells": num_cells,
                "axes": axes,
                "fixed": fixed,
                "working_dir": working_dir,
            }
            if sample is not None:
                summary["sample"] = effective_cells
            # Axis values, fixed values and the path are user data: echo
            # escapes what the console cannot encode instead of crashing.
            echo(_format_dry_run(summary))
            return summary

        from ._provenance import capture_base

        # The git state of the work tree holding the sweep's own code: the
        # task, the code a Study trains, else the workflow class, the first
        # defined in the project's files; else of the working directory.
        # Before the driver lock, whose file would read as an untracked one
        # in a working_dir inside that tree, and the sweep as run from a
        # dirty tree.
        _base_provenance = capture_base(
            (self.task, *getattr(self, "_mushin_code_roots", ()), type(self))
        )

        # Two drivers on one sweep: each would submit the cells it finds
        # unfinished, and two jobs would write one cell. Refuse a working_dir
        # another driver is running in, whatever launcher either uses: it
        # holds the dir's driver lock for as long as it runs, which this run
        # now takes until it returns. Then refuse one whose earlier jobs,
        # submitted by mushin's submitit launchers, may still be queued or
        # running (#345): a driver killed mid-sweep holds no lock, but its
        # jobs run on. Before anything else is written, and after every
        # check that needs no scheduler. The launches found over are removed
        # once this run's own launch has returned.
        from ._jobs import driving, refuse_live_launches

        with (
            contextlib.nullcontext()
            if working_dir is None
            else driving(str(working_dir), "run()")
        ):
            _over_launches = []
            if working_dir is not None:
                _over_launches = refuse_live_launches(str(working_dir))

            if task_fn_wrapper is None:
                task_fn_wrapper = _identity

            if pre_task_fn_wrapper is None:
                pre_task_fn_wrapper = _identity

            # Swept dimension names for the per-cell combo: from the full parse,
            # `hydra.*` keys included (unlike `_grid`, which drops them).
            _swept_names = tuple(
                k for k, v in parsed.items() if isinstance(v, multirun)
            )
            # BaseWorkflow (no sanitizer) records an empty combo, as before.
            _runner_swept = (
                _swept_names if hasattr(self, "_sanitize_coordinate_for_xarray") else ()
            )

            # Kill-durable resume state (only when resuming) — built here so the
            # runner can hold it. Slimmed to the completed {combo_key: dir} map:
            # out-of-process launchers pickle the runner to EVERY worker, so
            # shipping the full N-cell manifest would cost O(N^2) serialized bytes
            # across an N-cell sweep.
            _prior_manifest = None
            if resume:
                _prior_manifest = _PriorCells.for_resume(
                    # The dir Hydra writes to, not the text of an interpolation
                    # (`${oc.env:SWEEP_ROOT}`), or a resume found no cells (#410):
                    # `working_dir` holds what it resolved to (above).
                    Path(working_dir).resolve(),
                    list(_swept_names),
                )
                # A resume whose grid shape differs from the prior sweep (an axis
                # added or removed) cannot reuse the old cells — their combo keys
                # no longer correspond. Warn once so the full re-run isn't a
                # surprise (the per-cell lookup already refuses the mismatched
                # cells; this is the user-facing signal).
                if _prior_manifest.completed and set(_prior_manifest.params) != set(
                    _swept_names
                ):
                    import warnings

                    warnings.warn(
                        f"resume: the sweep grid changed (was over "
                        f"{sorted(_prior_manifest.params)}, now over "
                        f"{sorted(_swept_names)}); prior cells cannot be reused and "
                        "the full grid will be re-run.",
                        UserWarning,
                        stacklevel=2,
                    )

            from ._resume import (
                code_fingerprint,
                driver_script_entries,
                partial_task_cacheable,
            )

            # Grid subsampling: pick a deterministic random subset of the job indices
            # 0..num_cells-1. Seeding on (num_cells, sample, sample_seed) makes the
            # selection reproducible (`resume` refuses `sample`), and the runner
            # skips any cell whose job.num is not selected. `sample >= num_cells`
            # runs the whole grid (nothing to subsample).
            sampled_indices = None
            if sample is not None and sample < num_cells:
                import random as _random

                _rng = _random.Random(f"{num_cells}:{sample}:{sample_seed}")
                sampled_indices = frozenset(_rng.sample(range(num_cells), sample))

            _task_fn, _wants_resume = _prepare_task(self.task)
            _code_roots = (self.task, *getattr(self, "_mushin_code_roots", ()))
            _wrapped_task = task_fn_wrapper(_task_fn)
            # Whether each job's config holds the values its task ran with: a
            # wrapper that resolves it in place first (`zen`'s default) leaves
            # them there; a raw task may change it (`_resolved_by_jobs`, #392).
            self._task_resolves = zen_resolves(_wrapped_task)
            # The run's notes and tags, resolved now for collect to record, as
            # `jobs_post_process` would resolve them once the jobs end (#345).
            _lineage = None
            lineage_of = getattr(self, "_lineage_of", None)
            if detach and lineage_of is not None:
                _notes, _tags = lineage_of(Path(working_dir))
                _lineage = {"notes": _notes, "tags": list(_tags or [])}
            task_call = _TaskRunner(
                task=_wrapped_task,
                pre_task=pre_task_fn_wrapper(_signed(self.pre_task)),
                swept_names=_runner_swept,
                base_provenance=_base_provenance,
                on_error=on_error,
                inject_resume=_wants_resume,
                prior_manifest=_prior_manifest,
                # The task's source, through decorators and partials, and the
                # arguments a partial binds (`code_identity`): a resume after
                # changing them re-runs its cells. What it cannot cover is
                # warned about only where it matters: on a resume, or with
                # cache_dir.
                code_hash=code_fingerprint(
                    self.task, resume=resume, caching=bool(cache_dir)
                ),
                max_total_seconds=max_total_seconds,
                sampled_indices=sampled_indices,
                cache_dir=cache_dir,
                # Further roots a subclass names (Study's training functions,
                # which its task calls but does not import), and pre_task: the
                # project files their modules import are recorded like the task's.
                code_roots=_code_roots,
                code_body_roots=(self.pre_task,),
                cache_ok=partial_task_cacheable(self.task),
                script_entries=driver_script_entries((*_code_roots, self.pre_task)),
                detached=detach,
                lineage=_lineage,
                returns_metrics=self._task_returns_metrics,
            )

            self._capture_env = capture_env

            # Reset memoized override caches and loaded-from-disk state so a SECOND
            # run() on the same instance keys its grid on this sweep, not the
            # previous one (mirrors the reset in `load_from_dir` for reused loader
            # objects). Deliberately placed HERE — after every validation raise and
            # the dry_run early-return — so a preview or a rejected call on a
            # loaded workflow does not wipe state its next to_xarray() needs.
            self._multirun_task_overrides = {}
            self._interpolated_cells = None
            self._interpolated_records = {}
            self._interpolated_decision = None
            self._target_dir_multirun_overrides = None
            self._loaded_job_choices = None
            self._job_metrics_by_index = None
            self._job_keys_by_index = None
            self._awaiting_collect = False

            # Run a Multirun over epsilons
            try:
                jobs = launch(
                    self.eval_task_cfg,
                    task_call,
                    # Each job's hydra.yaml names this run, as its status records
                    # do, so a reload can tell a record an earlier run left in a
                    # reused dir (#355). Quoted: an id such as 1e5... must not
                    # read as a number.
                    overrides=[
                        *_route_to_mushin_launchers(launch_overrides),
                        f"++hydra.job.mushin_run_id='{task_call.run_id}'",
                    ],
                    version_base=version_base,
                    to_dictconfig=to_dictconfig,
                    config_name=config_name,
                    job_name=job_name,
                    with_log_configuration=with_log_configuration,
                    # Two cells in one dir, or one outside the sweep's: refused
                    # once the sweep's config is composed, before any job runs.
                    check_dirs=_refuse_cells_sharing_a_dir,
                )
            except Exception as e:
                amended = _with_launcher_hint(e, launcher)
                if amended is not None:
                    raise amended from e
                raise

            # This run's launch returned: it has superseded the earlier runs'
            # launches found over, whose files nothing else would remove (every
            # later run would ask about them again). Not when the launch raised:
            # this run then left its cells to a later one.
            if _over_launches:
                from ._jobs import forget_launch

                for path in _over_launches:
                    forget_launch(path)

            summary = None  # what `wait=False` returns
            if isinstance(jobs, list):
                # Hydra returns a list of per-batch job lists (one batch for the
                # basic sweeper, several when a sweeper/launcher batches — e.g.
                # `hydra.sweeper.max_batch_size`). Flatten to a single JobReturn
                # list; the old `len == 1` special case silently mishandled the
                # multi-batch shape (AssertionError after all jobs had run).
                flat = []
                for batch in jobs:
                    if isinstance(batch, list):
                        flat.extend(batch)
                    else:
                        flat.append(batch)
                jobs = flat
                if detach:
                    pending = [
                        job_return_value(j)
                        for j in jobs
                        if isinstance(job_return_value(j), _Pending)
                    ]
                    summary = self._detached_summary(working_dir, task_call, pending)
                    if pending:
                        # The jobs run on: their launch files stay for collect,
                        # and so does the budget start they read. The run is in
                        # the state of a waited run whose driver stopped
                        # mid-wait, which `show`, `cancel` and resume read.
                        if capture_env:
                            # The environment is this driver's either way.
                            _capture_env_snapshot(self.working_dir)
                        return summary
                if all(isinstance(j, JobReturn) for j in jobs):
                    # ensure jobs are always sorted by job-num. Results of another
                    # kind, from a sweeper of another kind, go to
                    # `jobs_post_process` as they came: a BaseWorkflow subclass's
                    # reads them, and a MultiRunMetricsWorkflow's refuses them.
                    _job_nums = [j.hydra_cfg.hydra.job.num for j in jobs]
                    jobs = _sort_x_by_k(jobs, _job_nums)

            # launch() returned, so every cell of this run is done with its budget
            # start: remove it from the sweep root. Only on a normal return of the
            # launch: when launch() raises (a failed cell under on_error="raise",
            # Ctrl-C, a submitit timeout), jobs a scheduler still holds can start
            # after this process is gone, and they must find the same start, not
            # create a fresh one. A start left behind is inert: no later run has
            # its id. Before the post-processing, which can raise on its own.
            _remove_budget_start(
                task_call, jobs if isinstance(jobs, list) else [jobs], working_dir
            )

            self.jobs = jobs
            self.jobs_post_process()

            if getattr(self, "_capture_env", False):
                _capture_env_snapshot(self.working_dir)
            if detach:
                # Nothing needed a job (a resume reusing every cell): the run
                # finished here, and returns the same shape either way.
                return summary

    def _detached_summary(self, working_dir, runner, pending: list) -> dict:
        """What ``run(wait=False)`` returns (#345), once the launch has
        returned. With ``pending`` jobs, the workflow waits for collect:
        ``to_xarray`` raises until then. With none, the launch files a batch
        whose cells all settled in the driver wrote for collect (a later
        batch's jobs might have been left running) are removed: the run
        finishes now."""
        from ._jobs import forget_launch, read_launches

        root = Path(working_dir)
        self.working_dir = root
        if pending:
            from ._collect import _forget_run

            # A run the workflow held before is not this one: its jobs,
            # failures and manifest (which `notes` reads) go, as collect
            # replaces them.
            _forget_run(self)
            self._awaiting_collect = True
        else:
            for held in read_launches(self.working_dir)[0]:
                if held.run_id == runner.run_id:
                    forget_launch(held.path)
        return {
            "working_dir": str(self.working_dir),
            "run_id": runner.run_id,
            "submitted": len(pending),
            # One per job array (or job), as `sbatch --dependency` and
            # `squeue` take them.
            "job_ids": list(dict.fromkeys(p.job_id.split("_")[0] for p in pending)),
        }

    def jobs_post_process(self):
        """Method to extract attributes and metrics relevant to the workflow."""
        raise NotImplementedError()

    def plot(self, **kwargs) -> None:
        """Plot workflow metrics."""
        raise NotImplementedError()

    def to_xarray(self):
        """Convert workflow data to xArray Dataset or DataArray."""
        raise NotImplementedError()


def _non_str_sequence(x: Any) -> TypeGuard[Sequence[Any]]:
    return isinstance(x, Sequence) and not isinstance(x, str)


def _refuse_name_clashes(
    metric_keys: Sequence[str],
    *,
    params: Mapping[str, Any],
    swept: Sequence[str],
    working_subdir: bool,
    working_dir: Any,
) -> None:
    """Refuse a metric whose name a dataset coordinate or variable takes.

    A Dataset holds one variable per name, coordinates included. A metric
    named like a swept parameter failed the Dataset with xarray's own
    "variables {'lr'} are found in both data_vars and coords", which named
    neither the metric nor what to do; as ``coord_from_metrics`` it replaced
    the swept values with its own, silently; and a metric named
    ``working_subdir`` was replaced by the data variable of that name."""
    # The cells ran and their records are kept: `show` reads them, labelling
    # such a metric's column as the metric's.
    kept = _results_kept(working_dir)
    clashes = [k for k in metric_keys if k in params]
    if clashes:
        kinds = [
            "swept"
            if k in swept
            else "kept as a length-1 dimension by "
            "`non_multirun_params_as_singleton_dims`"
            for k in clashes
        ]
        named = ", ".join(
            f"{k!r} ({kind})" for k, kind in zip(clashes, kinds, strict=True)
        )
        raise ValueError(
            f"to_xarray: the task returns a metric named like a parameter of the "
            f"sweep: {named}. A dataset holds one variable per name, and the "
            "parameter is the coordinate that labels the metrics. Return the "
            f"metric under another name (e.g. {clashes[0] + '_out'!r}).{kept}"
        )
    if working_subdir and "working_subdir" in metric_keys:
        raise ValueError(
            "to_xarray: the task returns a metric named 'working_subdir', the "
            "name of the data variable `include_working_subdirs_as_data_var=True` "
            f"adds. Return the metric under another name, or leave that off.{kept}"
        )


#: The attrs `MultiRunMetricsWorkflow.to_xarray` writes of its own, each
#: with what it records. Beside them, the dataset keeps each fixed
#: parameter's value in its attrs under the parameter's name.
_OWN_DATASET_ATTRS: Mapping[str, str] = {
    "mushin_failures": "the sweep's failed cells",
    "mushin_skipped": "the cells `max_total_seconds` skipped",
    "mushin_notes": "the sweep's `notes`",
    "mushin_tags": "the sweep's `tags`",
    "provenance": "the sweep's provenance",
}


def _refuse_own_attr_names(fixed: Iterable[str], own: Mapping[str, str]) -> None:
    """Refuse a fixed parameter (``fixed``, its names) named like an attr
    the dataset holds of its own (``own``, `_OWN_DATASET_ATTRS`). Each name
    means something a reader relies on (``ds.attrs["provenance"]`` is the
    sweep's provenance, a fixed ``lr`` is ``ds.attrs["lr"]``), so neither
    can move: the workflow's own was written over the parameter's, which
    the dataset then lost. Refused before launch, as no dataset of the
    sweep could keep both."""
    clashes = [k for k in fixed if k in own]
    if not clashes:
        return
    names = ", ".join(f"`{k}`" for k in clashes)
    held = "; ".join(f"`{k}` holds {own[k]}" for k in clashes)
    raise ValueError(
        f"{names} {'is' if len(clashes) == 1 else 'are'} given a fixed value, "
        f"but the sweep's dataset has an attr of its own of that name ({held}), "
        "and `to_xarray` keeps a fixed parameter's value in the dataset's attrs "
        "under its name: one would replace the other. Rename the parameter, or "
        f"sweep it (`{clashes[0]}=multirun([...])`, one value or more): a swept "
        "parameter is a coordinate, not an attr."
    )


def _refuse_trailing_nul(key: str, values: Sequence[Any]) -> None:
    """Refuse a swept string (one of axis ``key``'s ``values``) that ends in
    a NUL character, which no label of a coordinate holds: numpy, which
    xarray reads a coordinate and the label ``ds.sel`` is given through,
    drops a string's trailing NULs. So ``"a"`` and ``"a\\x00"``, two cells
    every guard keys apart, were labelled ``'a'`` both, and on an axis of
    objects (one holding None too) ``ds.sel`` by ``"a\\x00"`` found another
    cell or none: there is no label to give such a value."""
    for value in values:
        if isinstance(value, str) and value.endswith("\x00"):
            stripped = value.rstrip("\x00")
            raise ValueError(
                f"`{key}` sweeps {value!r}, a string that ends in a NUL "
                "character, which no label of the dataset's coordinate can "
                "hold: numpy, which xarray reads labels through (`ds.sel`'s "
                "too), drops a string's trailing NUL characters, so it would "
                f"be labelled {stripped!r}, a label another value may have, or "
                "one `ds.sel` cannot find. Sweep text that does not end in a "
                "NUL (an escaped form, such as `value.encode().hex()`) and make "
                "the value in the task."
            )


def _results_kept(working_dir: Any) -> str:
    """The sentence of a `to_xarray` refusal that says the cells' results
    are kept on disk, where `show` lists them; empty without a dir."""
    if working_dir is None:
        return ""
    return (
        f" The cells' results are kept: `mushin.show({str(working_dir)!r})` lists them."
    )


def _coerce_list_of_arraylikes(v: list[Any]):
    if v and hasattr(v[0], "__array__"):
        return [np.asarray(i) for i in v]
    return v


#: Every integer of at most this magnitude is a float64 exactly, so a
#: column of them with a cell missing can be a float one (`_missing_value`).
_EXACT_IN_FLOAT = 2**53


def _is_missing(value: Any) -> bool:
    """Whether a logged metric value is a missing one: None, or a float NaN,
    as a metrics file holds None (`_sweep_io.as_recorded`)."""
    return value is None or (isinstance(value, float | np.floating) and value != value)


def _float_holds(value: Any) -> bool:
    """Whether a float64 holds ``value`` as it is: a float, or an int (not a
    bool) of at most `_EXACT_IN_FLOAT` in magnitude."""
    if isinstance(value, float | np.floating):
        return True
    return (
        isinstance(value, int | np.integer)
        and not isinstance(value, bool | np.bool_)
        and abs(int(value)) <= _EXACT_IN_FLOAT
    )


def _leaves(value: Any) -> Iterator[Any]:
    """The values in a logged list, at every depth."""
    if isinstance(value, list | tuple):
        for item in value:
            yield from _leaves(item)
    else:
        yield value


def _cell_array(value: Any) -> np.ndarray:
    """A cell's value of a metric as an array: an object one where the value
    is a list holding a missing value (`_is_missing`) beside a value a float
    does not hold (`_float_holds`), which numpy would make a float of (a
    bool, an int past 2**53) or the missing value a string of (``'nan'``,
    which ``isnull()`` does not see)."""
    if isinstance(value, list | tuple):
        leaves = list(_leaves(value))
        if any(_is_missing(x) for x in leaves) and not all(
            _is_missing(x) or _float_holds(x) for x in leaves
        ):
            return np.asarray(value, dtype=object)
    return np.asarray(value)


def _missing_value(dtype: np.dtype, arrays: Iterable[np.ndarray]) -> tuple[Any, Any]:
    """``(dtype, missing value)`` of a metric column of ``dtype`` (the one
    numpy gives the cells' values, ``arrays``) that holds a missing value:
    xarray's, NaN in a float column (an int one too, when a float holds each
    of its values exactly) and NaT in a datetime one, and otherwise NaN in an
    object column, which keeps every other value as it was. A float column
    rounded an int past 2**53 in every cell, made a bool 1.0, and a string
    column held the string 'nan', which ``isnull()`` does not see."""
    if dtype.kind in "fc":
        return np.promote_types(dtype, np.float64), np.nan
    if dtype.kind in "iu" and all(
        a.size == 0
        or (int(a.min()) >= -_EXACT_IN_FLOAT and int(a.max()) <= _EXACT_IN_FLOAT)
        for a in arrays
    ):
        return np.dtype(np.float64), np.nan
    if dtype.kind in "mM":
        return dtype, dtype.type("NaT")
    return np.dtype(object), np.nan


def _metric_column(
    name: str,
    values: dict[int, Any],
    unwrapped: dict[int, list],
    combos: list[dict],
    working_dir: Any,
) -> np.ndarray:
    """Metric ``name`` over the grid as one array, ``(len(combos), *cell
    shape)``: ``values`` maps the index of each grid cell (``combos``, in
    grid order) that has a value to its value, a length-1 list unwrapped to
    its element (``unwrapped`` holds those lists), as `_process_metrics`
    does.

    A cell without a value holds a missing value (`_missing_value`). So
    does each position past a cell's own length in a metric whose length
    differs between cells (a per-epoch series under early stopping, a
    length-1 one among them a list again): the metric's dimensions are as
    long as its longest cell's, as when xarray aligns them. A metric whose
    number of dimensions differs between cells, or that a cell logs as lists
    of unequal lengths inside one list, is no one array: a ValueError names
    it and the cells.

    A cell that logs the metric as None (a float NaN in its metrics file) has
    no value of it either, and a None or NaN inside a logged list is missing
    there (`_cell_array`): the column's type is the other values', so a
    string metric one cell logged as None held the string 'nan' there, and
    an int one beside it was rounded past 2**53."""
    n = len(combos)
    values = {i: value for i, value in values.items() if not _is_missing(value)}
    unwrapped = {i: value for i, value in unwrapped.items() if i in values}
    if not values:
        return np.full(n, np.nan)
    arrays = {}
    for i, value in values.items():
        try:
            arrays[i] = _cell_array(value)
        except ValueError as error:  # numpy's own names no metric
            raise ValueError(
                f"to_xarray: cell {combos[i]} logged metric {name!r} as lists "
                f"of unequal lengths inside one list ({error}), which no array "
                "holds. Log lists of one length at each depth (padded with "
                "NaN), or a metric per list." + _results_kept(working_dir)
            ) from error
    if len({a.ndim for a in arrays.values()}) > 1 and unwrapped:
        # A list of length 1 in a metric other cells log as longer lists is
        # one of them, not a number.
        for i, value in unwrapped.items():
            values[i] = value
            arrays[i] = _cell_array(value)
    shapes = {a.shape for a in arrays.values()}
    if len({len(shape) for shape in shapes}) > 1:
        (first, a), *rest = arrays.items()
        other, b = next((i, b) for i, b in rest if b.ndim != a.ndim)
        raise ValueError(
            f"to_xarray: the cells log metric {name!r} with different numbers "
            f"of dimensions, so no one array holds it: cell {combos[first]} "
            f"logged a value of shape {a.shape}, and cell {combos[other]} one "
            f"of shape {b.shape}. Log it with the same nesting in every cell."
            + _results_kept(working_dir)
        )
    if len(shapes) == 1 and all(a.dtype.kind != "O" for a in arrays.values()):
        present = np.asarray(_coerce_list_of_arraylikes(list(values.values())))
        if len(values) == n:
            return present
        dtype = present.dtype
    elif len(shapes) == 1:
        # A cell's object array (`_cell_array`), which numpy would take apart
        # again into one type for them all.
        dtype = np.dtype(object)
    else:
        try:
            dtype = np.result_type(*(a.dtype for a in arrays.values()))
        except TypeError:  # no one type holds them (numbers and text)
            dtype = np.dtype(object)
    dtype, missing = _missing_value(dtype, arrays.values())
    cell_shape = tuple(max(lengths) for lengths in zip(*shapes, strict=True))
    column = np.full((n, *cell_shape), missing, dtype=dtype)
    for i, a in arrays.items():
        if dtype.kind == "O" and a.ndim == 0:
            # Its value, not a 0-d array of it, as numpy gives an object
            # column each element of a longer array.
            column[i] = a.item()
        else:
            column[(i, *(slice(0, length) for length in a.shape))] = a
    return column


def _metric_coordinate(name: str, cells: list[tuple[dict, Any]]) -> Any:
    """The coordinate ``to_xarray(coord_from_metrics=name)`` labels a
    metric's leading dimension with: the ``name`` metric of the first cell,
    in grid order, that completed and logged it (``cells`` holds each grid
    cell's combo and metrics, None for one with no result). Every other such
    cell must log the same values (NaN equal to NaN), or no single
    coordinate labels them all: a sweep whose cells log different values of
    equal length (``eval_every`` swept with a fixed number of evaluations)
    would otherwise label every cell's data with the first's, and nothing
    would say so. A cell without a result (failed, skipped) has nothing to
    compare and is passed over."""
    logged = [
        (combo, _as_coordinate(metrics[name]))
        for combo, metrics in cells
        if isinstance(metrics, Mapping) and name in metrics
    ]
    if not logged:
        raise ValueError(
            f"`coord_from_metrics={name!r}`: no completed cell logged it, so "
            "there is no coordinate to read."
        )
    (first_combo, first), *rest = logged
    for combo, values in rest:
        if not _same_values(first, values):
            shown = functools.partial(np.array2string, threshold=8)
            raise ValueError(
                f"`coord_from_metrics={name!r}`: the cells log different values "
                f"of it, so no one coordinate labels them all. Cell {combo} "
                f"logged {shown(values)}, and cell {first_combo}, the first, "
                f"{shown(first)}. Log the same values in every cell, or leave "
                "`coord_from_metrics` unset (the dimension is then numbered)."
            )
    return first


def _axis_labels(values: Sequence[Any]) -> Any:
    """The coordinate of ``values`` (a swept axis's, or an override's of the
    dirs `target_job_dirs` names) as `to_xarray` hands it to xarray:
    ``values`` as they are, for xarray to make one array of, unless that
    array would lose a None among them; then an object index of the array's
    labels, each None put back, which xarray keeps as given. Under pandas 3,
    xarray reads an object array of strings and None as text, each None
    NaN (pandas 2 kept the None): ``[None, nan, "auto"]`` was labelled
    ``[nan, nan, 'auto']``, two cells every guard of run() keys apart under
    one label, and ``[None, "auto"]`` ``[nan, 'auto']``, where ``ds.sel``
    by the value the task received raised KeyError. A run and a reload of
    it build the same."""
    import pandas as pd
    import xarray as xr

    values = list(values)
    if not any(v is None for v in values):
        return values
    try:
        labels = xr.Variable(("_",), values).values.tolist()
    except (TypeError, ValueError):  # no one array: the Dataset says why
        return values
    pairs = list(zip(values, labels, strict=True))
    if all(label is None for v, label in pairs if v is None):
        return values
    return pd.Index([None if v is None else label for v, label in pairs], dtype=object)


def _as_coordinate(value: Any) -> Any:
    """One cell's logged coordinate as an array (a tensor's values, a
    length-1 list's element as `to_xarray` unwraps it), at least 1-d."""
    if isinstance(value, list) and len(value) == 1:
        value = value[0]
    return np.atleast_1d(np.asarray(_coerce_list_of_arraylikes([value])[0]))


def _same_values(a: Any, b: Any) -> bool:
    """Whether two cells' coordinate arrays are the same: one shape, equal
    values, a NaN equal to a NaN (where the values are numbers)."""
    if a.shape != b.shape:
        return False
    try:
        return bool(np.array_equal(a, b, equal_nan=True))
    except TypeError:  # values that are not all numbers: one by one
        # An object array may still hold a NaN (beside a None or a text),
        # which `array_equal` called unequal to itself.
        return all(
            x == y or (_is_nan(x) and _is_nan(y))
            for x, y in zip(a.ravel().tolist(), b.ravel().tolist(), strict=True)
        )


def _unwrap_scalar(item: Any) -> Any:
    """Unwrap a NumPy/torch 0-d scalar (e.g. from ``np.arange``) to its Python
    scalar. Mirrors the unwrapping in ``_to_override_element`` so that a swept
    value read back from a config keys identically to its override element."""
    if array_scalar(item):
        return item.item()
    return item


class MultiRunMetricsWorkflow(BaseWorkflow):
    """Abstract class for workflows that record metrics using Hydra multirun.

    This workflow creates subdirectories of multirun experiments using Hydra.  These directories
    contain the Hydra YAML configuration and any saved metrics file (defined by the evaluationf task)::

        ├── working_dir
        │    ├── <experiment directory name: 0>
        │    |    ├── <hydra output subdirectory: (default: .hydra)>
        |    |    |    ├── config.yaml
        |    |    |    ├── hydra.yaml
        |    |    |    ├── overrides.yaml
        │    |    ├── <metrics_filename>
        │    ├── <experiment directory name: 1>
        |    |    ...

    The evaluation task is expected to return a dictionary that maps
    `metric-name (str) -> value (number | Sequence[number])`

    Examples
    --------
    Let's create a simple workflow where we perform a multirun over a parameter,
    `epsilon`, and evaluate a task function that computes an accuracy and loss based on
    that `epsilon` value and a specified `scale`.

    >>> from mushin.workflows import MultiRunMetricsWorkflow
    >>> from mushin import multirun

    >>> class LocalRobustness(MultiRunMetricsWorkflow):
    ...     @staticmethod
    ...     def task(epsilon: float, scale: float) -> dict:
    ...         epsilon *= scale
    ...         val = 100 - epsilon**2
    ...         result = dict(accuracies=val+2, loss=epsilon**2)
    ...         tr.save(result, "test_metrics.pt")
    ...         return result

    We'll run this workflow for six total configurations of three `epsilon` values and
    two `scale` values. This will launch a Hydra multirun job and aggregate the results.

    >>> wf = LocalRobustness()
    >>> wf.run(epsilon=multirun([1.0, 2.0, 3.0]), scale=multirun([0.1, 1.0]))
    [2022-05-02 11:57:59,219][HYDRA] Launching 6 jobs locally
    [2022-05-02 11:57:59,220][HYDRA] 	#0 : +epsilon=1.0 +scale=0.1
    [2022-05-02 11:57:59,312][HYDRA] 	#1 : +epsilon=1.0 +scale=1.0
    [2022-05-02 11:57:59,405][HYDRA] 	#2 : +epsilon=2.0 +scale=0.1
    [2022-05-02 11:57:59,498][HYDRA] 	#3 : +epsilon=2.0 +scale=1.0
    [2022-05-02 11:57:59,590][HYDRA] 	#4 : +epsilon=3.0 +scale=0.1
    [2022-05-02 11:57:59,683][HYDRA] 	#5 : +epsilon=3.0 +scale=1.0

    Now that this workflow has run, we can view the results as an xarray-dataset whose
    coordinates reflect the multirun parameters that were varied, and whose
    data-variables are our recorded metrics: "accuracies" and "loss".

    >>> ds = wf.to_xarray()
    >>> ds
    <xarray.Dataset>
    Dimensions:     (epsilon: 3, scale: 2)
    Coordinates:
    * epsilon     (epsilon) float64 1.0 2.0 3.0
    * scale       (scale) float64 0.1 1.0
    Data variables:
        accuracies  (epsilon, scale) float64 102.0 101.0 102.0 98.0 101.9 93.0
        loss        (epsilon, scale) float64 0.01 1.0 0.04 4.0 0.09 9.0

    We can also load this workflow by providing the working directory where it was run.

    >>> loaded = LocalRobustness().load_from_dir(wf.working_dir)
    >>> loaded.to_xarray()
    <xarray.Dataset>
    Dimensions:     (epsilon: 3, scale: 2)
    Coordinates:
    * epsilon     (epsilon) float64 1.0 2.0 3.0
    * scale       (scale) float64 0.1 1.0
    Data variables:
        accuracies  (epsilon, scale) float64 102.0 101.0 102.0 98.0 101.9 93.0
        loss        (epsilon, scale) float64 0.01 1.0 0.04 4.0 0.09 9.0
    """

    def __init__(self, eval_task_cfg=None, working_dir: Path | None = None) -> None:
        super().__init__(eval_task_cfg)
        self._working_dir = working_dir
        # Per-cell failure records ({"combo", "exception", "working_dir"}) and the
        # on-disk sweep manifest, populated by `jobs_post_process` under fail-soft.
        # For a sweep loaded from disk, `load_metrics` rebuilds `failures` and
        # `skipped`; there `exception` is None when no manifest describes the
        # attempt (the traceback is in the cell's mushin_error.txt).
        self.failures: list[dict[str, Any]] = []
        # Cells that were not run ({"combo", "working_dir"}): sampled out, or
        # skipped by an exhausted max_total_seconds budget. A loaded sweep also
        # lists cells that never finished; `working_dir` is None for one that
        # never started.
        self.skipped: list[dict[str, Any]] = []
        self._manifest: Any = None

        if self._working_dir is not None:
            self.load_from_dir(self.working_dir, metrics_filename=None)

    @property
    def is_complete(self) -> bool:
        """Whether every requested grid cell completed. For a workflow loaded
        from disk, whether its record (``failures``, ``skipped``) is empty: the
        record is rebuilt on each load, from the cells' statuses and, once
        metrics are loaded, their metrics. ``True`` for a workflow that has
        neither swept nor loaded. False for a run submitted with
        ``wait=False`` until it is collected."""
        if getattr(self, "_awaiting_collect", False):
            return False
        if self._manifest is not None:
            return self._manifest.is_complete()
        return not (self.failures or self.skipped)

    @property
    def notes(self) -> str | None:
        """Free-form note recorded for this sweep via ``run(notes=...)`` (or read
        from the manifest of a loaded sweep); ``None`` if none was set."""
        if self._manifest is not None:
            return self._manifest.notes
        return getattr(self, "_notes", None)

    @property
    def tags(self) -> list[str]:
        """Tags recorded for this sweep via ``run(tags=[...])`` (or read from the
        manifest of a loaded sweep); an empty list if none were set."""
        if self._manifest is not None:
            return list(self._manifest.tags)
        return list(getattr(self, "_tags", None) or [])

    @property
    def provenance(self) -> dict | None:
        """Best-effort per-run provenance (git/versions/config) read from one
        job's ``mushin_provenance.json``: the first that has an accelerator,
        else the first. ``None`` if no record is found."""
        from ._provenance import representative_record
        from ._sweep_io import PROVENANCE_FILE

        dirs = self.multirun_working_dirs or []
        return representative_record(Path(d) / PROVENANCE_FILE for d in dirs)

    _JOBDIR_NAME: str = "job_dir"
    # The attrs `to_xarray` writes of its own, which run() keeps a fixed
    # parameter from being named like (`_refuse_own_attr_names`).
    _DATASET_ATTRS: Mapping[str, str] = _OWN_DATASET_ATTRS
    # Each task's result is its cell's metrics (`BaseWorkflow`).
    _task_returns_metrics = True
    _target_dir_multirun_overrides: defaultdict[str, list[Any]] | None = None
    # Per swept axis whose elements a job received otherwise than written,
    # each element's coordinate (`_received_coordinates`), set with
    # `multirun_task_overrides`, for `_own_grid_keys`.
    _received_elements: dict[str, list] | None = None
    # Per-job `runtime.choices` recovered by `load_from_dir` (job-num order),
    # so offline loads key config-group axes by choice name like in-process.
    _loaded_job_choices: list[dict | None] | None = None
    # Job-aligned metrics from `load_metrics` (None = failed/skipped cell), so
    # `to_xarray` can rebuild the combo map with holes NaN-filled.
    _job_metrics_by_index: list[Any] | None = None
    # For a loaded workflow, the grid key of each job dir's cell (by index),
    # as `_record_cells_without_result` took it from the dir's judged record
    # (`_judged`): `to_xarray` keys the loaded metrics by it.
    _job_keys_by_index: dict[int, str] | None = None
    # Per job dir (job-num order), the run its hydra.yaml names when
    # `load_from_dir` found its status record older than that file, else
    # None: a record of another run there is not the cell's
    # (`_judged`, #355).
    _run_stamps: list[str | None] | None = None
    # The run a loaded sweep's multirun.yaml names (None: none, or a
    # workflow that ran here), by which `_judged` takes each record.
    _latest_run_id: str | None = None
    # Set while `load_metrics` reads a sweep's statuses before its metrics,
    # so the cells without a result are warned about once, by the latter.
    _statuses_quietly: bool = False
    output_subdir: str | None = None

    # List of all the dirs that the multirun writes to; sorted by job-num
    multirun_working_dirs: list[Path] | None = None

    @staticmethod
    def task(*args: Any, **kwargs: Any) -> Mapping[str, Any] | None:
        """Abstract `staticmethod` for users to define the task that is configured and
        launched by the workflow.

        It returns its cell's metrics, as a mapping of metric names to
        values, or None to record none. Any other result fails its cell with
        a ``TypeError``."""
        raise NotImplementedError()

    @staticmethod
    def metric_load_fn(file_path: Path) -> Mapping[str, Any]:
        """Loads a metric file and returns a dictionary of metric-name -> metric-value
        mappings.

        The default loader sniffs the file: a JSON metrics sidecar (the
        ``mushin_metrics.json`` a task writes by returning a dict) is read with
        ``json``; anything else with ``torch.load`` (the ``MetricsCallback``
        ``.pt`` path). Override this method for a custom format.

        Parameters
        ----------
        file_path : Path

        Returns
        -------
        named_metrics : Mapping[str, Any]
            metric-name -> metric-value(s)

        Examples
        --------
        Designing a workflow that uses the `pickle` module to save and load
        metrics

        >>> from mushin import MultiRunMetricsWorkflow, multirun
        >>> import pickle
        >>>
        >>> class PickledWorkFlow(MultiRunMetricsWorkflow):
        ...     @staticmethod
        ...     def metric_load_fn(file_path: Path):
        ...         with file_path.open("rb") as f:
        ...             return pickle.load(f)
        ...
        ...     @staticmethod
        ...     def task(a, b):
        ...         with open("./metrics.pkl", "wb") as f:
        ...             pickle.dump(dict(a=a, b=b), f)
        >>>
        >>> wf = PickledWorkFlow()
        >>> wf.run(a=multirun([1, 2, 3]), b=False)
        >>> wf.load_metrics("metrics.pkl")
        >>> wf.metrics
        dict(a=[1, 2, 3], b=[False, False, False])"""
        file_path = Path(file_path)
        # Sniff the content (not the extension): a JSON metrics sidecar starts
        # with `{`/`[`; a torch pickle/zip starts with other bytes. This lets
        # the default loader read the JSON sidecar written by dict-returning
        # tasks without the caller overriding metric_load_fn. The first bytes
        # are decoded before the check (the encoding json detects consumes a
        # byte-order mark), so a JSON file with one or in UTF-16/32, as
        # Windows tools write, is not taken for a pickle.
        try:
            with open(file_path, "rb") as f:
                head = f.read(64)
        except OSError:
            head = b""
        # "replace", not "ignore": a byte that is not text must not vanish
        # and leave a "{" behind it at the start.
        start = head.decode(json.detect_encoding(head), errors="replace")
        if start.lstrip()[:1] in ("{", "["):
            from ._sweep_io import _restore_nonfinite, decode_legacy

            with open(file_path, "rb") as f:
                data = f.read()

            # mushin's sidecar is UTF-8 (ASCII, in fact), but this loader
            # also reads a JSON file the user names (load_metrics("my.json")),
            # which an earlier release decoded in the locale's encoding: the
            # encoding json detects (UTF-8, UTF-16 or UTF-32, with or without
            # a byte-order mark) first, then the locale's, strictly, so a file
            # in neither raises rather than load with replaced characters.
            loaded = json.loads(
                decode_legacy(data, encoding=json.detect_encoding(data))
            )
            # Decode the sidecar's non-finite encodings (NaN as null, ±Inf
            # as a tagged marker) so an offline reload yields the same
            # float values the in-process run produced.
            return _restore_nonfinite(loaded)
        # weights_only=False: workflow-produced metrics files are trusted and
        # contain numpy arrays/dicts. torch 2.6 flipped this default to True.
        from ._extras import require_lightning

        require_lightning(
            f"load_metrics, reading {file_path} (not JSON, so a torch file)",
            ("torch",),
        )
        import torch as tr

        return tr.load(file_path, weights_only=False)

    def run(
        self,
        *,
        task_fn_wrapper: Callable[[Callable[..., T1]], Callable[[Any], T1]]
        | None = zen,
        pre_task_fn_wrapper: Callable[[Callable[..., None]], Callable[[Any], None]]
        | None = zen,
        working_dir: str | None = None,
        sweeper: str | None = None,
        launcher: str | None = None,
        launcher_config: Mapping[str, Any] | None = None,
        overrides: list[str] | None = None,
        version_base: str | type[Any] | None = _VERSION_BASE_DEFAULT,
        target_job_dirs: Sequence[str | Path] | None = None,
        to_dictconfig: bool = False,
        config_name: str = "mushin_workflow",
        job_name: str = "mushin_workflow",
        with_log_configuration: bool = True,
        on_error: str = "raise",
        resume: bool = False,
        capture_env: bool = False,
        dry_run: bool = False,
        confirm_above: int | None = None,
        max_total_seconds: float | None = None,
        sample: int | None = None,
        sample_seed: int = 0,
        cache_dir: str | None = None,
        notes: str | None = None,
        tags: list[str] | None = None,
        wait: bool = _WAIT_DEFAULT,
        **workflow_overrides: str | int | float | bool | multirun | hydra_list,
    ):
        """Run the sweep: one Hydra job per grid cell, metrics collected per cell.

        Extends ``BaseWorkflow.run`` (see it for the launcher/sweeper/
        Hydra parameters) with metrics-workflow behavior:

        Parameters
        ----------
        target_job_dirs : Sequence[str | Path] | None (default: None)
            Existing job directories to evaluate over: each directory becomes
            one cell of a ``job_dir`` sweep dimension, and the task receives
            that cell's directory as its ``job_dir`` argument. Use this to
            post-process completed runs (e.g. evaluate saved checkpoints)
            instead of sweeping parameter values. ``to_xarray`` labels the
            ``job_dir`` dimension with each override of the directories'
            own jobs that differs between them (each one with
            ``non_multirun_params_as_singleton_dims``), under its name, or
            as ``job_dir.<name>`` where the dataset has that name already:
            a parameter of this sweep (``seed``, swept again to evaluate
            each checkpoint), a metric, or ``job_dir`` itself, in an
            evaluation of an evaluation's directories.
        on_error : str (default: "raise")
            ``"raise"`` propagates the first failing cell's exception once
            its batch has run: Hydra's launchers run each job of a batch to
            its end, and a sweep is one batch unless
            ``hydra.sweeper.max_batch_size`` splits it, when the batches
            after the failing one do not run (a resume runs them).
            ``"nan"`` records the failure (``self.failures``, the sweep
            manifest, and a ``mushin_error.txt`` traceback in the cell dir,
            after a first line naming the run), fills that cell's metrics
            with NaN, and keeps sweeping. On the submitit launchers, a
            cell whose job ends without returning (an out-of-memory kill, a
            failed node, ``scancel``, or an error outside the task, such as
            the job failing to import it) fails the same way, and its
            ``mushin_error.txt`` names the job's log. A time limit usually
            reaches the task as an error submitit raises in it, which fails
            the cell as any task error does.
        resume : bool (default: False)
            Skip cells already recorded as completed in ``working_dir`` (their
            metrics are read from the sidecar) and re-run the rest. A completed
            cell is reused only if its swept-parameter combination AND
            fingerprints of its resolved config, its task source and the
            project code the task can run still match. That project code is
            every project file the task's module imports (and ``pre_task``'s),
            directly or through other project files, at any depth (imports
            inside functions included), and the modules of the classes the
            cell's config names (``_target_``, or hydra-zen's ``just()`` and
            ``zen_meta``), each with the ``__init__.py`` of the packages it is
            in, which importing it runs. Each file is compared as a whole, by its syntax tree
            without its main block and docstrings: an edit anywhere in it
            re-runs the cells, and a comment, a docstring or formatting does
            not (so neither does a prompt a decorator reads from a
            docstring). The task function's own source is compared as text,
            as before, so any edit to it re-runs its cells, a comment
            included, and so are the values it closes over and the defaults
            of its parameters that its source does not write as literals (a
            task a factory makes: ``def task(x, factor=scale)``), compared as
            a ``partial``'s arguments are, a function among any of them by its
            own code, defaults and closure. A task whose source no
            file holds (piped to ``python``, ``python -c``, made by ``exec``)
            has no code fingerprint: a resume does not see an edit to it, and
            ``cache_dir`` is not used; a run with either says so. A task
            defined in the driver script is compared by what
            its definition can reach by name in the script (a helper, a
            constant, a star import, a definition a project decorator
            registers, in the main block too), not by the run call, other
            top-level calls or prints, or what only they read (``GRID =
            dict(...)``), so extending the grid or adding a print is not an
            edit. The script is read when the run starts (a ``_target_``
            defined in it, when the first cell naming it runs), so editing it
            while the sweep runs does not change what its cells record. A task
            defined in a notebook is compared by the definitions its code
            reaches by name in the kernel as the run starts (each function
            and class its cells define, through decorators, a ``partial``, a
            bound method or an instance) and by every project module its
            cells import, so re-running an edited cell and resuming re-runs
            the cells; with ``cache_dir``, importing another project module
            in a cell can make them compute again. A class whose ``class``
            statement cannot be told from another kept version of its cell
            (or, on 3.11/3.12, from another statement of it its cell runs)
            can make a resume re-run them, and ``cache_dir`` compute them,
            when its cell runs again or after a restart. A class that a cell
            run after ``import mushin`` makes without stating it (in a
            ``%%time`` cell, by ``exec``, ``%run`` or a ``global`` factory, or
            a copy such as ``dataclass(slots=True)(C)``) is not read, but
            re-runs them whenever that cell runs again and after a restart. A
            resume on another Python version can also re-run the cells of a
            class stated more than once in its cell. No value the notebook
            holds is compared (a number, a string, a dict config): pass one as
            a swept parameter,
            or use a new ``working_dir`` after editing it. A re-run
            warns, naming the file (``helpers (file)``) or the notebook name
            (``helper (notebook)``). Files are compared as
            they are on disk: if one changes after this process loaded it and
            is not reloaded, the old code keeps running while the cells
            computed now are recorded as the new code's, so reload it (or
            restart) before resuming. mushin warns when it had recorded that
            file earlier in the same process. A run can import a module
            loaded through ``importlib.util.LazyLoader`` that has not run
            yet, even one the task does not use, so import such a module
            yourself before ``run()``. Not
            covered: installed packages other than editable ones, data files,
            the environment, in a notebook its values, a function reached
            only through a container (a registry), a closure or a default, a
            name one of its functions rebinds (``global helper``), a class's
            attribute values beyond its text, possibly a module loaded other
            than by a cell's ``import`` statement (``importlib.import_module``,
            a plugin loader that fills a registry, an import in a ``%%time``
            cell), possibly a class no ``class`` statement makes (``type(...)``,
            ``make_dataclass``) or one of which a cell holds more than one
            version (two ``class`` statements run, or a statement and a class
            bound from elsewhere), a ``_target_`` defined in the notebook,
            code whose text the kernel does not keep (a ``%%time`` cell,
            ``exec``, a ``%run`` file; a class it makes re-runs instead),
            possibly a cell holding a form feed, a vertical tab or another
            character that ends a line for ``str.splitlines`` (not a newline
            or a carriage return) that the shell's history does not hold and
            mushin did not see run (such as one ``%run`` runs from a notebook
            or an ``.ipy`` file, a silent one, or one run inside another cell
            before ``import mushin``; a cell holding one can re-run the
            cells instead), what an IPython input transformer
            changes in a cell, possibly a class a background thread or a
            callback makes while a cell runs (taken for that cell's), a
            top-level statement of the driver script that changes an object in
            place (``CFG["x"] = 2``, ``parser.add_argument(...)``) or a call
            in its main block that rebinds a global (``setup()``), a script
            definition reached only through an ``__init_subclass__`` or
            metaclass registry, a definition registered inside a block (``if
            ENABLED: @register class ...``), a class body reading the module's
            name it shadows (``SCALE = SCALE``), and code reached only through
            some other string. The script rule follows names, so state
            reached another way (``globals()``, ``exec``) can hide an edit:
            keep helpers in an imported module, which is compared as a whole
            file, when that matters. In a notebook, a name rebound through
            ``globals()`` or ``exec``, or by a function the notebook's names
            do not lead to (one kept only in an object's attributes), is
            still compared, so once a run rebinds it in the kernel, a resume
            re-runs the cells; the resilience guide lists where mushin looks.
            A very large project is covered up to a fixed number of files
            (with a warning). After upgrading a dependency, changing the data
            or editing such code, re-run from a fresh ``working_dir`` rather
            than resuming.
        capture_env : bool (default: False)
            After the sweep, snapshot the packages installed in the
            environment of the Python running it (``uv pip freeze`` asked
            about that interpreter, falling back to its own ``pip freeze``
            then an ``importlib.metadata`` dump), under a comment line naming
            the interpreter and its Python version, to
            ``working_dir/mushin_env.txt``, or ``mushin_env.<n>.txt`` if a
            snapshot already exists there (a resume never overwrites the
            original run's snapshot). A snapshot that cannot be written
            (the dir cannot be written to) is warned of, naming why; the
            sweep's results stand.
        dry_run : bool (default: False)
            Preview the sweep instead of running it: print the cell count and
            each swept axis with its values (a range typo shows up as an
            unexpectedly wide axis), then return a summary dict
            (``num_cells``/``axes``/``fixed``/``working_dir``) without launching
            any job.
        confirm_above : int | None (default: None)
            Refuse to launch a sweep with more than this many grid cells,
            raising a ``ValueError`` instead: a guard against an accidentally
            huge grid. The ``MUSHIN_MAX_CELLS`` environment variable supplies a
            default ceiling when this is not set (an explicit value wins); one
            that is not a whole number of cells raises a ``ValueError``, and
            an empty one means unset. Use
            ``dry_run=True`` to preview an over-limit sweep. ``sample=`` does
            not lower this gate: every grid cell is still composed, and
            launched, but on mushin's submitit launchers, which usually submit
            jobs only for the sampled cells (not when the sweep has Hydra
            callbacks).
        max_total_seconds : float | None (default: None)
            A graceful wall-clock budget. Once it is exhausted the remaining
            cells are skipped (recorded ``'skipped'``, NaN in the dataset,
            surfaced in ``self.skipped``) instead of the sweep running to the
            end. The clock starts when the sweep's first computed cell starts,
            so at least one cell always runs and resume cache hits do not
            consume it; a cell already running is never interrupted, so the
            sweep can end up to one cell's duration past the deadline (a cell
            that a scheduler preempts and requeues after the deadline still
            runs, since it started before it). Skipped cells are not
            completed, so a later ``resume=True`` with more time finishes
            them; pass ``max_total_seconds`` again to time-box that run too,
            and its clock starts afresh. The budget is one deadline for the
            whole sweep, whatever the launcher, as long as every worker sees
            the same sweep directory (a filesystem they share, as submitit
            needs anyway) and, on several nodes, synchronized clocks: under a
            parallel launcher (``launcher="joblib"``, submitit) no worker
            starts a cell after it passes, so it bounds elapsed time, not
            compute summed over the workers, and each worker can finish one
            cell it started just before it. The default sequential launcher
            keeps the deadline in memory; a parallel launcher's workers share
            the start through a hidden file in the sweep directory
            (``.mushin_budget_start.<id>``), compared across processes on the
            wall clock. ``run`` removes the file when its launch returns
            normally; a launch that raises leaves it, so jobs a scheduler
            still holds keep the same deadline, and it is inert afterwards
            because each run has its own id. If no start can be shared (the
            file cannot be created, or is gone when read) or the budget step
            fails, each worker process times the budget from its own first
            cell, which runs, with a warning raised in that worker (on its
            stderr, not through the caller's warning filters). Disabled (with
            a warning) for a cell run as one of several ranks or tasks
            (submitit DDP/FSDP, or a submitit job with ``tasks_per_node > 1``):
            each checks the deadline at its own moment, so DDP could hang at
            rendezvous, or a late task record the cell skipped; use the
            scheduler's time limit for those jobs instead.
        sample : int | None (default: None)
            Run only a random subset of ``sample`` cells from the full grid for
            fast exploration; the remaining cells are skipped (NaN, and
            ``self.skipped``). The subset is chosen deterministically (see
            ``sample_seed``), so it is reproducible: the same grid, ``sample``
            and ``sample_seed`` run the same cells. It cannot be combined with
            ``resume=True``; resuming WITHOUT ``sample`` fills in the remaining
            cells. The full grid is still composed by Hydra, and launched too
            (only the sampled cells run), but on mushin's submitit launchers,
            which usually submit jobs only for the sampled cells (not when the
            sweep has Hydra callbacks). ``sample >= n_cells`` runs everything.
            A sampled sweep is intentionally incomplete (``is_complete`` is
            False).
        sample_seed : int (default: 0)
            Seeds the ``sample`` selection; change it to draw a different
            reproducible subset of the same grid.
        cache_dir : str | None (default: None)
            A content-addressed cache of completed cells, shared across
            ``working_dir``\\ s. A cell whose resolved config, task source and
            the project code the task reaches match a cached entry (keyed on the
            same fingerprints as resume) reuses that result instead of
            recomputing, so a cell computed in one sweep is free in another.
            Newly-computed cells are stored there. Complements ``resume`` (which
            reuses within a single ``working_dir``); a changed config value, an
            edited task body or an edited project file is a cache miss. An
            entry an earlier mushin wrote is recomputed once. Files are read
            as they are on disk (see ``resume``): after editing a module in a
            running process, reload it (or restart) before using the cache, or
            the old code's results are stored under the new code's key. When
            the project code cannot be fingerprinted (a warning says so), the
            cache is not used for that cell, and a partial task never uses the
            cache, as on main: the key cannot see into the data it binds.
            Nor does a task with no readable source, or one closing over a
            value mushin cannot compare (a run with ``cache_dir`` says so).
        notes : str | None (default: None)
            A free-form note recorded for the sweep, in the manifest, on
            ``wf.notes``, and as the dataset attr ``mushin_notes``. Lineage for
            "why did I run this?". A resume that does not re-pass it keeps the
            original run's note.
        tags : list[str] | None (default: None)
            Tags recorded for the sweep, in the manifest, on ``wf.tags``, and as
            the dataset attr ``mushin_tags`` (preserved across a resume).
        wait : bool (default: True)
            ``False`` submits the sweep's jobs and returns at once, without
            waiting on them, so a login node need not stay connected. It
            returns a dict: ``working_dir`` (absolute), ``run_id``,
            ``submitted`` (the cells left to jobs) and ``job_ids`` (one per
            SLURM job array, as ``squeue`` and ``sbatch --dependency`` take
            them). Once the jobs have ended, ``mushin.collect(working_dir)``
            (or this workflow's ``collect()``) builds the result; until then
            ``to_xarray`` raises and ``is_complete`` is False. A run with
            nothing to submit (a resume reusing every cell) finishes at once
            and returns the dict with ``submitted=0``. Needs
            ``launcher="submitit_slurm"`` or ``"submitit_local"``, a
            ``working_dir``, and Hydra's basic sweeper (a ``ValueError``
            otherwise, before anything is written). Every batch of a
            ``max_batch_size`` sweep is submitted at once, and a Hydra
            ``on_multirun_end`` callback runs at submission. A ``wait=``
            for a task, ``pre_task`` or config field of that name is
            refused (it was the task's before ``wait`` was run()'s): pass
            it as ``overrides=["++wait=..."]``.
        **workflow_overrides
            The sweep itself: ``param=value`` fixes a value,
            ``param=multirun([...])`` makes a grid dimension. Nested config
            paths (``**{"model.width": multirun([4, 8])}``) and config groups
            are supported; see the workflows guide's "Sweep-axis support"
            section. A task parameter named like one of run()'s own
            keywords (``sample``, ``tags``, ``resume``, ...) is not reached
            this way, since ``sample=`` is run()'s: pass it as an override
            (``++sample=<value>`` in ``overrides``). When run() refuses a
            value given to such a keyword, its error gives the override to
            pass, or says that none passes the value as written (a string
            swept alone, which Hydra's ``choice()`` would retype, such as
            ``multirun(["INF"])``). When
            it finds the task's parameter of that name unprovided, which a
            value equal to run()'s default also leaves it (``resume=False``,
            ``sample=None``: run() cannot tell them from no value), its
            error gives the override's form and the exact override for that
            default. A task parameter named
            ``hydra``, Hydra's own config node, can be given no value at all:
            run() refuses it before launch (rename the parameter). Nor can a
            fixed value go to a parameter named like an attr the dataset has
            of its own (``provenance``, ``mushin_failures``,
            ``mushin_skipped``, ``mushin_notes``, ``mushin_tags``): the
            dataset keeps a fixed value in its attrs under its name, so
            run() refuses it before launch. Rename the parameter, or sweep
            it (``multirun([value])``), which makes it a coordinate.
        """
        with self._checking_own(notes=notes):
            if notes is not None and not isinstance(notes, str):
                raise ValueError(
                    f"`notes` must be a string or None, got {type(notes).__name__}."
                )
        with self._checking_own(tags=tags):
            if tags is not None and (
                not isinstance(tags, (list, tuple))
                or not all(isinstance(t, str) for t in tags)
            ):
                raise ValueError(f"`tags` must be a list of strings, got {tags!r}.")
        # For BaseWorkflow.run's advice on a task parameter that shares the
        # name of one of these (it reads them back, once).
        self._own_run_keywords_given = {
            "notes": notes,
            "tags": tags,
            "target_job_dirs": target_job_dirs,
        }
        # Stashed for jobs_post_process to record on the sweep manifest (run() and
        # jobs_post_process are separate methods; the manifest is built there).
        # `None` means "not passed" — distinct from an explicit `tags=[]`, which
        # is a request to clear — and the prior-manifest fallback only applies
        # on a resume (a fresh run reusing a dir is a NEW sweep, not lineage).
        self._notes = notes
        self._tags = list(tags) if tags is not None else None
        self._lineage_from_prior = resume

        if target_job_dirs is not None:
            with self._checking_own(target_job_dirs=target_job_dirs):
                if isinstance(target_job_dirs, str):
                    raise TypeError(
                        "`target_job_dirs` must be a sequence of pathlike "
                        f"objects, got: {target_job_dirs}"
                    )
                value_check("target_job_dirs", target_job_dirs, type_=Sequence)

            target_job_dirs = [Path(s).resolve() for s in target_job_dirs]
            for d in target_job_dirs:
                if not d.is_dir():
                    # FileNotFoundError for both, as before, so a caller that
                    # catches it still does; the message tells them apart.
                    why = "is not a directory" if d.exists() else "does not exist"
                    raise FileNotFoundError(
                        f"The specified target directory {why}: {d}"
                    )
            target_job_dirs = _TargetDirs([str(s) for s in target_job_dirs])
            workflow_overrides[self._JOBDIR_NAME] = target_job_dirs

        return super().run(
            working_dir=working_dir,
            sweeper=sweeper,
            launcher=launcher,
            launcher_config=launcher_config,
            overrides=overrides,
            task_fn_wrapper=task_fn_wrapper,
            pre_task_fn_wrapper=pre_task_fn_wrapper,
            version_base=version_base,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            with_log_configuration=with_log_configuration,
            on_error=on_error,
            resume=resume,
            capture_env=capture_env,
            dry_run=dry_run,
            confirm_above=confirm_above,
            max_total_seconds=max_total_seconds,
            sample=sample,
            sample_seed=sample_seed,
            cache_dir=cache_dir,
            # The default passes as itself, so run() tells it from a `wait=`
            # the caller wrote.
            wait=wait,
            **workflow_overrides,
        )

    @property
    def target_dir_multirun_overrides(self) -> dict[str, list[Any]]:
        """
        For a multirun that sweeps over the target directories of a
        previous multirun, `target_dir_multirun_overrides` provides
        the flattened overrides for that previous run.

        Examples
        --------
        >>> class A(MultiRunMetricsWorkflow):
        ...     @staticmethod
        ...     def task(value: float, scale: float):
        ...         pass
        ...

        >>> class B(MultiRunMetricsWorkflow):
        ...     @staticmethod
        ...     def task():
        ...         pass

        >>> a = A()
        >>> a.run(value=multirun([-1.0, 0.0, 1.0]), scale=multirun([11.0, 9.0]))
        [2022-05-13 17:19:51,497][HYDRA] Launching 6 jobs locally
        [2022-05-13 17:19:51,497][HYDRA] 	#0 : +value=-1.0 +scale=11.0
        [2022-05-13 17:19:51,555][HYDRA] 	#1 : +value=-1.0 +scale=9.0
        [2022-05-13 17:19:51,729][HYDRA] 	#2 : +value=1.0 +scale=11.0
        [2022-05-13 17:19:51,787][HYDRA] 	#3 : +value=1.0 +scale=9.0

        >>> b = B()
        >>> b.run(target_job_dirs=a.multirun_working_dirs)
        [2022-05-13 17:19:59,900][HYDRA] Launching 6 jobs locally
        [2022-05-13 17:19:59,900][HYDRA] 	#0 : +job_dir=/home/scratch/multirun/0
        [2022-05-13 17:19:59,958][HYDRA] 	#1 : +job_dir=/home/scratch/multirun/1
        [2022-05-13 17:20:00,015][HYDRA] 	#2 : +job_dir=/home/scratch/multirun/2
        [2022-05-13 17:20:00,073][HYDRA] 	#3 : +job_dir=/home/scratch/multirun/3

        >>> b.target_dir_multirun_overrides
        {'value': [-1.0, -1.0, 1.0, 1.0],
         'scale': [11.0, 9.0, 11.0, 9.0]}"""
        if self._target_dir_multirun_overrides is not None:
            return dict(self._target_dir_multirun_overrides)
        assert self.output_subdir is not None

        multirun_cfg = multirun_path(self.working_dir)
        # Cached only once every dir has been read: a read that raises
        # partway must not leave a part of the dirs to be returned next time.
        found: defaultdict[str, list[Any]] = defaultdict(list)

        loaded = load_from_yaml(multirun_cfg)
        self.overrides = multirun_task(loaded, self.working_dir)

        # Use Hydra's override parser (rather than naive string splitting) so
        # that the job-dir sweep – e.g. `+job_dir=choice('a','b')` – and any
        # quoted values containing '=' / commas are parsed correctly.
        parsed = self._parse_overrides(_override_texts(self.overrides, loaded))
        jobdir_value = parsed.get(self._JOBDIR_NAME, [])
        dirs = list(jobdir_value) if _non_str_sequence(jobdir_value) else []

        for d in dirs:
            job_overrides = load_from_yaml(
                snapshot_path(d, SNAPSHOT_OVERRIDES, self.output_subdir)
            )
            overrides = _override_texts(job_overrides, job_overrides)
            output = self._parse_overrides(overrides)

            for ko, vo in output.items():
                found[ko].append(vo)
        self._target_dir_multirun_overrides = found
        return dict(found)

    def jobs_post_process(self):
        if not isinstance(self.jobs, list) or not all(
            isinstance(job, JobReturn) for job in self.jobs
        ):
            # Hydra's basic sweeper returns its jobs' results (a list of each
            # batch's, which run() flattens). A sweeper that returns none in
            # their place (Optuna's returns None) leaves nothing to assemble
            # once its jobs have run, and an assert here named nothing.
            given = "None" if self.jobs is None else f"a {type(self.jobs).__name__}"
            raise RuntimeError(
                f"The sweeper returned {given} rather than its jobs' results, "
                "which run() assembles into the dataset. Use Hydra's basic "
                "sweeper (the default), or one that returns each job's result "
                "as it does."
            )
        assert len(self.jobs) > 0
        self.jobs: list[JobReturn]

        self.multirun_working_dirs = []
        # The stamps belong to the dirs a load found: reset with them, here,
        # not before a launch that may raise and leave the loaded dirs.
        self._run_stamps = None
        self._latest_run_id = None

        for job in self.jobs:
            _hydra_cfg = job.hydra_cfg
            assert _hydra_cfg is not None
            assert job.working_dir is not None
            self.multirun_working_dirs.append(_job_dir(job))

        # The sweep root, at any depth above the job dirs (`_sweep_root`).
        root = _sweep_root(self.jobs, self.multirun_working_dirs)
        self.working_dir = root
        # Each job dir under the root as `working_dir` holds it, resolved,
        # as a reload finds them: through a symlink (a cluster's /scratch
        # link, macOS's /tmp), the run's `working_subdir` and failures named
        # each dir by the link, and its reload by the path the link leads to.
        self.multirun_working_dirs = [
            self.working_dir / d.relative_to(root) for d in self.multirun_working_dirs
        ]
        nested = _cells_inside_cells(self.multirun_working_dirs)
        if nested:
            import warnings

            pairs = ", ".join(
                f"{cell_name(self.working_dir, inner)!r} in "
                f"{cell_name(self.working_dir, outer)!r}"
                for inner, outer in nested[:3]
            )
            warnings.warn(
                f"{len(nested)} cell dir(s) of this sweep lie inside another "
                f"cell's dir ({pairs}{', ...' if len(nested) > 3 else ''}). "
                "This run's results hold them, but no reader of the sweep "
                "looks inside a cell's dir: show, load_from_dir, a resume "
                "and the MCP server read none of them. Give each cell a dir "
                "no other cell's holds (under ${hydra:job.override_dirname}, "
                "one swept value a path prefix of another, like data=/x and "
                "data=/x/y, does this).",
                UserWarning,
                stacklevel=2,
            )

        hydra_cfg = self.jobs[0].hydra_cfg
        assert hydra_cfg is not None
        self.output_subdir = hydra_cfg.hydra.output_subdir

        # extract configs
        self.cfgs = [j.cfg for j in self.jobs]

        # Status-aware collection: build the combo-keyed metrics map (so
        # `to_xarray` can assemble the grid by config combination, resilient to
        # missing/failed cells), record failures, and persist a sweep manifest.
        from ._sweep_io import Manifest, combo_key

        on_error = getattr(self, "_on_error", "raise")
        swept_names = self._swept_param_names()
        # Scope the manifest to the CURRENT grid: constructing a fresh Manifest
        # (rather than load_or_new) drops stale cells left by a prior sweep that
        # reused this dir with a different/narrowed grid, so `is_complete()` does
        # not AND over cells absent from the current grid. Every current-grid
        # combo is re-marked in the loop below, and resume reads prior state from
        # its own `prior_manifest` (loaded in `run()` before this file is rewritten).
        # Lineage (notes/tags) from THIS run, falling back to the prior manifest
        # ONLY on a resume that did not re-pass them — so a resume preserves the
        # original run's lineage, while a fresh run reusing the dir starts clean
        # and an explicit `tags=[]` clears. (The fresh Manifest below is
        # deliberately not load_or_new — that is only to drop stale *cells*.)
        _notes, _tags = self._lineage_of(self.working_dir)
        # The run's id, as each job's hydra.yaml and multirun.yaml name it, so
        # `show` can tell this run's manifest from an earlier run's (one a
        # run that raised or was killed left in place). The same for a run
        # `collect` finishes: its jobs carry the id they were launched with.
        from ._hydra_yaml import hydra_run_stamp

        manifest = Manifest(
            self.working_dir,
            swept_names,
            notes=_notes,
            tags=_tags or [],
            run_id=hydra_run_stamp(hydra_cfg),
        )

        self._metrics_by_combo = {}
        self.failures = []
        self.skipped = []
        job_metrics: list[Any] = []
        # Each cell's key, with its swept values and the jobs that ran it.
        keyed: dict[str, tuple[dict, list[int]]] = {}
        for i, (job, cfg, wdir) in enumerate(
            zip(self.jobs, self.cfgs, self.multirun_working_dirs, strict=True)
        ):
            # Keyed on the swept params only (all `_combo_of_cfg` returns), as
            # `to_xarray`'s `_lookup_key` is, so `_metrics_by_combo` and the
            # grid align. The manifest keys a cell as its job resolved it,
            # which differs only for an interpolated swept value (#353).
            choices = _group_choices_of_job(job)
            swept_combo = self._combo_of_cfg(cfg, choices=choices, i=i)
            job_combo = self._job_combo(swept_combo, i)
            key = combo_key(swept_combo)
            keyed.setdefault(key, (swept_combo, []))[1].append(i)
            # A key an earlier job took: two swept values its jobs received
            # as one (a sweep run() refuses, `_received_coordinates`, but for
            # two lists or dicts its jobs merge into one value, said below).
            # One cell, the last of its jobs, as the manifest marks it and
            # every reader takes it (`_one_row_per_cell`).
            if key in self._metrics_by_combo or any(
                f["combo"] == key for f in (*self.failures, *self.skipped)
            ):
                self._metrics_by_combo.pop(key, None)
                self.failures = [f for f in self.failures if f["combo"] != key]
                self.skipped = [f for f in self.skipped if f["combo"] != key]

            # A budget-skipped cell completed the Hydra job with a `_SkippedRun`
            # sentinel: it never ran, so NaN-fill it (like a failure) but record
            # it as 'skipped' rather than 'failed' — no error occurred, and a
            # resume with more time will finish it.
            if job.status == JobStatus.COMPLETED and isinstance(
                job.return_value, _SkippedRun
            ):
                self.skipped.append({"combo": key, "working_dir": str(wdir)})
                manifest.mark(
                    job_combo, dir=cell_name(self.working_dir, wdir), status="skipped"
                )
                job_metrics.append(None)
                continue

            # Determine the raw return value / failure WITHOUT triggering a
            # re-raise: a real Hydra FAILED job stores its exception in
            # `_return_value`; under fail-soft, a completed job may carry a
            # `_FailedRun` sentinel wrapping the caught exception.
            if job.status == JobStatus.COMPLETED:
                rv = job.return_value
                exc = rv.exception if isinstance(rv, _FailedRun) else None
            else:
                rv = None
                exc = job_return_value(job)

            if exc is not None:
                if on_error == "raise":
                    raise exc
                # A dead job's error carries its error stream; keep one line,
                # shaped like a repr (#345).
                error = rv.summary if isinstance(rv, _DeadJob) else repr(exc)
                self.failures.append(
                    {
                        "combo": key,
                        "exception": error,
                        "working_dir": str(wdir),
                    }
                )
                manifest.mark(
                    job_combo,
                    dir=cell_name(self.working_dir, wdir),
                    status="failed",
                    error=error,
                )
                job_metrics.append(None)
            else:
                job_metrics.append(rv)
                if rv is not None:
                    self._metrics_by_combo[key] = rv
                manifest.mark(
                    job_combo, dir=cell_name(self.working_dir, wdir), status="completed"
                )

        self.metrics = self._process_metrics(job_metrics)
        # In grid order, as a reload lists them and the dataset holds the
        # cells, not in the order the jobs ran: a `shuffle()` sweep's run
        # and its reload named the same cells in `mushin_failures` in two
        # orders.
        self.failures = self._in_grid_order(self.failures)
        self.skipped = self._in_grid_order(self.skipped)
        # The coordinates this run gave an interpolated axis, which a reload
        # of this run reads rather than deciding them again (#353).
        manifest.interpolated = getattr(self, "_interpolated_decision", None)
        manifest.save()
        self._manifest = manifest
        # The run is recorded: the completed cells a resume set aside that a
        # dir records completed again go; those that may be the only copy of
        # their result (a dead job's failure recorded over it, a dir another
        # cell took) stay for a later resume.
        from ._sweep_io import clear_displaced

        clear_displaced(self.working_dir)

        _warn_jobs_received_one_cell(self.jobs, keyed)

        # With no metric from any cell, the dataset has no data variables to
        # set to NaN: a sweep whose every cell failed said "grid cells set to
        # NaN", and its `ds["score"]` then raised a KeyError (#419, T16).
        no_metric = (
            None
            if self.metrics
            else "no cell reported a metric, so the dataset has no data variables"
        )
        if self.failures:
            import warnings

            warnings.warn(
                f"{len(self.failures)} run(s) failed: "
                f"{[f['combo'] for f in self.failures]}; "
                f"{no_metric or 'grid cells set to NaN'}.",
                UserWarning,
                stacklevel=2,
            )

        if self.skipped:
            import warnings

            warnings.warn(
                f"{len(self.skipped)} cell(s) were not run (skipped); "
                f"{no_metric or 'their grid cells are set to NaN'}. "
                "Resume to run them (a budget-exhausted "
                "sweep needs more time; a sampled sweep needs a resume without "
                "`sample`).",
                UserWarning,
                stacklevel=2,
            )

    def _lineage_of(self, root: Path) -> tuple[str | None, list[str] | None]:
        """This run's notes and tags as its manifest in ``root`` records
        them: as passed, falling back to the prior manifest's only on a
        resume that did not pass them. `run(wait=False)` takes them at
        submission, for collect (#345); the prior manifest is the same one
        then, as no job writes it."""
        from ._sweep_io import Manifest

        notes = getattr(self, "_notes", None)
        tags = getattr(self, "_tags", None)
        if getattr(self, "_lineage_from_prior", False) and (
            notes is None or tags is None
        ):
            prior = Manifest.load_or_new(root, [])
            if notes is None:
                notes = prior.notes
            if tags is None:
                tags = prior.tags
        return notes, tags

    def collect(
        self: Self,
        working_dir: str | Path | None = None,
        metrics_filename: str | Sequence[str] = "mushin_metrics.json",
    ) -> Self:
        """Finish a run submitted with ``run(..., wait=False)``, once its
        jobs have ended, as ``run()`` would have finished it, and return
        ``self``. `mushin.collect` does the same and returns the dataset.

        Parameters
        ----------
        working_dir : str | Path | None (default: None)
            The run's ``working_dir``; None for the one this workflow last
            ran in.
        metrics_filename : str | Sequence[str] (default: "mushin_metrics.json")
            For a run with nothing left to collect (collected already, run
            with ``wait=True``, or its jobs cancelled): the metrics files
            ``load_from_dir`` reads.

        Returns
        -------
        Self

        Raises
        ------
        RuntimeError
            A job of the run has not ended (nothing is written), or cannot
            be read here; or, under ``on_error="raise"``, a cell failed,
            which is raised as a waited run raises it.

        Notes
        -----
        See `mushin.collect`.
        """
        from ._collect import collect_into

        if working_dir is None:
            if self._working_dir is None:
                raise ValueError(
                    "collect() needs `working_dir=`: this workflow has not run."
                )
            working_dir = self._working_dir
        return collect_into(self, working_dir, metrics_filename)

    def _swept_param_names(self) -> list[str]:
        """Names of the multirun (grid-dimension) parameters."""
        return [
            k
            for k, v in self.multirun_task_overrides.items()
            if isinstance(v, multirun)
        ]

    def _combo_of_cfg(
        self, cfg: Any, choices: dict | None = None, i: int | None = None
    ) -> dict[str, Any]:
        """`_swept_combo` of one job config; ``choices`` is the job's
        ``hydra.runtime.choices``. For job ``i``, an interpolated swept value
        is never resolved again (after the run it resolves differently, or
        not at all): this run's cell keys by its element's coordinate, and
        another run's dir by its record's value (#353). A ``cfg`` of None is
        a reloaded dir read by its record for want of its config (#465):
        each value as the record holds it, the value its job received."""

        def choice_of(name: str) -> str | None:
            choice = (choices or {}).get(name)
            return None if choice is None else str(choice)

        names = self._swept_param_names()
        cells = self._interpolated_names() if i is not None else {}
        as_written: set[str] = set()
        if cfg is None:
            combo = {}
            for n in names:
                if n in cells:
                    continue
                value = _NOT_TAKEN if i is None else self._recorded_value(i, n)
                if value is _NOT_TAKEN:
                    raise KeyError(f"swept {n!r} is not in the cell's record")
                combo[n] = value
        else:
            combo = _swept_combo(
                cfg,
                [n for n in names if n not in cells],
                choice_of,
                self._sanitize_coordinate_for_xarray,
                as_written,
            )
        for n in as_written:
            # A node read as written, which the driver cannot resolve
            # (`_node_as_read`): as job ``i``'s record holds it; with no
            # record of it, on a reload, as the job's own HydraConfig, which
            # its snapshot records, resolves it, as the job did (#465).
            recorded = _NOT_TAKEN if i is None else self._recorded_value(i, n)
            if recorded is not _NOT_TAKEN:
                combo[n] = recorded
                continue
            job_hydra = None if i is None else self._job_hydra(i)
            if job_hydra is not None:
                combo[n] = _swept_combo(
                    cfg,
                    [n],
                    choice_of,
                    self._sanitize_coordinate_for_xarray,
                    set(),
                    job_hydra,
                )[n]
        overrides = self.multirun_task_overrides
        for n, elements in cells.items():
            j = elements[i] if i is not None and i < len(elements) else None
            if j is not None:
                combo[n] = self._element_coord(overrides[n][j])
            else:
                combo[n] = self._unkeyed_value(cfg, n, i, choice_of)
        return {n: combo[n] for n in names if n in combo}

    def _as_recorded(self, combo: dict, record: dict) -> dict:
        """``combo`` (a reloaded job's `_combo_of_cfg`) with each swept value
        as the job's standing ``record`` holds it, where it can
        (`_received_value`): the config, read back from the job's snapshot,
        may not say what the job received (an Enum's member is written as
        its name). Not a value of an axis each job resolved for itself,
        whose cell keys by its element (#353)."""
        recorded = _record_combo(record)
        if recorded is None:
            return combo
        interpolated = self._interpolated_names()
        return {
            n: v if n in interpolated else self._received_value(v, recorded, n)
            for n, v in combo.items()
        }

    def _received_value(self, value: Any, recorded: dict, name: str) -> Any:
        """The swept value ``name`` a reloaded job received: as its record
        (``recorded``, its combo) holds it, whatever its type, where the
        record can hold the value its config gives (``value``), which it
        then holds as the job received it; else that value, which the
        record's JSON cannot (a dict keyed by a number keeps its keys only
        as text, `_round_trips`)."""
        if name not in recorded or not (value is _NOT_TAKEN or _round_trips(value)):
            return value
        return self._sanitize_coordinate_for_xarray(_restore_tags(recorded[name]))

    def _recorded_value(self, i: int, name: str) -> Any:
        """The swept value ``name`` as job dir ``i``'s status record holds
        it, the value its job received, or ``_NOT_TAKEN`` where it holds
        none (a job that died before its record)."""
        from ._resume import read_cell_status

        combo = _record_combo(read_cell_status(self.multirun_working_dirs[i])) or {}
        if name not in combo:
            return _NOT_TAKEN
        return self._sanitize_coordinate_for_xarray(combo[name])

    def _of_the_latest_run(self, record: Any) -> bool:
        """Whether a status ``record`` names the latest run of the loaded
        sweep (the one its multirun.yaml names)."""
        latest = self._latest_run_id
        return (
            isinstance(latest, str)
            and isinstance(record, dict)
            and record.get("run_id") == latest
        )

    def _unplaced_by_record(self, cell_dir: Path, error: Any) -> ValueError:
        """The error of a reload that reads ``cell_dir``'s cell by its
        record, for want of its snapshot, and cannot place the cell on the
        grid (#465): never counted not run, as the cell ran."""
        why = "" if error is None else f" ({_error_line(error)})"
        return ValueError(
            f"reload: the cell in {str(cell_dir)!r} keeps no Hydra snapshot "
            f"({self.output_subdir}/{SNAPSHOT_CONFIG}: lost, or never written under "
            "hydra.output_subdir=null), and its status record does not say "
            f"which cell of the grid it ran{why}: a record written before "
            "mushin recorded each job's own overrides does not, on an axis "
            "whose element its value does not name (a dict merged into its "
            "key's default). Restore the dir's snapshot from a copy of the "
            "sweep, or remove the dir and rerun its cell with resume=True."
        )

    def _order_unknown(self, i: int) -> bool:
        """Whether reloaded dir ``i``'s place among the jobs is not known:
        it keeps no Hydra snapshot, and its status record names no job
        number (`load_from_dir` puts it after the dirs whose is known)."""
        from ._resume import read_cell_status

        dir_ = self.multirun_working_dirs[i]
        hydra = snapshot_path(dir_, SNAPSHOT_HYDRA, self.output_subdir)
        if hydra is not None and hydra.is_file():
            return False
        num = (read_cell_status(dir_) or {}).get("job_num")
        return type(num) is not int

    def _job_hydra(self, i: int) -> Any:
        """Job dir ``i``'s ``hydra.yaml`` as its snapshot records it
        (`_hydra_yaml.load_hydra_record`), for a reload to resolve a node of
        the job's config that reads Hydra's `hydra` resolver as the job did
        (`_node_as_read`), or None: in a run, whose driver has each job's
        record, and where the dir keeps no snapshot that reads. Read only
        for a node no record of the job holds, which is rare, so not kept."""
        from ._hydra_yaml import load_hydra_record

        jobs = getattr(self, "jobs", None)
        dirs = self.multirun_working_dirs
        cfgs = self.cfgs
        if jobs and cfgs is not None and len(jobs) == len(cfgs):
            return None
        if not dirs or i >= len(dirs) or self.output_subdir is None:
            return None
        try:
            return load_hydra_record(
                snapshot_path(dirs[i], SNAPSHOT_HYDRA, self.output_subdir)
            )
        except Exception:  # noqa: BLE001 - no snapshot that reads: none
            return None

    def _unkeyed_value(self, cfg: Any, name: str, i: int | None, choice_of) -> Any:
        """An interpolated swept value of a dir that is not this run's cell
        (an earlier sweep's, left in a reused working_dir, or one whose
        snapshot cannot say which cell it ran): its record's value, else
        its config read as before, else a value no coordinate has, so it
        falls outside the grid instead of raising. The config is read as
        its job reads it, with no record of the job's HydraConfig
        (`_hydra.read_as_job`): a ``${hydra:...}`` there is the job's, which
        the reader cannot resolve, and the one the process holds (a
        ``@hydra.main`` app's own) gave the dir the app's value, which
        could key it as a cell (#450); a string that writes a container out
        as its text reads as the job wrote it (`_hydra.as_job_wrote`)."""
        from ._resume import read_cell_status

        if i is not None:
            combo = _record_combo(read_cell_status(self.multirun_working_dirs[i])) or {}
            if name in combo:
                return combo[name]
        try:
            with read_as_job(cfg) as job:
                return _swept_combo(
                    job,
                    [name],
                    choice_of,
                    lambda value: self._sanitize_coordinate_for_xarray(
                        as_job_wrote(value)
                    ),
                )[name]
        except Exception:  # noqa: BLE001 - e.g. ${hydra:...} offline
            return _UNKEYED

    def _job_combo(self, grid_combo: dict[str, Any], i: int) -> dict[str, Any]:
        """Job ``i``'s combo as its job resolved it, as the manifest keys it
        (a resume looks a cell up by its job's own combo): an interpolated
        value from this run's record of the cell, else its grid key's."""
        combo = dict(grid_combo)
        cells = self._interpolated_names()
        if cells:
            record = (self._interpolated_records or {}).get(i) or {}
            recorded = record.get("combo")
            if isinstance(recorded, dict):
                for n in cells:
                    if n in recorded:
                        combo[n] = recorded[n]
        return combo

    def _judged(self, i: int):
        """How job dir ``i``'s status record is taken, read now, by the one
        judgement every reader of a sweep takes (`_sweep_io.judge_record`,
        with the run the sweep's multirun.yaml names): whether it stands for
        the dir's cell (not when it is another run's than the dir's
        hydra.yaml names, and older than that file or beside the latest
        run's: the job died before its first record, #355), and whether the
        cell is keyed by the record's combo (the latest run's record beside
        another run's snapshot: the driver recorded a job that ended before
        its runner started, and could not write this run's snapshot). A
        workflow that ran in-process judges none: its jobs wrote these
        records."""
        from ._sweep_io import judge_record

        dirs = self.multirun_working_dirs or ()
        dir_ = dirs[i]
        stamps = self._run_stamps
        loaded = bool(stamps) and len(stamps) == len(dirs)
        snapshot = (
            snapshot_path(dir_, SNAPSHOT_HYDRA, self.output_subdir) if loaded else None
        )
        return judge_record(dir_, snapshot, latest_run=self._latest_run_id)

    def _job_choices(self, i: int) -> dict | None:
        """``runtime.choices`` for job ``i``, when jobs align with cfgs.

        Falls back to the choices `load_from_dir` recovered for each cell (from
        its status sidecar, else its hydra.yaml), so offline loads key
        config-group axes correctly."""
        jobs = getattr(self, "jobs", None)
        if jobs and len(jobs) == len(self.cfgs):
            return _group_choices_of_job(jobs[i])
        loaded = getattr(self, "_loaded_job_choices", None)
        if loaded is not None and len(loaded) == len(self.cfgs):
            return loaded[i]
        return None

    @staticmethod
    def _process_metrics(job_metrics: list[dict[str, Any] | None]) -> dict[str, Any]:
        """`metrics`: each metric's values, one per job of ``job_metrics``
        (a job's metrics, None for one whose cell has no result), in job
        order. NaN stands for the value of a job whose cell has none or that
        did not log the metric, as in the dataset: a column that left them
        out paired a job's value of one metric with another job's of the
        next."""
        names = dict.fromkeys(k for m in job_metrics if m is not None for k in m)
        metrics = defaultdict(list)
        for task_metrics in job_metrics:
            for k in names:
                if task_metrics is None or k not in task_metrics:
                    metrics[k].append(np.nan)
                    continue
                v = task_metrics[k]
                # get item if it's a single element array
                if isinstance(v, list) and len(v) == 1:
                    v = v[0]

                metrics[k].append(v)
        return metrics

    def load_from_dir(
        self: Self,
        working_dir: Path | str,
        metrics_filename: str | Sequence[str] | None,
    ) -> Self:
        """Loading workflow job data from a given working directory. The workflow
        is loaded in-place and "self" is returned by this method.

        Parameters
        ----------
        working_dir: str | Path
            The base working directory of the experiment. It is expected
            that subdirectories within this working directory will contain
            individual Hydra jobs data (yaml configurations) and saved metrics files.

        metrics_filename: str | Sequence[str] | None
            The filename(s) or glob-pattern(s) uses to load the metrics.
            If `None`, the metrics stored in `self.metrics` is used. Either
            way, a completed cell whose ``mushin_metrics.json`` is not the
            one its record wrote has no result: it is listed in
            ``failures`` (see `load_metrics`).

        Returns
        -------
        loaded_workflow : Self

        Raises
        ------
        ValueError
            The sweep's ``multirun.yaml`` does not say what every reader
            reads there (`mushin._hydra.YamlReadError`, naming the file and
            what it lacks): it does not parse, holds no ``hydra`` node, no
            grid at ``hydra.overrides.task``, a ``hydra.output_subdir`` that
            does not resolve there, or only part of what Hydra writes (read
            while Hydra writes it, as a run starts: read it again once the
            run has started). Raised here, or when the grid is first read.
        """
        # Point at the new directory first: the setter refuses one that does
        # not exist, and then this workflow is left as it was.
        self.working_dir = Path(working_dir)
        # Reset memoized caches so a reused workflow object does not return
        # stale overrides/coordinates from a previously loaded directory.
        self._multirun_task_overrides = {}
        self._interpolated_cells = None
        self._interpolated_records = {}
        self._interpolated_decision = None
        # A previous run's jobs and manifest are not this sweep's.
        self.jobs = []
        self._manifest = None
        self._awaiting_collect = False
        self._target_dir_multirun_overrides = None
        self._loaded_job_choices = None
        self._job_metrics_by_index = None
        self._job_keys_by_index = None
        self._run_stamps = None
        self._latest_run_id = None
        # Unset until the job directories and their configs are read:
        # `to_xarray` and `load_metrics` reload when it is None, so a load that
        # fails partway is retried, not half-reused.
        self.multirun_working_dirs = None

        from ._hydra_yaml import hydra_run_stamp
        from ._sweep_io import latest_run_dirs

        # Where each job keeps its Hydra snapshot, as every reader of the
        # sweep reads it: a file that holds no `hydra` node, or whose
        # `output_subdir` does not resolve, raises naming the file and why.
        multirun_cfg = read_multirun(self.working_dir)
        self.output_subdir = multirun_output_subdir(multirun_cfg, self.working_dir)

        # The latest run's job dirs only (`latest_run_dirs`): an earlier run
        # in this working_dir can leave a cell of the latest grid's combo in
        # a dir of its own, which a reload keyed by combo would take for the
        # latest run's, where the run itself, `show` and the export give the
        # latest run's value.
        #
        # The dirs every reader of a sweep's cells takes (`cell_dirs`): those
        # with a Hydra snapshot, and those whose status record names a cell
        # without one (its snapshot lost, or never written:
        # `hydra.output_subdir=null`), which is read by its record, as the
        # views read it (#465). A dir with neither (a stray dir beside the
        # cells, which `latest_run_dirs` may keep in a sweep from before runs
        # were named) holds no cell.
        latest_run = hydra_run_stamp(multirun_cfg)
        job_dirs = [
            d
            for d in latest_run_dirs(
                self.working_dir,
                cell_dirs(self.working_dir, self.output_subdir),
                output_subdir=self.output_subdir,
                run_id=latest_run,
            )
            if _holds_a_cell(d, self.output_subdir)
        ]
        if not job_dirs:
            raise FileNotFoundError(
                f"no job directories under {self.working_dir}: no job of its "
                "latest run has started yet (a sweep still queued on a "
                "cluster), the run was killed before its first job started, "
                "or its job directories were removed."
            )

        # ensure working dirs are sorted by job num; alongside, recover each
        # job's `runtime.choices` so a config-GROUP axis keys by its chosen
        # option name offline exactly as it does in-process (without this,
        # `_combo_of_cfg` falls back to the composed sub-config and no combo
        # ever matches the choice-name grid coordinates). Both come from the
        # cell's status sidecar when `run` recorded them there, unless Hydra
        # wrote the cell's hydra.yaml after it (a reused directory whose new
        # job never reached its first status write); otherwise, as for a sweep
        # from before they were recorded, from hydra.yaml, whose parse is most
        # of a reload's time.
        from ._hydra_yaml import hydra_job_fields, load_hydra_record
        from ._resume import read_cell_status, sidecar_state

        hydra_yamls = [
            snapshot_path(d, SNAPSHOT_HYDRA, self.output_subdir) for d in job_dirs
        ]
        # A record that does not stand (a late record of another run) keys
        # nothing: its dir is keyed by its snapshot, as the views key it.
        states = [
            sidecar_state(d, y, latest_run=latest_run)
            for d, y in zip(job_dirs, hydra_yamls, strict=True)
        ]
        fields = [f for f, _ in states]
        # A dir that keeps neither a hydra.yaml nor a config.yaml, whose
        # record names its cell but not its job's number and choices (a
        # record from before they were recorded, or one whose choices could
        # not be): its number is not known, and it is read, and keyed, by
        # its record. One that keeps its config.yaml still needs the
        # choices, which key a config group's axis by its option where the
        # config holds the option's content, so its hydra.yaml is read as
        # before (a FileNotFoundError when it is lost).
        for i, d in enumerate(job_dirs):
            yaml = hydra_yamls[i]
            config = snapshot_path(d, SNAPSHOT_CONFIG, self.output_subdir)
            if (
                fields[i] is None
                and (yaml is None or not yaml.is_file())
                and (config is None or not config.exists())
                and _read_by_record(d, yaml)
            ):
                num = (read_cell_status(d) or {}).get("job_num")
                fields[i] = (num if type(num) is int else None, None)
        from_yaml = [i for i, f in enumerate(fields) if f is None]
        # Every file is loaded before any field is read, so a sweep with
        # several broken files reports the error it always did.
        _records = [load_hydra_record(hydra_yamls[i]) for i in from_yaml]
        # A record older than its hydra.yaml, or one that does not stand, is
        # read from there (above): keep the run that hydra.yaml names, against
        # which a reload judges the record when it reads it (#355).
        stamps: list[str | None] = [None] * len(job_dirs)
        for i, record in zip(from_yaml, _records, strict=True):
            fields[i] = hydra_job_fields(record)
            if states[i][1]:
                stamps[i] = hydra_run_stamp(record)
        # By job number; a dir whose number is not known after those whose
        # is, in the order `cell_dirs` gives (its dir's name), which decides
        # nothing but where two dirs hold one cell, which is refused for it
        # (`_record_cells_without_result`).
        _job_nums, _choices = zip(*fields, strict=True)
        order = [(num is None, 0 if num is None else num) for num in _job_nums]
        stamps = _sort_x_by_k(stamps, order)
        job_dirs = _sort_x_by_k(job_dirs, order)
        cfgs = []
        for dir_ in job_dirs:
            # Each job's saved config (in hydra.job.output_subdir). A dir
            # whose config is lost, or was never written, while a record of
            # its cell stands is read by that record (`cfgs` holds None for
            # it); one with no such record names no cell it can be read by.
            cfg_file = snapshot_path(dir_, SNAPSHOT_CONFIG, self.output_subdir)
            if cfg_file is None or not cfg_file.exists():
                if _read_by_record(
                    dir_,
                    snapshot_path(dir_, SNAPSHOT_HYDRA, self.output_subdir),
                    latest_run,
                ):
                    cfgs.append(None)
                    continue
                raise FileNotFoundError(
                    f"{cfg_file} not found; the sweep directory is incomplete or "
                    "was cleaned. Re-run the sweep, or point load_from_dir at a "
                    "directory whose cells still have their .hydra/config.yaml."
                )
            cfgs.append(load_from_yaml(cfg_file))
        self.multirun_working_dirs = job_dirs
        self._loaded_job_choices = _sort_x_by_k(list(_choices), order)
        self._run_stamps = stamps
        self._latest_run_id = latest_run
        self.cfgs = cfgs

        if metrics_filename is not None:
            self.load_metrics(metrics_filename)
        elif not self.jobs:
            # No metrics to load, so record the cells without a result from
            # their statuses, so `is_complete` holds before any `to_xarray`.
            self._record_cells_without_result(None)

        # Surface any sweep-level lineage (notes/tags) recorded in the manifest,
        # so a loaded sweep reports the same wf.notes/wf.tags it ran with. The
        # manifest itself is not attached: `is_complete` reads the cell record
        # `load_metrics` rebuilds.
        try:
            from ._sweep_io import Manifest

            _m = Manifest.load_or_new(self.working_dir, [])
            self._notes = _m.notes
            self._tags = list(_m.tags)
        except Exception:  # noqa: BLE001 - lineage is best-effort
            pass

        return self

    def _in_grid_order(self, cells: list[dict]) -> list[dict]:
        """``cells`` (`failures` or `skipped`) in the order of the sweep's
        grid (`_grid_keys`), as `_record_cells_without_result` lists a
        reload's; a cell the grid does not key, after them, as they were."""
        try:
            place = {key: n for n, key in enumerate(self._grid_keys())}
        except Exception:  # noqa: BLE001 - a grid mushin cannot enumerate: as they ran
            return cells
        return sorted(cells, key=lambda cell: place.get(cell["combo"], len(place)))

    def _grid_keys(self) -> list[str]:
        """The key of every cell of the sweep's grid, in grid order, as
        `to_xarray` looks each cell up."""
        import itertools

        from ._sweep_io import combo_key

        swept = self._swept_param_names()
        overrides = self.multirun_task_overrides
        values = [self._sanitize_coordinate_for_xarray(overrides[n]) for n in swept]
        return [
            combo_key(dict(zip(swept, combo, strict=True)))
            for combo in itertools.product(*values)
        ]

    def _record_cells_without_result(
        self,
        job_metrics: list[Any] | None,
        judged: list | None = None,
        refused: dict[int, str] | None = None,
        manifest: tuple[Any, float] | None = None,
        own_keys: dict[int, str | None] | None = None,
    ) -> None:
        """Rebuild `failures` and `skipped` for a sweep loaded from disk.

        `.run()` records them as it collects each job, and `to_xarray` turns them
        into the `mushin_failures` / `mushin_skipped` attrs that
        `compare_methods` checks. A loaded workflow has no jobs, so derive them
        from the data `to_xarray` assembles: a cell of the sweep's grid that no
        job dir completed or gives metrics has no result. It failed if its job
        dir's status says so; otherwise it was not run (skipped, still running,
        or never started, as in a sweep killed between cells).

        A loaded metrics file is a result, even an empty one. With
        ``job_metrics=None`` (loaded without metrics) only the statuses are read.
        A job dir without a status sidecar (from before sidecars) takes its
        status from the sweep manifest when the manifest lists that dir, and
        otherwise counts as completed, as `load_metrics` would load it.

        ``judged`` is each dir's `_judged`, as `load_metrics` took it when it
        loaded the metrics (read here when None). The key each dir's cell
        takes is kept for `to_xarray`, which keys the loaded metrics by it:
        one judgement of each record, read once, decides both which cell a
        dir holds and whose metrics it gives.

        ``refused`` maps the index of each dir whose completed record has no
        result to why (its metrics file is not the one the record wrote,
        `_cells_without_result`): its cell failed, with that reason. It is
        found here, with one warning, when None.

        A job dir with no record is read by `_recordless`: its run's
        manifest calls its cell failed, or its job died before its first
        record, or it is a cell of a sweep from before records, as above.
        ``manifest`` is the sweep's ``(Manifest, mtime)``
        (`_reload_manifest`), as `load_metrics` read it to leave such a
        dir's metrics unread, and ``own_keys`` the cell each dir no record of
        which stands names (`_own_grid_keys`), as it keyed them; each read
        here when None.
        """
        from ._resume import STATUS_FILE
        from ._sweep_io import (
            combo_key,
            failed_in_anothers_dir,
            manifest_is_runs,
            run_failed_cell,
        )

        if manifest is None:
            manifest = self._reload_manifest()
        manifest_cells = manifest[0].cells
        # The run each failed cell's standing record names, by key: the
        # manifest's error describes that attempt only if it is that run's.
        record_runs: dict[str, Any] = {}

        with_result: set[str] = set()
        job_keys: dict[str, str] = {}
        dirs: dict[str, Path] = {}
        failed: set[str] = set()
        # The failed cells only the manifest calls failed (`run_failed_cell`):
        # no record of theirs stands to date the manifest's error by.
        by_manifest: set[str] = set()
        reasons: dict[str, str] = {}
        if job_metrics is None:
            job_metrics = [None] * len(self.cfgs)
            no_sidecar_counts = True
        else:
            no_sidecar_counts = False
        if judged is None:
            judged = [self._judged(i) for i in range(len(self.cfgs))]
        if refused is None:
            # A load of the statuses alone takes a cell's result by the same
            # rule as one that loads the metrics, so `is_complete` does not
            # change when they are loaded.
            refused = self._cells_without_result(judged)
            if not self._statuses_quietly:
                # warn <- here <- load_from_dir <- its caller
                self._warn_not_recorded(refused, judged, stacklevel=3)
        self._job_keys_by_index = {}
        seen: dict[str, int] = {}
        if own_keys is None:
            own_keys = self._own_grid_keys(judged)
        grid_keys: set[str] | None = None
        for i, (dir_, cfg, metrics, judgement) in enumerate(
            zip(self.multirun_working_dirs, self.cfgs, job_metrics, judged, strict=True)
        ):
            sidecar, another_runs = judgement.record, not judgement.stands
            stale = judgement.keyed_by_record
            try:
                if another_runs or sidecar is None:
                    # No record of its cell stands: the cell its job's own
                    # overrides name in its snapshot (`_own_grid_keys`), never
                    # one guessed from its position or its config, nor a
                    # combo recomputed for its job, which only its own record
                    # gives (#353). Its manifest verdict is then the entry
                    # that names the dir, as the views take it. A dir whose
                    # snapshot does not say names no cell: its grid cell is
                    # not run.
                    key, job_key = own_keys.get(i), None
                    if key is None:
                        continue
                elif stale:
                    # This run's record beside an earlier run's snapshot, of
                    # this cell or another: the driver recorded a job that
                    # ended before its runner started, and could not write
                    # this run's snapshot (`_record_dead_cell`). The cell is
                    # the record's, as the driver composed it.
                    key = job_key = combo_key(sidecar["combo"])
                else:
                    choices = self._job_choices(i)
                    grid_combo = self._as_recorded(
                        self._combo_of_cfg(cfg, choices=choices, i=i), sidecar
                    )
                    key = combo_key(grid_combo)
                    job_key = combo_key(self._job_combo(grid_combo, i))
            except Exception as error:
                # E.g. an earlier sweep's dir, over other axes: its grid cell
                # then counts as without result. Not a dir of the latest run
                # read by its record: that cell ran, and is never counted not
                # run.
                if cfg is None and self._of_the_latest_run(sidecar):
                    raise self._unplaced_by_record(dir_, error) from error
                continue
            if cfg is None and self._of_the_latest_run(sidecar):
                # A dir read by its record (#465) whose record does not place
                # it on the grid: one written before records held their job's
                # own overrides, on an axis whose element its value does not
                # name (a dict merged into its key's default).
                if grid_keys is None:
                    grid_keys = set(self._grid_keys())
                if key not in grid_keys:
                    raise self._unplaced_by_record(dir_, None)
            if key in seen:
                # Two dirs of one cell (two swept values their jobs received
                # as one): the cell is the last of its jobs, as a run takes
                # it, and the views (`_one_row_per_cell`), which a dir whose
                # job number is not known cannot say (`_order_unknown`).
                unknown = [j for j in (seen[key], i) if self._order_unknown(j)]
                if unknown:
                    raise ValueError(
                        f"reload: the dirs {str(self.multirun_working_dirs[seen[key]])!r} "
                        f"and {str(dir_)!r} hold one cell ({key!r:.120}), and which "
                        "of their jobs ran last, whose result the cell is, is not "
                        f"known: {str(self.multirun_working_dirs[unknown[0]])!r} "
                        "keeps no Hydra snapshot, and its status record names no "
                        "job number. Remove the dir that is not the cell's."
                    )
                for held in (with_result, failed, by_manifest):
                    held.discard(key)
                for held in (dirs, reasons, record_runs):
                    held.pop(key, None)
            seen[key] = i
            self._job_keys_by_index[i] = key
            # The manifest keys a cell as its job resolved it (#353); a dir
            # keyed by its own overrides takes the key of the entry naming it.
            if job_key is not None:
                job_keys[key] = job_key
            snapshot = snapshot_path(dir_, SNAPSHOT_HYDRA, self.output_subdir)
            if another_runs:
                # Its job died before its first record, or a late job of an
                # earlier run wrote over it. The manifest knows how it ended
                # when this run wrote it, after Hydra's snapshot (an earlier
                # run's would call the earlier cell completed): the rule the
                # views and the MCP server take too (`run_failed_cell`).
                verdict = run_failed_cell(*manifest, dir_, snapshot, key=job_key)
                if verdict is not None:
                    failed.add(key)
                    by_manifest.add(key)
                    job_keys[key] = verdict[0]
                dirs[key] = dir_
                continue
            status = (sidecar or {}).get("status")
            if sidecar is None:
                # No record (`_recordless`, the reading every reader takes):
                # its run's manifest calls the cell failed; or its job died
                # before its first record and nothing says how it ended (not
                # run); or a cell of a sweep from before records, which its
                # manifest entry gives the status of, else counts completed
                # by its metrics file.
                reading = self._recordless(i, manifest, job_key)
                if reading is not None and reading.key is not None:
                    job_keys[key] = reading.key
                if reading is not None and reading.status != "completed":
                    if reading.status == "failed":
                        failed.add(key)
                        if reading.dated:
                            by_manifest.add(key)
                    dirs[key] = dir_
                    continue
                if reading is not None or no_sidecar_counts:
                    status = "completed"
            if i in refused:
                # Recorded completed beside a metrics file it did not write:
                # no result, a failed cell, for the reason `load_metrics` gave.
                dirs[key] = dir_
                failed.add(key)
                reasons[key] = refused[i]
                continue
            # A loaded metrics file (even `{}`) is a result, as `.run()` counts it.
            if metrics is not None or status == "completed":
                with_result.add(key)
                continue
            dirs[key] = dir_
            if status == "failed":
                failed.add(key)
                record_runs[key] = (sidecar or {}).get("run_id")

        try:
            grid = self._grid_keys()
        except Exception:  # noqa: BLE001 - a grid mushin cannot enumerate: record
            grid = [*dirs]  # only the cells whose job dirs it found
        # The cells the run failed in a dir another of its cells holds, which
        # hold no dir of their own (`failed_in_anothers_dir`): failed, with
        # the manifest's error, in that dir, as the run listed them.
        claimed = failed_in_anothers_dir(
            manifest[0],
            self._latest_run_id,
            {
                cell_name(
                    self.working_dir, self.multirun_working_dirs[i]
                ): job_keys.get(key, key)
                for i, key in self._job_keys_by_index.items()
                if key is not None
            },
        )
        self.failures, self.skipped = [], []
        for key in grid:
            if key in with_result:
                continue
            dir_ = dirs.get(key)
            wdir = None if dir_ is None else str(dir_.absolute())
            if key in failed:
                # The manifest's error text, if it describes this attempt: it
                # lists this dir, and is the run's whose record says failed
                # (`manifest_is_runs`: a resume killed before its own manifest
                # leaves the old one), or, for a cell only the manifest calls
                # failed, the run's whose snapshot is there, as
                # `run_failed_cell` found: a late record of an earlier run
                # there is not the cell's status.
                entry = manifest_cells.get(job_keys.get(key, key), {})
                current = key in by_manifest or (
                    entry.get("dir") == cell_name(self.working_dir, dir_)
                    and manifest_is_runs(
                        manifest[0].run_id,
                        manifest[1],
                        record_runs.get(key),
                        _mtime(dir_ / STATUS_FILE),
                    )
                )
                self.failures.append(
                    {
                        "combo": key,
                        "exception": reasons.get(key)
                        or (entry.get("error") if current else None),
                        "working_dir": wdir,
                    }
                )
            elif dir_ is None and job_keys.get(key, key) in claimed:
                entry = claimed[job_keys.get(key, key)]
                self.failures.append(
                    {
                        "combo": key,
                        "exception": entry.get("error"),
                        "working_dir": str(
                            (self.working_dir / entry["dir"]).absolute()
                        ),
                    }
                )
            else:
                self.skipped.append({"combo": key, "working_dir": wdir})
        if not self._statuses_quietly:
            # The manifest keys a cell as its job resolved it, the grid by
            # its text (an axis each job resolves its own way,
            # ``${hydra:job.num}``): the cells the load read a verdict of,
            # by their manifest keys.
            taken = {job_keys.get(key, key) for key in with_result | failed}
            # warn <- here <- load_from_dir (or load_metrics) <- its caller
            self._warn_lost_records(manifest[0], taken, stacklevel=3)

    def _warn_lost_records(self, manifest, taken: set[str], *, stacklevel: int) -> None:
        """Warn of the cells the run's ``manifest`` lists completed whose
        record is gone (`_sweep_io.lost_records`): the load read no result
        of theirs, as no reader does, and counts each not run, so it says
        which, rather than drop a completed cell in silence. ``taken`` holds
        the manifest keys of the cells the load read a verdict of.
        ``stacklevel`` is the warning's from the caller of this method."""
        from ._sweep_io import lost_records, lost_records_text

        # Only a cell the load counts not run: one whose record is in
        # another dir (its dir moved since, or an earlier run's in a reused
        # working_dir) loaded from there. Matched by the manifest's key, not
        # against the grid keys of `skipped`: a cell of an axis each job
        # resolves (``lr=${hydra:job.num}``) has a grid key no manifest key
        # equals, and a lost cell whose dir is gone has no dir to map its
        # grid key by.
        gone = lost_records(manifest, self._latest_run_id, known=taken)
        if not gone:
            return
        from ._console import warn_best_effort

        warn_best_effort(
            lost_records_text(self.working_dir, gone)
            + ", so each loads as not run (listed in `skipped`), and a resume "
            "runs it again.",
            stacklevel=stacklevel + 1,
        )

    def load_metrics(
        self, metrics_filename: str | Sequence[str]
    ) -> dict[str, list[Any]]:
        """Loads and aggregates across all multirun working dirs, and stores
        the metrics in `self.metrics`.

        `self.metric_load_fn` is used to load each job's metric file(s).

        A cell recorded completed whose ``mushin_metrics.json`` is not the
        one its record wrote (a write cut short, a file rewritten since: the
        record holds the file's digest) has no result, whichever files are
        loaded: it loads as NaN, it is listed in ``failures`` with the
        reason (in a loaded sweep, as in one that ran in this process), and
        one warning names every such cell. A ``mushin_metrics.json`` beside
        a current record (its ``format``) that says its task returned None
        is not loaded either: no task of that attempt wrote it, so the cell
        stays completed with no metrics, with one warning; other files the
        task wrote load as before. The file is read once: the text judged
        the record's is the text parsed. A `metric_load_fn` of the
        workflow's own reads the file itself, and a cell whose file is
        rewritten while it reads it (a resume's next attempt) has no
        result, as above.

        A job dir with no status record that reads loads no metrics when its
        run's manifest calls its cell failed, or its Hydra snapshot names a
        run, which records every cell it runs: its job died after Hydra's
        snapshot and before its first record, and the cell is failed (with
        the manifest's error) or not run. Only a cell of a sweep from before
        records loads its metrics without a record, as one that completed;
        a missing file there raises ``FileNotFoundError``, naming the dir.
        A cell the run's manifest lists completed whose record is gone since
        (or its whole dir) is not run too, and one warning names each such
        cell.

        Parameters
        ----------
        metrics_filename : str | Sequence[str]
            The filename(s) or glob-pattern(s) used to load the metrics.
            Required (unlike ``to_xarray``/``load_from_dir``, this method does
            not accept ``None``). A pattern does not match the records
            mushin keeps in each cell dir (``mushin_cell_status.json``,
            ``mushin_provenance.json``), which hold no metrics; a name
            given whole loads its file.

        Returns
        -------
        metrics : Dict[str, List[Any]]
            Each metric's values, one per job dir in job order: NaN for a
            cell that has no result or did not log the metric.

        Raises
        ------
        ImportError
            A metrics file is not JSON, so it is read as a torch file, and
            torch is not installed: the `lightning` extra installs it
            (``pip install "mushin-py[lightning]"``).

        Examples
        --------
        Creating a workflow that saves named metrics using `torch.save`

        >>> from mushin.workflows import MultiRunMetricsWorkflow, multirun
        >>> import torch as tr
        >>>
        ... class TorchWorkFlow(MultiRunMetricsWorkflow):
        ...     @staticmethod
        ...     def task(a, b):
        ...         tr.save(dict(a=a, b=b), "metrics.pt")
        ...
        >>> wf = TorchWorkFlow()
        >>> wf.run(a=multirun([1, 2, 3]), b=False)
        [2022-06-01 12:35:51,650][HYDRA] Launching 3 jobs locally
        [2022-06-01 12:35:51,650][HYDRA] 	#0 : +a=1 +b=False
        [2022-06-01 12:35:51,715][HYDRA] 	#1 : +a=2 +b=False
        [2022-06-01 12:35:51,780][HYDRA] 	#2 : +a=3 +b=False

        `~MultiRunMetricsWorkflow.metric_load_fn` reads the JSON metrics sidecar
        or a torch file by default (refer to it to change this behavior).

        >>> wf.load_metrics("metrics.pt")
        defaultdict(list, {'a': [1, 2, 3], 'b': [False, False, False]})
        >>> wf.metrics
        defaultdict(list, {'a': [1, 2, 3], 'b': [False, False, False]})
        """
        if self.multirun_working_dirs is None:
            # Its statuses alone are read first; this load warns, once.
            self._statuses_quietly = True
            try:
                self.load_from_dir(self.working_dir, metrics_filename=None)
            finally:
                self._statuses_quietly = False
            assert self.multirun_working_dirs is not None

        if isinstance(metrics_filename, str):
            metrics_filename = [metrics_filename]

        from ._resume import STATUS_FILE, wrote_no_metrics
        from ._sweep_io import (
            METRICS_FILE,
            PROVENANCE_FILE,
            judged_metrics_text,
            vouches_for_metrics,
        )

        # Each record judged once (`_judged`), for loading its metrics here
        # and for keying the cell they belong to; and the manifest read once,
        # for a dir with no record (`_recordless`).
        judged = [self._judged(i) for i in range(len(self.multirun_working_dirs))]
        manifest = self._reload_manifest()
        # The cell each dir no record of which stands names, by its own
        # overrides (`_own_grid_keys`): one that names none has no result.
        own_keys = self._own_grid_keys(judged)
        job_metrics: list[Any] = []
        # Why each completed cell that has no result has none, and why a
        # metrics file beside a record that says its task wrote none is not
        # read, by job index.
        refused: dict[int, str] = {}
        ignored: dict[int, str] = {}
        for i, dir_ in enumerate(self.multirun_working_dirs):
            # A cell recorded 'failed' or 'skipped' (fail-soft, `sample=`, or an
            # exhausted `max_total_seconds` budget) deliberately has no valid
            # metrics: NaN-fill it exactly like the in-process path — never load
            # a stale sidecar a prior attempt left behind, and never raise for
            # its (expected) missing files. A cell still 'running' or 'pending'
            # (a sweep reloaded mid-run, or killed mid-cell) has no result yet
            # either; `_record_cells_without_result` records it as not run. So
            # has a cell whose record is another run's (`_judged`).
            record, another_runs = judged[i].record, not judged[i].stands
            status = (record or {}).get("status")
            # A dir with no record of a run that records every cell (its job
            # died before its first record), or whose run's manifest calls
            # its cell failed, has no result either (`_recordless`): only a
            # cell of a sweep from before records loads one without a record.
            if i in own_keys and own_keys[i] is None:
                job_metrics.append(None)  # it names no cell
                continue
            reading = self._recordless(i, manifest) if record is None else None
            if reading is not None and reading.status != "completed":
                job_metrics.append(None)
                continue
            if another_runs or status in (
                "failed",
                "skipped",
                "running",
                "pending",
            ):
                job_metrics.append(None)
                continue
            # A completed record beside a metrics file it did not write (a
            # write cut short, a file rewritten since) has no result, by the
            # rule every reader takes (`metrics_not_recorded`), whichever
            # files this load reads: the cell loads as NaN, a failed cell.
            # Read once: the text judged is the text this load parses of the
            # file (`_load_vouched`), as `show` parses it.
            text, not_its = judged_metrics_text(dir_, record)
            vouched = text if not_its is None and vouches_for_metrics(record) else None
            if not_its is not None and not_its.refused:
                refused[i] = not_its.why
                job_metrics.append(None)
                continue
            if not_its is not None:
                # Beside a record whose task returned None (one writer per
                # attempt): not its result, and not read; the cell completed
                # with no metrics. Only mushin's own file: the task's own
                # files load as before.
                ignored[i] = not_its.why
            # A completed cell whose task returned None wrote no metrics
            # file, and its record says so (#364): its sidecar is not looked
            # for. Any other missing file still raises: a lost one, a file of
            # the user's own, and a record from before the flag.
            _metrics = {}
            for name in metrics_filename:
                files = sorted(dir_.glob(name))
                if i in ignored:
                    files = [f for f in files if f != dir_ / METRICS_FILE]
                # A pattern (``*.json``) takes no record mushin keeps of a
                # cell for metrics: loaded, their fields (``status``,
                # ``config``, ``git``, ...) were metrics, and replaced a
                # metric of the task's of the same name. Named, one loads.
                files = [
                    f
                    for f in files
                    if f.name not in (STATUS_FILE, PROVENANCE_FILE)
                    or f.relative_to(dir_) == Path(name)
                ]
                if (
                    not files
                    and Path(name) == Path(METRICS_FILE)
                    and wrote_no_metrics(record)
                ):
                    continue
                if not files:
                    hint = ""
                    if record is None:
                        hint = (
                            f" ({str(dir_)!r} holds no status record that "
                            "reads, and no Hydra snapshot there names a run, "
                            "so it is read as a completed cell of a sweep from "
                            "before records, whose metrics file is lost: its "
                            "sweep's manifest does not say it failed)"
                        )
                    elif (
                        Path(name) == Path(METRICS_FILE)
                        and (record or {}).get("status") == "completed"
                        and "run_id" not in (record or {})
                    ):
                        hint = (
                            " (this completed cell's record is from an earlier "
                            "mushin version, which did not record a task that "
                            "returned no metrics: re-run the cell to reload it)"
                        )
                    raise FileNotFoundError(
                        f"No files with the path/pattern {dir_ / name} were found"
                        + hint
                    )

                for f_ in files:
                    if vouched is not None and f_ == dir_ / METRICS_FILE:
                        loaded = self._load_vouched(f_, vouched)
                        if loaded is None:
                            refused[i] = _rewritten_while_read(dir_)
                            break
                        _metrics.update(loaded)
                    else:
                        _metrics.update(self.metric_load_fn(f_))
                if i in refused:
                    break
            job_metrics.append(None if i in refused else _metrics)

        # Keep the job-aligned view (None = failed/skipped cell) so `to_xarray`
        # can rebuild `_metrics_by_combo` per cell even when some cells are
        # absent — the column-aligned `self.metrics` cannot express holes.
        self._job_metrics_by_index = job_metrics
        self.metrics = self._process_metrics(job_metrics)
        # Drop the metrics held before (an earlier load's, or what the run's
        # tasks returned) so `to_xarray` rebuilds them from these, and the
        # dataset holds the files loaded, as `metrics` does.
        self._metrics_by_combo = {}
        if not self.jobs:
            # A loaded workflow: rebuild the record of cells without a result.
            self._record_cells_without_result(
                job_metrics, judged, refused, manifest, own_keys
            )
        else:
            self._fail_cells_without_result(refused, judged)
        self._warn_not_recorded(refused, judged)
        self._warn_not_recorded(ignored, judged, ignored=True)

        return self.metrics

    def _load_vouched(self, path: Path, text: str) -> Mapping[str, Any] | None:
        """The metrics of mushin's own metrics file at ``path``, whose text
        ``text`` its record vouches for (`load_metrics` judged it): that
        text parsed, as `metric_load_fn` parses a JSON file, where it is the
        default; a `metric_load_fn` of the workflow's own reads the file
        itself, and its metrics are taken only while the file still holds
        that text. None where it does not: rewritten while it was read, the
        file is not the one the record wrote, and the cell has no result.
        Before, the file was read once to judge it and again to parse it,
        so a file rewritten between the two (a resume's next attempt) was
        judged the record's and loaded as another."""
        from ._sweep_io import _restore_nonfinite

        if self.metric_load_fn is MultiRunMetricsWorkflow.metric_load_fn:
            return _restore_nonfinite(json.loads(text))
        loaded = self.metric_load_fn(path)
        try:
            same = path.read_text(encoding="utf-8") == text
        except (OSError, ValueError):  # gone, or no longer UTF-8 text
            same = False
        return loaded if same else None

    def _reload_manifest(self) -> tuple[Any, float]:
        """The sweep's ``(Manifest, mtime)`` as a reload reads it, or an
        empty one at time 0.0 when there is none to read: it is best-effort
        here."""
        from ._sweep_io import MANIFEST_FILE, Manifest

        try:
            manifest = Manifest.load_or_new(self.working_dir, [])
            return manifest, (self.working_dir / MANIFEST_FILE).stat().st_mtime
        except Exception:  # noqa: BLE001 - the manifest is best-effort here
            return Manifest(self.working_dir, []), 0.0

    def _recordless(self, i: int, manifest: tuple[Any, float], key: str | None = None):
        """How job dir ``i``, which holds no status record, is read: the one
        reading every reader takes (`_sweep_io.read_without_record`, with the
        sweep's ``manifest``, `_reload_manifest`, and ``key``, the cell's,
        when known). ``failed`` when its run's manifest calls its cell
        failed; ``not run`` when its Hydra snapshot names a run, which
        records every cell it runs, so its job died after Hydra's snapshot
        and before its first record; for a cell of a sweep from before
        records, the status its manifest entry gives; None for one no entry
        names, which loads its metrics as one that completed."""
        from ._sweep_io import read_without_record

        if self.output_subdir is None:
            return None  # no snapshot to tell a dead job by
        dir_ = (self.multirun_working_dirs or ())[i]
        snapshot = snapshot_path(dir_, SNAPSHOT_HYDRA, self.output_subdir)
        return read_without_record(*manifest, dir_, snapshot, key=key)

    def _cells_without_result(self, judged: list) -> dict[int, str]:
        """``{job index: why}`` of the completed cells whose record stands
        and whose metrics file is not the one it wrote
        (`_sweep_io.metrics_not_recorded`): they have no result."""
        from ._sweep_io import metrics_not_recorded

        refused = {}
        for i, (dir_, judgement) in enumerate(
            zip(self.multirun_working_dirs or (), judged, strict=True)
        ):
            if not judgement.stands:
                continue
            not_its = metrics_not_recorded(dir_, judgement.record)
            if not_its is not None and not_its.refused:
                refused[i] = not_its.why
        return refused

    def _warn_not_recorded(
        self,
        found: dict[int, str],
        judged: list,
        *,
        ignored: bool = False,
        stacklevel: int = 2,
    ) -> None:
        """The one warning of a load that names each cell in ``found`` (job
        index: why), whose metrics file is not its record's: so it has no
        result, or, with ``ignored``, its record says its task returned None
        and the file is not read. ``stacklevel`` is the warning's from the
        caller of this method."""
        if not found:
            return
        from ._console import warn_best_effort
        from ._sweep_io import combo_key

        def cell(i: int) -> str:
            combo = (judged[i].record or {}).get("combo")
            return repr(combo_key(combo)) if isinstance(combo, dict) else "?"

        notes = [f"cell {cell(i)}: {why}" for i, why in found.items()]
        if ignored:
            head = "have a metrics file their record says they never wrote: "
            tail = ". Each loads as completed, with no metrics."
        else:
            head = "have no result: "
            tail = ". Each loads as NaN, listed in `failures`."
        warn_best_effort(
            f"{len(found)} completed cell(s) of the sweep in "
            f"{str(self.working_dir)!r} "
            + head
            + "; ".join(notes[:5])
            + (" ..." if len(notes) > 5 else "")
            + tail,
            stacklevel=stacklevel + 1,
        )

    def _fail_cells_without_result(self, refused: dict[int, str], judged) -> None:
        """For a workflow that ran here, fail each cell in ``refused`` (job
        index: why its metrics file is not its record's), as a reload of the
        sweep does: it is listed in ``failures`` with the reason, its value
        leaves the dataset, and ``is_complete`` turns False (the run's
        manifest in memory says failed; the file on disk is left alone)."""
        from ._sweep_io import combo_key

        listed = {f.get("combo") for f in self.failures}
        for i, why in refused.items():
            dir_ = self.multirun_working_dirs[i]
            try:
                key = combo_key(
                    self._combo_of_cfg(self.cfgs[i], choices=self._job_choices(i), i=i)
                )
            except Exception:  # noqa: BLE001 - a cell mushin cannot key: by its record
                key = combo_key(judged[i].record["combo"])
            self._metrics_by_combo.pop(key, None)
            if key not in listed:
                self.failures.append(
                    {"combo": key, "exception": why, "working_dir": str(dir_)}
                )
            combo = judged[i].record.get("combo")
            if self._manifest is not None and isinstance(combo, dict):
                self._manifest.mark(
                    combo,
                    dir=cell_name(self.working_dir, dir_),
                    status="failed",
                    error=why,
                )

    @staticmethod
    def _sanitize_coordinate_for_xarray(
        value: LoadedValue | Sequence[LoadedValue],
    ) -> str | int | float | bool | list[str | int | float | bool]:
        """Nested sequences are not permitted for xarray coordinates. This
        Returns a list of scalars when `value` is a multi-run or a scalar.

        Inner sequences are converted to strings"""
        if _non_str_sequence(value):
            if isinstance(value, multirun):
                _seq: Sequence[LoadedValue] = value
                return [str(_v) if _non_str_sequence(_v) else _v for _v in _seq]
            return str(value)
        return value

    def to_dataframe(self, **to_xarray_kwargs):
        """The sweep results as a tidy long-form ``pandas.DataFrame``.

        One row per sweep cell (times any extra metric dimensions), with the
        sweep parameters and metrics as plain columns: the pandas view of
        ``to_xarray`` (``to_xarray(...).to_dataframe().reset_index()``),
        for when you'd rather not touch xarray at all. Keyword arguments
        forward to ``to_xarray``. Dataset-level ``attrs`` (provenance,
        failure records) live only on the xarray form.
        """
        return self.to_xarray(**to_xarray_kwargs).to_dataframe().reset_index()

    def to_xarray(
        self,
        include_working_subdirs_as_data_var: bool = False,
        coord_from_metrics: str | None = None,
        non_multirun_params_as_singleton_dims: bool = False,
        metrics_filename: str | Sequence[str] | None = None,
    ):
        """Convert workflow data to xarray Dataset.

        Parameters
        ----------
        include_working_subdirs_as_data_var : bool, optional (default=False)
            If `True` then the data-variable "working_subdir" will be included in the
            xarray. This data variable is used to lookup the working sub-dir path
            (a string) by multirun coordinate.

        coord_from_metrics : str | None (default: None)
            If not `None` defines the metric key to use as a coordinate
            in the `Dataset`.  This function assumes that this coordinate
            represents the leading dimension for all data-variables. Its
            values are those the first completed cell logged; every other
            completed cell must log the same (a ``ValueError`` names the
            first that does not), and a failed or skipped cell plays no part.

        non_multirun_params_as_singleton_dims : bool, optional (default=False)
            If `True` then non-multirun entries from `workflow_overrides` will be
            included as length-1 dimensions in the xarray. Useful for merging/
            concatenation with other Datasets

        metrics_filename: Optional[str]
            The filename or glob-pattern uses to load the metrics.
            If `None`, the metrics stored in `self.metrics` is used.

        Returns
        -------
        results : xarray.Dataset
            A dataset whose dimensions and coordinate-values are determined by the
            quantities over which the multi-run was performed. The data variables
            correspond to the named results returned by the jobs, each value
            as the cell's metrics file holds it (a reload of the sweep reads
            the same). A cell without a value of a metric (failed, skipped,
            or one that did not log it) holds NaN: in a float variable, an
            int one too when a float holds each of its values exactly; NaT
            in a datetime one; else in an object variable, which keeps the
            other cells' strings, bools and ints as they are. A metric whose
            length differs between cells (a per-epoch series under early
            stopping) is as long as its longest cell's, each shorter one
            padded with NaN in the same way.

        Raises
        ------
        ValueError
            When a metric has a name the dataset gives a coordinate or another
            variable: a swept parameter's (or, with
            `non_multirun_params_as_singleton_dims`, a fixed one's),
            ``working_subdir`` with `include_working_subdirs_as_data_var`, or
            ``<metric>_dim<n>``, the name of another metric's own dimension.
            The message names it; the cells' records are kept. Also when
            `coord_from_metrics` is not a metric, or differs between completed
            cells, and when a metric has a different number of dimensions in
            different cells, or a cell logs it as lists of unequal lengths
            inside one list: no one array holds it, and the message names it
            and the cells.
        RuntimeError
            When the run was submitted with ``wait=False`` and has not been
            collected.

        Warns
        -----
        UserWarning
            For a sweep an earlier mushin ran with a fixed parameter named
            like an attr the dataset has of its own (``provenance``, say),
            which run() now refuses: the attr holds the dataset's own value,
            and the warning names where the parameter's is."""
        import xarray as xr

        if getattr(self, "_awaiting_collect", False):
            raise RuntimeError(
                "this run was submitted with `wait=False` and has not been "
                f"collected: `mushin.collect({str(self.working_dir)!r})` (or this "
                "workflow's collect()) builds the result once its jobs have ended."
            )
        if metrics_filename is not None:
            if self.multirun_working_dirs is None:
                self.load_from_dir(self.working_dir, metrics_filename=metrics_filename)
            else:
                self.load_metrics(metrics_filename)

        # all overrides containing non-multirun lists must be converted to
        # strings so that xarray treats that list value as a "scalar"
        #
        # stores: override-name -> value
        # where value is either a scalar (i.e. int|float|bool|str) or a list of scalars
        # A list of scalars indicates a multirun
        cast_overrides = {
            k: self._sanitize_coordinate_for_xarray(value)
            for k, value in self.multirun_task_overrides.items()
        }

        orig_coords = {
            k: (v if _non_str_sequence(v) else [v])
            for k, v in cast_overrides.items()
            if non_multirun_params_as_singleton_dims or _non_str_sequence(v)
        }

        if coord_from_metrics and coord_from_metrics not in self.metrics:
            raise ValueError(
                f"key `{coord_from_metrics}` not in metrics (available: "
                f"{list(self.metrics.keys())})"
            )

        attrs = {k: v for k, v in cast_overrides.items() if not _non_str_sequence(v)}

        # we will add additional coordinates as-needed for multi-dim metrics
        # Each axis labelled as `_axis_labels` keeps its values apart; the
        # grid keys its cells by `orig_coords`' values themselves.
        coords: dict[str, Any] = {k: _axis_labels(v) for k, v in orig_coords.items()}
        shape = tuple(len(v) for v in coords.values())

        # Assemble the metric data in *grid order*, keyed by each cell's config
        # combination, so that a missing/failed cell yields a full-shaped array
        # with NaN rather than mis-sizing a job-ordered reshape.
        import itertools

        from ._sweep_io import combo_key

        # The grid is keyed *only* on the swept (multirun) params. Under
        # `non_multirun_params_as_singleton_dims` `orig_coords` also carries
        # length-1 non-multirun dims; those must be projected out of the lookup
        # key so it matches `_combo_of_cfg` (which uses only swept names).
        swept_names = self._swept_param_names()

        def _lookup_key(combo: dict[str, Any]) -> str:
            return combo_key({n: combo[n] for n in swept_names})

        # If `_metrics_by_combo` was not populated by `jobs_post_process` (e.g. a
        # workflow loaded from disk), reconstruct it per cell. Prefer the
        # job-aligned `_job_metrics_by_index` from `load_metrics` (it expresses
        # holes: None marks a failed/skipped cell, which simply NaN-fills).
        # Otherwise fall back to inverting the column-aligned `self.metrics`,
        # which is only sound when every column aligns 1:1 with `self.cfgs`
        # (`_process_metrics` makes them so; one an earlier release built, or
        # one set by hand, may skip jobs): only full-length columns are read.
        if not self._metrics_by_combo and self.cfgs:
            n_jobs = len(self.cfgs)
            aligned = getattr(self, "_job_metrics_by_index", None)
            # A loaded sweep's cell keys, as its records were judged
            # (`_record_cells_without_result`): a dir keyed by its record
            # gives its metrics to the record's cell, not to the cell its
            # snapshot's config names, which that judgement lists as not run.
            keys = getattr(self, "_job_keys_by_index", None) or {}
            if aligned is not None and len(aligned) == n_jobs:
                for i, (cfg, per_job) in enumerate(
                    zip(self.cfgs, aligned, strict=True)
                ):
                    key = keys.get(i)
                    if key is None and per_job and cfg is not None:
                        key = combo_key(
                            self._combo_of_cfg(cfg, choices=self._job_choices(i), i=i)
                        )
                    if per_job:
                        self._metrics_by_combo[key] = per_job
                    elif key is not None:
                        # A later dir of one cell without a result: the cell
                        # is the last of its jobs (`_record_cells_without_result`).
                        self._metrics_by_combo.pop(key, None)
            elif all(len(col) == n_jobs for col in self.metrics.values()):
                for i, cfg in enumerate(self.cfgs):
                    per_job = {k: col[i] for k, col in self.metrics.items()}
                    key = keys.get(i)
                    if key is None and per_job and cfg is not None:
                        key = combo_key(
                            self._combo_of_cfg(cfg, choices=self._job_choices(i), i=i)
                        )
                    if per_job and key is not None:
                        self._metrics_by_combo[key] = per_job

        grid_names = list(orig_coords)
        grid_combos = [
            dict(zip(grid_names, vals, strict=True))
            for vals in itertools.product(*[orig_coords[n] for n in grid_names])
        ]

        metric_coords = {}
        if coord_from_metrics:
            metric_coords[coord_from_metrics] = _metric_coordinate(
                coord_from_metrics,
                [
                    (combo, self._metrics_by_combo.get(_lookup_key(combo)))
                    for combo in grid_combos
                ],
            )

        # Union of metric keys across all present cells, preserving first-seen order.
        metric_keys: list[str] = []
        _seen: set[str] = set()
        for m in self._metrics_by_combo.values():
            if not isinstance(m, Mapping):
                continue
            for k in m:
                if k not in _seen:
                    _seen.add(k)
                    metric_keys.append(k)

        def _grid_column(key: str) -> np.ndarray:
            """Metric ``key`` over the grid (`_metric_column`): each grid
            cell's value, a cell without one holding a missing value."""
            values: dict[int, Any] = {}
            unwrapped: dict[int, list] = {}
            for i, combo in enumerate(grid_combos):
                m = self._metrics_by_combo.get(_lookup_key(combo))
                if m is not None and key in m:
                    val = m[key]
                    # match `_process_metrics`: unwrap length-1 lists to a scalar
                    if isinstance(val, list) and len(val) == 1:
                        unwrapped[i] = val
                        val = val[0]
                    values[i] = val
            return _metric_column(key, values, unwrapped, grid_combos, self.working_dir)

        _refuse_name_clashes(
            metric_keys,
            params=orig_coords,
            swept=swept_names,
            working_subdir=include_working_subdirs_as_data_var,
            working_dir=self.working_dir,
        )
        metrics_to_add: dict[str, Any] = {k: _grid_column(k) for k in metric_keys}
        if (
            include_working_subdirs_as_data_var
            and self.multirun_working_dirs is not None
        ):
            # Emit `working_subdir` in the SAME grid order as the metric vars so
            # it cannot transpose relative to the data. Map each job's combo to
            # its working dir (cfgs and working dirs are job-aligned), then look
            # up per grid cell; a missing cell gets an empty string.
            # A reload keys each dir as its records were judged
            # (`_record_cells_without_result`, `_job_keys_by_index`): a dir
            # keyed by its record (beside another run's snapshot, or read by
            # it for want of its config, #465) is the record's cell's, not
            # the cell its snapshot's config names, if any; a dir it keyed
            # as no cell's gives none. In a run, by each job's config.
            keyed = self._job_keys_by_index
            if keyed is not None:
                workdir_by_combo = {
                    key: str(self.multirun_working_dirs[i])
                    for i, key in sorted(keyed.items())
                }
            else:
                workdir_by_combo = {
                    combo_key(
                        self._combo_of_cfg(cfg, choices=self._job_choices(i), i=i)
                    ): str(wd)
                    for i, (cfg, wd) in enumerate(
                        zip(self.cfgs, self.multirun_working_dirs, strict=True)
                    )
                }
            metrics_to_add["working_subdir"] = [
                workdir_by_combo.get(_lookup_key(combo), "") for combo in grid_combos
            ]

        data = {}
        for k, v in metrics_to_add.items():
            if coord_from_metrics and k == coord_from_metrics:
                continue

            column = np.asarray(v)  # a metric's column, or `working_subdir`'s texts
            datum = column.reshape(shape + column.shape[1:])

            k_coords = list(orig_coords)
            for n in range(datum.ndim - len(orig_coords)):
                if coord_from_metrics and n < len(metric_coords):
                    # Assume the first coordinate of the metric is the metric coordinate dimension
                    k_coords += list(metric_coords.keys())
                    coords.update(metric_coords)
                else:
                    # Create additional arbitrary coordinates as-needed for non-scalar
                    # metrics
                    dim = f"{k}_dim{n}"
                    if dim in orig_coords or dim in metrics_to_add:
                        # The name is a parameter's or a metric's already:
                        # assigning it here would relabel that one.
                        raise ValueError(
                            f"to_xarray: metric {k!r} has dimensions of its own, "
                            f"which are named {k}_dim0, {k}_dim1, ..., and "
                            f"{dim!r} is already the name of a "
                            f"{'parameter' if dim in orig_coords else 'metric'}. "
                            "Rename one of them."
                        )
                    k_coords += [dim]
                    coords[f"{k}_dim{n}"] = np.arange(datum.shape[len(orig_coords) + n])

            data[k] = (k_coords, datum)

        coords.update(metric_coords)

        # Record fail-soft failures (combo keys of NaN-filled cells) on the
        # dataset. Only set when a fail-soft run actually recorded failures so a
        # fully-completed sweep's `attrs` is unchanged from prior behavior.
        # Stored as a JSON string: a raw list of strings is not a portable
        # netCDF attr (the scipy engine rejects it, and netCDF4 collapses a
        # 1-element list to a bare str on reload).
        own: dict[str, Any] = {}  # the attrs of `_OWN_DATASET_ATTRS`
        if self.failures:
            own["mushin_failures"] = json.dumps([f["combo"] for f in self.failures])
        # Budget-skipped cells (NaN-filled, not errors) carry their own signal so
        # a reloaded dataset knows the sweep is incomplete-by-budget, distinct
        # from failures.
        if getattr(self, "skipped", None):
            own["mushin_skipped"] = json.dumps([s["combo"] for s in self.skipped])
        # Lineage annotations travel with the dataset (tags as a JSON string:
        # netCDF attrs cannot portably hold a list of strings).
        if self.notes is not None:
            own["mushin_notes"] = self.notes
        if self.tags:
            own["mushin_tags"] = json.dumps(self.tags)
        # Attach best-effort per-run provenance (git/versions/config) from one
        # job's sidecar, so a saved/re-loaded dataset carries its lineage. Stored
        # as a JSON string (nested dicts are not valid netCDF-serializable attrs).
        prov = self.provenance
        if prov is not None:
            own["provenance"] = json.dumps(prov)
        # A fixed parameter named like one of these, which run() refuses
        # before launch (`_refuse_own_attr_names`), in a sweep an earlier
        # mushin ran: the attr is mushin's, as a reader takes it, and the
        # warning says where the parameter's value is.
        for name in sorted(set(own) & set(attrs)):
            _warn_from_caller(
                f"to_xarray: the sweep gives its fixed parameter `{name}` the "
                f"value {attrs[name]!r}, but the dataset's attr `{name}` holds "
                f"{_OWN_DATASET_ATTRS[name]}, as it does in every sweep (run() "
                "refuses such a parameter before launch). The parameter's value "
                f"is `multirun_task_overrides[{name!r}]`.",
                UserWarning,
            )
        attrs.update(own)
        out = xr.Dataset(coords=coords, data_vars=data, attrs=attrs)

        if self._JOBDIR_NAME in set(out.coords):
            exp_dir = out.coords[self._JOBDIR_NAME]
            coords = {}
            # An override named like a name the dataset holds already (a
            # parameter of this sweep, a metric, or `job_dir` itself, which
            # an evaluation's dirs hold when they are evaluated in turn) is
            # `job_dir.<name>`: under its own name it replaced that one, so
            # a metric, the sweep's own labels or the dim's were lost.
            taken = set(out.variables) | set(out.dims)
            for k, v in self.target_dir_multirun_overrides.items():
                if len(v) != len(exp_dir):
                    continue
                # Told apart by type and text: `np.unique` sorted them,
                # which raised TypeError on None beside a number, and
                # flattened lists, so a list each dir had alike varied.
                varies = len({_scalar_repr(item) for item in v}) > 1
                if not (varies or non_multirun_params_as_singleton_dims):
                    continue
                name = k
                while name in taken:
                    name = f"{self._JOBDIR_NAME}.{name}"
                taken.add(name)
                coords[name] = (
                    [self._JOBDIR_NAME],
                    _axis_labels(
                        [self._sanitize_coordinate_for_xarray(item) for item in v]
                    ),
                )
            out = out.assign_coords(coords)
        return out


class RobustnessCurve(MultiRunMetricsWorkflow):
    """Abstract class for workflows that measure performance for different perturbation
    values.

    This workflow requires and uses parameter `epsilon` as the configuration option for
    varying the perturbation.

    Deprecated since 0.22 and removed in 0.23: subclass `MultiRunMetricsWorkflow`
    and sweep ``epsilon`` like any other parameter
    (``wf.run(epsilon=multirun([0.0, 0.1, 0.2]))``), then plot the dataset
    ``wf.to_xarray()`` returns (``ds["accuracy"].sortby("epsilon").plot()``).

    Warns
    -----
    DeprecationWarning
        When an instance is made.

    See Also
    --------
    MultiRunMetricsWorkflow
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        # Here and not in `run`: an instance also loads an earlier sweep
        # (`load_from_dir`) and plots it, without running one.
        _warn_from_caller(
            "RobustnessCurve is deprecated and will be removed in mushin 0.23: "
            "subclass MultiRunMetricsWorkflow, sweep epsilon as any parameter "
            "(run(epsilon=multirun([...]))) and plot the dataset to_xarray() "
            'returns (ds["<metric>"].sortby("epsilon").plot()).',
            DeprecationWarning,
        )
        super().__init__(*args, **kwargs)

    def run(
        self,
        *,
        epsilon: str | Sequence[float],
        task_fn_wrapper: Callable[[Callable[..., T1]], Callable[[Any], T1]]
        | None = zen,
        pre_task_fn_wrapper: Callable[[Callable[..., None]], Callable[[Any], None]]
        | None = zen,
        target_job_dirs: Sequence[str | Path] | None = None,
        version_base: str | type[Any] | None = _VERSION_BASE_DEFAULT,
        working_dir: str | None = None,
        sweeper: str | None = None,
        launcher: str | None = None,
        launcher_config: Mapping[str, Any] | None = None,
        overrides: list[str] | None = None,
        to_dictconfig: bool = False,
        config_name: str = "mushin_workflow",
        job_name: str = "mushin_workflow",
        with_log_configuration: bool = True,
        on_error: str = "raise",
        resume: bool = False,
        capture_env: bool = False,
        **workflow_overrides: str | int | float | bool | multirun | hydra_list,
    ):
        """Run the experiment for varying value `epsilon`.

        Parameters
        ----------
        epsilon: str | Sequence[float]
            The configuration parameter for the perturbation.  Unlike Hydra overrides,
            this parameter can be a list of floats that will be converted into a
            multirun sequence override for Hydra.

        task_fn_wrapper: Callable[[Callable[..., T1]], Callable[[Any], T1]] | None, optional (default=zen)
            A wrapper applied to `self.task` prior to launching the task.
            The default is mushin's own `zen`
            (``mushin.workflows.zen``), which behaves as hydra-zen's
            ``zen`` did as this default: it resolves the job's config in
            place, then calls the task with the config fields its
            signature names, each config among them instantiated. Unlike
            hydra-zen's, it hands the task an escaped interpolation
            (``\\${x}``) as the text ``${x}``, and a parameter named like
            one of ``DictConfig``'s methods (``items``, ``keys``, ``get``,
            ...) the config's value, not that method. hydra-zen's ``zen``
            may still be passed. Specify `None` for no wrapper to be
            applied: each cell then calls the task with the job's config
            alone (``task(cfg)``), which run() checks the task can take.
            Before launch, run() refuses a parameter of the task that no
            field or override provides only under a ``zen``; another
            wrapper calls the task as it likes.

        working_dir: str (default: None, the Hydra default will be used)
            The directory to run the experiment in.  This value is used for
            setting `hydra.sweep.dir`. One holding an interpolation
            (``${oc.env:SWEEP_ROOT}/exp``, ``${hydra:job.name}``, a resolver
            of your own) is resolved once, before the launch, against the
            sweep's own config, and every cell runs under the dir it names,
            which a resume, a dry run's summary and ``wait=False`` read too.
            One that writes out as it is what only each job's config holds
            (``${hydra:runtime.output_dir}``, ``${hydra:job.num}``, a swept
            parameter or config group, ``${hydra:overrides.task}``), or that
            cannot be resolved, raises a ``ValueError`` before anything is
            written; per-cell naming is ``hydra.sweep.subdir``'s. A run
            refuses, with a ``ValueError``, a ``working_dir`` another
            ``run()`` or `mushin.collect` is running in, from any process:
            it holds a lock there (``mushin_jobs/driver.lock``) until it
            returns, which the system releases when its process ends. And
            it refuses a ``working_dir`` whose
            earlier jobs, submitted by ``launcher="submitit_slurm"`` or
            ``"submitit_local"``, may still be queued or running, whatever
            launcher it uses: a ``ValueError``, or a ``RuntimeError`` when
            ``scontrol`` gives no answer it can read or the jobs were sent to
            other clusters (``--clusters``). Where those jobs cannot be
            checked (no ``scontrol``, or a ``"submitit_local"`` run of
            another host), it warns and runs, unless they are a ``wait=False``
            run's not yet collected: that is a ``RuntimeError``, since running
            would replace the ``multirun.yaml`` that `mushin.collect` reads.

        sweeper: str | None (default: None)
            The configuration name of the Hydra Sweeper to use (i.e., the override for
            `hydra/sweeper=sweeper`)

        launcher: str | None (default: None)
            The configuration name of the Hydra Launcher to use (i.e., the override for
            `hydra/launcher=launcher`)

        launcher_config: Mapping[str, Any] | None (default: None)
            Fields for the selected ``launcher``, applied as
            ``hydra.launcher.<key>=<value>`` overrides: no hand-rolled
            strings. A mapping value (``additional_parameters={"requeue":
            True}``) is merged into the field, whatever keys it has. Pair with `mushin.slurm` for cells that each run as
            one SLURM job, e.g. ``run(launcher="submitit_slurm",
            launcher_config=mushin.slurm(gpus=1, partition="gpu"))``, or
            with `mushin.submitit_slurm_config` for DDP cells, a task per GPU.
            ``cells_per_job`` (``mushin.slurm(..., cells_per_job=20)``) has
            each job run several cells, one after another, on
            ``"submitit_slurm"`` or ``"submitit_local"`` only. Requires
            ``launcher=``.

        overrides: List[str] | None (default: None)
            Parameter overrides not considered part of the swept workflow
            parameter set (which are exposed via `multirun_task_overrides`).

        **workflow_overrides: str | int | float | bool | multirun | hydra_list
            These parameters represent the values for configurations to use for the
            experiment.

            These values will be appended to the `overrides` for the Hydra job.
        """

        if isinstance(epsilon, str):
            # Convenience string form, e.g. "0,1,2,3": parse the comma-separated
            # values into a multirun explicitly. (Fixed scalar strings no longer
            # auto-split into sweeps in the general override path, so this axis
            # must be built here rather than relying on that behavior.)
            def _parse(tok: str):
                tok = tok.strip()
                for cast in (int, float):
                    try:
                        return cast(tok)
                    except ValueError:
                        continue
                return tok

            epsilon = multirun([_parse(t) for t in epsilon.split(",")])
        else:
            epsilon = multirun(epsilon)

        return super().run(
            task_fn_wrapper=task_fn_wrapper,
            pre_task_fn_wrapper=pre_task_fn_wrapper,
            working_dir=working_dir,
            sweeper=sweeper,
            launcher=launcher,
            launcher_config=launcher_config,
            version_base=version_base,
            overrides=overrides,
            to_dictconfig=to_dictconfig,
            config_name=config_name,
            job_name=job_name,
            with_log_configuration=with_log_configuration,
            on_error=on_error,
            resume=resume,
            capture_env=capture_env,
            **workflow_overrides,
            # epsilon after the other parameters, so it varies fastest of them
            # and is the trailing dim of each metric among them. The `job_dir`
            # dim of `target_job_dirs` comes after it: `MultiRunMetricsWorkflow`
            # puts it last, as it does in the sweep that replaces this class.
            target_job_dirs=target_job_dirs,
            epsilon=epsilon,
        )

    def to_xarray(
        self,
        include_working_subdirs_as_data_var: bool = False,
        coord_from_metrics: str | None = None,
        non_multirun_params_as_singleton_dims: bool = False,
        metrics_filename: str | Sequence[str] | None = None,
    ):
        """Convert workflow data to xarray Dataset.

        Parameters
        ----------
        include_working_subdirs_as_data_var : bool, optional (default=False)
            If `True` then the data-variable "working_subdir" will be included in the
            xarray. This data variable is used to lookup the working sub-dir path
            (a string) by multirun coordinate.

        coord_from_metrics : str | None (default: None)
            If not `None` defines the metric key to use as a coordinate
            in the `Dataset`.  This function assumes that this coordinate
            represents the leading dimension for all data-variables. Its
            values are those the first completed cell logged; every other
            completed cell must log the same (a ``ValueError`` names the
            first that does not), and a failed or skipped cell plays no part.

        non_multirun_params_as_singleton_dims : bool, optional (default=False)
            If `True` then non-multirun entries from `workflow_overrides` will be
            included as length-1 dimensions in the xarray. Useful for merging/
            concatenation with other Datasets

        metrics_filename: Optional[str]
            The filename or glob-pattern uses to load the metrics.
            If `None`, the metrics stored in `self.metrics` is used.

        Returns
        -------
        results : xarray.Dataset
            A dataset whose dimensions and coordinate-values are determined by the
            quantities over which the multi-run was performed. The data variables
            correspond to the named results returned by the jobs."""
        return (
            super()
            .to_xarray(
                include_working_subdirs_as_data_var=include_working_subdirs_as_data_var,
                coord_from_metrics=coord_from_metrics,
                non_multirun_params_as_singleton_dims=non_multirun_params_as_singleton_dims,
                metrics_filename=metrics_filename,
            )
            .sortby("epsilon")
        )

    def plot(
        self,
        metric: str,
        ax: Any = None,
        group: str | None = None,
        save_filename: str | None = None,
        non_multirun_params_as_singleton_dims: bool = False,
        **kwargs,
    ) -> Any:
        """Plot metrics versus `epsilon`.

        Using the `xarray.Dataset` from `to_xarray`, plot the metrics
        against the workflow perturbation parameters.

        Parameters
        ----------
        metric: str
            The metric saved

        ax: Axes | None (default: None)
            If not `None`, the matplotlib.Axes to use for plotting.

        group: str | None (default: None)
            Needed if other parameters besides `epsilon` were varied.

        save_filename: str | None (default: None)
            If not `None` save figure to the filename provided.

        non_multirun_params_as_singleton_dims : bool, optional (default=False)
            If `True` then non-multirun entries from `workflow_overrides` will be
            included as length-1 dimensions in the xarray. Useful for merging/
            concatenation with other Datasets

        **kwargs: Any
            Additional arguments passed to `xarray.plot`.
        """
        import matplotlib.pyplot as plt

        created_fig = ax is None
        if ax is None:
            _, ax = plt.subplots()

        try:
            xdata = self.to_xarray(
                non_multirun_params_as_singleton_dims=non_multirun_params_as_singleton_dims
            )
            if group is None:
                plots = xdata[metric].plot.line(x="epsilon", ax=ax, **kwargs)
            else:
                # `group` takes one name: xarray at the 2024.6.0 floor
                # cannot group by several.
                dg = xdata.groupby(group)
                plots = [
                    grp[metric].plot(x="epsilon", label=name, ax=ax, **kwargs)
                    for name, grp in dg
                ]
        except Exception:
            # Don't leak the figure we created if assembling/plotting fails.
            if created_fig:
                plt.close(ax.figure)
            raise

        if save_filename is not None:
            # Save the figure `ax` belongs to — `plt.savefig` targets whatever
            # figure is current, which need not be this one when the caller
            # passed their own `ax`.
            ax.figure.savefig(save_filename)

        if created_fig and save_filename is not None:
            # We created the figure and the caller asked for a file, not a live
            # figure: close it so repeated plotting in one process doesn't
            # accumulate open figures (matplotlib warns past 20).
            plt.close(ax.figure)

        return plots
