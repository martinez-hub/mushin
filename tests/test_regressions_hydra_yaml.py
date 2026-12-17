# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in how mushin reads YAML back
(`mushin._hydra.load_yaml`, `check_yaml_nesting`, and the fast hydra.yaml
read in `mushin._hydra_yaml`): every file mushin wrote reads back whatever
its size, a file nested past `YAML_MAX_NESTING` is refused before any
reader composes it, whichever libyaml is installed, and the fast read gives
what `load_yaml` gives.

OmegaConf 2.4.1 (which Hydra 1.4 requires) limits the nodes a YAML read may
expand to; the suite runs on OmegaConf 2.3, which has no limit, so where the
installed OmegaConf lacks it these tests put a model of 2.4.1's limit in its
place (`_omegaconf_241_node_limit`). Where it has one, they use it.
"""

from __future__ import annotations

import functools
import os
import tempfile
from pathlib import Path

import hypothesis.strategies as st
import pytest
import yaml
from hypothesis import HealthCheck, example, given, settings
from omegaconf import OmegaConf

from mushin import _hydra, _hydra_yaml
from mushin._hydra import (
    NODE_LIMIT_ENV,
    YamlReadError,
    check_yaml_nesting,
    load_yaml,
)
from mushin._hydra_yaml import hydra_job_fields, load_hydra_record, read_hydra_job

# --- documents of a known depth ---------------------------------------------------


def _nested(kinds: list[str], flow_from: int) -> str:
    """A YAML node nesting ``len(kinds)`` containers, outermost first, each a
    mapping (``"map"``) or a sequence (``"seq"``): block style down to level
    ``flow_from``, flow style from there (flow cannot hold block), around one
    scalar. Its text as a value starting on its own line at column 2."""

    def flow(i: int) -> str:
        if i == len(kinds):
            return "x"
        return (
            "{k: " + flow(i + 1) + "}" if kinds[i] == "map" else "[" + flow(i + 1) + "]"
        )

    if flow_from == 0 or not kinds:
        return " " + flow(0)
    lines = []
    for i in range(min(flow_from, len(kinds))):
        header = " " * (2 * (i + 1)) + ("k:" if kinds[i] == "map" else "-")
        lines.append(header)
    # The innermost block container takes the rest inline: a scalar, or the
    # flow part.
    lines[-1] += " " + flow(min(flow_from, len(kinds)))
    return "\n" + "\n".join(lines)


@st.composite
def _documents(draw, depths) -> tuple[str, int]:
    """(text, depth): a mapping with a few plain siblings and one key whose
    value nests containers ``draw(depths)`` deep, in any mix of mappings and
    sequences, block and flow style. The depth counts the top mapping, as a
    YAML parser's events do."""
    inner = draw(depths)
    kinds = draw(
        st.lists(st.sampled_from(["map", "seq"]), min_size=inner, max_size=inner)
    )
    flow_from = draw(st.integers(0, inner))
    siblings = draw(st.sampled_from(["", "a: 1\n", "a: 1\nb: [1, {c: 2}]\n"]))
    text = f"{siblings}deep:{_nested(kinds, flow_from)}\nz: 0\n"
    depth = max(1 + inner, 3 if "{c" in siblings else 1)
    return text, depth


def _around(n: int) -> st.SearchStrategy[int]:
    return st.integers(max(0, n - 3), n + 3)


# Depths near mushin's limit, near libyaml 0.2.6's own (1,000: it refuses
# nesting itself from there, before yielding a single event in flow style),
# past both, and small ones. Read at import, so a change of the limit moves
# the probes with it.
_DEPTHS = st.one_of(
    st.integers(0, 30),
    _around(_hydra.YAML_MAX_NESTING),
    _around(1_000),
    st.integers(1_004, 1_200),
)


@settings(deadline=None)
@given(
    doc=_documents(_DEPTHS),
    second=st.one_of(st.none(), st.sampled_from(["before", "after"])),
)
@example(doc=("a: " + "[" * 1_001 + "]" * 1_001 + "\n", 1_001), second=None).via(
    "9c6a6fd: libyaml 0.2.6 refuses this before any event; the check let it by"
)
@example(doc=("a: " + "[" * 505 + "]" * 505 + "\n", 505), second="before").via(
    "#437 review: the check refused nesting in a second document"
)
def test_the_nesting_check_refuses_exactly_a_first_document_past_the_limit(doc, second):
    """For any YAML document, of mappings and sequences in any mix, block or
    flow, `check_yaml_nesting` raises RecursionError exactly when its first
    document nests deeper than `YAML_MAX_NESTING`, whatever follows it, and
    whatever nesting libyaml itself refuses.

    Regression: unreleased (9c6a6fd/b408bed, after #437): libyaml 0.2.6
    (PyYAML 6.0.4) refuses nesting past 1,000 levels with an error of its
    own, before yielding the events the check counts, and the check took
    that for text it leaves to the reader. Regression: unreleased (77312ef,
    #437 review): the check went on into a second document, which the
    reader never composes.
    """
    text, depth = doc
    shallow = "a: 1\n"
    if second == "before":
        text = f"{shallow}---\n{text}"
    elif second == "after":
        text = f"{text}---\n{shallow}"
    refused = second != "before" and depth > _hydra.YAML_MAX_NESTING
    try:
        check_yaml_nesting(text, "x.yaml")
    except RecursionError as error:
        assert refused, (depth, second)
        assert f"more than {_hydra.YAML_MAX_NESTING} levels" in str(error)
    else:
        assert not refused, (depth, second)


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(doc=_documents(_DEPTHS))
@example(doc=("a: " + "[" * 30_000 + "]" * 30_000 + "\n", 30_000)).via(
    "#437: OmegaConf 2.4.1's C composer crashed on this; refused before it"
)
def test_load_yaml_refuses_a_file_too_deep_before_any_reader_sees_it(tmp_path, doc):
    """For any one-document YAML file, `load_yaml` refuses one nested past
    `YAML_MAX_NESTING` with YamlReadError, from its RecursionError, before
    OmegaConf reads it, and reads any other as OmegaConf does (the same
    config, or YamlReadError from the same error).

    Regression: unreleased (77312ef, #437): OmegaConf 2.4.1 composes YAML in
    C, which crashes the process (SIGSEGV) on a file nested some 30,000
    levels deep; mushin's reads were not guarded.
    """
    text, depth = doc
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "x.yaml"
    path.write_text(text, encoding="utf-8")
    reads = []
    # mushin parses with the loader OmegaConf parses with (`_omegaconf_loader`)
    # and builds the config from what it gives: asking for that loader is
    # where OmegaConf's read starts.
    real_loader = _hydra._omegaconf_loader

    @functools.wraps(real_loader)
    def spy():
        reads.append(path)
        return real_loader()

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_hydra, "_omegaconf_loader", spy)
        ours = _outcome(lambda: load_yaml(path))
    if depth > _hydra.YAML_MAX_NESTING:
        assert ours[:2] == ("raises", "YamlReadError from RecursionError"), ours
        assert "nested more than" in ours[2]
        assert reads == []
    else:
        assert reads == [path]
        theirs = _outcome(lambda: OmegaConf.load(path))
        if theirs[0] == "raises":
            theirs = ("raises", f"YamlReadError from {theirs[1]}", theirs[2])
        assert ours[:2] == theirs[:2]


def _outcome(read) -> tuple:
    """What a read did: its result, or its error's type and message. Python's
    own RecursionError is kept by its type alone: its message depends on the
    frame it overflowed in, and the two reads compared reach OmegaConf from
    different depths. mushin's guard names the limit, so it is kept whole.
    mushin's readers raise YamlReadError from the parser's error: it counts
    as that error, named with the type it came from."""
    try:
        result = read()
    except Exception as error:  # noqa: BLE001 - the error is the outcome
        name = type(error).__name__
        if isinstance(error, YamlReadError) and error.__cause__ is not None:
            error = error.__cause__
            name = f"{name} from {type(error).__name__}"
        message = str(error)
        if isinstance(error, RecursionError) and "nested more than" not in message:
            message = ""
        return ("raises", name, message)
    if OmegaConf.is_config(result):
        result = OmegaConf.to_container(result)
    return ("returns", repr(result), "")


# --- OmegaConf 2.4.1's node limit ------------------------------------------------

#: OmegaConf 2.4.1's default limit on the nodes a YAML read expands to.
_OMEGACONF_DEFAULT_NODE_LIMIT = 10_000


def _node_count(text: str) -> int:
    """The nodes OmegaConf 2.4.1 counts in a document without aliases: each
    scalar, sequence and mapping, a mapping's keys included."""
    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    return _nodes_in(yaml.compose(text, Loader=loader))


def _nodes_in(node: yaml.Node | None) -> int:
    """`_node_count` of a composed document."""
    stack, total = [node], 0
    while stack:
        node = stack.pop()
        if node is None:
            continue
        total += 1
        if isinstance(node, yaml.SequenceNode):
            stack.extend(node.value)
        elif isinstance(node, yaml.MappingNode):
            stack.extend(n for pair in node.value for n in pair)
    return total


_DEFAULT = object()


def _omegaconf_241_node_limit(mp: pytest.MonkeyPatch) -> None:
    """Where the installed OmegaConf has no node limit, give it 2.4.1's, in
    the loader that ``OmegaConf.load`` parses with there and mushin parses
    with (``omegaconf.omegaconf.get_yaml_loader``): a
    ``max_yaml_expanded_nodes`` argument, by default the user's
    ``OMEGACONF_MAX_YAML_EXPANDED_NODES`` or else 10,000, and a document
    past it refused with a ConstructorError before it is built. The loader
    is otherwise the installed OmegaConf's."""
    if _hydra._load_takes_node_limit():
        return  # the real one decides
    from omegaconf import omegaconf

    installed = _hydra.omegaconf_yaml_loader_factory()

    def get_yaml_loader(*, max_yaml_expanded_nodes=_DEFAULT):
        limit = max_yaml_expanded_nodes
        if limit is _DEFAULT:
            env = os.environ.get(NODE_LIMIT_ENV)
            limit = (
                _OMEGACONF_DEFAULT_NODE_LIMIT
                if env is None
                else None
                if env.strip().lower() == "none"
                else int(env)
            )

        class Loader(installed()):
            def construct_document(self, node):
                if limit is not None and _nodes_in(node) > limit:
                    raise yaml.constructor.ConstructorError(
                        None,
                        None,
                        f"YAML node expansion exceeds the configured limit of {limit}",
                    )
                return super().construct_document(node)

        return Loader

    mp.setattr(omegaconf, "get_yaml_loader", get_yaml_loader, raising=False)
    mp.setattr(_hydra, "_load_takes_node_limit", lambda: True)


# List lengths around OmegaConf 2.4.1's default, and well past it.
_LENGTHS = st.one_of(
    st.integers(0, 50),
    _around(_OMEGACONF_DEFAULT_NODE_LIMIT - 7),
    st.integers(10_000, 16_000),
)


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    length=_LENGTHS,
    user_limit=st.one_of(st.none(), st.integers(1, 30_000), st.just("none")),
)
@example(length=12_000, user_limit=None).via(
    "#437: a sweep's config holding one long fixed list did not read back"
)
def test_a_file_reads_back_whatever_its_size_unless_the_user_limits_it(
    tmp_path, length, user_limit
):
    """For any config mushin saved, holding a list of any length, `load_yaml`
    reads it back as written when the user set no node limit; with
    ``OMEGACONF_MAX_YAML_EXPANDED_NODES`` set, that limit decides.

    Regression: unreleased (77312ef, #437): OmegaConf 2.4.1 refuses a file
    past 10,000 nodes by default, so a sweep whose config held one long
    fixed list (a `hydra_list` of widths, say) ran and could not be read
    back.
    """
    config = {"a": {"b": 1}, "ws": list(range(length))}
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "multirun.yaml"
    OmegaConf.save(OmegaConf.create(config), path)
    with pytest.MonkeyPatch.context() as mp:
        _omegaconf_241_node_limit(mp)
        if user_limit is None:
            mp.delenv(NODE_LIMIT_ENV, raising=False)
        else:
            mp.setenv(NODE_LIMIT_ENV, str(user_limit))
        try:
            read = OmegaConf.to_container(load_yaml(path))
        except Exception:  # noqa: BLE001 - refused: checked below
            read = None
    count = _node_count(path.read_text(encoding="utf-8"))
    if isinstance(user_limit, int) and count > user_limit:
        assert read is None
    else:
        assert read == config


# --- the fast hydra.yaml read --------------------------------------------------------


@st.composite
def _hydra_files(draw) -> str:
    """A job's hydra.yaml as Hydra writes it, or edited by hand (a comment
    added, which sends it past the fast read), whose fields may hold a long
    list (past OmegaConf 2.4.1's default node limit) or nest past
    `YAML_MAX_NESTING`."""
    num = draw(st.integers(0, 9))
    choices = draw(
        st.one_of(st.none(), st.just({"db": "mysql", "hydra/launcher": "basic"}))
    )
    long = draw(st.one_of(st.just(0), st.integers(0, 30), st.integers(10_000, 14_000)))
    tree = {
        "hydra": {
            "job": {"num": num, "name": "w"},
            "runtime": {"choices": choices},
            "overrides": {"task": [f"+x={i}" for i in range(long)]},
        }
    }
    text = OmegaConf.to_yaml(OmegaConf.create(tree))
    deep = draw(
        st.one_of(st.just(0), st.integers(1, 20), _around(_hydra.YAML_MAX_NESTING))
    )
    if deep:
        text += "junk: " + "[" * deep + "]" * deep + "\n"
    if draw(st.booleans()):
        text = "# edited by hand\n" + text
    return text


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(text=_hydra_files(), fast=st.booleans())
@example(
    text="# edited\n"
    + OmegaConf.to_yaml(
        OmegaConf.create(
            {"hydra": {"job": {"num": 3}, "overrides": {"task": ["+x=0"] * 12_000}}}
        )
    ),
    fast=True,
).via("#437: the read past the fast path was OmegaConf's, under its node limit")
def test_the_fast_read_gives_what_load_yaml_gives(tmp_path, text, fast):
    """For any job's hydra.yaml, `read_hydra_job` returns what `load_yaml`
    reads in it (the job number and choices), or fails as `load_yaml` does
    (a file too deep refused by mushin's guard), with the fast read on or
    stepped aside (as on OmegaConf 2.4.1, whose loader it does not model),
    under OmegaConf 2.4.1's node limit.

    Regression: unreleased (77312ef, #437): a file the fast read leaves to
    OmegaConf was read with hydra-zen's `load_from_yaml`, which is
    `OmegaConf.load` under its default node limit and without the nesting
    guard, so a hydra.yaml that `load_yaml` reads could not be read back.
    """
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "hydra.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.MonkeyPatch.context() as mp:
        _omegaconf_241_node_limit(mp)
        mp.delenv(NODE_LIMIT_ENV, raising=False)
        if not fast:
            mp.setattr(_hydra_yaml, "_plain_codecs", lambda: None)
        ours = _outcome(lambda: read_hydra_job(path))
        theirs = _outcome(lambda: hydra_job_fields(load_yaml(path)))
    assert ours == theirs


# --- the read's error contract -----------------------------------------------------

# Pieces of YAML that make its parsers and constructors fail in their own ways
# (an empty `!!int` raised IndexError, a malformed `!!timestamp`
# AttributeError), or that OmegaConf misreads (a top-level string read again
# as YAML text), mixed with nesting, aliases, tabs and bytes that are not
# UTF-8.
_YAML_PIECES = [
    "!!int",
    "!!int x",
    "!!timestamp",
    "!!timestamp 2001-13-45",
    "!!float x",
    "!!bool maybe",
    "!!binary x",
    "!!binary aGk=",
    "!!set {a}",
    "!!omap [a: 1]",
    "!!python/object:os.system x",
    "!!str",
    "!!null",
    "!",
    '"just a string"',
    "'q'",
    "5",
    "null",
    "~",
    "a: ",
    "a: 1",
    "- ",
    "? [a]",
    ": 1",
    "{",
    "}",
    "[",
    "]",
    ", ",
    "&x ",
    "*x",
    "${",
    "???",
    "---",
    "...",
    "\t",
    "\n",
    "  ",
    "#",
    "%YAML 1.1",
    "[" * 600 + "]" * 600,
    "﻿",
]


@st.composite
def _yaml_bytes(draw) -> bytes:
    """Any bytes, or text built from `_YAML_PIECES`, possibly broken as
    UTF-8."""
    if draw(st.booleans()):
        return draw(st.binary(max_size=40))
    pieces = draw(st.lists(st.sampled_from(_YAML_PIECES), max_size=6))
    data = "".join(pieces).encode("utf-8")
    if draw(st.booleans()):
        cut = draw(st.integers(0, len(data)))
        data = (
            data[:cut] + draw(st.sampled_from([b"\xff", b"\xc3", b"\x80"])) + data[cut:]
        )
    return data


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(data=_yaml_bytes())
@example(data=b"!!int\n").via("a top-level `!!int` with no value raised IndexError")
@example(data=b"a: !!int\n").via("`!!int` with no value raised IndexError")
@example(data=b"a: !!timestamp x\n").via("a bad `!!timestamp` raised AttributeError")
@example(data=b'"just a string"\n').via(
    "a quoted top-level string read back as {'just a string': None}"
)
@example(data=b"5\n").via("a top-level number raised OSError, though read")
@example(data=b"a: \xff\n").via("bytes that are not UTF-8 raised UnicodeDecodeError")
@example(data=b"a: " + b"[" * 600 + b"]" * 600).via("past the nesting limit")
@example(data=b"").via("an empty file read as an empty config")
def test_a_yaml_read_gives_a_config_or_a_yaml_read_error(tmp_path, data):
    """For any bytes in a file, `load_yaml` returns a DictConfig or a
    ListConfig, read from a mapping or a list at the file's top, or raises
    `YamlReadError` (from the parser's error, when one raised), and nothing
    else; a file holding no document (empty, or a null) is refused, as no
    file of a sweep is written so. The hydra.yaml readers
    (`load_hydra_record`, `read_hydra_job`) likewise. A caller that reads a
    sweep dir catches exactly ``(OSError, YamlReadError)``.

    Not a regression: found in review (unreleased): malformed YAML raised
    the parsers' own errors, of any type (IndexError, AttributeError,
    AssertionError on OmegaConf 2.4.1 for a quoted top-level string), so
    each caller caught every exception to survive one.
    """
    from omegaconf import DictConfig, ListConfig

    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "x.yaml"
    path.write_bytes(data)
    for read, returns in [
        (load_yaml, (DictConfig, ListConfig)),
        (load_hydra_record, (dict, DictConfig, ListConfig)),
        (read_hydra_job, (tuple,)),
    ]:
        try:
            result = read(path)
        except YamlReadError as error:
            assert str(path) in str(error), read
        else:
            assert isinstance(result, returns), (read, result)
            # A config is read from a mapping or a list, never from a scalar
            # (OmegaConf 2.3 read a string there again, as YAML text) nor
            # from no document at all (read as an empty config).
            assert all(
                isinstance(node, (yaml.MappingNode, yaml.SequenceNode))
                for node in _top_nodes(data)
            ), (read, result)


def _top_nodes(data: bytes) -> list:
    """The top node of ``data``'s one YAML document, as each of PyYAML's
    composers that can compose it gives it (None for no document)."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return []
    nodes = []
    for loader in filter(None, [getattr(yaml, "CSafeLoader", None), yaml.SafeLoader]):
        try:
            nodes.append(yaml.compose(text, Loader=loader))
        except (yaml.YAMLError, RecursionError):
            continue
    return nodes


@pytest.mark.parametrize("read", [load_yaml, load_hydra_record, read_hydra_job])
def test_a_file_that_cannot_be_read_raises_oserror(tmp_path, read):
    """A file that is missing, or a directory, raises the OSError its read
    raised, not `YamlReadError`: the two mean different things to a caller
    (no file, or a file holding no config)."""
    with pytest.raises(FileNotFoundError):
        read(tmp_path / "absent.yaml")
    with pytest.raises(OSError) as raised:
        read(tmp_path)
    assert not isinstance(raised.value, YamlReadError)


# --- a string OmegaConf writes unquoted, read back -------------------------------

# Text shaped like a number: digits, a point, underscores, an exponent, a sign.
_NUMBER_LIKE = st.text(st.sampled_from("0123456789._eE+-"), min_size=1, max_size=8)


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(text=_NUMBER_LIKE | st.sampled_from(["inf", ".inf", "nan", "1:30.5", "1_0"]))
@example(text="1.0_e5")
@example(text="1._e5")
@example(text="2.5_e3")
@example(text="1.0__0e5")
def test_a_string_omegaconf_writes_reads_back_as_that_string(tmp_path, text):
    """Every string OmegaConf writes into a config (as Hydra writes a job's
    config.yaml), as a value and as a key, reads back as that string,
    through `load_yaml` and through the parse the MCP server reads with
    (`yaml_data`).

    Regression: unreleased (invariant audit, H2): OmegaConf writes a string
    such as ``'1.0_e5'`` unquoted (``float()`` refuses it, and so does
    PyYAML's YAML 1.1 float pattern), and its own loader's wider float
    pattern read it back as 100000.0, on OmegaConf 2.3 and 2.4.1 alike, so a
    reload's configs held a float where the task was given the string."""
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "config.yaml"
    path.write_text(OmegaConf.to_yaml({"v": text, "k": {text: 0}}), encoding="utf-8")
    read = OmegaConf.to_container(load_yaml(path), resolve=False)
    parsed = _hydra.yaml_data(path.read_bytes(), path)
    for got in (read, parsed):
        assert type(got["v"]) is str and got["v"] == text
        ((key, _),) = got["k"].items()
        assert type(key) is str and key == text


@settings(deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    value=st.floats() | st.floats(width=32) | st.integers(-(10**20), 10**20),
)
@example(value=1e5)
@example(value=1e-300)
@example(value=float("-inf"))
def test_a_number_omegaconf_writes_reads_back_as_that_number(tmp_path, value):
    """A float or an int OmegaConf writes reads back as itself, of its type,
    as a value and as a key: `load_yaml` reads as a string only the text
    OmegaConf writes for a string, never one it writes for a number."""
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "config.yaml"
    path.write_text(OmegaConf.to_yaml({"v": value, "k": {value: 0}}), encoding="utf-8")
    read = OmegaConf.to_container(load_yaml(path), resolve=False)
    ((key, _),) = read["k"].items()
    for got in (read["v"], key):
        assert type(got) is type(value)
        assert got == value or (got != got and value != value)


@pytest.mark.parametrize(
    "text", ["v: 1e5\n", "v: 1_000.5\n", "v: .inf\n", "v: -.Inf\n", "v: 1.5e+3\n"]
)
def test_a_float_written_by_hand_reads_as_omegaconf_reads_it(tmp_path, text):
    """Text OmegaConf never writes for a string (``float()`` or YAML 1.1
    reads it as a number, so its writer quotes such a string), written by
    hand, reads as ``OmegaConf.load`` reads it: OmegaConf's own float
    pattern, which reads ``1e5`` as a float where YAML 1.1 does not, still
    decides there."""
    path = Path(tempfile.mkdtemp(dir=tmp_path)) / "config.yaml"
    path.write_text(text, encoding="utf-8")
    assert OmegaConf.to_container(load_yaml(path)) == OmegaConf.to_container(
        OmegaConf.load(path)
    )
