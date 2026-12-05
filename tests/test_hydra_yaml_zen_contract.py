# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Behaviours of the fast hydra.yaml read (`mushin._hydra_yaml`) and of
mushin's `zen` (`mushin._zen`) that the weekly mutation run found unpinned:
each test here fails on a change to the code that the leg's other tests let
through.

The fast read caches its codecs for the process (`_hydra_yaml._codecs_cache`),
and a mutation run swaps each mutant into a process in which an earlier test
already filled that cache. A test of how the codecs are built therefore starts
from an empty cache (`fresh_codecs`): from a filled one, the build it means to
test never runs.
"""

from __future__ import annotations

import dataclasses
import enum
import functools
import importlib
import inspect
import io
import os
import re
import sys
import types
import warnings
from pathlib import Path

import hydra_zen
import pytest
import yaml
from hydra_zen.errors import HydraZenValidationError
from omegaconf import OmegaConf

import mushin
from _mutation_run import calls_are_trampolined
from mushin import _hydra, _hydra_yaml, _zen
from mushin._hydra import YamlReadError, omegaconf_yaml_loader_factory
from mushin._hydra_yaml import (
    hydra_run_stamp,
    load_hydra_record,
    read_hydra_job,
)
from mushin._zen import ConfigValidationError, Zen, as_mushin_marker, zen

# The fast read models OmegaConf 2.2-2.3's loader, with libyaml; elsewhere
# every file goes to OmegaConf.load by design (`_hydra_yaml._plain_codecs`).
needs_fast_read = pytest.mark.skipif(
    omegaconf_yaml_loader_factory() is None or _hydra_yaml.CParser is None,
    reason="no libyaml, or OmegaConf 2.4.1 and later: the fast read steps aside",
)


def _hydra_text(tree) -> str:
    """``tree`` written as Hydra writes hydra.yaml (``OmegaConf.to_yaml``)."""
    return OmegaConf.to_yaml(OmegaConf.create(tree))


def _omegaconf_dump(tree) -> str:
    """``tree`` through OmegaConf's dumper with ``OmegaConf.to_yaml``'s
    settings, for a tree that ``OmegaConf.to_yaml`` would first convert (it
    writes an Enum as its name)."""
    from omegaconf._utils import get_omega_conf_dumper

    return yaml.dump(
        tree,
        Dumper=get_omega_conf_dumper(),
        default_flow_style=False,
        allow_unicode=True,
        sort_keys=False,
    )


def _write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "hydra.yaml"
    path.write_text(text, encoding="utf-8")
    return path


def _forbid_omegaconf(monkeypatch) -> None:
    """Make the two steps the fast read exists to skip fail: a full
    ``OmegaConf.load`` of the file (`mushin._hydra.yaml_config`, which
    `load_hydra_record` falls back to) and building a config from the
    parsed tree (``OmegaConf.create``, which `hydra_job_fields` falls back
    to). Compute any OmegaConf reference before calling this."""

    def refuse(*args, **kwargs):
        raise AssertionError("the read left the fast path")

    monkeypatch.setattr(_hydra, "yaml_config", refuse)
    monkeypatch.setattr(OmegaConf, "create", staticmethod(refuse))


@pytest.fixture
def fresh_codecs(monkeypatch):
    """The fast read's codecs, built in this test rather than taken from the
    cache an earlier read in the process filled (see the module docstring)."""
    monkeypatch.setattr(_hydra_yaml, "_codecs_cache", None)


# --- the codecs read and write as OmegaConf's tables do -----------------------


@needs_fast_read
def test_a_path_and_a_quoted_number_take_the_fast_path(
    tmp_path, monkeypatch, fresh_codecs
):
    """A Path (written with a pathlib tag only OmegaConf's loader
    constructs) and a string OmegaConf quotes because it reads as a number
    (``'1e3'``, quoted by OmegaConf's string representer, which PyYAML's
    would leave plain) read on the fast path, to what OmegaConf.load gives.
    Codecs built from PyYAML's own tables instead of OmegaConf's would send
    both to OmegaConf."""
    tree = {
        "hydra": {
            "job": {"num": 3},
            "runtime": {"cwd": Path("/tmp"), "choices": {"sci": "1e3"}},
        }
    }
    path = _write(tmp_path, _hydra_text(tree))
    assert "'1e3'" in path.read_text(encoding="utf-8")
    expected = OmegaConf.to_container(_hydra.load_yaml(path))

    _forbid_omegaconf(monkeypatch)
    assert load_hydra_record(path) == expected
    assert expected["hydra"]["runtime"]["cwd"] == Path("/tmp")
    assert read_hydra_job(path) == (3, {"sci": "1e3"})


@needs_fast_read
def test_a_value_only_omegaconfs_loader_reads_as_a_float_reads_as_it_does(
    tmp_path, fresh_codecs
):
    """OmegaConf writes the string ``1._5e3`` unquoted (Python cannot parse
    it as a float) and its loader, whose float pattern is wider than
    PyYAML's, reads it back as 1500.0. A fast read that resolved scalars
    with PyYAML's patterns would read the string and write it back
    unchanged, so take it; it must give what OmegaConf.load gives."""
    path = _write(tmp_path, _hydra_text({"hydra": {"job": {"num": 3}}, "x": "1._5e3"}))
    assert "x: 1._5e3\n" in path.read_text(encoding="utf-8")
    assert _hydra.load_yaml(path).x == 1500.0
    assert load_hydra_record(path)["x"] == 1500.0


class _Color(enum.Enum):
    RED = 1


@needs_fast_read
def test_tables_a_library_grows_are_followed_on_the_fast_path(
    tmp_path, monkeypatch, fresh_codecs
):
    """A library may add to the PyYAML tables OmegaConf's loader and dumper
    start from: a tag it reads (a multi-constructor on yaml.SafeLoader) and
    writes (a multi-representer on yaml.Dumper), and an implicit resolver on
    yaml.Dumper (as ``yaml.add_implicit_resolver`` adds one), which makes
    OmegaConf quote a string it matches. A file so written reads on the fast
    path, as OmegaConf.load reads it: the codecs carry those tables too."""
    multi_constructors = {
        **yaml.SafeLoader.yaml_multi_constructors,
        "!color": lambda loader, suffix, node: _Color[loader.construct_scalar(node)],
    }
    # Quoted: the two emitters write a tagged plain scalar differently.
    multi_representers = {
        **yaml.Dumper.yaml_multi_representers,
        _Color: lambda dumper, member: dumper.represent_scalar(
            "!color", member.name, style="'"
        ),
    }
    resolvers = {k: list(v) for k, v in yaml.Dumper.yaml_implicit_resolvers.items()}
    resolvers.setdefault("v", []).append(
        ("tag:example,2026:version", re.compile(r"^v\d+$"))
    )
    monkeypatch.setattr(yaml.SafeLoader, "yaml_multi_constructors", multi_constructors)
    monkeypatch.setattr(yaml.Dumper, "yaml_multi_representers", multi_representers)
    monkeypatch.setattr(yaml.Dumper, "yaml_implicit_resolvers", resolvers)
    tree = {
        "hydra": {
            "job": {"num": 3},
            "palette": _Color.RED,
            "runtime": {"choices": {"model": "v2"}},
        }
    }
    path = _write(tmp_path, _omegaconf_dump(tree))
    text = path.read_text(encoding="utf-8")
    assert "palette: !color 'RED'" in text and "model: 'v2'" in text
    expected = OmegaConf.to_container(_hydra.load_yaml(path))
    assert expected == tree

    _forbid_omegaconf(monkeypatch)
    assert load_hydra_record(path) == expected
    assert read_hydra_job(path) == (3, {"model": "v2"})


@needs_fast_read
def test_the_codecs_are_built_once_while_what_they_are_built_from_holds(
    fresh_codecs,
):
    """Building the codecs makes two classes; a reload of a large sweep reads
    a hydra.yaml per cell, so they are built once and reused until something
    they are built from changes."""
    first = _hydra_yaml._plain_codecs()
    assert first is not None
    assert _hydra_yaml._plain_codecs() is first
    assert _hydra_yaml._plain_codecs() is first


@needs_fast_read
def test_a_resolver_added_in_place_after_the_codecs_were_built_is_followed(
    tmp_path, monkeypatch, fresh_codecs
):
    """``add_implicit_resolver`` on a class that already has its own table
    appends to that table's lists in place, as a library's second resolver
    does. The codecs, built before, must see it, as OmegaConf.load (which
    builds its loader on every load) does: a choice the new resolver reads as
    null is null in the reload too."""
    # SafeLoader's own copy of its table, so the in-place change below is
    # undone with it.
    monkeypatch.setattr(
        yaml.SafeLoader,
        "yaml_implicit_resolvers",
        {k: list(v) for k, v in yaml.SafeLoader.yaml_implicit_resolvers.items()},
    )
    tree = {"hydra": {"job": {"num": 3}, "runtime": {"choices": {"db": "nada"}}}}
    path = _write(tmp_path, _hydra_text(tree))
    assert read_hydra_job(path) == (3, {"db": "nada"})  # builds the codecs

    assert "n" in yaml.SafeLoader.yaml_implicit_resolvers  # so it appends in place
    yaml.SafeLoader.add_implicit_resolver(
        "tag:yaml.org,2002:null", re.compile("^nada$"), ["n"]
    )
    assert _hydra.load_yaml(path).hydra.runtime.choices.db is None
    assert read_hydra_job(path) == (3, {"db": None})


# --- what takes the fast path, and what steps aside -----------------------------


@needs_fast_read
@pytest.mark.parametrize(
    "tree",
    [
        # OmegaConf's emitter writes an empty key as `? ''`, libyaml's as `''`.
        {"hydra": {"job": {"num": 1}}, "": 2},
        # libyaml's emitter writes a key over 128 bytes as `? key`.
        {"hydra": {"job": {"num": 1}}, "\xe9" * 130: 2},
    ],
    ids=["empty key", "long key"],
)
def test_a_complex_key_only_one_emitter_writes_takes_the_fast_path(
    tree, tmp_path, monkeypatch
):
    """Where libyaml's emitter and OmegaConf's write a key differently (one
    of them as a complex key, ``? ``), the file is checked against
    OmegaConf's emitter too, whichever of the two texts holds the ``? ``,
    and takes the fast path; neither text here holds an escape, the other
    reason to try OmegaConf's emitter."""
    path = _write(tmp_path, _hydra_text(tree))
    assert "\\" not in path.read_text(encoding="utf-8")

    _forbid_omegaconf(monkeypatch)
    assert load_hydra_record(path) == tree
    assert read_hydra_job(path) == (1, None)


@needs_fast_read
def test_a_null_runtime_is_read_on_the_fast_path(tmp_path, monkeypatch):
    """``runtime: null`` means no choices, read from the parsed tree without
    building a config from it."""
    path = _write(
        tmp_path, _hydra_text({"hydra": {"job": {"num": 2}, "runtime": None}})
    )

    _forbid_omegaconf(monkeypatch)
    assert read_hydra_job(path) == (2, None)


@needs_fast_read
@pytest.mark.parametrize("kind", ["mapping", "sequence"])
def test_nesting_is_taken_on_the_fast_path_down_to_its_limit(kind):
    """OmegaConf.create recurses per level, and overflows at a depth that
    depends on the recursion limit, so the fast read takes a container
    nested at most ``_MAX_PLAIN_DEPTH`` levels below the top, and leaves a
    deeper one to OmegaConf, for mappings and sequences alike."""

    def nested(depth: int) -> dict:
        node = "x"
        for _ in range(depth):
            node = {"k": node} if kind == "mapping" else [node]
        # The innermost container sits `depth` levels below the top mapping.
        return {"hydra": {"job": {"num": 0}}, "deep": node}

    limit = _hydra_yaml._MAX_PLAIN_DEPTH
    at_limit, past = nested(limit), nested(limit + 1)
    assert _hydra_yaml._parse_plain(_hydra_text(at_limit).encode()) == at_limit
    assert _hydra_yaml._parse_plain(_hydra_text(past).encode()) is None


@needs_fast_read
@pytest.mark.parametrize(
    "module, name",
    [
        ("omegaconf", "DictKeyType"),
        ("omegaconf._utils", "is_primitive_type_annotation"),
    ],
)
def test_the_fast_read_steps_aside_if_omegaconfs_type_helpers_move(
    monkeypatch, module, name
):
    """The check that OmegaConf.create would accept the parsed tree asks
    OmegaConf which key and leaf types it takes. Without those helpers it
    cannot check, so the file goes to OmegaConf.load instead of being
    taken unchecked."""
    data = _hydra_text({"hydra": {"job": {"num": 1}}}).encode()
    assert _hydra_yaml._parse_plain(data) is not None
    monkeypatch.delattr(importlib.import_module(module), name)
    assert _hydra_yaml._parse_plain(data) is None


class _Stamping:
    """A mixin a library might put in yaml.SafeLoader's bases: it changes
    what OmegaConf.load gives, which subclasses yaml.SafeLoader, and not
    what the plain loader gives, which does not."""

    def construct_document(self, node):
        data = super().construct_document(node)
        if isinstance(data, dict):
            data["stamped"] = True
        return data


def _stranger_init(self, stream):
    yaml.loader.SafeLoader.__init__(self, stream)


_PYYAML_BASES = yaml.loader.SafeLoader.__bases__
_SAFE_LOADERS = {
    "another base": ((_Stamping, *_PYYAML_BASES), yaml.loader.SafeLoader.__init__),
    "an __init__ that is not a function": (
        _PYYAML_BASES,
        functools.partialmethod(yaml.loader.SafeLoader.__init__),
    ),
    "an __init__ from elsewhere": (_PYYAML_BASES, _stranger_init),
}


@needs_fast_read
@pytest.mark.parametrize("case", sorted(_SAFE_LOADERS))
def test_a_safe_loader_that_is_not_pyyamls_sends_files_to_omegaconf(
    case, tmp_path, monkeypatch, fresh_codecs
):
    """OmegaConf's loader subclasses yaml.SafeLoader and the plain loader does
    not, so a yaml.SafeLoader other than PyYAML's own (other bases, or an
    ``__init__`` that is not PyYAML's function) changes OmegaConf.load alone:
    the fast read must step aside, and the read give what OmegaConf.load
    gives."""
    bases, init = _SAFE_LOADERS[case]
    path = _write(tmp_path, _hydra_text({"hydra": {"job": {"num": 3}}}))
    monkeypatch.setattr(
        yaml, "SafeLoader", type("SafeLoader", bases, {"__init__": init})
    )

    assert _hydra_yaml._plain_codecs() is None
    record = load_hydra_record(path)
    assert OmegaConf.to_container(record) == OmegaConf.to_container(
        _hydra.load_yaml(path)
    )
    if case == "another base":
        assert record["stamped"] is True


@needs_fast_read
def test_a_file_is_decoded_as_utf8_whatever_the_locale(tmp_path, monkeypatch):
    """OmegaConf.load reads a file as UTF-8. Where the locale's encoding is
    another (cp1252 on Windows, before Python 3.15 made UTF-8 the default),
    a decode that took the locale's would read ``été`` as ``Ã©tÃ©`` and
    write that back unchanged, so take it, mangled. The locale is stood in
    for by the encoding an unnamed one defaults to."""
    tree = {"hydra": {"job": {"num": 1}, "runtime": {"choices": {"db": "\xe9t\xe9"}}}}
    path = _write(tmp_path, _hydra_text(tree))
    real = io.TextIOWrapper

    def cp1252_locale(buffer, encoding=None, *args, **kwargs):
        return real(buffer, encoding or "cp1252", *args, **kwargs)

    with monkeypatch.context() as patched:
        patched.setattr(io, "TextIOWrapper", cp1252_locale)
        record = load_hydra_record(path)
    assert record == tree


def test_the_error_for_a_missing_job_number_names_the_file_and_its_cause(tmp_path):
    """The error names the file and the type of the error the job number
    raised, which is what a caller that prints it shows of the cause."""
    path = _write(tmp_path, "hydra:\n  job:\n    num: ???\n")
    with pytest.raises(YamlReadError) as raised:
        read_hydra_job(path)
    assert str(path) in str(raised.value)
    assert "(MissingMandatoryValue: " in str(raised.value)


# --- the run a job names ------------------------------------------------------


@pytest.mark.parametrize(
    "stamp, expected",
    [
        ("r1", "r1"),
        ("", None),
        ("???", None),
        ("${run}", None),
        ("x${run}", None),
        (7, None),
        (None, None),
    ],
)
@pytest.mark.parametrize("read", ["parsed tree", "config"])
def test_the_run_stamp_is_a_plain_id_as_written(stamp, expected, read):
    """``run()`` writes a plain, non-empty id: an empty value, ``???``, an
    interpolation or a non-string names no run, on both read paths (the
    parsed tree, and the config `load_hydra_record` gives when the fast
    read steps aside), and an interpolation is not resolved to name one."""
    job = {} if stamp is None else {"mushin_run_id": stamp}
    tree = {"run": "r9", "hydra": {"job": job}}
    record = tree if read == "parsed tree" else OmegaConf.create(tree)
    assert hydra_run_stamp(record) == expected


# --- zen ------------------------------------------------------------------------


def _take(x):
    return x


def _sum(x, y=10):
    return x + y


class _Doubler:
    def __call__(self, x):
        return 2 * x


@pytest.mark.parametrize(
    "func, params",
    [(functools.partial(_sum, y=5), "x, y"), (_Doubler(), "x")],
    ids=["partial", "instance"],
)
def test_the_repr_of_a_callable_without_a_name_is_hydra_zens(func, params):
    """A callable with no ``__name__`` (a partial, an instance) is shown by
    its repr, as hydra-zen's ``zen`` shows it."""
    assert repr(zen(func)) == f"zen[{func!r}({params})](cfg, /)"
    assert repr(zen(func)) == repr(hydra_zen.zen(func))


@pytest.mark.parametrize(
    "cfg",
    [lambda: OmegaConf.create([1, 2]), lambda: "- 1\n- 2\n"],
    ids=["list", "yaml"],
)
def test_a_list_config_is_refused_as_hydra_zen_refuses_it(cfg):
    """A config that is a list (a ListConfig, or YAML text of one) is not a
    mapping of fields: the call and validate() refuse it with hydra-zen's
    message, which names what was given."""

    def message(wrapper, use, error):
        wrapped = wrapper(_take)
        with pytest.raises(error) as raised:
            (wrapped if use == "call" else wrapped.validate)(cfg())
        return str(raised.value)

    for use in ("call", "validate"):
        ours = message(zen, use, ConfigValidationError)
        assert ours == message(hydra_zen.zen, use, HydraZenValidationError)
        assert ours.endswith("Got [1, 2]")


@dataclasses.dataclass
class _Built:
    _target_: str = "builtins.dict"
    a: int = 1


@pytest.mark.parametrize("default", [_Built(), _Built], ids=["instance", "class"])
def test_a_dataclass_default_is_instantiated_as_hydra_zen_does(default):
    """A parameter whose default is a dataclass config, for a field the
    config lacks, gets that config instantiated, as hydra-zen's ``zen``
    gives it."""

    def task(x=default):
        return x

    assert zen(task)({}) == hydra_zen.zen(task)({}) == {"a": 1}


def test_a_zen_made_directly_resolves_the_config_in_place_by_default():
    """``Zen(func)`` without options resolves the config's interpolations in
    place before the call, as ``zen(func)`` does: ``run()`` relies on it."""
    wrapped = Zen(_take)
    assert wrapped.resolve_pre_call is True
    cfg = OmegaConf.create({"y": 1, "x": "${y}"})
    assert wrapped(cfg) == 1
    assert not OmegaConf.is_interpolation(cfg, "x")


def test_zen_without_a_function_makes_wrappers_with_its_options():
    """``zen(pre_call=..., resolve_pre_call=...)`` is a wrapper that makes a
    `Zen` with those options, as ``run(task_fn_wrapper=...)`` takes it."""
    seen = []
    wrapped = zen(pre_call=seen.append, resolve_pre_call=False)(_take)
    assert wrapped.resolve_pre_call is False
    cfg = OmegaConf.create({"x": 1})
    assert wrapped(cfg) == 1
    assert seen == [cfg]


@pytest.mark.parametrize("hydra_zen_wrapper", ["imported", "not imported"])
def test_validate_passes_over_a_pre_call_that_is_not_a_zen(
    hydra_zen_wrapper, monkeypatch
):
    """validate() validates each pre_call that is a `Zen` (mushin's or
    hydra-zen's) and passes over any other, calling nothing; hydra-zen's is
    looked up only if its module is loaded."""
    if hydra_zen_wrapper == "imported":
        importlib.import_module("hydra_zen.wrapper")
    else:
        monkeypatch.delitem(sys.modules, "hydra_zen.wrapper", raising=False)
    seen = []
    assert zen(_take, pre_call=seen.append).validate({"x": 1}) is None
    assert seen == []


def test_without_hydra_zens_errors_loaded_the_error_is_mushins_alone(monkeypatch):
    """With hydra-zen's errors module not loaded, the validation error is
    mushin's own class, carrying its message. In process, beside the
    subprocess test in tests/test_zen.py, so a mutation run judges it."""
    monkeypatch.delitem(sys.modules, "hydra_zen.errors", raising=False)
    error = _zen.validation_error("boom")
    assert type(error) is ConfigValidationError
    assert str(error) == "boom"


def test_a_hydra_zen_without_the_markers_leaves_a_value_alone(monkeypatch):
    """The markers are looked up on whatever ``hydra_zen`` module is loaded,
    so one that has none (a release that drops them) changes nothing and
    warns of nothing."""
    monkeypatch.setitem(sys.modules, "hydra_zen", types.ModuleType("hydra_zen"))
    value = mushin.multirun([1, 2])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert as_mushin_marker("lr", value) is value


def test_the_deprecation_names_the_first_frame_outside_mushin(monkeypatch):
    """The DeprecationWarning for hydra-zen's marker is attributed to the
    first frame outside mushin's package, however many of mushin's frames
    lie between: Python shows one by default only when it is attributed to
    the user's ``__main__``.

    The frame expected is read off the stack at the ``warnings.warn`` call,
    not assumed to be this test's: in a mutation run, mutmut's trampoline
    (outside the package) calls each function, so it is the first frame
    outside, and a warning attributed to this file would be wrong there
    (tests/_mutation_run.py)."""
    package = os.path.dirname(os.path.abspath(_zen.__file__)) + os.sep
    real_warn = warnings.warn
    stacks = []

    def recording_warn(message, category=None, stacklevel=1, **kwargs):
        frame, stack = sys._getframe(1), []
        while frame is not None:
            stack.append((frame.f_code.co_filename, frame.f_lineno))
            frame = frame.f_back
        stacks.append(stack)
        # One frame more than the caller asked for: this one.
        real_warn(message, category, stacklevel=stacklevel + 1, **kwargs)

    monkeypatch.setattr(warnings, "warn", recording_warn)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        swept = as_mushin_marker("lr", hydra_zen.multirun([1, 2]))
    assert type(swept) is mushin.multirun and swept == [1, 2]
    ((record,), (stack,)) = caught, stacks
    assert record.category is DeprecationWarning
    outside = [frame for frame in stack if not frame[0].startswith(package)]
    assert stack[0][0].startswith(package)  # warn's caller is mushin's
    assert (record.filename, record.lineno) == outside[0]  # location read off the stack
    if not calls_are_trampolined():
        assert (record.filename, record.lineno) == (__file__, line)
