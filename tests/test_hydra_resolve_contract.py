# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Behaviours of `mushin._hydra` that no other test pinned: how
`instantiate` builds a config (a dataclass's, under Hydra 1.4's execution
whitelist), how a job's config is resolved in place (`resolve_in_place`), what
``run()`` reads of a task wrapper and a ``version_base`` (`zen_resolves`,
`_is_hydra_zens_not_set`), the placeholders `sweep_dir` resolves a sweep's dir
against (`_swept_keys`, `_shape`, `_place_mark`, `_take_out`, `_keys_read`,
`_reads_a_node_alone`, `_unset_keys`), and the checks a YAML file of a sweep
passes before OmegaConf reads it (`check_yaml_nesting`, `_not_a_container`,
`yaml_config`).

Each test runs the helper in this process. Where a behaviour belongs to an upstream release other than the locked
one (Hydra 1.4's whitelist, OmegaConf 2.4's ``TupleConfig``, a PyYAML without
libyaml), the test stands that release's side in, so that the suite on the
locked versions still judges mushin's.
"""

from __future__ import annotations

import dataclasses
import locale
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import yaml
from omegaconf import OmegaConf

from mushin import _hydra
from mushin._hydra import YAML_MAX_NESTING, YamlReadError, check_yaml_nesting

# --- instantiate ----------------------------------------------------------------


class _Built:
    """A target `instantiate` builds: it keeps what it was called with."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs


@dataclasses.dataclass
class _BuiltConfig:
    _target_: str = f"{__name__}._Built"
    value: object = None


def test_instantiate_builds_a_dataclass_config_holding_an_object_with_its_arguments():
    """A dataclass config (an instance, as ``builds`` makes, or the type)
    may hold any object, as hydra-zen's ``instantiate`` allowed (Hydra 1.4
    refuses one by default: hydra-zen#911), and the call's positional and
    keyword arguments reach the target as Hydra passes them."""
    held = object()
    built = _hydra.instantiate(_BuiltConfig(value=held), 1, 2, extra=3)
    assert built.args == (1, 2)
    assert built.kwargs == {"value": held, "extra": 3}
    assert _hydra.instantiate(_BuiltConfig).kwargs == {"value": None}


@pytest.fixture()
def hydra_instantiate(monkeypatch):
    """Hydra's ``instantiate`` replaced by a recorder: each call's config and
    keyword arguments, in a list this returns. A whitelist reaches Hydra as
    a keyword (``_execution_whitelist_``), which Hydra 1.3 would hand the
    target, so the tests that stand Hydra 1.4 in read the call instead."""
    import hydra.utils

    calls: list[tuple[Any, dict[str, Any]]] = []

    def record(config: Any, *args: Any, **kwargs: Any) -> None:
        calls.append((config, kwargs))

    monkeypatch.setattr(hydra.utils, "instantiate", record)
    return calls


def test_instantiate_hands_hydra_a_structured_config_allowing_objects(
    hydra_instantiate,
):
    """mushin builds the structured config of a dataclass itself, allowing
    objects in it, rather than leaving it to Hydra: Hydra 1.3 allows them
    where it builds one, Hydra 1.4 does not."""
    held = object()
    _hydra.instantiate(_BuiltConfig(value=held))
    ((config, _),) = hydra_instantiate
    assert OmegaConf.is_config(config)
    assert config.value is held


@pytest.mark.parametrize("container", ["list", "dict"])
def test_instantiate_hands_hydra_a_plain_container_allowing_objects(
    hydra_instantiate, container
):
    """A plain list or dict is built into a config allowing objects, as Hydra
    1.3 built one and Hydra 1.4 does not: a task's default holding a function
    reached the task on 1.3 and failed on 1.4 (`Zen` instantiates each
    field a task takes, its defaults included)."""
    held = object()
    _hydra.instantiate([1, held] if container == "list" else {"a": [held]})
    ((config, _),) = hydra_instantiate
    assert OmegaConf.is_config(config)
    assert (config[1] if container == "list" else config.a[0]) is held


#: What stands in for Hydra 1.4's ``hydra.utils.UNSAFE_DISABLE_EXECUTION_CHECKS``.
_UNCHECKED = object()

#: A whitelist a caller gives `instantiate`.
_GIVEN = {"_execution_whitelist_": ["a.*"]}


@pytest.mark.parametrize(
    "has_whitelists, active, given, passed",
    [
        # Hydra 1.4, no whitelist active and none given: the config is the
        # caller's code, as hydra-zen treats it, so the checks are off.
        (True, False, {}, {"_execution_whitelist_": _UNCHECKED}),
        # A whitelist the caller made active decides.
        (True, True, {}, {}),
        # A whitelist given to the call is passed on as given.
        (True, False, _GIVEN, _GIVEN),
        (True, True, _GIVEN, _GIVEN),
        # Hydra 1.3 has no whitelist, and no switch to turn its checks off.
        (False, False, {}, {}),
    ],
    ids=["none", "active", "given", "given and active", "Hydra 1.3"],
)
def test_instantiate_turns_hydras_checks_off_only_under_no_whitelist(
    monkeypatch, hydra_instantiate, has_whitelists, active, given, passed
):
    """On a Hydra with an execution whitelist (1.4), `instantiate` passes
    Hydra's own switch that turns the checks off only where no whitelist is
    active and the call gives none; otherwise Hydra is called with what the
    call gave. The installed Hydra is stood in for: its switch, and whether
    a whitelist is active."""
    import hydra.utils

    if has_whitelists:
        monkeypatch.setattr(
            hydra.utils, "UNSAFE_DISABLE_EXECUTION_CHECKS", _UNCHECKED, raising=False
        )
    else:
        monkeypatch.delattr(
            hydra.utils, "UNSAFE_DISABLE_EXECUTION_CHECKS", raising=False
        )
    monkeypatch.setattr(_hydra, "_execution_whitelist_active", lambda: active)
    _hydra.instantiate({"_target_": f"{__name__}._Built"}, **given)
    ((_, kwargs),) = hydra_instantiate
    assert kwargs == passed


# --- what run() reads of a task wrapper and a version_base ------------------------


def test_run_reads_whether_hydra_zens_zen_resolves_the_config():
    """A caller may pass hydra-zen's ``zen`` as ``task_fn_wrapper`` (and a
    runner pickled by an earlier mushin holds one): whether it resolves the
    job's config before the task reads it is its private ``_resolve``."""
    import hydra_zen  # a core dependency: imported, never skipped

    def task(x):
        return x

    assert _hydra.zen_resolves(hydra_zen.zen(task)) is True
    assert _hydra.zen_resolves(hydra_zen.zen(task, resolve_pre_call=False)) is False


def test_no_value_is_hydra_zens_not_set_where_hydra_zen_defines_none(monkeypatch):
    """hydra-zen's ``_NotSet`` is looked up, not imported: where its launch
    module was never imported, or lacks the name, nothing (None included) is
    taken for it, and a ``version_base`` is passed on as given."""
    monkeypatch.delitem(sys.modules, "hydra_zen._launch", raising=False)
    assert _hydra._is_hydra_zens_not_set(None) is False
    monkeypatch.setitem(
        sys.modules, "hydra_zen._launch", types.ModuleType("hydra_zen._launch")
    )
    assert _hydra._is_hydra_zens_not_set(None) is False
    assert _hydra.resolve_version_base("1.2") == "1.2"


# --- resolving a job's config in place ----------------------------------------------


def _resolved(resolve, config: Any) -> Any:
    """``config`` after ``resolve`` resolved it, unresolved where it left an
    interpolation; or the type of the error it raised."""
    cfg = OmegaConf.create(config)
    try:
        resolve(cfg)
    except Exception as e:  # noqa: BLE001 - the error is the outcome
        return type(e)
    return OmegaConf.to_container(cfg, resolve=False)


@pytest.mark.parametrize(
    "config",
    [
        # A node interpolation before the node it names, which holds one.
        {"copy": "${model}", "model": {"lr": "${base}", "lrs": ["${base}"]}, "base": 1},
        # A value interpolating a missing one, with values after it.
        {"a": "???", "b": "${a}", "c": "${x}", "x": 1},
    ],
    ids=["a node", "a missing value"],
)
def test_resolve_in_place_leaves_a_config_as_omegaconfs_resolve_does(config):
    """Without escaped interpolations (where `resolve_in_place` departs from
    it on purpose), a config is left as ``OmegaConf.resolve`` leaves it: a
    node interpolation copied in resolved, wherever the node it names sits;
    a value interpolating a missing one left missing (OmegaConf 2.2 and 2.3)
    or refused (2.4.1), and every value after it resolved still."""
    assert _resolved(_hydra.resolve_in_place, config) == _resolved(
        OmegaConf.resolve, config
    )


def _leaf_reads(cfg: Any) -> dict:
    """What reading each leaf of ``cfg`` gives, by its path: its value and
    type, or the type of the error the read raises."""
    reads: dict = {}

    def walk(node: Any, path: tuple) -> None:
        keys = list(node.keys()) if OmegaConf.is_dict(node) else range(len(node))
        for key in keys:
            try:
                value = node[key]
            except Exception as e:  # noqa: BLE001 - the error is the outcome
                reads[(*path, key)] = type(e)
                continue
            if OmegaConf.is_config(value):
                walk(value, (*path, key))
            else:
                reads[(*path, key)] = (value, type(value) is str)

    walk(cfg, ())
    return reads


@pytest.mark.parametrize("env", ["???", "\\???", "x"])
def test_resolve_in_place_leaves_a_value_resolving_to_the_marker_as_read(
    monkeypatch, env
):
    """A value that resolves to the text ``'???'`` (an ``${oc.env:...}``
    whose variable holds it), and each value that reads it, reads after
    `resolve_in_place` as OmegaConf's lazy read gives it, the read a plain
    Hydra task makes: the string on OmegaConf 2.3; on 2.4.1, which reads any
    value that resolves to ``'???'`` as missing, the call raises that read's
    error, as ``OmegaConf.resolve`` does there. 2.4.1's escape (``\\???``)
    reads back as the string it gives there.

    Regression: unreleased (invariant audit, H4): the resolved ``'???'``
    was written back as OmegaConf's marker of a missing value, so on 2.3
    every read of it raised MissingMandatoryValue, and every cell of a sweep
    whose config held it failed where a plain Hydra task got the string."""
    monkeypatch.setenv("MUSHIN_TEST_NOTE", env)
    config = {
        "note": "${oc.env:MUSHIN_TEST_NOTE}",
        "copy": "${note}",
        "pre": "pre${note}",
        "items": ["${oc.env:MUSHIN_TEST_NOTE}", 1],
        "node": {"k": "${oc.env:MUSHIN_TEST_NOTE}"},
    }
    lazy = _leaf_reads(OmegaConf.create(config))
    failed = {read for read in lazy.values() if isinstance(read, type)}
    cfg = OmegaConf.create(config)
    if failed:
        with pytest.raises(tuple(failed)):
            _hydra.resolve_in_place(cfg)
        return
    _hydra.resolve_in_place(cfg)
    assert _leaf_reads(cfg) == lazy
    # Resolved once: nothing reads the environment again.
    monkeypatch.setenv("MUSHIN_TEST_NOTE", "changed")
    assert _leaf_reads(cfg) == lazy


@pytest.mark.parametrize("text", ["???", "${a}", "\\${a}", "a\\${a}", "x"])
def test_config_text_reads_back_as_the_text(text):
    """`as_config_text` writes a string so that OmegaConf reads it back as
    that string: one holding ``${`` escaped, ``'???'`` as text this
    OmegaConf reads as the string, not as its marker of a missing value."""
    cfg = OmegaConf.create({"v": _hydra.as_config_text(text), "a": 1})
    assert not OmegaConf.is_missing(cfg, "v")
    assert cfg.v == text


class _TupleConfigLike:
    """Stands in for OmegaConf 2.4's ``TupleConfig``: it refuses item
    assignment, and its own ``OmegaConf.resolve`` writes a resolved element
    back through ``_set_item_for_resolution``."""

    def __init__(self) -> None:
        self.written: list[tuple[Any, Any]] = []

    def __setitem__(self, key: Any, value: Any) -> None:
        raise TypeError("a TupleConfig refuses item assignment")

    def _set_item_for_resolution(self, key: Any, value: Any) -> None:
        self.written.append((key, value))


def test_a_resolved_value_is_written_back_as_the_nodes_own_resolve_writes_it():
    """A node with OmegaConf 2.4's setter for resolution (a ``TupleConfig``)
    gets each resolved value through it, at its key; any other node by item
    assignment."""
    node = _TupleConfigLike()
    _hydra._set_resolved(node, 1, "value")
    assert node.written == [(1, "value")]
    cfg = OmegaConf.create({"a": "${b}", "b": 2})
    _hydra._set_resolved(cfg, "a", 2)
    assert OmegaConf.to_container(cfg, resolve=False) == {"a": 2, "b": 2}


# --- the placeholders a sweep's dir is resolved against --------------------------


class _Groups:
    """Stands in for `names_group` bound to a run, which `_swept_keys` asks
    whether a swept name is a config group: each of ``groups`` is one, any
    other name is not."""

    def __init__(self, *groups: str) -> None:
        self.groups = groups

    def __call__(self, name: str) -> bool:
        return name in self.groups


def test_a_swept_group_marks_its_choice_and_the_node_its_package_names():
    """Each swept config group marks its ``hydra.runtime.choices`` entry and
    the node it fills: its package (``model@net``), else its path, dotted
    (``opt/sched``); a group placed in the root (``@_global_``) fills no node
    of its own, and the overrides after it are read still. A swept parameter
    marks its key. Each node is shaped as its default."""
    from hydra.core.override_parser.overrides_parser import OverridesParser

    swept = OverridesParser.create().parse_overrides(
        ["db@_global_=a,b", "model@net=a,b", "opt/sched=a,b", "lr=1,2"]
    )
    cfg = OmegaConf.create(
        {"net": {"width": 1}, "opt": {"sched": {"gamma": 0.5}}, "lr": 0.1}
    )
    assert _hydra._swept_keys(cfg, swept, _Groups("db", "model", "opt/sched")) == [
        ("hydra.runtime.choices.db", None),
        ("hydra.runtime.choices.model", None),
        ("net", {"width": None}),
        ("hydra.runtime.choices.opt/sched", None),
        ("opt.sched", {"gamma": None}),
        ("lr", None),
    ]


def test_a_shape_follows_an_interpolated_node_but_not_around_a_cycle():
    """A field interpolating another node is shaped as that node, and nodes
    interpolating each other in a cycle (``a: {b: ${d}}``, ``d: {e: ${a}}``)
    are followed once round: the node the cycle comes back to is one mark."""
    cfg = OmegaConf.create({"a": {"b": "${d}", "c": 1}, "d": {"e": "${a}"}})
    assert _hydra._shape(cfg.a) == {"b": {"e": None}, "c": None}


def test_a_shape_calls_no_resolver_and_keeps_a_field_that_cannot_resolve():
    """A field calling a resolver is one mark, and the resolver is not
    called (a clock, a counter, or a resolver making the dir it names is
    read once, when the dir is); a field that cannot resolve is one mark,
    beside the rest of its node."""
    calls = []
    OmegaConf.register_new_resolver(
        "mushin_test_counted", lambda: calls.append(1) or "x"
    )
    try:
        cfg = OmegaConf.create(
            {
                "opt": {
                    "lr": 1,
                    "stamp": "${mushin_test_counted:}",
                    "named": "${x}${mushin_test_counted:}",
                    "gone": "${nowhere}",
                    "sub": {"k": 1},
                },
                "x": "y",
            }
        )
        shape = _hydra._shape(cfg.opt)
    finally:
        OmegaConf.clear_resolver("mushin_test_counted")
    assert shape == {
        "lr": None,
        "stamp": None,
        "named": None,
        "gone": None,
        "sub": {"k": None},
    }
    assert calls == []


@dataclasses.dataclass
class _Opt:
    name: str = "adam"
    nickname: str | None = "a"


@dataclasses.dataclass
class _Rated:
    lr: float = 0.1


def _config(**fields: Any) -> Any:
    """A structured config of ``fields``: name to (type, default factory)."""
    made = dataclasses.make_dataclass(
        "Config",
        [
            (name, kind, dataclasses.field(default_factory=factory))
            for name, (kind, factory) in fields.items()
        ],
    )
    return OmegaConf.structured(made)


_DECODED = "${oc.decode:'M'}"


@pytest.mark.parametrize(
    "make, key, shape, placed",
    [
        (lambda: OmegaConf.create({"lr": 0.1}), "lr", None, {"lr": "M"}),
        (lambda: OmegaConf.create({"a": 1}), "new", None, {"a": 1, "new": "M"}),
        (lambda: OmegaConf.structured(_Rated), "lr", None, {"lr": _DECODED}),
        (
            lambda: _config(opts=(dict[str, _Opt], lambda: {"a": _Opt()})),
            "opts.a",
            {"name": None, "nickname": None},
            {"opts": {"a": {"name": "M", "nickname": "M"}}},
        ),
        (
            lambda: _config(opts=(list[_Opt], lambda: [_Opt()])),
            "opts.0",
            {"name": None, "nickname": None},
            {"opts": [{"name": "M", "nickname": "M"}]},
        ),
    ],
    ids=[
        "a key",
        "a key added",
        "a float",
        "a Dict[str, Opt] entry",
        "a List[Opt] entry",
    ],
)
def test_a_mark_is_text_wherever_the_node_takes_text(make, key, shape, placed):
    """`_place_mark` writes the mark as text where the node takes it: an
    untyped key (added where the config lacks it), and each field of an
    entry its parent types (a ``Dict[str, Opt]``'s, a ``List[Opt]``'s), into
    which the marks are merged, an Optional field included (which takes
    None too). Only a field that takes no text (``lr: float``) holds an
    interpolation of it (``oc.decode``), which reading fails on, naming the
    mark. Each counts as placed: `_place_mark` returns False."""
    cfg = make()
    assert _hydra._place_mark(cfg, key, shape, "M") is False
    assert OmegaConf.to_container(cfg, resolve=False) == placed


def test_a_node_taken_out_is_returned_with_its_dict_and_key_as_written():
    """`_take_out` deletes the node at a dotted key from the dict holding it
    and returns that dict, the key there and the node, an interpolation as
    its text; a key whose parent is a list is refused (deleting it would
    move the rest), naming the key, and the list is left as it was."""
    cfg = OmegaConf.create({"x": 5, "a": {"b": "${x}", "c": {"d": 1}}, "lst": [1, 2]})
    parent, last, node = _hydra._take_out(cfg, "a.b")
    assert (parent is cfg.a, last, node) == (True, "b", "${x}")
    parent, last, node = _hydra._take_out(cfg, "a.c.d")
    assert (parent is cfg.a.c, last, node) == (True, "d", 1)
    with pytest.raises(KeyError, match="lst.0"):
        _hydra._take_out(cfg, "lst.0")
    assert OmegaConf.to_container(cfg, resolve=False) == {
        "x": 5,
        "a": {"c": {}},
        "lst": [1, 2],
    }


@pytest.mark.parametrize(
    "text",
    [
        "${lr}/${oc.env:MUSHIN_TEST_UNSET,h}",
        "${oc.env:MUSHIN_TEST_UNSET,h}/${lr}",
        "${now:%Y}/${oc.select:lr,0}",
    ],
)
def test_a_dirs_read_is_found_beside_a_resolver_reading_no_path(text):
    """`_keys_read` names the swept key a dir reads by a path, whatever
    resolver reading no path (``oc.env``, ``now``) stands before or after
    the read."""
    assert _hydra._keys_read(text, ["lr", "wd"]) == ["lr"]


@pytest.mark.parametrize("text", ["${oc.select:posX,0}", "${oc.select:'posX',0}"])
def test_a_resolvers_path_argument_loses_only_its_quotes(text):
    """A resolver's path argument is read with its quotes stripped and
    nothing else: a key named ``posX`` is read as ``posX``."""
    assert _hydra._keys_read(text, ["posX", "pos"]) == ["posX"]


@pytest.mark.parametrize(
    "text, alone",
    [
        ("${sch}", True),
        ("${opt.sch}", True),
        ("${sch}_${oc.env:MUSHIN_TEST_UNSET,h}", False),
        ("${oc.env:MUSHIN_TEST_UNSET,h}", False),
        ("plain", False),
    ],
)
def test_a_value_reads_a_node_alone_only_through_interpolations_and_no_resolver(
    text, alone
):
    """A value reads a node alone where it holds an interpolation of a node
    and calls no resolver: one calling a resolver beside it, a resolver
    alone, or plain text does not."""
    assert _hydra._reads_a_node_alone(text) is alone


def test_an_unset_value_is_named_by_its_path_through_lists_too():
    """Each ``???`` under a key is named by its path: a dict's field
    dotted, a list's element by its index."""
    node = {"a": "???", "b": ["???", 1, {"c": "???"}], "d": {"e": "???", "f": 0}}
    assert list(_hydra._unset_keys(node, "hydra")) == [
        "hydra.a",
        "hydra.b[0]",
        "hydra.b[2].c",
        "hydra.d.e",
    ]


# --- checks a YAML file passes before OmegaConf reads it ----------------------


def _nested(depth: int, inner: str = "x") -> str:
    """``depth`` flow sequences, one in another, around ``inner``."""
    return "[" * depth + inner + "]" * depth


#: For a test of how libyaml reads a text: every CI leg's PyYAML has it
#: (tests/test_no_libyaml.py runs mushin without it).
needs_libyaml = pytest.mark.skipif(
    not hasattr(yaml, "CBaseLoader"), reason="this PyYAML has no libyaml"
)


def test_the_nesting_limit_is_a_depth_reached_not_a_count_of_containers():
    """A first document nested exactly `YAML_MAX_NESTING` deep passes and
    one level more is refused; many containers side by side pass however
    many they are, and a container closed before going deeper does not
    count towards the depth after it."""
    check_yaml_nesting(_nested(YAML_MAX_NESTING), "x.yaml")
    with pytest.raises(RecursionError, match="x.yaml"):
        check_yaml_nesting(_nested(YAML_MAX_NESTING + 1), "x.yaml")
    check_yaml_nesting("[" + ", ".join(["[]"] * 2 * YAML_MAX_NESTING) + "]", "x.yaml")
    deep = _nested(YAML_MAX_NESTING - 100, "[], " + _nested(101))
    with pytest.raises(RecursionError, match="x.yaml"):
        check_yaml_nesting(deep, "x.yaml")


@needs_libyaml
def test_the_nesting_check_reads_the_text_as_libyaml_does():
    """The check reads YAML as libyaml does, as OmegaConf 2.4.1's reader
    does: a tab after ``---``, where PyYAML's own parser stops, does not
    end the check before a document nested too deep."""
    with pytest.raises(RecursionError, match="x.yaml"):
        check_yaml_nesting("---\t" + _nested(YAML_MAX_NESTING + 1), "x.yaml")


def test_the_nesting_check_works_without_libyaml(monkeypatch):
    """With a PyYAML built without libyaml (no ``yaml.CBaseLoader``), the
    check parses in Python, with the same limit."""
    monkeypatch.delattr(yaml, "CBaseLoader", raising=False)
    check_yaml_nesting(_nested(YAML_MAX_NESTING), "x.yaml")
    with pytest.raises(RecursionError, match="x.yaml"):
        check_yaml_nesting(_nested(YAML_MAX_NESTING + 1), "x.yaml")


def test_a_file_too_deep_is_refused_the_same_whichever_limit_refuses_it():
    """A file past mushin's limit reads the same refusal whether mushin's
    count refused it or libyaml's own limit did first: libyaml 0.2.6
    (PyYAML 6.0.4) refuses 1,000 levels in flow style before yielding any
    event the count sees."""
    with pytest.raises(RecursionError) as counted:
        check_yaml_nesting(_nested(YAML_MAX_NESTING + 1), "x.yaml")
    with pytest.raises(RecursionError) as past_libyamls_limit:
        check_yaml_nesting(_nested(1_001), "x.yaml")
    assert str(past_libyamls_limit.value) == str(counted.value)


@pytest.mark.parametrize(
    "text, top",
    [
        # libyaml reads a scalar where PyYAML's own parser stops at the tab.
        pytest.param("---\t1", "scalar '1'", marks=needs_libyaml, id="libyaml's"),
        # libyaml refuses the unknown directive; PyYAML's own reads a scalar.
        pytest.param("%FOO bar\n--- 1", "scalar '1'", id="PyYAML's"),
        # libyaml reads a list, PyYAML's own a scalar starting with the BOM.
        pytest.param(
            "# c\n\ufeff- 1", "scalar '\\ufeff- 1'", id="PyYAML's, past a list"
        ),
        pytest.param("a: 1", None, id="a mapping"),
        pytest.param("- 1", None, id="a list"),
    ],
)
def test_a_top_either_parser_reads_as_a_scalar_is_no_container(text, top):
    """A top is refused where either of PyYAML's parsers, libyaml's
    (OmegaConf 2.4.1's) or its own (OmegaConf 2.3's), reads it as a scalar,
    whichever is asked first, the other failing or reading a container."""
    found = _hydra._not_a_container(text)
    if top is None:
        assert found is None
    else:
        assert found is not None
        assert top in found


def test_a_top_is_read_without_libyaml_too(monkeypatch):
    """With a PyYAML built without libyaml, the top is asked of PyYAML's own
    parser alone."""
    monkeypatch.delattr(yaml, "CBaseLoader", raising=False)
    assert "scalar '1'" in _hydra._not_a_container("1")
    assert _hydra._not_a_container("a: 1") is None


def test_a_file_is_read_as_utf8_whatever_the_locale():
    """A YAML file of a sweep is decoded as UTF-8, as ``OmegaConf.load``
    decodes one, not in the locale's encoding (ASCII under the C locale, an
    ANSI code page on Windows), which Python's UTF-8 mode would hide."""
    previous = locale.setlocale(locale.LC_CTYPE)
    try:
        locale.setlocale(locale.LC_CTYPE, "C")
    except locale.Error:
        pytest.skip("the C locale cannot be set here")
    try:
        cfg = _hydra.yaml_config("name: \u00e9t\u00e9\n".encode(), "x.yaml")
    finally:
        locale.setlocale(locale.LC_CTYPE, previous)
    assert cfg.name == "\u00e9t\u00e9"


def test_a_file_refused_says_where_and_why(tmp_path):
    """A file no config can be built from is refused naming it, and the
    error that refused it: the nesting check's names the file as well, and
    a decoding error is named by its type."""
    path = tmp_path / "runs" / "x.yaml"
    path.parent.mkdir()
    path.write_text("a: " + _nested(YAML_MAX_NESTING + 1) + "\n", encoding="utf-8")
    with pytest.raises(YamlReadError) as deep:
        _hydra.load_yaml(path)
    assert isinstance(deep.value.__cause__, RecursionError)
    assert str(Path(path)) in str(deep.value.__cause__)
    with pytest.raises(YamlReadError, match="UnicodeDecodeError") as undecodable:
        _hydra.yaml_config(b"a: \xff\n", "x.yaml")
    assert str(undecodable.value).startswith("x.yaml")
