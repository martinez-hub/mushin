# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin's own `zen`, sweep markers and validation error (`mushin._zen`),
which stand in for hydra-zen's.

`zen` is the wrapper every task runs through by default, so it is compared
with hydra-zen's, case by case, while hydra-zen is installed: the two must
call a task with the same values and fail with the same messages.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import pickle
import re
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import hypothesis.strategies as st
import pytest
from hypothesis import example, given
from omegaconf import DictConfig, OmegaConf
from omegaconf.errors import ConfigAttributeError, MissingMandatoryValue

import mushin
from mushin import MultiRunMetricsWorkflow
from mushin._zen import ConfigValidationError, Zen, validation_error, zen
from mushin.workflows import ConfigValidationError as PublicConfigValidationError


@dataclasses.dataclass
class Inner:
    lr: float = 0.1
    depth: int = 2


@dataclasses.dataclass
class Outer:
    x: int = 1
    inner: Inner = dataclasses.field(default_factory=Inner)


def _sum(x, y=10):
    return x + y


def _take(x):
    return x


def _with_cfg(x, zen_cfg):
    return x, zen_cfg


def _positional(a, /, b):
    return a, b


def _variadic(x, *args, **kwargs):
    return x, args, kwargs


def _structured() -> DictConfig:
    return OmegaConf.structured(Outer)


#: (task, config) pairs both wrappers are called with. A config is built
#: fresh for each wrapper, since a call resolves it in place.
CASES = {
    "fields by name": (_sum, lambda: {"x": 1, "y": 2, "unused": 3}),
    "a default for a field the config lacks": (_sum, lambda: {"x": 1}),
    "an interpolation": (_sum, lambda: {"x": 1, "y": "${x}"}),
    "a target instantiated": (
        _take,
        lambda: {"x": {"_target_": "builtins.dict", "a": 1}},
    ),
    "a node with no target as a dict": (_take, lambda: {"x": {"a": "${b}"}, "b": 2}),
    "a list node as a list": (_take, lambda: {"x": [1, {"a": 2}]}),
    "a structured node as its dataclass": (_take, lambda: {"x": _structured()}),
    "a whole structured config": (_take, _structured),
    "the whole config as zen_cfg": (_with_cfg, lambda: {"x": 1, "y": "${x}"}),
    "_args_ by position": (_positional, lambda: {"_args_": [1], "b": 2}),
    "variadic parameters skipped": (_variadic, lambda: {"x": 1, "args": 2}),
    "a partial": (functools.partial(_sum, y=5), lambda: {"x": 1}),
    "a dataclass config": (_sum, lambda: Outer),
    "a YAML string": (_sum, lambda: "x: 1\ny: 4\n"),
    "a missing field": (_sum, lambda: {"y": 1}),
    "a config that is not one": (_sum, lambda: 5),
}


def _outcome(wrapper, task, make_cfg):
    cfg = make_cfg()
    try:
        result = wrapper(task)(cfg)
    except Exception as error:  # noqa: BLE001 - the error is the outcome
        return "raises", type(error).__name__, str(error)
    if (
        isinstance(result, tuple)
        and len(result) == 2
        and OmegaConf.is_config(result[1])
    ):
        # zen_cfg: the config itself, compared by its values
        result = (result[0], OmegaConf.to_container(result[1]))
    return "returns", type(result).__name__, result


def _hydra_zen():
    import hydra_zen

    return hydra_zen


@pytest.mark.parametrize("case", sorted(CASES))
def test_zen_calls_a_task_as_hydra_zens_does(case):
    task, make_cfg = CASES[case]
    ours = _outcome(zen, task, make_cfg)
    theirs = _outcome(_hydra_zen().zen, task, make_cfg)
    if case == "a missing field":
        # The same error, ConfigAttributeError, but with a message that
        # names the field and how to give it: OmegaConf's, which
        # hydra-zen's raises, named the config's class
        # ("Key 'x' not in '_EmptyConfig'") in a job.
        assert ours[:2] == theirs[:2] == ("raises", "ConfigAttributeError")
        assert ours[2].startswith("_sum() requires `x`, which its config does not hold")
    elif ours[0] == "raises":
        # The same message, and the same error; or for a config that is not
        # one, mushin's own (which, hydra-zen imported, is hydra-zen's too).
        assert ours[2] == theirs[2]
        assert ours[1] == theirs[1] or (
            ours[1] == "ConfigValidationError"
            and theirs[1] == "HydraZenValidationError"
        )
    else:
        assert ours == theirs


@pytest.mark.parametrize("option", [{}, {"zen_partial": True}, {"zen_meta": {"m": 2}}])
def test_zen_instantiates_hydra_zens_configs_as_hydra_zens_does(option):
    """Configs built with hydra-zen (`builds`, `just`), which users keep
    writing: each instantiates through mushin's `zen` to what hydra-zen's
    gives."""
    hydra_zen = _hydra_zen()

    def outcome(wrapper):
        made = wrapper(_take)(
            {"x": hydra_zen.builds(dict, a=1, **option), "f": hydra_zen.just(dict)}
        )
        return made() if isinstance(made, functools.partial) else made

    assert outcome(zen) == outcome(hydra_zen.zen)
    assert zen(lambda f: f)({"f": hydra_zen.just(dict)}) is dict


@pytest.mark.parametrize("resolve", [True, False])
def test_the_config_is_resolved_in_place_before_pre_call(resolve, monkeypatch):
    """`run()` relies on it: provenance is taken before the wrapper runs
    (#383), a reload reads a job's resolved config (#392), and an
    environment variable `pre_task` sets reaches the task only when the
    config was not resolved first (#353)."""
    monkeypatch.delenv("MUSHIN_TEST_ZEN", raising=False)
    seen = {}

    def pre_call(cfg):
        seen["at pre_call"] = OmegaConf.is_interpolation(cfg, "y")
        monkeypatch.setenv("MUSHIN_TEST_ZEN", "set")

    for wrapper in (zen, _hydra_zen().zen):
        cfg = OmegaConf.create({"x": 1, "y": "${oc.env:MUSHIN_TEST_ZEN,unset}"})
        wrapped = wrapper(lambda y: y, pre_call=pre_call, resolve_pre_call=resolve)
        monkeypatch.delenv("MUSHIN_TEST_ZEN", raising=False)
        assert wrapped(cfg) == ("unset" if resolve else "set")
        assert seen["at pre_call"] is not resolve
        assert OmegaConf.is_interpolation(cfg, "y") is not resolve


def test_resolve_pre_call_is_what_run_reads():
    from mushin._hydra import zen_resolves

    assert zen(_take).resolve_pre_call is True
    assert zen(_take, resolve_pre_call=False).resolve_pre_call is False
    assert zen_resolves(zen(_take)) is True
    assert zen_resolves(zen(resolve_pre_call=False)(_take)) is False
    with pytest.raises(TypeError, match="resolve_pre_call"):
        zen(_take, resolve_pre_call=1)


def test_pre_calls_run_in_order_and_validate_through_zen():
    order = []
    wrapped = zen(
        _take,
        pre_call=[lambda cfg: order.append("a"), None, lambda cfg: order.append("b")],
    )
    assert wrapped({"x": 1}) == 1
    assert order == ["a", "b"]
    with pytest.raises(ConfigValidationError, match="missing the following fields: s"):
        zen(_take, pre_call=zen(lambda s: None)).validate({"x": 1})


def _defaulted(x, y=2):
    return x + y


@pytest.mark.parametrize(
    "pre_call",
    [lambda: None, lambda a, b: None, 5],
    ids=["no_argument", "two_arguments", "not_callable"],
)
def test_a_pre_call_that_cannot_take_the_config_is_refused_as_hydra_zen_refuses(
    pre_call,
):
    def outcome(wrapper):
        # The validation errors are each library's own class; the message,
        # and whether it is a TypeError (not callable), must match.
        try:
            wrapper(_take, pre_call=pre_call)
        except Exception as error:  # noqa: BLE001 - the error is the outcome
            return isinstance(error, TypeError), str(error)
        return None

    assert outcome(zen) is not None
    assert outcome(zen) == outcome(_hydra_zen().zen)


def test_validate_recurses_into_hydra_zens_zen_as_a_pre_call():
    hz = _hydra_zen()
    wrapped = zen(_take, pre_call=hz.zen(lambda s: None))
    with pytest.raises(Exception, match="missing the following fields: s"):
        wrapped.validate({"x": 1})


@pytest.mark.parametrize(
    "task, cfg",
    [
        (_sum, {"y": 1}),
        (_sum, {"x": 1}),
        (_positional, {"b": 1}),
        (_positional, {"_args_": [1], "b": 1}),
        (_positional, {"_args_": 1, "b": 1}),
        (_variadic, {}),
        (_with_cfg, {}),
        # A defaulted parameter's field is read too: `???` and an
        # unresolvable interpolation fail validation, as in each job.
        (_defaulted, {"x": 1, "y": "???"}),
        (_defaulted, {"x": 1, "y": "${nope}"}),
    ],
)
def test_validate_says_what_hydra_zens_says(task, cfg):
    def outcome(wrapper):
        try:
            wrapper(task).validate(cfg)
        except Exception as error:  # noqa: BLE001 - the error is the outcome
            return str(error)
        return None

    assert outcome(zen) == outcome(_hydra_zen().zen)


#: Every name a DictConfig answers attribute access with before its keys,
#: but a dunder: its methods (`items`, `keys`, `get`, ..., and the private
#: ones) and an instance's own attributes (`_content`, `_metadata`, ...).
_DICTCONFIG_NAMES = sorted(
    {name for name in dir(DictConfig) if not name.startswith("__")}
    | set(vars(OmegaConf.create({})))
)


def _config_holding(kind: str, name: str, held: str):
    """A config of ``kind`` holding ``other: 2`` and, unless ``held`` is
    "absent", ``name``: 3 ("value"), ``${other}`` ("interpolation") or
    ``???``."""
    fields = {"other": 2}
    if held != "absent":
        fields[name] = {"value": 3, "interpolation": "${other}", "???": "???"}[held]
    if kind == "dataclass":
        return dataclasses.make_dataclass(
            "Config", [(key, Any, value) for key, value in fields.items()]
        )
    if kind == "dict":
        return fields
    cfg = OmegaConf.create(fields)
    # A job's config, as Hydra hands it to the task: a key it lacks is
    # "not in struct", where a plain DictConfig's is a "Missing key".
    OmegaConf.set_struct(cfg, kind == "a job's DictConfig")
    return cfg


@given(
    name=st.sampled_from(_DICTCONFIG_NAMES),
    held=st.sampled_from(["value", "interpolation", "???", "absent"]),
    has_default=st.booleans(),
    kind=st.sampled_from(["dict", "DictConfig", "a job's DictConfig", "dataclass"]),
    resolve=st.booleans(),
)
# The reported input (CI's Hydra pre-release job): the task's `items` got
# the bound method `DictConfig.items` for the config's 1.
@example(
    name="items",
    held="value",
    has_default=False,
    kind="a job's DictConfig",
    resolve=True,
)
@example(name="keys", held="absent", has_default=False, kind="DictConfig", resolve=True)
@example(name="get", held="???", has_default=True, kind="dict", resolve=False)
def test_a_field_named_like_a_dictconfig_attribute_is_read_by_key(
    name, held, has_default, kind, resolve
):
    """A task parameter named like any attribute of OmegaConf's DictConfig
    is the config's field of that name, read as attribute access reads a
    field of any other name, whatever the config was given as: the value
    held there, an interpolation resolved, `???` raising
    MissingMandatoryValue (default or not), a field the config lacks its
    default, or with none the ConfigAttributeError attribute access raises
    for it; and validate() passes, raises the same MissingMandatoryValue,
    or names the missing field. Regression: every release (hydra-zen's
    `zen`, and mushin's own after it, read a field by attribute, which finds
    the class's attributes first): a parameter `items`, `keys`, `get`, ...
    received the DictConfig's bound method for the config's value, and
    validate() took such a field for present when the config lacked it."""
    default = 0 if has_default else inspect.Parameter.empty
    task = lambda **kwargs: kwargs  # noqa: E731
    task.__signature__ = inspect.Signature(
        [inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=default)]
    )
    wrapped = zen(task, resolve_pre_call=resolve)
    cfg = lambda: _config_holding(kind, name, held)  # noqa: E731
    if held == "???":
        expected = f"Missing mandatory value: {re.escape(name)}\n"
        with pytest.raises(MissingMandatoryValue, match=expected):
            wrapped(cfg())
        with pytest.raises(MissingMandatoryValue, match=expected):
            wrapped.validate(cfg())
    elif held == "absent" and not has_default:
        with pytest.raises(ConfigAttributeError, match=rf"\b{re.escape(name)}\b"):
            wrapped(cfg())
        with pytest.raises(
            ConfigValidationError,
            match=f"missing the following fields: {re.escape(name)}$",
        ):
            wrapped.validate(cfg())
    else:
        value = {"value": 3, "interpolation": 2, "absent": 0}[held]
        assert wrapped(cfg()) == {name: value}
        assert wrapped.validate(cfg()) is None


def test_a_callable_without_a_signature_is_refused():
    class NoSignature:
        __signature__ = 5

        def __call__(self, x):
            return x

    with pytest.raises(ConfigValidationError, match="inspectable signatures"):
        zen(NoSignature())


class _Unpicklable:
    def __reduce__(self):
        raise TypeError("an annotation that does not pickle")


def _annotated(x: int, y: int = 2):
    return x + y


_annotated.__annotations__["x"] = _Unpicklable()


def test_zen_pickles_without_the_annotations():
    """The runner, and the wrapper in it, is pickled to a parallel launcher's
    workers. The wrapper keeps its parameters' defaults, not their
    annotations, so one that does not pickle (a ``ForwardRef`` holding a
    module, #330) is no matter."""
    wrapped = pickle.loads(pickle.dumps(zen(_annotated)))
    assert wrapped({"x": 1}) == 3
    assert repr(wrapped) == "zen[_annotated(x, y)](cfg, /)"


def test_the_repr_is_hydra_zens():
    for task in (_sum, _with_cfg, _positional, _variadic):
        assert repr(zen(task)) == repr(_hydra_zen().zen(task))


# --- the validation error -----------------------------------------------------


def test_the_error_is_a_value_error_and_public():
    assert PublicConfigValidationError is ConfigValidationError
    assert issubclass(ConfigValidationError, ValueError)
    assert "ConfigValidationError" in mushin.workflows.__all__


def test_the_error_is_hydra_zens_too_once_hydra_zen_is_imported():
    from hydra_zen.errors import HydraZenValidationError

    error = validation_error("boom")
    assert isinstance(error, ConfigValidationError)
    assert isinstance(error, HydraZenValidationError)
    assert type(error).__name__ == "ConfigValidationError"
    assert type(validation_error("again")) is type(error)  # one class, cached
    with pytest.raises(HydraZenValidationError, match="missing the following"):
        zen(_sum).validate({})


def test_the_error_pickles_by_its_message():
    """A job's error reaches the driver pickled; the driver decides which
    class it gets (`test_without_hydra_zen_the_error_is_mushins_alone`)."""
    sent = validation_error("boom")
    sent.add_note("a note")
    error = pickle.loads(pickle.dumps(sent))
    assert type(error) is type(sent)
    assert str(error) == "boom"
    assert error.__notes__ == ["a note"]


class _SubclassedError(ConfigValidationError):
    """A user's own kind of the error, at module level so pickle finds it."""


@pytest.mark.parametrize(
    "make",
    [
        pytest.param(lambda: ConfigValidationError(), id="no-argument"),
        pytest.param(lambda: ConfigValidationError("a", "b"), id="two-arguments"),
        pytest.param(lambda: _SubclassedError("boom"), id="a-subclass"),
        pytest.param(lambda: validation_error(), id="dual-no-argument"),
        pytest.param(lambda: validation_error("a", "b"), id="dual-two-arguments"),
    ],
)
def test_the_error_pickles_and_copies_as_itself(make):
    """Regression: the error pickled by its message through
    `validation_error`, which takes one, so an error of none or of two could
    not be copied or unpickled, and a subclass came back as the base class.
    Only the class made to be hydra-zen's error too needs that (`_by_message`);
    the rest pickle as any exception does."""
    import copy

    _hydra_zen()  # so validation_error makes the dual class
    sent = make()
    sent.add_note("a note")
    for back in (
        pickle.loads(pickle.dumps(sent)),
        copy.copy(sent),
        copy.deepcopy(sent),
    ):
        assert type(back) is type(sent)
        assert back.args == sent.args
        assert back.__notes__ == ["a note"]


def test_the_dual_error_unpickles_without_hydra_zen(tmp_path):
    """The error a job raises while hydra-zen is imported reaches a driver
    that never imported it as mushin's own, by its message."""
    from hydra_zen.errors import HydraZenValidationError

    sent = validation_error("boom", "more")
    assert isinstance(sent, HydraZenValidationError)
    code = (
        "import pickle, sys\n"
        "from mushin._zen import ConfigValidationError\n"
        "error = pickle.loads(sys.stdin.buffer.read())\n"
        "assert type(error) is ConfigValidationError, type(error).__mro__\n"
        "assert 'hydra_zen' not in sys.modules\n"
        "print(error.args)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        input=pickle.dumps(sent),
        capture_output=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr.decode()
    assert done.stdout.decode().strip() == "('boom', 'more')"


def test_without_hydra_zen_the_error_is_mushins_alone(tmp_path):
    """A process that never imports hydra-zen gets mushin's error, and
    raising it imports nothing."""
    code = (
        "import pickle, sys\n"
        "from mushin.workflows import ConfigValidationError, MultiRunMetricsWorkflow\n"
        "class W(MultiRunMetricsWorkflow):\n"
        "    @staticmethod\n"
        "    def task(a): ...\n"
        "try:\n"
        "    W().validate()\n"
        "except ConfigValidationError as error:\n"
        "    caught = error\n"
        "assert type(caught) is ConfigValidationError, type(caught).__mro__\n"
        "assert type(pickle.loads(pickle.dumps(caught))) is ConfigValidationError\n"
        "assert 'hydra_zen' not in sys.modules\n"
        "print('missing the following fields: a' in str(caught))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "True"


# --- the markers --------------------------------------------------------------


def test_the_markers_are_mushins_own_lists():
    hydra_zen = _hydra_zen()
    assert mushin.multirun is mushin.workflows.multirun
    assert mushin.hydra_list is mushin.workflows.hydra_list
    assert mushin.multirun is not hydra_zen.multirun
    swept = mushin.multirun([1, 2])
    # As hydra-zen's: a list in all but its type.
    assert repr(swept) == repr(hydra_zen.multirun([1, 2])) == "[1, 2]"
    assert swept == [1, 2]
    assert type(swept[:1]) is mushin.multirun
    assert type(swept + [3]) is mushin.multirun
    assert mushin.multirun[int] is not None  # generic, for annotations
    assert pickle.loads(pickle.dumps(swept)) == swept


_TAKEN_APART = {
    "str": ("relu", "character by character", "multirun(['relu'])"),
    "user-string": (
        __import__("collections").UserString("relu"),
        "character by character",
        "multirun(['relu'])",
    ),
    "bytes": (b"ab", "as the integers (97, 98)", "a list of the values"),
    "bytearray": (bytearray(b"ab"), "as the integers (97, 98)", "a list"),
    "dict": ({"a": 1, "b": 2}, "by its keys only ('a', 'b')", "multirun(list(d))"),
    "mapping-proxy": (
        __import__("types").MappingProxyType({"a": 1}),
        "by its keys only",
        "multirun(list(d.values()))",
    ),
    "set": ({"a", "b"}, "hash order", "multirun(sorted(values))"),
    "frozenset": (frozenset({1, 2}), "hash order", "multirun(sorted(values))"),
}


@pytest.mark.parametrize("marker", ["multirun", "hydra_list"])
@pytest.mark.parametrize("case", sorted(_TAKEN_APART))
def test_a_marker_refuses_what_it_would_take_apart(marker, case):
    """Regression: a marker took any iterable, as a ``UserList`` does, so
    ``multirun("relu")`` swept 'r', 'e', 'l', 'u', a dict swept its keys
    alone, and a set swept in its hash order, which for strings changes from
    one process to the next (so a resume's grid did not match its run's)."""
    values, how, remedy = _TAKEN_APART[case]
    with pytest.raises(TypeError) as info:
        getattr(mushin, marker)(values)
    message = str(info.value)
    assert message.startswith(f"{marker}() takes a list of the values to ")
    assert how in message
    assert remedy.replace("multirun", marker) in message


def test_a_dict_may_be_swept_as_one_value():
    with pytest.raises(TypeError, match=re.escape("or multirun([d]) to sweep the")):
        mushin.multirun({"a": 1})


def test_a_hydra_list_of_a_string_offers_the_string_itself():
    with pytest.raises(TypeError, match=r"or pass the string itself without"):
        mushin.hydra_list("relu")


@pytest.mark.parametrize("marker", ["multirun", "hydra_list"])
def test_a_marker_takes_any_ordered_iterable(marker):
    import collections

    import numpy as np

    make = getattr(mushin, marker)
    ordered = {"b": 2, "a": 1}
    for values, expected in [
        ([1, 2], [1, 2]),
        ((1, 2), [1, 2]),
        (range(2), [0, 1]),
        ((x for x in (1, 2)), [1, 2]),
        (ordered.keys(), ["b", "a"]),
        (ordered.values(), [2, 1]),
        (ordered.items(), [("b", 2), ("a", 1)]),
        (collections.UserList([1, 2]), [1, 2]),
        (np.array([1, 2]), [1, 2]),
        (["relu"], ["relu"]),
        ([{"a": 1}], [{"a": 1}]),
        (None, []),
    ]:
        assert make(values) == expected
        assert type(make(values)) is make
    assert make() == []
    # hydra-zen's markers, which run() converts, as they are.
    assert make(getattr(_hydra_zen(), marker)([1, 2])) == [1, 2]


class _Sweep(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, widths):
        return dict(v=float(a + sum(widths)))


def test_hydra_zens_markers_still_sweep_with_a_deprecation_warning(tmp_path):
    hydra_zen = _hydra_zen()
    wf = _Sweep()
    with pytest.warns(DeprecationWarning) as seen:
        wf.run(
            a=hydra_zen.multirun([1, 2]),
            widths=hydra_zen.hydra_list([10, 20]),
            working_dir=str(tmp_path / "s"),
        )
    assert wf.to_xarray()["v"].values.tolist() == [31.0, 32.0]
    messages = sorted(str(w.message) for w in seen)
    assert len(messages) == 2
    assert "`a` was given hydra-zen's `multirun`" in messages[0]
    assert "pass `mushin.multirun` instead" in messages[0]
    assert "`widths` was given hydra-zen's `hydra_list`" in messages[1]
    assert "pass `mushin.hydra_list` instead" in messages[1]
    # Attributed to the caller, so Python's default filters show it to a
    # script, whose code runs as __main__.
    assert {Path(w.filename).name for w in seen} == {Path(__file__).name}


def test_a_sweep_handle_attributes_the_warning_to_its_caller(tmp_path):
    hydra_zen = _hydra_zen()

    @mushin.sweep
    def experiment(a):
        return dict(v=float(a))

    with pytest.warns(DeprecationWarning, match="mushin.multirun") as seen:
        experiment.run(a=hydra_zen.multirun([1]), working_dir=str(tmp_path / "s"))
    assert {Path(w.filename).name for w in seen} == {Path(__file__).name}


def test_mushins_markers_warn_of_nothing(tmp_path):
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        _Sweep().run(
            a=mushin.multirun([1]),
            widths=mushin.hydra_list([1]),
            working_dir=str(tmp_path / "s"),
        )


def _double(v):
    return 2 * v


def _apply_steps(x, steps):
    for step in steps["all"] if isinstance(steps, dict) else steps:
        x = step(x)
    return dict(v=float(x))


@pytest.mark.parametrize("steps", [[_double, _double], {"all": [_double, _double]}])
def test_a_default_holding_a_function_reaches_the_task(tmp_path, steps):
    """A task whose default is a list (or dict) of functions, here bound by a
    partial, gets them as given, on Hydra 1.3 and 1.4 alike, in a call and
    in a sweep: Hydra 1.4 refused to build a plain container holding a
    function, so the task failed there."""
    task = functools.partial(_apply_steps, steps=steps)
    assert zen(task)({"x": 3}) == {"v": 12.0}

    class _Steps(MultiRunMetricsWorkflow):
        task = staticmethod(functools.partial(_apply_steps, steps=steps))

    sweep = _Steps()
    sweep.run(x=mushin.multirun([1, 2]), working_dir=str(tmp_path / "s"))
    assert sweep.to_xarray()["v"].values.tolist() == [4.0, 8.0]


def test_zen_is_the_default_wrapper():
    import inspect

    for cls in (MultiRunMetricsWorkflow, mushin.workflows.RobustnessCurve):
        params = inspect.signature(cls.run).parameters
        assert params["task_fn_wrapper"].default is zen
        assert params["pre_task_fn_wrapper"].default is zen
    assert isinstance(zen(_take), Zen)
