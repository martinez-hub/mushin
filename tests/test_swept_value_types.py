# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Swept values of unusual types, from `run()` through the job to the
dataset, `show` and a resume: each cell is named by the value its task
received, a pair the dataset cannot tell apart is refused before launch, and
so is a value no cell could receive."""

from __future__ import annotations

import contextlib
import dataclasses
import enum
import functools
import io
import re
from pathlib import Path

import pytest
from omegaconf import OmegaConf, open_dict

import mushin
from mushin import hydra_list, multirun
from mushin.workflows import MultiRunMetricsWorkflow

CALLS: list = []


@pytest.fixture(autouse=True)
def _no_calls():
    CALLS.clear()
    yield
    CALLS.clear()


def _quiet_show(root):
    with contextlib.redirect_stdout(io.StringIO()):
        return mushin.show(root)


class _Received(MultiRunMetricsWorkflow):
    """Records what each cell's task received."""

    @staticmethod
    def task(x, seed=0):
        CALLS.append((x, seed))
        return dict(score=float(seed), got=repr(x))


@pytest.mark.parametrize(
    "values",
    [
        [{1: "a"}, {2: "b"}],
        [{True: "a"}, {False: "b"}],
        [{1.5: "a"}, {2.5: "b"}],
        [{"a": {1: "x"}}, {"a": {2: "y"}}],
    ],
    ids=["int", "bool", "float", "nested"],
)
def test_a_resume_reuses_cells_swept_as_dicts_with_number_keys(tmp_path, values):
    """Regression: a cell's record holds its combo as JSON, whose keys are
    text, so the resume's map of the prior cells keyed `{1: "a"}` as
    `{"1": "a"}` while the job looked it up as `{1: "a"}`: every such cell
    ran again, with no warning, on every resume."""
    first = _Received()
    first.run(x=multirun(values), seed=multirun([0, 1]), working_dir=tmp_path)
    assert len(CALLS) == 4
    ds = first.to_xarray()

    CALLS.clear()
    again = _Received()
    again.run(
        x=multirun(values), seed=multirun([0, 1]), working_dir=tmp_path, resume=True
    )
    assert CALLS == []
    assert again.to_xarray().identical(ds)


@dataclasses.dataclass
class _StrField:
    x: str = "a"
    seed: int = 0


@dataclasses.dataclass
class _IntField:
    x: int = 0
    seed: int = 0


@dataclasses.dataclass
class _FloatField:
    x: float = 0.0
    seed: int = 0


@pytest.mark.parametrize(
    "cfg, swept, received",
    [
        (_StrField, [1, 2], ["1", "2"]),
        (_StrField, [True, False], ["True", "False"]),
        (_IntField, ["1", "2"], [1, 2]),
        (_FloatField, ["1.5", "2.5"], [1.5, 2.5]),
    ],
    ids=["str<-int", "str<-bool", "int<-str", "float<-str"],
)
def test_a_typed_field_labels_each_cell_by_the_value_its_task_received(
    tmp_path, cfg, swept, received
):
    """Regression: received and written values were compared by their text,
    which is alike for `1` and `'1'`, so the coordinate kept the type
    written while the task, its record and `show` had the field's: `ds.sel`
    by the value the task received raised KeyError."""
    wf = _Received(cfg)
    wf.run(x=multirun(swept), seed=multirun([0, 1]), working_dir=tmp_path)
    assert sorted({x for x, _ in CALLS}, key=repr) == sorted(received, key=repr)
    ds = wf.to_xarray()
    labels = ds["x"].values.tolist()
    assert labels == received
    assert [type(v) for v in labels] == [type(v) for v in received]
    for value in received:
        assert ds["got"].sel(x=value, seed=0).item() == repr(value)
    rows = _quiet_show(tmp_path).rows
    assert sorted({repr(r["x"]) for r in rows}) == sorted(map(repr, received))
    reloaded = MultiRunMetricsWorkflow().load_from_dir(tmp_path, "mushin_metrics.json")
    assert reloaded.to_xarray()["x"].values.tolist() == received


class _Optim(MultiRunMetricsWorkflow):
    @staticmethod
    def task(optim):
        CALLS.append(dict(optim))
        return dict(score=float(optim["lr"]) + float(optim["momentum"]))


def test_a_dict_written_in_another_key_order_than_its_default_reads_its_cells(
    tmp_path,
):
    """A job merges a swept dict into its default's key order, which keys
    its cell, so a coordinate compared by type alone (`combo_text` sorts a
    dict's keys) kept the order written and named no cell: every value NaN.
    Received values are compared by their key's text and their type both."""
    config = OmegaConf.create({"optim": {"lr": 0.1, "momentum": 0.9}})
    wf = _Optim(config)
    wf.run(
        optim=multirun([{"momentum": 0.5, "lr": 0.1}, {"momentum": 0.9, "lr": 0.2}]),
        working_dir=tmp_path,
    )
    ds = wf.to_xarray()
    assert [list(c) for c in ds["optim"].values.tolist()] == [["lr", "momentum"]] * 2
    assert ds["score"].values.tolist() == pytest.approx([0.6, 1.1])
    reloaded = MultiRunMetricsWorkflow().load_from_dir(tmp_path, "mushin_metrics.json")
    assert reloaded.to_xarray()["score"].values.tolist() == pytest.approx([0.6, 1.1])


@pytest.mark.parametrize(
    "values",
    [[True, 1], [1, 1.0], [0, -0.0], [False, 0.0], [2, None, 2.0]],
    ids=["True-1", "1-1.0", "0--0.0", "False-0.0", "2-None-2.0"],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_values_equal_in_python_are_refused_as_a_repeat(tmp_path, values, dry_run):
    """Regression: each ran as a cell of its own (their keys hold their
    text), but numpy built the coordinate `[True, 1]` as `[1, 1]`: two cells
    under one label, which `ds.sel` could not find (`[0, -0.0]` gave two
    labels equal to each other, and an object coordinate, one holding None
    too, finds a label by `==`)."""
    with pytest.raises(ValueError, match="equal in Python though written"):
        _Received().run(x=multirun(values), working_dir=tmp_path / "s", dry_run=dry_run)
    assert CALLS == []
    assert not (tmp_path / "s").exists()


@pytest.mark.parametrize("dry_run", [False, True])
def test_an_axis_of_no_value_is_refused(tmp_path, dry_run):
    """A sweep needs at least one value (a filtered list that came out
    empty sweeps none): run() says so, naming the key.

    Regression: found in an audit of the zen wrapper. run() wrote the axis
    as `+x=choice()`, which Hydra refuses, so the run failed with a parse
    error of an override the user never wrote."""
    with pytest.raises(
        ValueError, match=r"^`x` sweeps no value \(`multirun\(\[\]\)`\)"
    ):
        _Received().run(x=multirun([]), working_dir=tmp_path / "s", dry_run=dry_run)
    assert CALLS == []
    assert not (tmp_path / "s").exists()


def test_values_equal_in_python_are_refused_in_a_raw_sweep(tmp_path):
    with pytest.raises(ValueError, match=r"True, 1\b"):
        _Received().run(overrides=["+x=True,1"], working_dir=tmp_path / "s")
    assert CALLS == []


@pytest.mark.parametrize("dry_run", [False, True])
def test_values_equal_in_python_that_a_str_field_receives_apart_run(tmp_path, dry_run):
    """A `str` field takes 1 and 1.0 as '1' and '1.0', two labels, so the
    sweep is judged by those, not as written. Regression: refused as equal
    in Python."""
    wf = _Received(_StrField)
    wf.run(x=multirun([1, 1.0]), working_dir=tmp_path, dry_run=dry_run)
    if dry_run:
        assert CALLS == []
        return
    assert sorted(x for x, _ in CALLS) == ["1", "1.0"]
    assert wf.to_xarray()["x"].values.tolist() == ["1", "1.0"]


def test_values_a_field_receives_equal_in_python_are_refused(tmp_path):
    """Judged as received: a `float` field takes 1 and '1.0' as 1.0 both,
    one value, and an untyped field keeps True and 1, equal in Python."""
    with pytest.raises(ValueError, match="reaches the task as the same value"):
        _Received(_FloatField).run(x=multirun([1, "1.0"]), working_dir=tmp_path / "f")
    with pytest.raises(ValueError, match=r"equal in Python though written.*True, 1"):
        _Received().run(x=multirun([True, 1]), working_dir=tmp_path / "u")
    assert CALLS == []


@pytest.mark.parametrize("values", [[32, "32"], [True, "True"], [1.0, "1.0"]], ids=repr)
def test_values_whose_label_is_alike_as_text_are_refused(tmp_path, values):
    """An axis mixing strings with numbers has a text coordinate, so a
    number and its text would be one label: refused as a repeat."""
    with pytest.raises(ValueError, match="duplicate sweep values"):
        _Received().run(x=multirun(values), working_dir=tmp_path / "s")
    assert CALLS == []


@pytest.mark.parametrize(
    "values",
    [[True, 1, "auto"], [1, 1.0, "auto"], [0, -0.0, False, "auto"]],
    ids=repr,
)
def test_values_equal_in_python_on_a_text_axis_run(tmp_path, values):
    """An axis mixing a string with numbers has a text coordinate, where
    each is a label of its own (`'True'`, `'1'`), so none is refused as
    equal in Python. Regression: refused, though the dataset told them
    apart."""
    wf = _Received()
    wf.run(x=multirun(values), working_dir=tmp_path)
    assert sorted(repr(x) for x, _ in CALLS) == sorted(repr(v) for v in values)
    ds = wf.to_xarray()
    assert ds["x"].values.tolist() == [str(v) for v in values]
    for v in values:
        assert ds.sel(x=str(v))["got"].item() == repr(v)


def test_values_equal_in_python_on_an_object_axis_are_refused(tmp_path):
    """An axis holding None too has a coordinate of objects, whose labels
    are found by `==`: `True` and `1` would be one label (`ds.sel(x=1)`
    gave both cells)."""
    with pytest.raises(ValueError, match=r"equal in Python though written.*True, 1"):
        _Received().run(x=multirun([True, 1, None]), working_dir=tmp_path / "s")
    assert CALLS == []


def test_an_axis_mixing_text_and_numbers_has_a_text_coordinate(tmp_path):
    """As the workflows guide says: the coordinate holds one type, so the
    labels are text, and `show` keeps each value's own type."""
    wf = _Received()
    wf.run(x=multirun([32, "auto"]), working_dir=tmp_path)
    ds = wf.to_xarray()
    assert ds["x"].values.tolist() == ["32", "auto"]
    assert ds["got"].sel(x="32").item() == "32"
    rows = _quiet_show(tmp_path).rows
    assert {(type(r["x"]), r["x"]) for r in rows} == {(int, 32), (str, "auto")}


def _reloaded(root):
    return (
        MultiRunMetricsWorkflow().load_from_dir(root, "mushin_metrics.json").to_xarray()
    )


def _labels(ds, name="x"):
    """A coordinate's labels with their types: a NaN label equals none."""
    return [(type(v), repr(v)) for v in ds[name].values.tolist()]


@pytest.mark.parametrize(
    "values",
    [[None, float("nan"), "auto"], [None, "auto"], [None, "nan", "None "]],
    ids=["None-NaN-str", "None-str", "None-strs"],
)
def test_none_beside_strings_is_labelled_none_in_the_run_and_on_reload(
    tmp_path, values
):
    """Each value is labelled as itself, the labels are distinct, and
    `ds.sel` by one finds its cell, in the run's dataset and a reload's
    alike.

    Regression: under pandas 3, xarray read an object array of strings and
    None as text, each None NaN, so `None` and NaN, which every guard of
    run() keys apart and whose cells each received its own, were two cells
    labelled NaN, and a None beside strings was labelled NaN, which
    `ds.sel(x=None)` did not find."""
    wf = _Received()
    wf.run(x=multirun(values), working_dir=tmp_path)
    assert sorted(repr(x) for x, _ in CALLS) == sorted(repr(v) for v in values)
    expected = [(type(v), repr(v)) for v in values]
    for ds in (wf.to_xarray(), _reloaded(tmp_path)):
        assert _labels(ds) == expected
        assert ds.indexes["x"].is_unique
        for value in values:
            assert ds["got"].sel(x=value).item() == repr(value)


@pytest.mark.parametrize(
    "values", [["a", "a\x00"], ["a\x00\x00", "b"], [None, 1, "a\x00"]], ids=repr
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_swept_string_ending_in_nul_is_refused(tmp_path, values, dry_run):
    """No coordinate label holds a string's trailing NUL characters: numpy,
    which xarray reads labels through (`ds.sel`'s too), drops them.

    Regression: every guard of run() keyed `"a"` and `"a\\x00"` apart and
    each cell received its own, but the dataset labelled both `'a'`, and
    `ds.sel(x="a")` gave both cells; on an object axis, `ds.sel` by the
    value found another cell, or none."""
    with pytest.raises(
        ValueError, match=r"^`x` sweeps 'a(\\x00)+', a string that ends"
    ):
        _Received().run(x=multirun(values), working_dir=tmp_path / "s", dry_run=dry_run)
    assert CALLS == []
    assert not (tmp_path / "s").exists()


def test_a_raw_sweep_of_a_string_ending_in_nul_is_refused(tmp_path):
    with pytest.raises(ValueError, match="ends in a NUL character"):
        _Received().run(overrides=["+x='a','a\x00'"], working_dir=tmp_path / "s")
    assert CALLS == []


class _Kwargs(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, **kw):
        CALLS.append((lr, kw))
        return dict(score=float(lr))


def test_a_near_miss_is_refused_for_a_task_whose_kwargs_zen_leaves_empty(tmp_path):
    """Regression: a task with `**kwargs` opted out of the typo check, but
    mushin's `zen` hands `**kwargs` no field, so `lrate=` reached no cell:
    four cells ran with `kw == {}` and the dataset grew a phantom `lrate`
    dimension."""
    with pytest.raises(ValueError) as caught:
        _Kwargs().run(
            lr=multirun([0.1, 0.2]), lrate=multirun([1, 2]), working_dir=tmp_path
        )
    message = str(caught.value)
    assert "did you mean 'lr'?" in message
    assert "`**kwargs` would not take it" in message
    assert CALLS == []


def test_a_kwargs_task_under_hydra_zens_unpack_kwargs_takes_any_name(tmp_path):
    """hydra-zen's `zen(unpack_kwargs=True)` fills `**kwargs`, so a task it
    wraps keeps the opt-out."""
    from hydra_zen import zen as hydra_zens_zen

    wrapper = functools.partial(hydra_zens_zen, unpack_kwargs=True)
    wf = _Kwargs()
    wf.run(
        lr=multirun([0.1, 0.2]),
        lrate=multirun([1, 2]),
        working_dir=tmp_path,
        task_fn_wrapper=wrapper,
    )
    assert sorted(kw["lrate"] for _, kw in CALLS) == [1, 1, 2, 2]


class _KwargsWithDefault(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr=0, **kw):
        CALLS.append((lr, kw))
        return dict(score=float(lr))


def _lr_from_lrate(cfg):
    """A `pre_call` that reads a field no parameter names."""
    with open_dict(cfg):
        cfg.lr = cfg.lrate


def test_a_kwargs_task_under_a_zen_with_a_pre_call_takes_any_name(tmp_path):
    """A `zen`'s `pre_call` runs before the task's fields are read and may
    consume any field, so a `**kwargs` task it wraps keeps the opt-out."""
    from mushin.workflows import zen as mushins_zen

    _KwargsWithDefault().run(
        lrate=multirun([1, 2]),
        working_dir=tmp_path,
        task_fn_wrapper=functools.partial(mushins_zen, pre_call=_lr_from_lrate),
    )
    assert sorted(lr for lr, _ in CALLS) == [1, 2]


class _KwargsTakingTheConfig(MultiRunMetricsWorkflow):
    @staticmethod
    def task(zen_cfg, lr=0, **kw):
        CALLS.append((zen_cfg.lrate, kw))
        return dict(score=float(zen_cfg.lrate))


def test_a_kwargs_task_that_takes_the_whole_config_takes_any_name(tmp_path):
    """Regression: a task taking `zen_cfg` reads any field from it, so its
    `**kwargs` opt-out holds; the check refused `lrate=` as a typo of
    `lr`."""
    _KwargsTakingTheConfig().run(lrate=multirun([1, 2]), working_dir=tmp_path)
    assert sorted(lrate for lrate, _ in CALLS) == [1, 2]


class _KwargsAfterAPreTask(_KwargsWithDefault):
    @staticmethod
    def pre_task(zen_cfg):
        with open_dict(zen_cfg):
            zen_cfg.lr = zen_cfg.lrate


def test_a_kwargs_task_after_a_pre_task_that_takes_the_config_takes_any_name(
    tmp_path,
):
    """Regression: a cell runs `pre_task` on the config the task then reads,
    so one taking `zen_cfg` may hand the task any field (`cfg.lr =
    cfg.lrate`); the check refused `lrate=` as a typo of `lr`."""
    _KwargsAfterAPreTask().run(lrate=multirun([1, 2]), working_dir=tmp_path)
    assert sorted(lr for lr, _ in CALLS) == [1, 2]


def test_a_pre_task_with_its_own_parameters_keeps_the_near_miss_refused(tmp_path):
    """A `pre_task` that names its parameters reads no other field, so a
    near miss beside it still reaches no cell."""

    class _Named(_KwargsWithDefault):
        @staticmethod
        def pre_task(seed=0):
            pass

    with pytest.raises(ValueError, match="did you mean 'lr'"):
        _Named().run(lrate=multirun([1, 2]), working_dir=tmp_path / "s")
    assert CALLS == []


def test_a_kwargs_task_after_a_pre_task_hydra_zen_unpacks_takes_any_name(tmp_path):
    """hydra-zen's `zen(unpack_kwargs=True)` hands a `pre_task(**kwargs)`
    every field, so it may consume `lrate=`. Regression: refused as a typo of
    `lr`."""
    from hydra_zen import zen as hydra_zens_zen

    class _Unpacked(_KwargsWithDefault):
        @staticmethod
        def pre_task(**kwargs):
            CALLS.append(("pre_task", kwargs.get("lrate")))

    _Unpacked().run(
        lrate=multirun([1, 2]),
        working_dir=tmp_path,
        pre_task_fn_wrapper=functools.partial(hydra_zens_zen, unpack_kwargs=True),
    )
    assert sorted(v for k, v in CALLS if k == "pre_task") == [1, 2]


class _PlainLr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr=0):
        CALLS.append((lr, {}))
        return dict(score=float(lr))


@pytest.mark.parametrize(
    "workflow", [_KwargsWithDefault, _PlainLr], ids=["kwargs", "plain"]
)
@pytest.mark.parametrize("given", ["config", "keyword", "raw override"])
def test_a_near_miss_another_field_interpolates_is_no_typo(tmp_path, workflow, given):
    """`lr: ${lrate}` hands the task's `lr` the value of `lrate=`, whether
    `lr` comes from the base config, a `run()` keyword or a raw override, so
    `lrate` is no typo. Regression: refused as a near miss of `lr` (on
    `main` too, for a task with no `**kwargs`)."""
    config = {"lr": 0}
    kw: dict = {}
    if given == "config":
        config["lr"] = "${lrate}"
    elif given == "keyword":
        kw["lr"] = "${lrate}"
    else:
        kw["overrides"] = ["lr=${lrate}"]
    workflow(OmegaConf.create(config)).run(
        lrate=multirun([1, 2]), working_dir=tmp_path, **kw
    )
    assert sorted(lr for lr, _ in CALLS) == [1, 2]


class _OptimGroup(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr=0, optim=None):
        CALLS.append((optim["lr"], {}))
        return dict(score=float(optim["lr"]))


@pytest.mark.config_group("optim")
def test_a_near_miss_a_chosen_group_option_reads_is_no_typo(
    tmp_path, restore_config_group
):
    """A field of the config group option the run chooses may read the
    name (`lr: ${lrate}`); an option that reads no such field leaves the
    near miss refused."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(group="optim", name="fast", node={"lr": "${lrate}"})
    cs.store(group="optim", name="fixed", node={"lr": 0.5})
    config = OmegaConf.create({"lr": 0, "optim": None})
    _OptimGroup(config).run(optim="fast", lrate=multirun([1, 2]), working_dir=tmp_path)
    assert sorted(lr for lr, _ in CALLS) == [1, 2]

    CALLS.clear()
    with pytest.raises(ValueError, match="did you mean 'lr'"):
        _OptimGroup(config).run(
            optim="fixed", lrate=multirun([1, 2]), working_dir=tmp_path / "s"
        )
    assert CALLS == []


class _PositionalOnly(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, /, seed):
        CALLS.append((x, seed))
        return dict(score=float(x + seed))


class _PositionalOnlyWithDefault(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x=0, /, *, seed):
        CALLS.append((x, seed))
        return dict(score=float(x + seed))


@pytest.mark.parametrize(
    "workflow",
    [_PositionalOnly, _PositionalOnlyWithDefault],
    ids=["required", "default"],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_an_override_of_a_positional_only_parameter_is_refused(
    tmp_path, workflow, dry_run
):
    """Regression: `x=` counted as providing the task's positional-only `x`,
    which `zen` fills only from `_args_`: with no default every cell failed
    ("missing 1 required positional argument"), and with one every cell ran
    with the default while the dataset labelled it by the swept value."""
    with pytest.raises(ValueError) as caught:
        workflow().run(
            x=multirun([1, 2]),
            seed=multirun([0, 1]),
            working_dir=tmp_path / "s",
            dry_run=dry_run,
        )
    message = str(caught.value)
    assert "the task's parameter 'x' is positional-only" in message
    assert "no cell would receive the value given for it" in message
    assert CALLS == []
    assert not (tmp_path / "s").exists()


def test_a_required_positional_only_parameter_with_no_args_is_refused(tmp_path):
    with pytest.raises(ValueError, match="every cell would fail for want of it"):
        _PositionalOnly().run(seed=multirun([0, 1]), working_dir=tmp_path / "s")
    assert CALLS == []


def test_a_positional_only_parameter_takes_args(tmp_path):
    """The way the error gives: `_args_` fills it. Regression: the check of
    required parameters, which counts them by name, refused it as not
    provided."""
    wf = _PositionalOnly()
    wf.run(_args_=hydra_list([5]), seed=multirun([0, 1]), working_dir=tmp_path)
    assert sorted(CALLS) == [(5, 0), (5, 1)]


def _args_from_x(cfg):
    """A `pre_call` that hands the swept `x` to the task by position."""
    with open_dict(cfg):
        cfg._args_ = [cfg.x]


@pytest.mark.parametrize("which", ["mushin", "hydra-zen"])
def test_a_pre_call_that_writes_args_fills_a_positional_only_parameter(tmp_path, which):
    """A `zen` runs its `pre_call`s before it reads `_args_`, so one may
    write `_args_` from a field: `x=` then reaches the positional-only `x`,
    and the sweep is not refused (it cannot be told before launch)."""
    from hydra_zen import zen as hydra_zens_zen

    from mushin.workflows import zen as mushins_zen

    base = mushins_zen if which == "mushin" else hydra_zens_zen
    _PositionalOnly().run(
        x=multirun([1, 2]),
        seed=multirun([0, 1]),
        working_dir=tmp_path,
        task_fn_wrapper=functools.partial(base, pre_call=_args_from_x),
    )
    assert sorted(CALLS) == [(1, 0), (1, 1), (2, 0), (2, 1)]


class _PositionalOnlyReadFromTheConfig(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x=0, /, *, zen_cfg):
        CALLS.append(zen_cfg.x)
        return dict(score=float(zen_cfg.x))


def test_a_task_taking_the_config_reads_an_override_of_its_positional_name(
    tmp_path,
):
    """`zen_cfg` hands the task the whole config, so `x=` reaches it there
    (`zen_cfg.x`), though not its positional-only `x`. Regression: refused
    as reaching no cell."""
    _PositionalOnlyReadFromTheConfig().run(x=multirun([1, 2]), working_dir=tmp_path)
    assert sorted(CALLS) == [1, 2]


def test_a_required_positional_only_parameter_is_refused_beside_the_config(
    tmp_path,
):
    """Taking `zen_cfg` fills no positional-only parameter: one that is
    required, with no `_args_`, still fails every cell."""

    class _Required(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, /, *, zen_cfg):
            CALLS.append(x)
            return dict(score=float(x))

    with pytest.raises(ValueError, match="every cell would fail for want of it"):
        _Required().run(x=multirun([1, 2]), working_dir=tmp_path / "s")
    assert CALLS == []


class _PositionalOnlyPreTaskBesideTheConfig(MultiRunMetricsWorkflow):
    @staticmethod
    def pre_task(x=0, /):
        CALLS.append(("pre_task", x))

    @staticmethod
    def task(zen_cfg):
        CALLS.append(("task", zen_cfg.x))
        return dict(score=float(zen_cfg.x))


def test_a_task_taking_the_config_reads_an_override_named_like_pre_tasks(
    tmp_path,
):
    """The task reads the config `pre_task` ran on, so one taking
    `zen_cfg` reads `x=` there, though `pre_task`'s positional-only `x` does
    not (it keeps its default). Regression: refused as reaching no cell."""
    _PositionalOnlyPreTaskBesideTheConfig().run(
        x=multirun([1, 2]), working_dir=tmp_path
    )
    assert sorted(CALLS) == [("pre_task", 0), ("pre_task", 0), ("task", 1), ("task", 2)]


def test_a_required_positional_only_pre_task_parameter_is_refused_beside_the_config(
    tmp_path,
):
    """A task taking `zen_cfg` fills no positional-only parameter of
    `pre_task`: one that is required, with no `_args_`, still fails every
    cell."""

    class _Required(_PositionalOnlyPreTaskBesideTheConfig):
        @staticmethod
        def pre_task(x, /):
            CALLS.append(("pre_task", x))

    with pytest.raises(ValueError, match="every cell would fail for want of it"):
        _Required().run(x=multirun([1, 2]), working_dir=tmp_path / "s")
    assert CALLS == []


class _PositionalOnlyAfterAPreTask(_PositionalOnly):
    @staticmethod
    def pre_task(zen_cfg):
        _args_from_x(zen_cfg)


def test_a_pre_task_that_writes_args_fills_a_positional_only_parameter(tmp_path):
    """Regression: a cell runs `pre_task` on the config whose `_args_` the
    task's `zen` then reads, so one taking `zen_cfg` may write `_args_` from
    `x`, as a `pre_call` may; `x=` was refused as reaching no cell."""
    _PositionalOnlyAfterAPreTask().run(
        x=multirun([1, 2]), seed=multirun([0, 1]), working_dir=tmp_path
    )
    assert sorted(CALLS) == [(1, 0), (1, 1), (2, 0), (2, 1)]


@pytest.mark.parametrize("given", ["config", "keyword", "raw override"])
def test_an_args_interpolation_hands_a_positional_only_parameter_its_override(
    tmp_path, given
):
    """`_args_=["${x}"]` reads `x` when the job's config resolves, so `x=`
    reaches the positional-only `x` through it, whether `_args_` comes from
    the base config, a `run()` keyword or a raw override."""
    config = {"x": 0, "seed": 0}
    kw: dict = {}
    if given == "config":
        config["_args_"] = ["${x}"]
    elif given == "keyword":
        kw["_args_"] = hydra_list(["${x}"])
    else:
        kw["overrides"] = ["+_args_=[${x}]"]
    _PositionalOnly(OmegaConf.create(config)).run(
        x=multirun([1, 2]), seed=multirun([0, 1]), working_dir=tmp_path, **kw
    )
    assert sorted(CALLS) == [(1, 0), (1, 1), (2, 0), (2, 1)]


class _PositionalOnlyBesideAField(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x=0, /, *, y=0):
        CALLS.append((x, y))
        return dict(score=float(y))


@pytest.mark.parametrize("given", ["config", "keyword", "raw override"])
def test_an_override_another_field_interpolates_reaches_the_task(tmp_path, given):
    """`y: ${x}` hands the task's `y` the value of `x=`, though its
    positional-only `x` keeps its default, whether `y` comes from the base
    config, a `run()` keyword or a raw override. Regression: refused as
    reaching no cell."""
    config = {"x": 0, "y": 0}
    kw: dict = {}
    if given == "config":
        config["y"] = "${x}"
    elif given == "keyword":
        kw["y"] = "${x}"
    else:
        kw["overrides"] = ["y=${x}"]
    _PositionalOnlyBesideAField(OmegaConf.create(config)).run(
        x=multirun([1, 2]), working_dir=tmp_path, **kw
    )
    assert sorted(CALLS) == [(0, 1), (0, 2)]


@pytest.mark.config_group("model")
def test_an_override_a_chosen_group_option_may_read_is_not_refused(
    tmp_path, restore_config_group
):
    """A config group's option is read only as the job composes, so a field
    of it may interpolate `x` (`width: ${x}`): `x=` is not refused then."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(group="model", name="small", node={"width": "${x}"})

    class _Grouped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x=0, /, *, model=None):
            CALLS.append((x, model["width"]))
            return dict(score=float(model["width"]))

    _Grouped(OmegaConf.create({"x": 0, "model": None})).run(
        model="small", x=multirun([1, 2]), working_dir=tmp_path
    )
    assert sorted(CALLS) == [(0, 1), (0, 2)]

    # An option that reads no `x` hands the task none of its values.
    ConfigStore.instance().store(group="model", name="fixed", node={"width": 3})
    CALLS.clear()
    with pytest.raises(ValueError, match="no cell would receive the value given"):
        _Grouped(OmegaConf.create({"x": 0, "model": None})).run(
            model="fixed", x=multirun([1, 2]), working_dir=tmp_path / "s"
        )
    assert CALLS == []


class _RequiredPositionalOnly(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, /, seed=0):
        CALLS.append((x, seed))
        return dict(score=float(x))


@pytest.mark.config_group("args")
@pytest.mark.parametrize(
    "chosen", ["defaults list", "raw override", "raw override at _global_"]
)
def test_positional_values_a_chosen_group_option_gives_are_not_refused(
    tmp_path, restore_config_group, chosen
):
    """A config group's option may give the config its `_args_` (here in
    the `_global_` package), so a required positional-only parameter is not
    refused for want of one when the run chooses such an option, by the
    base config's defaults list or an override. Regression: refused as
    failing every cell, though each cell received `_args_` and ran."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    if chosen == "raw override at _global_":
        store.store(group="args", name="fixed", node={"_args_": [5]})
        config, overrides = {"x": 0}, ["+args@_global_=fixed"]
    else:
        store.store(
            group="args", name="fixed", node={"_args_": [5]}, package="_global_"
        )
        if chosen == "defaults list":
            config, overrides = {"defaults": ["_self_", {"args": "fixed"}], "x": 0}, []
        else:
            config, overrides = {"x": 0}, ["+args=fixed"]
    _RequiredPositionalOnly(OmegaConf.create(config)).run(
        seed=multirun([0, 1]), overrides=overrides, working_dir=tmp_path
    )
    assert sorted(CALLS) == [(5, 0), (5, 1)]


@pytest.mark.config_group("args")
def test_a_chosen_group_option_without_positional_values_is_still_refused(
    tmp_path, restore_config_group
):
    """An option the run chooses that stores no `_args_` gives the task's
    required positional-only parameter nothing: every cell would fail."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(
        group="args", name="none", node={"y": 1}, package="_global_"
    )
    with pytest.raises(ValueError, match="every cell would fail for want of it"):
        _RequiredPositionalOnly(OmegaConf.create({"x": 0})).run(
            seed=multirun([0, 1]), overrides=["+args=none"], working_dir=tmp_path
        )
    assert CALLS == []


class _PositionalOnlyNamedLikeAGroup(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x=0, /, *, y=0, seed=0):
        CALLS.append((x, y, seed))
        return dict(score=float(y))


@pytest.mark.config_group("x")
def test_a_group_named_like_a_positional_only_parameter_chooses_its_option(
    tmp_path, restore_config_group
):
    """``x="fast"`` chooses the option ``fast`` of the config group ``x``,
    which sets ``y``: it gives the task's positional-only ``x`` no value, so
    it is not refused as one no cell would receive.

    Regression: found in review of #501 (Codex), which refused it."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(
        group="x", name="fast", node={"y": 5}, package="_global_"
    )
    _PositionalOnlyNamedLikeAGroup(OmegaConf.create({"y": 0})).run(
        x="fast", seed=multirun([0, 1]), working_dir=tmp_path
    )
    assert sorted(CALLS) == [(0, 5, 0), (0, 5, 1)]


def test_an_override_beside_fields_that_read_other_keys_is_still_refused(tmp_path):
    """`y: ${z}` reads `z`, not `x`: none of `x=`'s values reach the task."""
    config = OmegaConf.create({"x": 0, "y": "${z}", "z": 1})
    with pytest.raises(ValueError, match="no cell would receive the value given"):
        _PositionalOnlyBesideAField(config).run(
            x=multirun([1, 2]), working_dir=tmp_path / "s"
        )
    assert CALLS == []


@pytest.mark.parametrize(
    ("text", "reads"),
    [
        ("${x}", True),
        ("${x.a}", True),
        ("${x[0]}", True),
        ("run_${x}_end", True),
        ("${..x}", True),
        ("${oc.select:x,0}", True),
        ("${oc.env:HOME,${x}}", True),
        ("${xy}", False),
        ("${y.x}", False),
        ("${oc.env:x}", False),
        ("x", False),
        (["${y}", {"k": "${x}"}], True),
        (["${y}", {"k": "${z}"}], False),
    ],
    ids=repr,
)
def test_reads_key_finds_the_interpolations_that_may_read_a_key(text, reads):
    from mushin._hydra import reads_key

    assert reads_key(text, "x") is reads


def test_an_override_beside_args_that_read_no_config_is_still_refused(tmp_path):
    """`_args_` of literals hands the task none of `x=`'s values."""
    with pytest.raises(ValueError, match="no cell would receive the value given"):
        _PositionalOnly().run(
            _args_=hydra_list([5]),
            x=multirun([1, 2]),
            seed=multirun([0, 1]),
            working_dir=tmp_path / "s",
        )
    assert CALLS == []


@pytest.mark.parametrize(
    "value",
    ["${", "a${", "${ab", "${}", "${a b}", "${a}${", "\\${a"],
    ids=repr,
)
@pytest.mark.parametrize("how", ["swept", "fixed", "dry run"])
def test_a_value_whose_interpolation_cannot_be_read_is_refused(tmp_path, value, how):
    """Regression: Hydra keeps each job's override in its config, which reads
    a `${` in it as an interpolation, and one it could not read failed the
    whole sweep before any cell ran, with a ConfigCompositionException whose
    message was empty; a dry run previewed it."""
    kw = (
        dict(x=value, seed=multirun([0, 1]))
        if how == "fixed"
        else dict(x=multirun([value, "b"]))
    )
    with pytest.raises(ValueError) as caught:
        _Received().run(**kw, working_dir=tmp_path / "s", dry_run=how == "dry run")
    message = str(caught.value)
    assert f"`x`'s value {value!r} holds a `${{` that OmegaConf cannot read" in message
    assert CALLS == []


@pytest.mark.parametrize(
    "value", [hydra_list(["${", "b"]), multirun([{"k": "${"}, {"k": "b"}])], ids=repr
)
def test_an_unreadable_interpolation_inside_a_list_or_dict_is_refused(tmp_path, value):
    with pytest.raises(ValueError, match="holds a `\\$\\{` that OmegaConf cannot read"):
        _Received().run(x=value, working_dir=tmp_path / "s")
    assert CALLS == []


@pytest.mark.parametrize("value", ["${seed}", "a$b", "x}${seed}", "${oc.env:HOME,x}"])
def test_a_value_whose_interpolation_can_be_read_still_runs(tmp_path, value):
    wf = _Received()
    wf.run(x=multirun([value, "b"]), seed=3, working_dir=tmp_path)
    assert len(CALLS) == 2


def _config(kind: str):
    """A base config holding `lr`, read from `lrate`, as each documented way
    builds one."""
    from hydra_zen import make_config

    @dataclasses.dataclass
    class Config:
        lr: float = "${lrate}"  # type: ignore[assignment]
        lrate: float = 0.0

    return {
        "make_config": lambda: make_config(lr="${lrate}", lrate=0.0),
        "dataclass": lambda: Config,
        "dataclass instance": lambda: Config(),
        "dict": lambda: {"lr": "${lrate}", "lrate": 0.0},
    }[kind]()


class _Lr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr):
        CALLS.append(lr)
        return dict(score=float(lr))


@pytest.mark.parametrize("workflow", [_Lr, _KwargsWithDefault], ids=["plain", "kwargs"])
@pytest.mark.parametrize(
    "kind", ["make_config", "dataclass", "dataclass instance", "dict"]
)
def test_an_override_of_a_field_of_the_base_config_is_no_typo(tmp_path, workflow, kind):
    """Regression: the check read the base config's fields as a mapping
    alone, so a dataclass config (`make_config`'s) named none, and `lrate=`,
    a field of it that `lr` reads, was refused as a typo of `lr`."""
    workflow(_config(kind)).run(lrate=multirun([1, 2]), working_dir=tmp_path)
    got = [c if workflow is _Lr else c[0] for c in CALLS]
    assert sorted(got) == [1, 2]


@pytest.mark.parametrize("workflow", [_Lr, _KwargsWithDefault], ids=["plain", "kwargs"])
def test_a_near_miss_of_no_field_of_the_base_config_is_still_refused(
    tmp_path, workflow
):
    from hydra_zen import make_config

    with pytest.raises(ValueError, match="did you mean 'lr'"):
        workflow(make_config(lr=0.0)).run(
            lrate=multirun([1, 2]), working_dir=tmp_path / "s"
        )
    assert CALLS == []


# --- values run() writes as their text ---------------------------------------


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


class _Shade(enum.StrEnum):
    LIGHT = "light"


@dataclasses.dataclass
class _PathField:
    x: Path = Path(".")


@dataclasses.dataclass
class _ColorField:
    x: _Color = _Color.RED


@dataclasses.dataclass
class _ShadeField:
    x: _Shade = _Shade.LIGHT


@pytest.mark.parametrize(
    "config, values, labels",
    [
        # A path's text is the platform's: `b\c` on Windows.
        (_PathField, [Path("a"), Path("b/c")], ["a", str(Path("b/c"))]),
        (_ColorField, [_Color.RED, _Color.BLUE], ["_Color.RED", "_Color.BLUE"]),
    ],
    ids=["path", "enum"],
)
def test_a_typed_field_reads_a_value_written_as_its_text_back(
    tmp_path, config, values, labels
):
    """run() writes a Path or an Enum into its override as its text, which a
    field typed as it (`x: Path`) reads back as the value: the task receives
    the value, swept or fixed, and the dataset labels it by its text.
    Regression: a fixed one was refused by its type, though its job read it
    back."""
    wf = _Received(config)
    wf.run(x=multirun(values), working_dir=tmp_path / "swept")
    assert [x for x, _ in CALLS] == values
    assert all(type(x) is type(v) for (x, _), v in zip(CALLS, values, strict=True))
    assert wf.to_xarray()["x"].values.tolist() == labels

    CALLS.clear()
    wf.run(x=multirun(values), working_dir=tmp_path / "swept", resume=True)
    assert CALLS == []  # each cell is found again by its label

    wf.run(x=values[1], working_dir=tmp_path / "fixed")
    assert CALLS == [(values[1], 0)]
    assert type(CALLS[0][0]) is type(values[1])


class _Level(enum.IntEnum):
    LOW = 1
    HIGH = 2


@dataclasses.dataclass
class _LevelField:
    x: _Level = _Level.LOW


@pytest.mark.parametrize(
    "cfg, swept, labels",
    [
        (_ColorField, ["RED", "BLUE"], ["_Color.RED", "_Color.BLUE"]),
        (_ColorField, [_Color.RED, "BLUE"], ["_Color.RED", "_Color.BLUE"]),
        (_ColorField, [_Color.RED, _Color.BLUE], ["_Color.RED", "_Color.BLUE"]),
        (_LevelField, ["LOW", "HIGH"], [1, 2]),
    ],
    ids=["names", "member-and-name", "members", "IntEnum-names"],
)
def test_an_enum_field_is_labelled_as_its_record_holds_it_in_the_run_and_on_reload(
    tmp_path, cfg, swept, labels
):
    """An Enum field receives a member however it is swept, and its cell is
    labelled as the cell's record holds the member (an Enum's as its text,
    an IntEnum's as its int, as JSON writes it), which is all a reload has
    of it: the run's dataset and a reload's select alike.

    Regression: in the run, an element swept by its name was labelled by
    the member its job received, and one swept as a member by its text,
    while a reload labelled each by its record's text: `ds.sel` by the one
    raised KeyError on the other, and one axis mixed members and text."""
    members = list(type(cfg.x))
    wf = _Received(cfg)
    wf.run(x=multirun(swept), working_dir=tmp_path)
    assert {x for x, _ in CALLS} == set(members)
    expected = [(type(v), repr(v)) for v in labels]
    for ds in (wf.to_xarray(), _reloaded(tmp_path)):
        assert _labels(ds) == expected
        for member, label in zip(members, labels, strict=True):
            assert ds["got"].sel(x=label).item() == repr(member)


@pytest.mark.parametrize(
    "given",
    [
        pytest.param(lambda: multirun([Path("a"), Path("b")]), id="swept"),
        pytest.param(lambda: Path("a"), id="fixed"),
        pytest.param(lambda: hydra_list([Path("a")]), id="in-a-list"),
        pytest.param(lambda: multirun([{"p": Path("a")}]), id="in-a-dict"),
    ],
)
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_path_an_untyped_key_would_hand_the_task_as_text_is_refused(
    tmp_path, given, dry_run
):
    """Regression: found in an audit of the zen wrapper. run() wrote a swept
    Path as its text, which an untyped key (every `mushin.sweep` config's)
    hands the task as a str, unseen: `p.exists()` raised in each cell, or
    `p / "f"` did. Refused before launch, with what to pass."""
    with pytest.raises(TypeError) as info:
        _Received().run(x=given(), working_dir=tmp_path / "s", dry_run=dry_run)
    message = str(info.value)
    assert f"{Path('a')!r}" in message  # WindowsPath on Windows
    assert "would reach the task as 'a'" in message
    assert "Pass the text (`str(path)`)" in message
    assert "type the field (`x: Path`" in message
    assert CALLS == []
    assert not (tmp_path / "s").exists()


def test_an_enum_an_untyped_key_would_hand_the_task_as_text_is_refused(tmp_path):
    with pytest.raises(
        TypeError,
        match=r"^`x` sweeps <_Color\.RED: 1>, which would reach the task as "
        r"'_Color\.RED'.*Pass the member's name \(`member\.name`\).*`x: _Color`",
    ):
        _Received().run(x=multirun([_Color.RED]), working_dir=tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_an_object_written_as_its_text_is_refused(tmp_path):
    """An object of no type a field reads text back as reached the task as
    its `str()`, and labelled its cell so."""

    class Model:
        def __str__(self):
            return "Model"

    with pytest.raises(
        TypeError,
        match=r"would reach the task as 'Model'.*Pass a name for it .*config group",
    ):
        _Received().run(x=multirun([Model()]), working_dir=tmp_path / "s")
    assert not (tmp_path / "s").exists()


def _enum_field_takes_a_value() -> bool:
    """Whether the installed OmegaConf's Enum field reads a member by its
    value as well as by its name: 2.4's does (Hydra 1.4 requires it), 2.3's
    (Hydra 1.3's) reads a name only."""
    from omegaconf.errors import ValidationError

    cfg = OmegaConf.structured(_ShadeField)
    try:
        cfg.x = "light"
    except ValidationError:
        return False
    return cfg.x is _Shade.LIGHT


def test_a_str_enum_on_an_enum_field_runs_where_the_field_takes_its_value(tmp_path):
    """A StrEnum is written as its value (`'light'`). An Enum field that
    reads a member by its name only (OmegaConf 2.3) does not take it, so its
    job failed: refused before launch, naming the name to pass. One that
    reads it by its value too (OmegaConf 2.4) hands the task the member, so
    the sweep runs. run() asks the field, so each holds where its OmegaConf
    is installed.

    Regression: the test asserted the refusal alone, which Hydra 1.4's
    OmegaConf 2.4 no longer gives (the hydra-prerelease job)."""
    if _enum_field_takes_a_value():
        _Received(_ShadeField).run(
            x=multirun([_Shade.LIGHT]), working_dir=tmp_path / "s"
        )
        assert CALLS == [(_Shade.LIGHT, 0)]
        assert type(CALLS[0][0]) is _Shade
        return
    with pytest.raises(
        TypeError, match=r"would fail in its job.*by its name: 'LIGHT'\.$"
    ):
        _Received(_ShadeField).run(
            x=multirun([_Shade.LIGHT]), working_dir=tmp_path / "s"
        )
    assert not (tmp_path / "s").exists()


def test_a_number_its_field_does_not_take_as_text_is_refused(tmp_path):
    """A Fraction is written as its text, '1/2', which a float field does
    not take: its job failed. A Decimal is written as '0.1', which a float
    field reads as the float 0.1, not equal to the Decimal (nor does the
    field take the Decimal itself), and an untyped key as the str '0.1':
    each is refused before launch."""
    from decimal import Decimal
    from fractions import Fraction

    with pytest.raises(TypeError, match=r"Fraction\(1, 2\).*would fail in its job"):
        _Received(_FloatField).run(
            x=multirun([Fraction(1, 2)]), working_dir=tmp_path / "s"
        )
    with pytest.raises(
        TypeError, match=r"Decimal\('0\.1'\), which would reach the task as 0\.1:"
    ):
        _Received(_FloatField).run(
            x=multirun([Decimal("0.1")]), working_dir=tmp_path / "s"
        )
    with pytest.raises(
        TypeError, match=r"Decimal\('0\.1'\), which would reach the task as '0\.1':"
    ):
        _Received().run(x=multirun([Decimal("0.1")]), working_dir=tmp_path / "s")
    assert not (tmp_path / "s").exists()
    assert CALLS == []


def test_a_value_its_untyped_key_reads_back_equal_runs(tmp_path):
    """A str-mixin Enum is written as its value, which an untyped key hands
    the task as a str equal to the member: the rule is the value read back,
    not its type."""
    wf = _Received()
    wf.run(x=multirun([_Shade.LIGHT]), working_dir=tmp_path)
    assert CALLS == [("light", 0)]


@pytest.mark.config_group("model")
def test_a_value_written_as_text_for_a_config_group_is_refused(
    tmp_path, restore_config_group
):
    """A config group's override names one of its options."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(group="model", name="big", node={"width": 2})
    config = OmegaConf.create({"x": 0, "model": None})
    with pytest.raises(
        TypeError,
        match=r"^`model` is a config group, whose override names one of its "
        r"options: pass the option's name as a str, not "
        + re.escape(repr(Path("big"))),
    ):
        _Received(config).run(model=Path("big"), working_dir=tmp_path / "s")
    assert not (tmp_path / "s").exists()


@pytest.mark.config_group("model")
def test_a_value_written_as_text_under_a_swept_group_is_refused(
    tmp_path, restore_config_group
):
    """Each job's option types what lies under a swept group, and the
    config composed before launch holds only its default's: what a job
    makes of the text is not known there."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(group="model", name="big", node={"path": "a"})
    cs.store(group="model", name="small", node={"path": "b"})
    config = OmegaConf.create({"x": 0, "model": None})
    with pytest.raises(
        TypeError,
        match=r"^`model\.path` lies under the config group `model`, which this "
        r"run sweeps",
    ):
        _Received(config).run(
            model=multirun(["big", "small"]),
            **{"model.path": Path("c")},
            working_dir=tmp_path / "s",
        )
    assert not (tmp_path / "s").exists()


def test_a_collection_is_refused_with_its_items_as_a_list(tmp_path):
    """A set, bytes, a generator or a dict view is a collection of values,
    which run() writes as one only as a list or a dict: fixed, it is refused
    by its type, naming those; swept, by what its job would read of its
    text, with the list to pass."""
    for fixed in ({1, 2}, b"ab", (i for i in (1, 2)), {"a": 1}.keys()):
        with pytest.raises(TypeError, match=r"^`x` must be of type"):
            _Received().run(x=fixed, working_dir=tmp_path / "s")
    with pytest.raises(
        TypeError, match=r"Pass its items as a list \(`sorted\(value\)`\)"
    ):
        _Received().run(x=multirun([{1, 2}]), working_dir=tmp_path / "s")
    with pytest.raises(TypeError, match=r"\(`value\.decode\(\)`\)"):
        _Received().run(x=multirun([b"ab"]), working_dir=tmp_path / "s")
    assert not (tmp_path / "s").exists()


def test_a_field_that_converts_the_value_itself_runs(tmp_path):
    """A field's type, not run()'s text, decides what the task receives: a
    `str` field makes '/data/a' of `Path("/data/a")`, as it makes '1' of 1,
    written as text or not.

    Regression: found in review of the check of values written as text,
    which refused it, as an untyped key's text."""
    wf = _Received(_StrField)
    paths = [Path("/data/a"), Path("/data/b")]
    text = [str(p) for p in paths]  # `\data\a` on Windows
    wf.run(x=multirun(paths), working_dir=tmp_path)
    assert sorted(x for x, _ in CALLS) == text
    assert wf.to_xarray()["x"].values.tolist() == text


class _Size(enum.StrEnum):
    BIG = "big"
    SMALL = "small"


class _Depth(enum.IntEnum):
    DEEP = 3


class _Model(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        CALLS.append((dict(model), 0))
        return dict(score=float(model["width"]))


@pytest.mark.config_group("model")
def test_a_str_or_int_enum_written_as_its_plain_value_runs_on_a_group(
    tmp_path, restore_config_group
):
    """A StrEnum is written as its str and an IntEnum as its int: the same
    override as the plain value's, so it names a config group's option, or
    sets a key under a swept group, as that value does.

    Regression: found in review of the check of values written as text,
    which refused every such value there, as one written as its text."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(group="model", name="big", node={"width": 2, "depth": 1})
    cs.store(group="model", name="small", node={"width": 1, "depth": 1})
    config = OmegaConf.create({"model": None})
    _Model(config).run(
        model=multirun([_Size.BIG, _Size.SMALL]), working_dir=tmp_path / "a"
    )
    assert sorted(m["width"] for m, _ in CALLS) == [1, 2]
    CALLS.clear()
    _Model(config).run(model=_Size.BIG, working_dir=tmp_path / "b")
    assert [m["width"] for m, _ in CALLS] == [2]
    CALLS.clear()
    # A key the config holds, under a group the overrides sweep.
    _Model(OmegaConf.create({"model": {"width": 0, "depth": 1}})).run(
        overrides=["+model=big,small"],
        **{"model.depth": _Depth.DEEP},
        working_dir=tmp_path / "c",
    )
    assert sorted((m["width"], m["depth"]) for m, _ in CALLS) == [(1, 3), (2, 3)]


@dataclasses.dataclass
class _PathModel:
    path: Path = Path(".")


class _ModelPath(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        CALLS.append((model.path, 0))
        return dict(score=1.0)


@pytest.mark.config_group("model")
@pytest.mark.parametrize("choice", ["big", _Size.BIG], ids=["str", "StrEnum"])
@pytest.mark.parametrize("typed", [True, False], ids=["typed", "untyped"])
def test_a_fixed_group_option_types_the_keys_under_it_however_it_is_chosen(
    tmp_path, restore_config_group, choice, typed
):
    """The option a fixed keyword chooses types what lies under its group in
    every job, whether the keyword names it as a str or as a StrEnum, which
    is written as that str: a ``Path`` swept under it passes the check of
    values written as text where the option types its field, and is refused
    where it does not. (A dry run: the check is run()'s, before launch.)

    Regression: found in review of #501 (Codex): the check composed without
    the StrEnum's choice, since a StrEnum is itself written as its text,
    found ``model.path`` untyped there, and refused the paths."""
    from hydra.core.config_store import ConfigStore

    node = _PathModel if typed else {"path": "."}
    ConfigStore.instance().store(group="model", name="big", node=node)

    def run():
        return _ModelPath(OmegaConf.create({"model": None})).run(
            model=choice,
            **{"model.path": multirun([Path("a"), Path("b")])},
            working_dir=tmp_path,
            dry_run=True,
        )

    if typed:
        assert run()["num_cells"] == 2
    else:
        with pytest.raises(TypeError, match=r"would reach the task as 'a'"):
            run()
    assert CALLS == []


@pytest.mark.config_group("model")
@pytest.mark.parametrize("choice", ["big", _Size.BIG], ids=["str", "StrEnum"])
def test_a_path_swept_under_a_fixed_group_option_reaches_the_task_as_a_path(
    tmp_path, restore_config_group, choice
):
    """The run the dry run above checks, launched: the option a fixed
    keyword chooses, named as a str or a StrEnum, types ``model.path`` in
    every job, so the task receives each swept ``Path`` as a ``Path``, one
    job per value.

    Regression: two fixes meet here. The check of values written as text
    refused the paths until it composed with the StrEnum's choice (above),
    and until a key the chosen option holds took ``++``, every job failed to
    append ``model.path`` onto it ("An item is already at 'model.path'")."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(group="model", name="big", node=_PathModel)
    _ModelPath(OmegaConf.create({"model": None})).run(
        model=choice,
        **{"model.path": multirun([Path("a"), Path("b")])},
        working_dir=tmp_path,
    )
    assert sorted(path for path, _ in CALLS) == [Path("a"), Path("b")]
    assert all(isinstance(path, Path) for path, _ in CALLS)


class _Which(enum.Enum):
    BIG = "big"


class _Unknown(enum.StrEnum):
    HUGE = "huge"


@pytest.mark.config_group("model")
def test_a_fixed_group_choice_that_names_no_option_leaves_what_lies_under_it(
    tmp_path, restore_config_group
):
    """A choice that composes no option tells nothing of the fields under
    its group. A plain Enum's text names no option, and run() refuses the
    group's own value; a StrEnum's text names one that is not there, which
    `launch` reports as Hydra does. Neither is refused for the ``Path``
    under the group, which no option types."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(group="model", name="big", node=_PathModel)

    def run(choice):
        return _ModelPath(OmegaConf.create({"model": None})).run(
            model=choice,
            **{"model.path": multirun([Path("a"), Path("b")])},
            working_dir=tmp_path,
            dry_run=True,
        )

    with pytest.raises(TypeError, match=r"`model` is a config group"):
        run(_Which.BIG)
    assert run(_Unknown.HUGE)["num_cells"] == 2
    assert CALLS == []


@pytest.mark.parametrize(
    "plugin",
    [
        pytest.param(dict(launcher="rq"), id="launcher"),
        pytest.param(dict(sweeper="no_such_sweeper"), id="sweeper"),
    ],
)
def test_a_dry_run_of_a_value_written_as_text_previews_without_its_plugin(
    tmp_path, plugin
):
    """A launcher or sweeper types no task field: the check of values
    written as text composes without it, so a sweep previewed where its
    plugin is not installed (a cluster sweep on a laptop) previews, as a
    sweep of plain values does.

    Regression: found in review of that check, which composed with them and
    raised Hydra's MissingConfigException in a dry run."""
    try:
        import hydra_plugins.hydra_rq_launcher  # noqa: F401

        pytest.skip("hydra-rq-launcher installed; missing-plugin path unreachable")
    except ImportError:
        pass
    preview = _Received(_PathField).run(
        x=multirun([Path("a"), Path("b")]), working_dir=tmp_path, dry_run=True, **plugin
    )
    assert preview["num_cells"] == 2
    assert CALLS == []


def test_an_object_whose_equality_raises_is_refused_as_not_the_value(tmp_path):
    """A user's `__eq__` may raise for the text the job holds (reading an
    attribute a str lacks): that is not the value, and run() says so.

    Regression: found in review: the AttributeError escaped from run()."""

    class Named:
        def __init__(self, name):
            self.name = name

        def __eq__(self, other):
            return self.name == other.name

        __hash__ = object.__hash__

        def __str__(self):
            return self.name

    with pytest.raises(TypeError, match=r"would reach the task as 'a'"):
        _Received().run(
            x=multirun([Named("a")]), working_dir=tmp_path / "s", dry_run=True
        )
    assert not (tmp_path / "s").exists()
