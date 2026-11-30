# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""SPIKE: swept values passed to jobs as data (`mushin._token_axes`).

The spike's tests 1-7 (docs/superpowers/specs/2026-11-29-swept-values-as-data.md).
Each sweep here runs with the spike's flag on (``MUSHIN_TOKEN_AXES=1``)
unless it says otherwise; the flag-off runs are the reference.
"""

from __future__ import annotations

import json
import math
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import hypothesis.strategies as st
import pytest
import xarray as xr
from hypothesis import HealthCheck, assume, given, settings
from omegaconf import OmegaConf

import _token_axes_tasks as tasks
from mushin import _token_axes, multirun
from mushin._token_axes import decode, encode
from mushin.workflows import MultiRunMetricsWorkflow

TESTS = Path(__file__).resolve().parent

#: Values `run()` refuses before launch today, or crashes on (None).
REFUSED = [None, "true", "it's", "héllo", "a#b", "1"]
#: The advisor's further cases: values that run today as text, but are
#: outside the whitelist, so the flag makes their axis a token axis.
TOKENIZED = [*REFUSED, {"a b": 1}, [None, "x"]]


@pytest.fixture
def tokens_on(monkeypatch):
    monkeypatch.setenv(_token_axes.ENV_FLAG, "1")


@pytest.fixture
def calls(monkeypatch, tmp_path):
    """Count task calls across processes (`_token_axes_tasks._count_call`)."""
    path = tmp_path / "calls.jsonl"
    monkeypatch.setenv("MUSHIN_TOKEN_TEST_CALLS", str(path))
    # A submitit or joblib job imports the tasks by name.
    pp = [str(TESTS), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in pp if p))
    return tasks.calls


def _task_overrides(wd: Path) -> list[str]:
    loaded = OmegaConf.load(wd / "multirun.yaml")
    return list(OmegaConf.to_container(loaded.hydra.overrides.task, resolve=False))


# --- the codec ---------------------------------------------------------------

_scalars = (
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text()
)
_plain = st.recursive(
    _scalars,
    lambda children: (
        st.lists(children, max_size=3)
        | st.dictionaries(
            st.none()
            | st.booleans()
            | st.integers()
            | st.floats(allow_nan=False)
            | st.text(),
            children,
            max_size=3,
        )
    ),
    max_leaves=8,
)


def _same(a: Any, b: Any) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a):
        return math.isnan(b)
    if type(a) is not type(b):
        return False
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return list(a) == list(b) and all(_same(a[k], b[k]) for k in a)
    return a == b or (isinstance(a, float) and str(a) == str(b))


@given(_plain)
def test_a_token_gives_back_its_value_exactly(value):
    token = encode(value)
    assert token.startswith("mushin_")
    assert set(token[len("mushin_") :]) <= set("0123456789abcdef")
    assert _same(decode(token), value)


@given(_plain)
@settings(suppress_health_check=[HealthCheck.too_slow])
def test_hydra_reads_a_token_back_unchanged(value):
    """As the basic sweeper writes it into a job's override, and as the job
    and every reader parse it again."""
    from mushin.workflows import _job_read, _override_parser

    token = encode(value)
    (sweep,) = _override_parser().parse_overrides([f"+k=choice({token})"])
    (job,) = list(sweep.sweep_string_iterator())
    assert job == token
    assert _job_read(job) == token


# --- the boundary helper ----------------------------------------------------


def test_the_applier_takes_python_values_as_hydra_takes_parsed_ones():
    """`apply_value_overrides` pins Hydra's private applier: an ADD of a
    missing key adds it, a CHANGE of a typed field converts and validates."""
    from omegaconf.errors import ValidationError

    from mushin._hydra import apply_value_overrides

    @dataclass
    class C:
        n: int = 0
        s: str = "x"

    cfg = OmegaConf.structured(C)
    apply_value_overrides([("new", {"a b": [None]}, True), ("s", 1, False)], cfg)
    assert cfg.new == {"a b": [None]} and cfg.s == "1"
    with pytest.raises(Exception) as err:
        apply_value_overrides([("n", "x", False)], cfg)
    assert isinstance(err.value.__cause__ or err.value, ValidationError)


# --- 1. refused or crashing values reach the task --------------------------


def test_the_values_refused_today_are_refused_with_the_flag_off(tmp_path):
    """The reference: with the flag off each of these is refused before
    launch, or (None) crashes in Hydra's parser."""
    from hydra.errors import OverrideParseException

    for value in REFUSED:
        with pytest.raises((ValueError, OverrideParseException)):
            tasks.echo.run(
                x=multirun([1]),
                tag=multirun([value, "plain"]),
                working_dir=str(tmp_path / "off"),
                dry_run=True,
            )


@pytest.mark.usefixtures("tokens_on")
def test_refused_values_reach_the_task_as_written(tmp_path):
    wd = tmp_path / "s"
    ds = tasks.echo.run(
        x=multirun([1, 2]), tag=multirun(TOKENIZED), working_dir=str(wd)
    )
    # Every cell's task got the value itself.
    assert [str(r) for r in ds["rep"].sel(x=1).values] == [repr(v) for v in TOKENIZED]
    # Only the axis outside the whitelist is a token axis.
    overrides = _task_overrides(wd)
    assert overrides[0] == "+x=choice(1,2)"
    assert overrides[1].startswith("+_mushin_add.tag=choice(mushin_")
    # Each job's config holds the value, not the token or the reserved key.
    cfg = OmegaConf.load(wd / "0" / ".hydra" / "config.yaml")
    assert "_mushin_add" not in cfg and cfg.tag is None
    # The dataset's coordinates are the values (lists and dicts as text, as
    # for a list axis today), and a reload gives the same dataset.
    assert ds["tag"].values.tolist()[:4] == [None, "true", "it's", "héllo"]
    loaded = tasks.echo.workflow_cls().load_from_dir(wd, "mushin_metrics.json")
    xr.testing.assert_equal(loaded.to_xarray(), ds)


@pytest.mark.usefixtures("tokens_on")
def test_a_target_job_dir_with_a_hash_runs(tmp_path):
    """`target_job_dirs=` sweeps paths as strings; one Hydra cannot write
    unquoted ('#') is refused today (#319). As a token axis it runs."""

    class First(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(m=float(a))

    class Second(MultiRunMetricsWorkflow):
        @staticmethod
        def task(job_dir):
            return dict(m=1.0, d=str(job_dir))

    first = First()
    first.run(a=multirun([1, 2]), working_dir=str(tmp_path / "a#b"))
    second = Second()
    second.run(
        target_job_dirs=first.multirun_working_dirs,
        working_dir=str(tmp_path / "second"),
    )
    assert second.target_dir_multirun_overrides["a"] == [1, 2]
    dirs = [str(d) for d in second.to_xarray()["d"].values]
    assert dirs == [str(Path(d).resolve()) for d in first.multirun_working_dirs]


@pytest.mark.usefixtures("tokens_on")
def test_dict_keys_hydra_cannot_write_reach_the_task(tmp_path):
    """Refused today (Hydra has no quoted dict key); data in a token."""
    keys = ["1", "1.5", "a ", "a:0,b", "true", "null", "a=b"]

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(d):
            d = OmegaConf.to_container(d) if OmegaConf.is_config(d) else d
            return dict(r=repr(d))

    wf = W()
    wf.run(d=multirun([{k: 0} for k in keys]), working_dir=str(tmp_path / "s"))
    assert [str(r) for r in wf.to_xarray()["r"].values] == [repr({k: 0}) for k in keys]


# --- 2. the token path hashes as the text path does ------------------------


@dataclass
class _Fields:
    any_: Any = 0
    int_: int = 0
    float_: float = 0.0
    str_: str = "s"
    bool_: bool = False
    opt_str: Optional[str] = None  # noqa: UP045 - OmegaConf's own form
    list_: list[Any] = field(default_factory=list)
    dict_: dict[str, Any] = field(default_factory=dict)


_FIELDS = [None, *(f.name for f in _Fields.__dataclass_fields__.values())]

_text = st.text(
    alphabet=st.sampled_from(list("ab1 ,='\"\\#:[]{}()é-._")),
    max_size=6,
).filter(lambda s: "${" not in s and s != "???") | st.sampled_from(
    ["true", "null", "1", "1.5", "nan", "inf", "[1]", "{a:1}"]
)
_value = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-(10**6), 10**6)
    | st.floats(allow_nan=True, allow_infinity=True, width=64)
    | _text,
    lambda children: (
        st.lists(children, max_size=3)
        | st.dictionaries(st.sampled_from(["a", "b c", "1", 2]), children, max_size=2)
    ),
    max_leaves=5,
)


def _compose_all(base, overrides_by_path: dict[str, list[str]], tokens: set[str]):
    """Each path's job config, composed as a job's is, its tokens applied
    where the path is in ``tokens``; an exception where it fails."""
    from hydra import initialize
    from hydra.core.global_hydra import GlobalHydra
    from hydra.types import RunMode
    from omegaconf import open_dict

    from mushin._hydra import VERSION_BASE_DEFAULT, store_config, version_base_kwargs
    from mushin._token_axes import apply_tokens

    store_config("token_probe", base)
    out = {}
    with initialize(config_path=None, **version_base_kwargs(VERSION_BASE_DEFAULT)):
        loader = GlobalHydra.instance().config_loader()
        for path, overrides in overrides_by_path.items():
            try:
                cfg = loader.load_configuration(
                    "token_probe", overrides, RunMode.RUN, from_shell=False
                )
                if path in tokens:
                    apply_tokens(cfg)
                with open_dict(cfg):
                    del cfg["hydra"]
                out[path] = cfg
            except Exception as e:  # noqa: BLE001 - compared below
                out[path] = e
    return out


@given(
    name=st.sampled_from(_FIELDS),
    to_dictconfig=st.booleans(),
    value=_value,
)
@settings(
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
    deadline=None,
)
def test_the_token_path_hashes_as_the_text_path(name, to_dictconfig, value):
    """For every value the fixed text path composes (the reference the
    advisor's check matched), the token path composes the same config, with
    the same `config_hash`; and so does the swept text path, where it gives
    what the fixed one gives (a value that runs today)."""
    from hydra.errors import OverrideParseException

    from mushin._resume import config_fingerprint
    from mushin.workflows import (
        _cfg_missing_or_none,
        _override_parser,
        _to_override_element,
    )

    base: Any = _Fields
    if to_dictconfig:
        base = OmegaConf.create(OmegaConf.to_container(OmegaConf.structured(_Fields)))
    key = name or "added"
    add = _cfg_missing_or_none(base, key)
    prefix = "+" if add else ""
    root = _token_axes.ROOT_ADD if add else _token_axes.ROOT_SET
    try:
        element = _to_override_element(value)
    except ValueError:
        assume(False)  # a dict key Hydra cannot write: refused today
    try:
        (sweep,) = _override_parser().parse_overrides(
            [f"{prefix}{key}=choice({element})"]
        )
        (job_text,) = list(sweep.sweep_string_iterator())
        swept = [f"{prefix}{key}={job_text}"]
    except OverrideParseException:
        swept = None  # crashes today (None, top level)
    paths = {
        "fixed": [f"{prefix}{key}={element}"],
        # A job's own override, as the basic sweeper writes it.
        "token": [f"+{root}.{key}={encode(value)}"],
    }
    if swept is not None:
        paths["swept"] = swept
    got = _compose_all(base, paths, tokens={"token"})
    fixed, token = got["fixed"], got["token"]
    assume(not isinstance(fixed, Exception))
    assert not isinstance(token, Exception), (paths, token)
    assert config_fingerprint(token) == config_fingerprint(fixed)
    assert OmegaConf.to_container(token) == OmegaConf.to_container(fixed) or (
        # NaN != NaN; the fingerprint above compared them as text
        "nan" in json.dumps(OmegaConf.to_container(fixed), default=str).lower()
    )
    swept_cfg = got.get("swept")
    if swept_cfg is not None and not isinstance(swept_cfg, Exception):
        if config_fingerprint(swept_cfg) == config_fingerprint(fixed):
            assert config_fingerprint(token) == config_fingerprint(swept_cfg)


# --- 3. a sweep made with the flag off resumes with it on --------------------

_LISTS = dict(
    x=multirun([[1, 2], [3]]),
    d=multirun([{"a": 1}, {"a": 2, "b": [None, "z"]}]),
)


def test_a_text_sweep_resumes_as_a_token_sweep(tmp_path, monkeypatch, calls):
    wd = str(tmp_path / "s")
    first = tasks.lists.run(working_dir=wd, **_LISTS)
    assert len(calls()) == 4
    assert not any("_mushin_" in o for o in _task_overrides(Path(wd)))

    monkeypatch.setenv(_token_axes.ENV_FLAG, "1")
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no fingerprint or grid warning
        again = tasks.lists.run(working_dir=wd, resume=True, **_LISTS)
    assert len(calls()) == 4  # no cell ran again
    assert all("_mushin_" in o for o in _task_overrides(Path(wd)))
    xr.testing.assert_equal(again["rep"], first["rep"])


@pytest.mark.skipif(sys.platform == "win32", reason="submitit's local executor")
def test_a_text_sweep_resumes_as_a_token_sweep_under_submitit_local(
    tmp_path, monkeypatch, calls
):
    pytest.importorskip("hydra_plugins.hydra_submitit_launcher")
    local = dict(launcher="submitit_local", launcher_config={"timeout_min": 2})
    wd = tmp_path / "s"
    tasks.lists.run(working_dir=str(wd), **_LISTS, **local)
    jobs = sorted((wd / ".submitit").iterdir())
    assert len(calls()) == 4

    monkeypatch.setenv(_token_axes.ENV_FLAG, "1")
    again = tasks.lists.run(working_dir=str(wd), resume=True, **_LISTS, **local)
    assert sorted((wd / ".submitit").iterdir()) == jobs  # no job submitted
    assert len(calls()) == 4
    assert again["v"].values.tolist() == [[2.0, 2.0], [1.0, 1.0]]


@pytest.mark.skipif(sys.platform == "win32", reason="submitit's local executor")
@pytest.mark.usefixtures("tokens_on")
def test_token_axes_run_under_submitit_local(tmp_path, calls):
    pytest.importorskip("hydra_plugins.hydra_submitit_launcher")
    local = dict(launcher="submitit_local", launcher_config={"timeout_min": 2})
    values = [None, "it's", {"a b": [None]}]
    ds = tasks.echo.run(
        x=multirun([1]), tag=multirun(values), working_dir=str(tmp_path / "s"), **local
    )
    assert [str(r) for r in ds["rep"].values.ravel()] == [repr(v) for v in values]
    assert os.getpid() not in ds["pid"].values.tolist()


@pytest.mark.usefixtures("tokens_on")
def test_token_axes_run_under_joblib(tmp_path, calls):
    pytest.importorskip("hydra_plugins.hydra_joblib_launcher")
    values = [None, "it's", {"a b": [None]}, "héllo"]
    ds = tasks.echo.run(
        x=multirun([1, 2]),
        tag=multirun(values),
        working_dir=str(tmp_path / "s"),
        launcher="joblib",
        launcher_config={"n_jobs": 2},
    )
    assert [str(r) for r in ds["rep"].sel(x=2).values] == [repr(v) for v in values]


def test_a_text_sweeps_cache_is_hit_by_a_token_sweep(tmp_path, monkeypatch, calls):
    cache = str(tmp_path / "cache")
    tasks.lists.run(working_dir=str(tmp_path / "a"), cache_dir=cache, **_LISTS)
    assert len(calls()) == 4
    monkeypatch.setenv(_token_axes.ENV_FLAG, "1")
    ds = tasks.lists.run(working_dir=str(tmp_path / "b"), cache_dir=cache, **_LISTS)
    assert len(calls()) == 4  # every cell from the cache, in a fresh dir
    assert all("_mushin_" in o for o in _task_overrides(tmp_path / "b"))
    assert ds["v"].notnull().all()


# --- 4. a mixed sweep with sample= keeps its job numbers ---------------------


def _combos_by_job(wd: Path) -> dict[int, tuple]:
    out = {}
    for status in wd.glob("*/mushin_cell_status.json"):
        record = json.loads(status.read_text())
        if record["status"] == "completed":
            out[record["job_num"]] = json.dumps(record["combo"], sort_keys=True)
    return out


@pytest.mark.config_group("tokgrp")
def test_a_mixed_sweep_samples_the_same_cells(
    tmp_path, monkeypatch, restore_config_group
):
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    cs = ConfigStore.instance()
    for option in ("small", "big"):
        cs.store(group="tokgrp", name=option, node=make_config(width=len(option)))

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed, tag, tokgrp):
            return dict(v=float(seed) + tokgrp.width, rep=repr(tag))

    kwargs = dict(
        overrides=["+seed=0,1"],
        tag=multirun([[1], [2, None], [3]]),
        tokgrp=multirun(["small", "big"]),
        sample=5,
    )
    W(make_config(tokgrp=None)).run(working_dir=str(tmp_path / "off"), **kwargs)
    monkeypatch.setenv(_token_axes.ENV_FLAG, "1")
    W(make_config(tokgrp=None)).run(working_dir=str(tmp_path / "on"), **kwargs)
    overrides = _task_overrides(tmp_path / "on")
    assert overrides[0] == "+seed=0,1"
    assert overrides[1].startswith("+_mushin_add.tag=choice(mushin_")
    assert overrides[2] == "+tokgrp=choice('small','big')"  # a group stays text
    off, on = _combos_by_job(tmp_path / "off"), _combos_by_job(tmp_path / "on")
    assert len(off) == 5
    assert on == off


# --- 5. the task and a Hydra callback see the values in config.yaml ----------


@pytest.mark.usefixtures("tokens_on")
def test_callbacks_and_the_saved_config_hold_the_values(tmp_path, monkeypatch, calls):
    probe = tmp_path / "probe.jsonl"
    monkeypatch.setenv("MUSHIN_TOKEN_TEST_PROBE", str(probe))
    values = [None, "true", {"a b": [None]}]
    wd = tmp_path / "s"
    tasks.echo.run(
        x=multirun([1]),
        tag=multirun(values),
        working_dir=str(wd),
        overrides=["+hydra.callbacks.probe._target_=_token_axes_tasks.ConfigProbe"],
    )
    seen = [json.loads(line)["cfg"] for line in probe.read_text().splitlines()]
    assert seen == [repr({"x": 1, "tag": v}) for v in values]
    for i, v in enumerate(values):
        saved = OmegaConf.load(wd / str(i) / ".hydra" / "config.yaml")
        assert OmegaConf.to_container(saved) == {"x": 1, "tag": v}
    assert [c["tag"] for c in calls()] == [repr(v) for v in values]


# --- 6. hydra.sweep.subdir interpolating a token axis ------------------------


@pytest.mark.usefixtures("tokens_on")
def test_a_subdir_interpolating_a_token_axis(tmp_path, calls):
    wd = tmp_path / "s"
    ds = tasks.echo.run(
        x=multirun([1, 2]),
        tag=multirun(["true", "héllo", "it's"]),
        working_dir=str(wd),
        overrides=["hydra.sweep.subdir=${x}_${tag}"],
    )
    assert {p.name for p in wd.iterdir() if p.is_dir()} == {
        f"{x}_{t}" for x in (1, 2) for t in ("true", "héllo", "it's")
    }
    assert ds["v"].notnull().all()
    assert [str(r) for r in ds["rep"].sel(x=1).values] == [
        "'true'",
        "'héllo'",
        '"it\'s"',
    ]


# --- with the flag on, what stays text ---------------------------------------


@pytest.mark.usefixtures("tokens_on")
@pytest.mark.parametrize(
    "values",
    [
        [1, 2.5, True],  # numbers and bools
        ["a", "b c", "C:\\data"],  # strings Hydra reads back as themselves
        ["${base}", None],  # an interpolation keeps the axis text
    ],
)
def test_an_axis_in_the_whitelist_stays_text(values):
    assert _token_axes.token_values("k", multirun(values)) is None


def test_with_the_flag_off_nothing_is_a_token_axis(tmp_path):
    wd = tmp_path / "s"
    tasks.lists.run(working_dir=str(wd), **_LISTS)
    hydra = OmegaConf.load(wd / "0" / ".hydra" / "hydra.yaml").hydra
    assert hydra.sweeper._target_.startswith("hydra._internal")
    assert not any("_mushin_" in o for o in _task_overrides(wd))


# --- 8. a HydraDDP child rank reads the values -------------------------------


@pytest.mark.usefixtures("tokens_on")
@pytest.mark.filterwarnings("ignore::UserWarning", "ignore::DeprecationWarning")
def test_a_hydra_ddp_child_rank_reads_the_values(tmp_path):
    """HydraDDP starts each child rank from the job's saved config.yaml, so
    that file must hold the values. Two CPU processes over gloo: the GPU
    tests skip without two GPUs."""
    pytest.importorskip("pytorch_lightning")
    from hydra_zen import builds, make_config
    from pytorch_lightning import Trainer

    from mushin.lightning import HydraDDP
    from mushin.testing.lightning import SimpleLightningModule

    trainer = builds(
        Trainer,
        max_epochs=1,
        accelerator="cpu",
        devices=2,
        strategy=builds(HydraDDP),
        fast_dev_run=True,
        enable_progress_bar=False,
        logger=False,
        enable_checkpointing=False,
    )

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(trainer, module, tag):
            trainer.fit(module)
            tag = OmegaConf.to_container(tag) if OmegaConf.is_config(tag) else tag
            return dict(r=repr(tag))

    values = [None, "it's", {"a b": [None]}]
    wd = tmp_path / "s"
    wf = W(make_config(trainer=trainer, module=builds(SimpleLightningModule)))
    wf.run(working_dir=str(wd), tag=multirun(values))
    assert [str(r) for r in wf.to_xarray()["r"].values] == [repr(v) for v in values]
    for i, v in enumerate(values):
        child = OmegaConf.load(wd / str(i) / ".pl_hydra_rank_1" / "config.yaml")
        assert child.tag == v if v is not None else child.tag is None
        assert not [k for k in child if str(k).startswith("_mushin")]
