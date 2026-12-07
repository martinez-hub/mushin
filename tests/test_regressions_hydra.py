# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs at mushin's boundary with Hydra: the
``version_base`` it passes, the configs it stores, the launch, the sweep dir
``run()`` reads before it, the checks made before anything is written, and
the files a run reads back with ``torch.load``.

The suite runs on hydra-core 1.3. Where a bug showed only on Hydra 1.4, a
test either switches on the 1.4 rule mushin applies (as
``tests/test_upstream_internals.py`` does), or models what 1.4 does at the
seam (a ConfigStore that warns on a name stored twice), or skips on 1.3.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import enum
import itertools
import pickle
import re
import string
import tempfile
import warnings
from pathlib import Path
from typing import Any

import hypothesis.strategies as st
import numpy as np
import pytest
from hydra.experimental.callback import Callback
from hypothesis import HealthCheck, example, given, settings
from hypothesis.extra import numpy as hnp
from omegaconf import MISSING

from _global_state import logging_kept
from mushin import MultiRunMetricsWorkflow, _hydra, multirun
from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    NotSet,
    forget_config,
    hydra_at_least_14,
    resolve_version_base,
    version_base_kwargs,
)

# Sweeps write into a fresh dir per example, under the test's tmp_path.
_SWEEP = settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)


def _fresh(tmp_path: Path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _shown(seen) -> list[str]:
    """The warnings a user sees by default: all but the deprecations, which
    Python hides outside ``__main__``."""
    return [
        f"{w.category.__name__}: {w.message}"
        for w in seen
        if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning))
    ]


# --- version_base ---------------------------------------------------------------


def _copied(value, steps):
    for step in steps:
        if step == "copy":
            value = copy.copy(value)
        elif step == "deepcopy":
            value = copy.deepcopy(value)
        else:
            value = pickle.loads(pickle.dumps(value))
    return value


@settings(deadline=None)
@given(
    given_=st.one_of(
        st.tuples(
            st.just("default"),
            st.lists(st.sampled_from(["copy", "deepcopy", "pickle"]), max_size=3),
        ),
        st.tuples(st.just("none"), st.just(None)),
        st.tuples(st.just("marker"), st.sampled_from(["mushin", "hydra_zen"])),
        st.tuples(
            st.just("explicit"),
            st.sampled_from(["1.1", "1.2", "1.3", "1.4"])
            | st.from_regex(r"\A[0-9]\.[0-9]{1,2}\Z"),
        ),
    ),
    hydra14=st.booleans(),
)
@example(given_=("default", []), hydra14=True).via(
    "#437: Hydra 1.4 warned at every run() over the default version_base"
)
@example(given_=("default", ["pickle"]), hydra14=True).via(
    "#437 review: an unpickled default was passed to Hydra 1.4 as an explicit 1.3"
)
def test_version_base_reaches_hydra_only_where_it_means_something(given_, hydra14):
    """For anything a caller passes as ``version_base`` (the default, however
    copied or unpickled; None; mushin's or hydra-zen's "leave it out"
    marker; an explicit version), on Hydra 1.3's rules or 1.4's: the default
    and None are left out on 1.4, which deprecates the parameter and warns
    whenever it is given; the default is a plain "1.3" on 1.3; a marker is
    always left out; an explicit version is always passed as given.

    Regression: unreleased (77312ef, #437): run() passed its default to
    Hydra 1.4, which warned at every call; and the default was recognised by
    identity, so a copied or unpickled one was passed as an explicit "1.3".
    """
    kind, detail = given_
    if kind == "default":
        value = _copied(VERSION_BASE_DEFAULT, detail)
    elif kind == "marker":
        if detail == "hydra_zen":
            from hydra_zen._launch import _NotSet as value
        else:
            value = NotSet
    else:
        value = detail
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(_hydra, "hydra_at_least_14", lambda: hydra14)
        resolved = resolve_version_base(value)
        kwargs = version_base_kwargs(value)
    if kind == "marker" or (hydra14 and kind in ("default", "none")):
        assert resolved is NotSet
        assert kwargs == {}
        return
    expected = {"default": "1.3", "none": None}.get(kind, value)
    assert resolved == expected
    # What Hydra's own initialize and main receive: a plain str or None.
    assert type(resolved) is type(expected)
    assert kwargs == {"version_base": expected}


# --- the ConfigStore --------------------------------------------------------------


def _hydra_14_store(mp: pytest.MonkeyPatch, takes_replace: bool) -> None:
    """Hydra 1.4's ConfigStore policy on the installed Hydra: a top-level
    name stored again without ``replace=True`` warns (Hydra 1.5 raises).
    ``takes_replace`` says whether this store takes ``replace=`` (1.4) or
    not (1.3); mushin's check of that is answered for it, so its cached
    answer about the real store is not changed. A real store that takes
    ``replace=`` (Hydra 1.4) applies its own policy."""
    import inspect

    from hydra.core.config_store import ConfigStore

    real = ConfigStore.store
    real_takes_replace = "replace" in inspect.signature(real).parameters

    def store(self, name, node, group=None, package=None, provider=None, **kw):
        replace = kw.pop("replace", None)
        assert not kw
        if replace is not None and not takes_replace:
            raise TypeError("store() got an unexpected keyword argument 'replace'")
        stored = dict(name=name, node=node, group=group, package=package)
        if real_takes_replace:
            return real(self, **stored, provider=provider, replace=replace)
        key = name if name.endswith(".yaml") else f"{name}.yaml"
        if group is None and key in self.repo and replace is not True:
            warnings.warn(
                f"ConfigStore config '{key}' is already registered. Use "
                "replace=True to replace it.",
                UserWarning,
                stacklevel=2,
            )
        return real(self, **stored, provider=provider)

    mp.setattr(ConfigStore, "store", store)
    mp.setattr(_hydra, "_store_takes_replace", lambda: takes_replace)


class _Seed(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        return dict(val=float(seed))


#: Config names run() may store its task's config under.
_CONFIG_NAMES = ["mushin_workflow", "mushin_regress_a", "mushin_regress_b"]


@_SWEEP
@given(
    names=st.lists(st.sampled_from(_CONFIG_NAMES), min_size=1, max_size=3),
    takes_replace=st.booleans(),
    own=st.sets(st.sampled_from(_CONFIG_NAMES)),
)
@example(
    names=["mushin_workflow", "mushin_workflow"],
    takes_replace=False,
    own={"mushin_workflow"},
).via("#437: a second run() in one process re-stored its config")
def test_any_number_of_runs_in_one_process_leave_the_config_store_as_they_found_it(
    tmp_path, names, takes_replace, own
):
    """For any sequence of run() calls in one process, under any config
    names, some of which hold a config the caller stored itself, on a store
    that takes ``replace=`` or not, with Hydra 1.4's warning for a name
    stored twice in place: no run shows a warning, and the store ends as it
    began, holding the caller's own configs (the same objects) and none of
    the runs'.

    Regression: unreleased (77312ef, #437): each run() stored its config
    under its name again, which Hydra 1.4 warns of (and 1.5 will refuse);
    and Hydra 1.4 warned over the default version_base at every call.
    Regression: unreleased (34a40cd, found in review): a run() left its
    task's config stored under its name, in place of the config a caller
    (a `@hydra.main` app, which composes it later) had stored there.
    """
    from hydra.core.config_store import ConfigStore

    def stored():
        repo = ConfigStore.instance().repo
        return {name: repo.get(f"{name}.yaml") for name in _CONFIG_NAMES}

    base = _fresh(tmp_path)
    try:
        for name in own:
            _hydra.store_config(name, {"mine": name})
        before = stored()
        with (
            pytest.MonkeyPatch.context() as mp,
            warnings.catch_warnings(record=True) as seen,
        ):
            _hydra_14_store(mp, takes_replace)
            warnings.simplefilter("always")
            for i, name in enumerate(names):
                _Seed().run(
                    seed=multirun([0, 1]),
                    working_dir=str(base / str(i)),
                    config_name=name,
                )
        assert _shown(seen) == []
        after = stored()
        assert after.keys() == before.keys()
        for name, node in before.items():
            assert after[name] is node, name
    finally:
        for name in _CONFIG_NAMES:
            forget_config(name)


# --- the launch -----------------------------------------------------------------

#: The cells `_Grid` ran, as (a, b).
_GRID_CALLS: list[tuple] = []


class _Grid(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b=None):
        _GRID_CALLS.append((a, b))
        return dict(v=float(a))


@_SWEEP
@given(
    a=st.lists(st.integers(0, 9), min_size=1, max_size=3, unique=True),
    b=st.one_of(
        st.none(), st.lists(st.sampled_from("xyz"), min_size=1, max_size=2, unique=True)
    ),
)
@example(a=[1, 2], b=None).via("#211: every multirun raised on hydra-core 1.3.7")
def test_any_grid_launches_on_the_installed_hydra_and_runs_each_cell_once(
    tmp_path, a, b
):
    """For any grid, run() launches it through Hydra's own multirun on the
    installed hydra-core, which builds the sweeper through its plugin
    registry, and every cell runs exactly once.

    Regression: 0.14.2 (c107e37, #211): hydra-core 1.3.7 refuses to
    instantiate the `hydra._internal` sweeper target that hydra-zen's
    `launch` named directly, so every sweep raised InstantiationException on
    a fresh install. (Since #441 mushin launches through `Hydra.multirun`,
    which takes the plugin route.)
    """
    from hydra._internal.hydra import Hydra

    routes = []
    real = Hydra.multirun

    def spy(self, *args, **kwargs):
        routes.append(kwargs.get("config_name"))
        return real(self, *args, **kwargs)

    _GRID_CALLS.clear()
    sweep = {"a": multirun(a), **({"b": multirun(b)} if b else {})}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Hydra, "multirun", spy)
        wf = _Grid()
        wf.run(**sweep, working_dir=str(_fresh(tmp_path)))
    assert routes == ["mushin_workflow"]
    expected = sorted(itertools.product(a, b or [None]))
    assert sorted(_GRID_CALLS) == expected
    assert dict(wf.to_xarray().sizes) == {
        "a": len(a),
        **({"b": len(b)} if b else {}),
    }


# --- the sweep dir run() reads before the launch ----------------------------------


@contextlib.contextmanager
def _stale_hydra_config():
    """A HydraConfig left in the process, as a Hydra app's job holds its
    own (its job's name, number and output dir set), or as an earlier
    launch could leave one: ``${hydra:...}`` resolved against it names a dir
    that is not the sweep's."""
    from hydra import compose, initialize
    from hydra.core.config_store import ConfigStore
    from hydra.core.hydra_config import HydraConfig
    from omegaconf import open_dict

    outer = HydraConfig.instance().cfg
    ConfigStore.instance().store(name="mushin_regress_stale", node={"a": 1})
    try:
        with initialize(
            config_path=None,
            job_name="an_app",
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        ):
            cfg = compose("mushin_regress_stale", return_hydra_config=True)
        with open_dict(cfg.hydra):
            cfg.hydra.runtime.output_dir = "an_app_output"
            cfg.hydra.job.num = 7
            cfg.hydra.job.id = "7"
        HydraConfig.instance().set_config(cfg)
        yield
    finally:
        HydraConfig.instance().cfg = outer
        forget_config("mushin_regress_stale")


#: Keys of Hydra's config a sweep dir cannot read, and what a working_dir
#: reading each is refused for: what only each job's config holds (the
#: subdir reads the job's number), or the sweep dir itself, which does not
#: resolve.
_JOBS_OWN = {
    "runtime.output_dir": "`hydra.runtime.output_dir`, which only each job's",
    "job.num": "`hydra.job.num`, which only each job's",
    "job.id": "`hydra.job.id`, which only each job's",
    "sweep.subdir": "`hydra.job.num`, which only each job's",
    "job.override_dirname": "`hydra.job.override_dirname`, which only each job's",
    "sweep.dir": "cannot be resolved against the sweep's config",
}

#: Every spelling of a call to Hydra's ``hydra`` resolver OmegaConf's
#: grammar reads as one (blanks around the resolver's name, the call nested
#: in another resolver's arguments) of such a key, with that key.
_HYDRA_CALLS = st.builds(
    lambda before, after, key, nest: (
        nest.format(f"${{{before}hydra{after}:{key}}}"),
        key,
    ),
    st.sampled_from(["", " ", "\t", "  "]),
    st.sampled_from(["", " ", "\t"]),
    st.sampled_from(list(_JOBS_OWN)),
    st.sampled_from(["{}", "${{oc.select:no_such_key,{}}}"]),
)


@_SWEEP
@given(
    prefix=st.sampled_from(["", "out/", "sweeps_"]),
    call=_HYDRA_CALLS,
    suffix=st.sampled_from(["", "/s", "_x/y"]),
    stale=st.booleans(),
    resume=st.booleans(),
    dry_run=st.booleans(),
)
@example(
    prefix="",
    call=("${hydra:runtime.output_dir}", "runtime.output_dir"),
    suffix="/s",
    stale=True,
    resume=False,
    dry_run=False,
).via("#441: refused by resolving it, a stale HydraConfig let it launch")
@example(
    prefix="",
    call=("${ hydra:runtime.output_dir}", "runtime.output_dir"),
    suffix="/sweep",
    stale=True,
    resume=False,
    dry_run=False,
).via("review of 34a40cd: refused by its text, a blank let it launch in an app")
def test_a_working_dir_only_each_job_resolves_is_refused_before_anything_is_written(
    tmp_path, prefix, call, suffix, stale, resume, dry_run
):
    """For any working_dir that reads, through Hydra's ``hydra`` resolver
    however OmegaConf lets it be spelled (``${ hydra:...}``, nested in
    another resolver), what only each job's config holds
    (``runtime.output_dir``, ``job.num``, ``job.override_dirname``; Hydra's
    resolver reads one the sweep's config leaves unset as None) or the
    sweep dir itself, with or without a HydraConfig left in the process
    that sets them all (as a ``@hydra.main`` app's job has its own),
    resumed or not, a dry run or not: run() refuses it, naming what it
    reads, before writing anything, since it resolves the sweep dir against
    the sweep's own config, once, before the launch.

    Regression: unreleased (29c13b7, #441): run() reads the sweep dir before
    the launch (to resume, and to refuse a second driver), so such a dir was
    read as its text and a resume re-ran every cell; and the first refusal
    resolved it first, so a HydraConfig left in the process made it resolve
    to a dir that is not the sweep's, and it launched there. Regression:
    unreleased (found in review of 34a40cd, which let run() work inside an
    app): the refusal matched the text ``${hydra:``, so inside an app
    ``${ hydra:runtime.output_dir}/sweep`` resolved against the app's
    HydraConfig before the launch and against the sweep's in it, and the
    sweep ran in ``None/sweep``.
    """
    import re

    cwd = _fresh(tmp_path)
    call, key = call
    working_dir = f"{prefix}{call}{suffix}"
    with (
        pytest.MonkeyPatch.context() as mp,
        _stale_hydra_config() if stale else contextlib.nullcontext(),
    ):
        mp.chdir(cwd)
        with pytest.raises(ValueError, match=re.escape(_JOBS_OWN[key])) as e:
            _Seed().run(
                seed=multirun([0, 1]),
                working_dir=working_dir,
                resume=resume,
                dry_run=dry_run,
            )
    assert "run() writes every cell under the one dir it names" in str(e.value)
    assert list(cwd.iterdir()) == []


@_SWEEP
@given(
    spelling=st.sampled_from(
        ["${seed}", "${oc.select:seed,0}", "${mushin_regress_pick:seed}"]
    ),
    default=st.booleans(),
)
def test_a_working_dir_reading_a_swept_parameter_is_refused(
    tmp_path, spelling, default
):
    """A working_dir that reads a parameter the sweep sweeps, directly, with
    a fallback, or through a resolver of the caller's own, whether the
    config holds a default for it or not, is refused before anything is
    written, naming the parameter: each cell has its own value of it, and
    run() writes every cell under one dir.

    Regression: unreleased (found in review of 2cb33fc, whose fix resolves
    the dir against the sweep's config): resolved there, such a dir took
    the parameter's default, and every cell ran under it.
    """
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="reads `seed`, which only each job's"):
            _Seed(make_config(seed=5) if default else None).run(
                seed=multirun([0, 1]), working_dir=f"runs/{spelling}"
            )
    assert list(cwd.iterdir()) == []


class _Spelled(MultiRunMetricsWorkflow):
    """A task of two parameters, each holding a dict, whose keys spell one
    key's path with ``.`` where the other's has ``_``."""

    @staticmethod
    def task(a, a_b, x, x_y):
        return dict(val=float(a["b"] + a_b + x["y_z"] + x_y["z"]))


#: Swept keys whose paths differ only in characters other than letters and
#: digits, with the config that holds them all.
_SPELLED_ALIKE = [("a.b", "a_b"), ("x.y_z", "x_y.z")]


@pytest.mark.parametrize("pair", _SPELLED_ALIKE, ids=" vs ".join)
@pytest.mark.parametrize("which", [0, 1])
def test_a_working_dir_reading_one_of_two_keys_spelled_alike_names_that_one(
    tmp_path, pair, which
):
    """Two swept keys whose paths differ only in ``.`` and ``_`` (``a.b``,
    a dict's field, and ``a_b``): a working_dir that reads one is refused
    naming that one, and not the other.

    Regression: unreleased (dbcb7cf, #453; found by the mutation run):
    each key's placeholder wrote every character that is not a letter or
    digit as ``_``, so ``a.b`` and ``a_b`` had one, and the refusal named
    whichever of the two took it first.
    """
    from hydra_zen import make_config

    read, other = pair[which], pair[1 - which]
    cwd = _fresh(tmp_path)
    config = make_config(a=dict(b=0), a_b=0, x=dict(y_z=0), x_y=dict(z=0))
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="which only each job's") as e:
            _Spelled(config).run(
                overrides=[f"{pair[0]}=1,2", f"{pair[1]}=3,4"],
                working_dir=f"runs/${{{read}}}",
            )
    assert f"reads `{read}`," in str(e.value)
    assert f"`{other}`" not in str(e.value)
    assert list(cwd.iterdir()) == []


class _Opt(MultiRunMetricsWorkflow):
    @staticmethod
    def task(opt):
        return dict(val=float(opt["lr"]))


#: Spellings of a read of a swept dict-valued parameter, each with the dir
#: it names where the config holds no default dict (None: refused there too).
_DICT_READS = {
    "lr_${opt.lr}": None,
    "${opt}": None,
    "x/${opt.lr}/y": None,
    "${oc.select:opt.lr,0}": "0",
    "${mushin_regress_pick:opt.lr}": "None",
}


@_SWEEP
@given(spelling=st.sampled_from(list(_DICT_READS)), default=st.booleans())
@example(spelling="${oc.select:opt.lr,0}", default=True).via(
    "review of 5601997: ran under `0`, the fallback, a default's field one text"
)
@example(spelling="${mushin_regress_pick:opt.lr}", default=True).via(
    "review of 5601997: ran under `None`, a default's field one text"
)
@example(spelling="${oc.select:opt.lr,0}", default=False)
def test_a_working_dir_reading_a_swept_dict_valued_parameter_is_refused(
    tmp_path, spelling, default
):
    """A working_dir that writes out as it is a dict-valued parameter the
    sweep sweeps, or a field of it that its default in the config declares,
    directly, with a fallback or through a resolver of the caller's own, is
    refused before anything is written, naming the parameter: each cell has
    its own dict. Where the config holds no default dict (the sweep adds
    `+opt`), the field is absent from the sweep's config, as it is where
    Hydra's multirun resolves `hydra.sweep.dir`: a read with a fallback
    names one dir, the fallback, for the whole sweep.

    Regression: unreleased (found in review of 29dcfb5): a swept key was
    marked as each job's own only where its value in the sweep's config was
    not a dict, so `${opt.lr}` read the default's `lr` and every cell ran
    under `lr_0`, a value neither cell had. Regression: unreleased (found in
    review of 5601997): a swept dict's placeholder was one text, so
    `${oc.select:opt.lr,0}` found no `lr` in it and every cell ran under
    `0`, though the config declares `lr`.
    """
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    workflow = _Opt(make_config(opt=dict(lr=0)) if default else None)
    sweep = dict(opt=multirun([dict(lr=1), dict(lr=2)]), working_dir=f"runs/{spelling}")
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        if not default and _DICT_READS[spelling] is not None:
            workflow.run(**sweep)
            assert (
                workflow.working_dir == (cwd / "runs" / _DICT_READS[spelling]).resolve()
            )
            return
        with pytest.raises(ValueError, match="reads `opt`, which only each job's"):
            workflow.run(**sweep)
    assert list(cwd.iterdir()) == []


@dataclasses.dataclass
class _TypedOpt:
    name: str = "adam"
    lr: float = 0.0


@dataclasses.dataclass
class _TypedOptConfig:
    opt: _TypedOpt = dataclasses.field(default_factory=_TypedOpt)


@pytest.mark.parametrize(
    "default, sweep, spelling",
    [
        ("typed", "opt", "${opt.name}"),
        ("typed", "opt", "${oc.select:opt.lr,0}"),
        ("empty", "++opt", "${opt}"),
    ],
)
def test_a_working_dir_reading_a_swept_dict_whose_default_is_typed_or_empty_is_refused(
    tmp_path, default, sweep, spelling
):
    """A swept dict-valued parameter whose default in the config is a
    dataclass's (a typed node, which takes no plain dict in its place), or
    an empty dict (a sweep with `++` adds its fields), still holds its
    placeholder in the sweep's config: a working_dir reading it, or a field
    the default declares, is refused before anything is written, naming the
    parameter.

    Regression: unreleased (found in fixing review of 5601997's M9): shaped
    as its default, the placeholder of a typed node fit no form tried, so
    the node kept its default and every cell ran under `adam`; and that of
    an empty dict held no mark, so every cell ran under `{}`.
    """
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    config = _TypedOptConfig if default == "typed" else make_config(opt={})
    values = "{name:adam,lr:1.0},{name:sgd,lr:2.0}"
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="reads `opt`, which only each job's"):
            _Opt(config).run(
                overrides=[f"{sweep}={values}"], working_dir=f"runs/{spelling}"
            )
    assert list(cwd.iterdir()) == []


def test_a_field_a_swept_dicts_default_does_not_declare_reads_as_hydra_reads_it(
    tmp_path,
):
    """A field that a dict swept over its default adds (``++opt=``, which
    Hydra merges into the default), and the default does not declare, is
    absent from the sweep's config, as it is where Hydra's multirun
    resolves `hydra.sweep.dir`: a read of it with a fallback names one dir,
    the fallback, for the whole sweep, while a field the default declares
    is refused."""
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    sweep = ["++opt={lr:1,name:a},{lr:2,name:b}"]
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        workflow = _Opt(make_config(opt=dict(lr=0)))
        workflow.run(overrides=sweep, working_dir="runs/${oc.select:opt.name,none}")
        assert workflow.working_dir == (cwd / "runs" / "none").resolve()
        assert workflow.to_xarray()["val"].values.tolist() == [1.0, 2.0]
        with pytest.raises(ValueError, match="reads `opt`, which only each job's"):
            _Opt(make_config(opt=dict(lr=0))).run(
                overrides=sweep, working_dir="elsewhere/${oc.select:opt.lr,0}"
            )
    assert not (cwd / "elsewhere").exists()


@pytest.mark.parametrize(
    "default, spelling, sweep",
    [
        ({"opt": [{"lr": 7}]}, "${oc.select:opt.0.lr,fb}", "opt=[{lr:1}],[{lr:2}]"),
        ({"opt": [7]}, "${oc.select:opt.0,fb}", "opt=[1],[2]"),
        ({"opt": {"lrs": [7]}}, "${oc.select:opt.lrs.0,fb}", "opt={lrs:[1]},{lrs:[2]}"),
        (
            {"sch": {"g": 7}, "opt": {"s": "${sch}"}},
            "${oc.select:opt.s.g,fb}",
            "opt={s:{g:1}},{s:{g:2}}",
        ),
    ],
    ids=["a list of dicts", "a list", "a dict's list", "an interpolated dict"],
)
def test_a_field_declared_through_a_list_or_an_interpolation_is_refused(
    tmp_path, default, spelling, sweep
):
    """A field of a swept parameter that its default declares through a
    list (`opt[0]`, `opt.lrs[0]`), or through a field interpolating another
    dict (`s: ${sch}`, into which the job merges the dict swept), read with
    a fallback, is refused before anything is written, naming the
    parameter: each cell has its own value there.

    Regression: unreleased (found in review of bb00b4c): the parameter's
    placeholder took the fields of dicts only, written as they are, so a
    list or an interpolation held one mark, the field read was absent, and
    every cell ran under `fb`.
    """
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="reads `opt`, which only each job's"):
            _Opt(make_config(**default)).run(
                overrides=[sweep], working_dir=f"runs/{spelling}"
            )
    assert list(cwd.iterdir()) == []


@dataclasses.dataclass
class _FloatsOpt:
    """A dict that types each entry it holds, or is given, as a float."""

    opt: dict[str, float] = dataclasses.field(default_factory=lambda: {"lr": 0.0})


@pytest.mark.parametrize("first", ["the field", "the dict"])
@pytest.mark.parametrize(
    "default, field, whole",
    [
        ("plain", "+opt.extra=1,2", "opt={lr:1},{lr:2}"),
        ("typed", "+opt.extra=1,2", "opt={lr:1},{lr:2}"),
        ("listed", "+opt.0.extra=1,2", "opt.0={lr:1},{lr:2}"),
    ],
    ids=["a dict", "a dict[str, float]", "a list's dict"],
)
def test_a_field_swept_into_a_swept_dict_is_refused_whichever_comes_first(
    tmp_path, default, field, whole, first
):
    """A field swept into a dict that is swept too (`+opt.extra=1,2` beside
    `opt={lr:1},{lr:2}`) is each job's own: Hydra merges the dict's value
    into its node, keeping the field, whichever override comes first. A
    working_dir reading the field, with a fallback, is refused before
    anything is written, naming it, in either order.

    Regression: unreleased (found by the mutation run's hydra leg): the
    dict's placeholder took the place of its node, so with the field swept
    first its mark was dropped, the read took its fallback, and every cell
    ran under `runs/fb` though each job held its own `opt.extra`; swept
    after the dict, it was refused.
    """
    from hydra_zen import make_config

    config = {
        "plain": lambda: make_config(opt=dict(lr=0)),
        "typed": lambda: _FloatsOpt,
        "listed": lambda: make_config(opt=[dict(lr=0)]),
    }[default]()
    key = field.lstrip("+").partition("=")[0]
    overrides = [field, whole] if first == "the field" else [whole, field]
    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match=f"reads `{re.escape(key)}`, which only"):
            _Opt(config).run(
                overrides=overrides, working_dir=f"runs/${{oc.select:{key},fb}}"
            )
    assert list(cwd.iterdir()) == []


@dataclasses.dataclass
class _TSmall:
    width: int = 4


@dataclasses.dataclass
class _TBig(_TSmall):
    width: int = 8
    depth: int = 2


@dataclasses.dataclass
class _TModelConfig:
    defaults: list[Any] = dataclasses.field(
        default_factory=lambda: ["_self_", {"mushin_regress_tmodel": "small"}]
    )
    mushin_regress_tmodel: _TSmall = MISSING


#: The cells `_Typed` ran, as its task got each value.
_TYPED_SEEN: list[str] = []


class _Typed(MultiRunMetricsWorkflow):
    @staticmethod
    def task(opt=None, mushin_regress_tmodel=None):
        _TYPED_SEEN.append(
            repr(opt if mushin_regress_tmodel is None else mushin_regress_tmodel)
        )
        return dict(val=1.0)


#: Each kind of default a dict hash must name one dir over: the config, the
#: key, the sweep in one order and the other, and a read of a field of it.
_TYPED_DEFAULTS = {
    "a dataclass-typed parameter": (
        lambda: _TypedOptConfig,
        "opt",
        dict(opt=multirun([dict(name="a", lr=1.0), dict(name="b", lr=2.0)])),
        dict(opt=multirun([dict(name="b", lr=2.0), dict(name="a", lr=1.0)])),
        "w${opt.name}",
    ),
    "a dataclass-typed config group": (
        lambda: _TModelConfig,
        "mushin_regress_tmodel",
        dict(overrides=["mushin_regress_tmodel=small,big"]),
        dict(overrides=["mushin_regress_tmodel=big,small"]),
        "w${mushin_regress_tmodel.width}",
    ),
    "an empty dict": (
        lambda: __import__("hydra_zen").make_config(opt={}),
        "opt",
        dict(opt=multirun([dict(lr=1), dict(lr=2)])),
        dict(opt=multirun([dict(lr=2), dict(lr=1)])),
        "w${opt}",
    ),
}


@pytest.mark.config_group("mushin_regress_tmodel")
@pytest.mark.parametrize("default", sorted(_TYPED_DEFAULTS))
def test_a_dict_hash_of_a_typed_or_empty_default_names_one_dir(
    tmp_path, restore_config_group, default
):
    """A working_dir hashing, as a dict, a swept parameter or config group
    whose default is a dataclass's (a typed node), or an empty dict, names
    one dir whatever the order swept (a resume over the grid reversed finds
    it and computes nothing), beside `${hydra:job.name}`, which reads the
    sweep's HydraConfig there; while a working_dir reading a field of it, or
    the empty dict as it is, is refused.

    Regression: unreleased (found in review of bb00b4c): the placeholder of
    a typed node held interpolations of the marks, which its int and float
    fields refuse to resolve to, and that of an empty dict was one text, so
    a dict hash failed and the sweep was refused.
    """
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="mushin_regress_tmodel", name="small", node=_TSmall)
    store.store(group="mushin_regress_tmodel", name="big", node=_TBig)
    config, key, first, second, field = _TYPED_DEFAULTS[default]
    cwd = _fresh(tmp_path)
    working_dir = f"runs/${{hydra:job.name}}/${{mushin_regress_dict_hash:${{{key}}}}}"
    dirs = []
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        for sweep, computed in [(first, 2), (second, 0)]:
            _TYPED_SEEN.clear()
            wf = _Typed(config())
            wf.run(working_dir=working_dir, resume=True, **sweep)
            assert len(_TYPED_SEEN) == computed
            dirs.append(wf.working_dir)
        with pytest.raises(ValueError, match=f"reads `{key}`, which only each job's"):
            _Typed(config()).run(working_dir=f"elsewhere/{field}", **first)
    assert dirs[0] == dirs[1]
    assert dirs[0].parent == (cwd / "runs" / "mushin_workflow").resolve()
    assert not (cwd / "elsewhere").exists()


@dataclasses.dataclass
class _TypedOpts:
    """A dict that types each entry it holds, or is given, as `_TypedOpt`."""

    opts: dict[str, _TypedOpt] = dataclasses.field(
        default_factory=lambda: {"a": _TypedOpt()}
    )


@dataclasses.dataclass
class _TypedOptList:
    """A list that types each entry it holds, or is given, as `_TypedOpt`."""

    opts: list[_TypedOpt] = dataclasses.field(default_factory=lambda: [_TypedOpt()])


class _Opts(MultiRunMetricsWorkflow):
    @staticmethod
    def task(opts):
        _TYPED_SEEN.append(repr(opts))
        return dict(val=1.0)


def _sweeps_of(key: str) -> list[str]:
    """A sweep of ``key``, in one order and the other."""
    return [
        f"{key}={{name:a,lr:1.0}},{{name:b,lr:2.0}}",
        f"{key}={{name:b,lr:2.0}},{{name:a,lr:1.0}}",
    ]


@pytest.mark.parametrize(
    "spelling, refusal",
    [
        ("${oc.select:KEY.name,0}", "reads `KEY`, which only each job's"),
        ("${KEY.name}", "reads `KEY`, which only each job's"),
        # Its `lr` holds its mark as an interpolation, which a float refuses.
        ("${mushin_regress_dict_hash:${KEY}}", "and it reads `KEY`"),
        # A text hash of it names one dir, whatever the order swept.
        ("${mushin_regress_hash:${KEY}}", None),
    ],
)
@pytest.mark.parametrize(
    "config, key",
    [(_TypedOpts, "opts.a"), (_TypedOptList, "opts.0")],
    ids=["Dict[str, Opt]", "List[Opt]"],
)
def test_a_swept_entry_of_a_dict_typing_its_entries_holds_a_mark_in_each_field(
    tmp_path, config, key, spelling, refusal
):
    """A swept entry of a dict or list that types each of its entries
    (`opts: Dict[str, Opt]`, swept as `opts.a=...`; `opts: List[Opt]`, as
    `opts.0=...`) holds a mark in each field its default declares in the
    sweep's config, though it keeps its type there, as
    docs/guides/workflows.md ("Where a sweep runs") says: a working_dir
    reading a field of it, with a fallback or not, or reading it as a dict,
    is refused before anything is written, naming it; and a text hash of it
    names one dir whatever the order swept (a resume over the other order
    finds it and computes nothing).

    Regression: unreleased (found in review of 025c2e1): the entry of a
    dict, taken out so that its marks stood untyped, could not be added
    back so (the dict types each key it is given) and was not put back, so
    it held one text: on Hydra 1.3 `${oc.select:opts.a.name,0}` took its
    fallback and every cell ran under `runs/0`, and on Hydra 1.4 a text hash
    of it was refused ("str is not a subclass of _TypedOpt").
    """
    cwd = _fresh(tmp_path)
    working_dir = f"runs/{spelling.replace('KEY', key)}"
    sweeps = _sweeps_of(key)
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        if refusal:
            with pytest.raises(
                ValueError, match=re.escape(refusal.replace("KEY", key))
            ):
                _Opts(config).run(overrides=sweeps[:1], working_dir=working_dir)
            assert list(cwd.iterdir()) == []
            return
        dirs = []
        for sweep, computed in zip(sweeps, [2, 0]):
            _TYPED_SEEN.clear()
            wf = _Opts(config)
            wf.run(overrides=[sweep], working_dir=working_dir, resume=True)
            assert len(_TYPED_SEEN) == computed
            dirs.append(wf.working_dir)
    assert dirs[0] == dirs[1]
    assert dirs[0].parent == (cwd / "runs").resolve()


@dataclasses.dataclass(frozen=True)
class _FrozenSched:
    gamma: float = 0.5


class _Color(enum.Enum):
    red = 1


@dataclasses.dataclass
class _OptFrozenFirst:
    sched: _FrozenSched = dataclasses.field(default_factory=_FrozenSched)
    name: str = "adam"
    lr: float = 0.0


@dataclasses.dataclass
class _OptFrozenSub:
    name: str = "adam"
    lr: float = 0.0
    sched: _FrozenSched = dataclasses.field(default_factory=_FrozenSched)


@dataclasses.dataclass
class _OptIntKeyed:
    name: str = "adam"
    lr: float = 0.0
    weights: dict[int, float] = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class _OptEnumKeyed:
    name: str = "adam"
    lr: float = 0.0
    weights: dict[_Color, float] = dataclasses.field(default_factory=dict)


#: Types whose fields take no placeholder where an entry of theirs keeps
#: its type: a frozen dataclass in it (before its other fields, so that a
#: merge of marks into it stops at once, or after them), an empty dict keyed
#: by int or an Enum.
_NO_PLACEHOLDER = {
    "a frozen dataclass first": _OptFrozenFirst,
    "a frozen dataclass last": _OptFrozenSub,
    "an empty int-keyed dict": _OptIntKeyed,
    "an empty Enum-keyed dict": _OptEnumKeyed,
}


def _holding(opt: type, kind: str) -> tuple[type, str, type]:
    """A config holding ``opt`` as ``kind`` says (an entry of a `Dict[str,
    Opt]` at `opts.a`, of a `List[Opt]` at `opts.0`, a field `opt`) and
    `out`, a key holding a read of its `name`; with that key, and the
    workflow whose task takes it."""
    key, holder = {
        "Dict entry": (
            "opts.a",
            (
                "opts",
                dict[str, opt],
                dataclasses.field(default_factory=lambda: {"a": opt()}),
            ),
        ),
        "List entry": (
            "opts.0",
            ("opts", list[opt], dataclasses.field(default_factory=lambda: [opt()])),
        ),
        "field": ("opt", ("opt", opt, dataclasses.field(default_factory=opt))),
    }[kind]
    out = ("out", str, dataclasses.field(default=f"${{oc.select:{key}.name,0}}"))
    workflow = _Typed if kind == "field" else _Opts
    return dataclasses.make_dataclass("Config", [holder, out]), key, workflow


@contextlib.contextmanager
def _rootname(key: str):
    """`mushin_regress_rootname`, a resolver taking no path that reads
    ``key``'s `name` off the config's root (`_root_`), registered while it
    runs."""
    from omegaconf import OmegaConf

    OmegaConf.register_new_resolver(
        "mushin_regress_rootname",
        lambda _root_: OmegaConf.select(_root_, f"{key}.name", default="dflt"),
    )
    try:
        yield
    finally:
        OmegaConf.clear_resolver("mushin_regress_rootname")


@pytest.mark.parametrize(
    "spelling",
    [
        "${KEY.name}",
        "${oc.select:KEY.name,0}",
        "${out}",
        "${oc.select:...KEY.name,0}",
        "${mushin_regress_rootname:}",
        "${mushin_regress_hash:${KEY}}",
    ],
)
@pytest.mark.parametrize("holding", sorted(_NO_PLACEHOLDER))
@pytest.mark.parametrize("kind", ["Dict entry", "List entry", "field"])
def test_a_swept_entry_that_takes_no_placeholder_refuses_a_dir_reading_the_config(
    tmp_path, kind, holding, spelling
):
    """A swept entry of a `Dict[str, Opt]` or a `List[Opt]` whose `Opt`
    holds a frozen dataclass, or an empty dict keyed by int or an Enum,
    takes no placeholder in the sweep's config (it keeps its type, which
    takes none in all its fields): while it is swept, a working_dir that
    reads the config in any way (a field of it, a key holding such a read,
    a relative path, a resolver reading the root with no path, a hash of
    it) is refused before it is resolved, naming it and saying to sweep its
    fields instead, the same on either Hydra. A field `opt: Opt` of the same
    type, whose placeholder stands untyped, is unchanged: a read of a field
    of it is refused as each job's, and a text hash of it names one dir
    whatever the order swept.

    Regression: unreleased (found in review of 1e00dfb and of 436f3c6): the
    entry took one text, or no mark (a `List[Opt]` element on Hydra 1.3,
    which takes no text), so on Hydra 1.3 a read of its field ran every
    cell under the fallback or the default's name; a refusal of the reads
    written in the dir alone missed a key holding one, a relative path and
    a resolver reading the root, and refused `oc.select`'s literal default.
    """
    config, key, workflow = _holding(_NO_PLACEHOLDER[holding], kind)
    cwd = _fresh(tmp_path)
    working_dir = f"runs/{spelling.replace('KEY', key)}"
    sweeps = _sweeps_of(key)
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd), _rootname(key):
        mp.chdir(cwd)
        if kind != "field" or "hash" not in spelling:
            with pytest.raises(ValueError) as e:
                workflow(config).run(overrides=sweeps[:1], working_dir=working_dir)
            assert list(cwd.iterdir()) == []
            if kind == "field":
                assert f"reads `{key}`, which only each job's" in str(e.value)
            else:
                assert f"while `{key}` is swept, whose type mushin cannot" in str(
                    e.value
                )
                assert f"Sweep its fields instead (`{key}.name=a,b`" in str(e.value)
            return
        dirs = [
            workflow(config).run(
                overrides=[sweep], working_dir=working_dir, dry_run=True
            )["working_dir"]
            for sweep in sweeps
        ]
    assert dirs[0] == dirs[1]


@pytest.mark.parametrize("kind", ["Dict entry", "List entry"])
def test_a_dir_reading_no_config_runs_with_an_entry_without_placeholder_swept(
    tmp_path, kind
):
    """A working_dir that reads none of the sweep's config, only an
    environment variable, the clock and Hydra's own node, runs with a swept
    entry that takes no placeholder: every cell under the one dir, which a
    resume over the other order finds, computing nothing."""
    config, key, workflow = _holding(_OptFrozenFirst, kind)
    cwd = _fresh(tmp_path)
    working_dir = "runs/${oc.env:MUSHIN_REGRESS_ROOT}/${hydra:job.name}/${now:%Y}"
    dirs = []
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        mp.setenv("MUSHIN_REGRESS_ROOT", "root")
        for sweep, computed in zip(_sweeps_of(key), [2, 0]):
            _TYPED_SEEN.clear()
            wf = workflow(config)
            wf.run(overrides=[sweep], working_dir=working_dir, resume=True)
            assert len(_TYPED_SEEN) == computed
            dirs.append(wf.working_dir)
    assert dirs[0] == dirs[1]
    assert dirs[0].parent.parent == (cwd / "runs" / "root").resolve()


@dataclasses.dataclass(frozen=True)
class _FrozenOuter:
    opt: dict[str, Any] = dataclasses.field(default_factory=lambda: {"lr": 1})
    opts: list[Any] = dataclasses.field(default_factory=lambda: [1])


@dataclasses.dataclass
class _HoldingFrozen:
    outer: _FrozenOuter = dataclasses.field(default_factory=_FrozenOuter)
    out: str = "x"


class _Outer(MultiRunMetricsWorkflow):
    @staticmethod
    def task(outer, out):
        return dict(val=1.0)


#: A dict and a list field of a frozen dataclass, each swept as a raw
#: override and as a keyword.
_FROZEN_FIELD_SWEEPS = {
    "outer.opt": ("outer.opt={lr:2},{lr:3}", [{"lr": 2}, {"lr": 3}]),
    "outer.opts": ("outer.opts=[2],[3]", [[2], [3]]),
}


@pytest.mark.parametrize("spelling", ["${out}", "${mushin_regress_hash:${KEY}}"])
@pytest.mark.parametrize("how", ["raw", "keyword"])
@pytest.mark.parametrize("key", sorted(_FROZEN_FIELD_SWEEPS))
def test_a_swept_field_of_a_frozen_dataclass_fails_with_hydras_error_whatever_the_dir(
    tmp_path, key, how, spelling
):
    """A dict or list swept onto a field of a frozen dataclass (`outer.opt`
    of `outer: Outer`), which no job can override, fails with Hydra's own
    error, naming the read-only node, whether the working_dir reads the
    sweep's config (another key, `${out}`, or a hash of the swept one) or
    reads none: the same error, with the same cause, after the launch has
    written the same files under the dir it names.

    Regression: unreleased (#451): such a key takes no placeholder in the
    sweep's config either, so a working_dir reading the config was refused
    with mushin's "cannot place a placeholder" error, whose advice (sweep
    the key's fields) fails with Hydra's error too, which it hid."""
    from hydra.errors import ConfigCompositionException
    from omegaconf.errors import ReadonlyConfigError

    raw, values = _FROZEN_FIELD_SWEEPS[key]

    def attempt(working_dir: str):
        cwd = _fresh(tmp_path)
        with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
            mp.chdir(cwd)
            with pytest.raises(ConfigCompositionException) as e:
                if how == "raw":
                    _Outer(_HoldingFrozen).run(overrides=[raw], working_dir=working_dir)
                else:
                    _Outer(_HoldingFrozen).run(
                        **{key: multirun(values)}, working_dir=working_dir
                    )
        (named,) = (cwd / "runs").iterdir()
        written = sorted(p.relative_to(named).as_posix() for p in named.rglob("*"))
        return e.value, written

    failed, written = attempt(f"runs/{spelling.replace('KEY', key)}")
    expected, expected_written = attempt("runs/fixed")
    assert isinstance(failed.__cause__, ReadonlyConfigError)
    assert "Error merging override" in str(failed)
    assert (type(failed), str(failed)) == (type(expected), str(expected))
    assert (type(failed.__cause__), str(failed.__cause__)) == (
        type(expected.__cause__),
        str(expected.__cause__),
    )
    assert written == expected_written


@dataclasses.dataclass
class _TypedOptUnset:
    opt: _TypedOpt = MISSING


@dataclasses.dataclass
class _TypedOptNone:
    opt: _TypedOpt | None = None


@pytest.mark.parametrize("config", [_TypedOptUnset, _TypedOptNone], ids=["???", "None"])
def test_a_text_hash_of_a_swept_dict_typed_with_no_default_runs_only_on_hydra_13(
    tmp_path, config
):
    """A text hash of a swept dict whose field a dataclass types and leaves
    `???` or None (no default to shape its placeholder: one text, as an
    interpolation, which the typed field takes) names one dir on Hydra 1.3,
    whatever the order swept; on Hydra 1.4, whose OmegaConf refuses text
    resolved into that field, it is refused before anything is written,
    naming the parameter, as docs/guides/workflows.md ("Where a sweep
    runs") says.
    """
    cwd = _fresh(tmp_path)
    working_dir = "runs/${mushin_regress_hash:${opt}}"
    grid = [dict(name="a", lr=1.0), dict(name="b", lr=2.0)]
    dirs = []
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        if hydra_at_least_14():
            with pytest.raises(ValueError, match="is not a subclass of _TypedOpt") as e:
                _Typed(config).run(opt=multirun(grid), working_dir=working_dir)
            assert "and it reads `opt`, which only each job's" in str(e.value)
            assert list(cwd.iterdir()) == []
            return
        for values, computed in [(grid, 2), (grid[::-1], 0)]:
            if config is _TypedOptNone:
                # Hydra 1.3's OmegaConf merges no dict into a typed field
                # holding None, in the job ("'NoneType' object has no
                # attribute 'get'"), so the dir is named by a dry run.
                summary = _Typed(config).run(
                    opt=multirun(values), working_dir=working_dir, dry_run=True
                )
                dirs.append((cwd / summary["working_dir"]).resolve())
                continue
            _TYPED_SEEN.clear()
            wf = _Typed(config)
            wf.run(opt=multirun(values), working_dir=working_dir, resume=True)
            assert len(_TYPED_SEEN) == computed
            dirs.append(wf.working_dir)
    assert dirs[0] == dirs[1]
    assert dirs[0].parent == (cwd / "runs").resolve()


class _OptSum(MultiRunMetricsWorkflow):
    @staticmethod
    def task(opt):
        _COUNTED.append(sum(opt.values()))
        return dict(val=float(sum(opt.values())))


@pytest.mark.parametrize("default", [False, True])
@pytest.mark.parametrize("grid", ["extended", "shuffled"])
def test_a_hash_of_a_swept_dict_names_one_dir_whatever_its_values(
    tmp_path, grid, default
):
    """A working_dir that hashes a dict-valued parameter the sweep sweeps
    names the same dir whichever values are swept, and in whichever order:
    a resume over a grid extended by a dict with another key, or one whose
    order `shuffle()` draws anew each time (in order, then reversed, here),
    finds the dir of the first run and computes only the cells it lacks.
    So does a hash that takes the dict as a dict, where the config holds a
    default for it (whose fields the placeholder holds).

    Regression: unreleased (found in review of c735119): the parameter's
    placeholder took the keys of the values swept, in their order, so its
    hash named another dir when the grid grew or was reordered, and the
    resume re-ran every cell. Regression: unreleased (found in review of
    5601997): the placeholder was one text, which a hash taking a dict
    refused.
    """
    import hydra.core.override_parser.types
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    if default:
        working_dir = "runs/${mushin_regress_dict_hash:${opt}}"
        config = make_config(opt=dict(a=0, b=0, c=0))
        add = ""
    else:
        working_dir = "runs/${mushin_regress_hash:${opt}}"
        config = None
        add = "+"
    if grid == "extended":
        runs = [
            dict(opt=multirun([dict(a=1), dict(a=2)])),
            dict(opt=multirun([dict(a=1), dict(a=2), dict(a=3, b=4)])),
        ]
        computed = [[1, 2], [7]]
    else:
        runs = [dict(overrides=[f"{add}opt=shuffle({{b:1}},{{c:2}})"])] * 2
        computed = [[1, 2], []]
    dirs = []
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        for i, (sweep, cells) in enumerate(zip(runs, computed, strict=True)):
            # Hydra's `shuffle()` draws its order with `random.shuffle`:
            # the first run keeps the order written, the second reverses it.
            mp.setattr(
                hydra.core.override_parser.types,
                "shuffle",
                list.reverse if i else lambda values: None,
            )
            _COUNTED.clear()
            wf = _OptSum(config)
            wf.run(working_dir=working_dir, resume=True, **sweep)
            assert sorted(_COUNTED) == cells
            dirs.append(wf.working_dir)
    assert dirs[0] == dirs[1]
    assert dirs[0].parent == (cwd / "runs").resolve()


@pytest.mark.parametrize(
    "spelling, default, error",
    [
        (
            "${mushin_regress_dict_hash:${opt}}",
            False,
            "Input cfg is not an OmegaConf config object",
        ),
        (
            "${oc.env:MUSHIN_REGRESS_UNSET}/${oc.select:opt.a,0}",
            True,
            "Environment variable 'MUSHIN_REGRESS_UNSET' not found",
        ),
        (
            '${oc.env:MUSHIN_REGRESS_UNSET}/${mushin_regress_pick:"opt.a"}',
            True,
            "Environment variable 'MUSHIN_REGRESS_UNSET' not found",
        ),
    ],
)
def test_a_working_dir_a_resolver_cannot_resolve_names_the_swept_keys_it_reads(
    tmp_path, spelling, default, error
):
    """A working_dir whose resolution fails, where it gives a swept
    parameter to a resolver of the caller's own (a hash taking a dict, given
    the text placeholder of a dict the config holds no default for), or for
    a reason of its own (an unset environment variable) beside a read of a
    swept parameter by a path given to `oc.select` or to a resolver of the
    caller's own, is refused before anything is written, quoting the error
    and naming the parameter as each job's own, which the error does not.

    Regression: unreleased (found in review of 5601997): the refusal said
    only that the dir could not be resolved, naming nothing the dir reads.
    Regression: unreleased (found in review of bb00b4c): a read through a
    resolver's argument (`${oc.select:opt.a,0}`) was not named.
    """
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        mp.delenv("MUSHIN_REGRESS_UNSET", raising=False)
        with pytest.raises(ValueError) as e:
            _OptSum(make_config(opt=dict(a=0)) if default else None).run(
                opt=multirun([dict(a=1), dict(a=2)]), working_dir=f"runs/{spelling}"
            )
    message = str(e.value)
    assert "cannot be resolved against the sweep's config" in message
    assert error in message
    assert "and it reads `opt`, which only each job's config holds" in message
    assert list(cwd.iterdir()) == []


class _JobAndModel(MultiRunMetricsWorkflow):
    @staticmethod
    def task(job, mushin_regress_tmodel):
        return dict(val=float(job))


@pytest.mark.config_group("mushin_regress_tmodel")
@pytest.mark.parametrize(
    "spelling, named",
    [
        ("${hydra:job.name}", None),
        (
            "${hydra:runtime.choices.mushin_regress_tmodel}",
            "hydra.runtime.choices.mushin_regress_tmodel",
        ),
    ],
)
def test_a_working_dir_hydras_resolver_reads_names_what_it_reads_under_hydra(
    tmp_path, restore_config_group, spelling, named
):
    """A working_dir whose resolution fails for a reason of its own (an
    unset environment variable) beside a read through Hydra's `hydra`
    resolver names what that read reads under `hydra`: a swept config
    group's choice (`${hydra:runtime.choices.model}`), and no swept
    parameter named like the root of its path (`${hydra:job.name}`, with
    `job` swept).

    Regression: unreleased (found in review of 025c2e1): the resolver's
    argument was taken as a path from the root, so `${hydra:job.name}` was
    said to read the swept `job`, and a group's choice was not named.
    """
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="mushin_regress_tmodel", name="small", node=_TSmall)
    store.store(group="mushin_regress_tmodel", name="big", node=_TBig)
    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        mp.delenv("MUSHIN_REGRESS_UNSET", raising=False)
        with pytest.raises(ValueError) as e:
            _JobAndModel(_TModelConfig).run(
                job=multirun([1, 2]),
                overrides=["mushin_regress_tmodel=small,big"],
                working_dir=f"runs/${{oc.env:MUSHIN_REGRESS_UNSET}}/{spelling}",
            )
    message = str(e.value)
    assert "Environment variable 'MUSHIN_REGRESS_UNSET' not found" in message
    if named:
        assert f"and it reads `{named}`, which only each job's" in message
    else:
        assert "and it reads" not in message
    assert list(cwd.iterdir()) == []


def test_a_working_dir_reading_a_dict_that_holds_a_swept_key_is_refused(tmp_path):
    """A working_dir that reads a dict a swept key sits in (`${opt}`, with
    `opt.lr` swept), which OmegaConf writes out without resolving it, is
    refused naming the swept key, before anything is written."""
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="reads `opt.lr`, which only each job's"):
            _Opt(make_config(opt=dict(lr=0))).run(
                overrides=["opt.lr=1,2"], working_dir="runs/${opt}"
            )
    assert list(cwd.iterdir()) == []


class _Model(MultiRunMetricsWorkflow):
    @staticmethod
    def task(mushin_regress_model=None):
        return dict(width=float(mushin_regress_model["width"]))


@pytest.mark.config_group("mushin_regress_model")
@pytest.mark.parametrize(
    "spelling, reads",
    [
        (
            "${hydra:runtime.choices.mushin_regress_model}",
            "hydra.runtime.choices.mushin_regress_model",
        ),
        ("${mushin_regress_model.width}", "mushin_regress_model"),
        ("${oc.select:mushin_regress_model.width,0}", "mushin_regress_model"),
    ],
)
@pytest.mark.parametrize("swept", ["raw override", "multirun"])
@pytest.mark.parametrize("source", ["the ConfigStore", "a search path"])
def test_a_working_dir_reading_a_swept_config_group_is_refused(
    tmp_path, restore_config_group, spelling, reads, swept, source
):
    """A working_dir that reads a config group the sweep sweeps, its
    choice (`hydra.runtime.choices`) or a field of the option it fills,
    whether swept as Hydra's own override over a group the config's
    defaults list chooses or as `multirun` (written `+group=`, the config
    choosing none), is refused before anything is written, naming what it
    reads: each cell has its own option. The same for a group whose options
    are files in a config dir a `hydra.searchpath` override adds.

    Regression: unreleased (found in review of 29dcfb5): a swept group was
    never marked as each job's own, so every cell ran under the dir its
    default named (`small`, `4`), or `None` where the config chose none.
    Regression: unreleased (#448): a group only on a search path was not
    seen as one, so its choice was not marked.
    """
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    overrides = []
    if source == "the ConfigStore":
        store = ConfigStore.instance()
        store.store(group="mushin_regress_model", name="small", node={"width": 4})
        store.store(group="mushin_regress_model", name="big", node={"width": 8})
    else:
        conf = _fresh(tmp_path)
        (conf / "mushin_regress_model").mkdir()
        for name, width in (("small", 4), ("big", 8)):
            (conf / "mushin_regress_model" / f"{name}.yaml").write_text(
                f"width: {width}\n", encoding="utf-8"
            )
        overrides.append(f"hydra.searchpath=[file://{conf.as_posix()}]")
    cwd = _fresh(tmp_path)
    if swept == "raw override":
        workflow = _Model(
            make_config(
                defaults=["_self_", {"mushin_regress_model": "small"}],
                mushin_regress_model=None,
            )
        )
        sweep = {"overrides": [*overrides, "mushin_regress_model=small,big"]}
    else:
        workflow = _Model(make_config(mushin_regress_model=None))
        sweep = {
            "mushin_regress_model": multirun(["small", "big"]),
            "overrides": overrides,
        }
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        if swept == "multirun" and spelling.startswith("${oc.select:"):
            # The sweep's config composes no option of a group a `+group=`
            # sweep adds, so the read finds nothing there and takes its
            # fallback: one dir for the whole sweep, as a per-job value
            # written out changed names.
            workflow.run(working_dir=f"runs/{spelling}", **sweep)
            assert workflow.working_dir == (cwd / "runs" / "0").resolve()
            return
        with pytest.raises(ValueError, match=f"reads `{reads}`, which only each"):
            workflow.run(working_dir=f"runs/{spelling}", **sweep)
    assert list(cwd.iterdir()) == []


def hashlib_md5(text: str) -> str:
    """The first 8 hex digits of ``text``'s MD5, as `mushin_regress_hash`
    writes it."""
    import hashlib

    return hashlib.md5(text.encode()).hexdigest()[:8]


#: The cells `_CountedLr` ran, by seed and lr.
_COUNTED_LR: list[tuple[int, float]] = []


class _CountedLr(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed, lr):
        _COUNTED_LR.append((seed, lr))
        return dict(val=float(seed) + lr)


#: Hydra's idioms for a dir named by a sweep's overrides with its swept
#: keys left out, `{}` for those keys: Hydra 1.4's resolver with its
#: options, and `hydra.job.override_dirname` (1.4 defines it by that
#: resolver), with Hydra's own option for the keys it leaves out.
_WITHOUT_SWEPT = {
    "resolver": ("${{hydra_override_dirname:{{exclude_keys:[{}]}}}}", None),
    "override_dirname": (
        "${{hydra:job.override_dirname}}",
        "hydra.job.config.override_dirname.exclude_keys=[{}]",
    ),
}


@pytest.mark.parametrize("idiom", list(_WITHOUT_SWEPT))
def test_a_working_dir_named_by_the_sweeps_fixed_overrides_is_one_dir(tmp_path, idiom):
    """A working_dir named by the sweep's overrides with every swept key
    left out (Hydra's idiom for one dir per sweep) is the same dir in every
    job: run() accepts it, every cell runs under `runs/lr=0.5`, and a resume
    reuses every cell.

    Regression: unreleased (found in review of 93abe61): every override of
    the sweep was marked as each job's own, the fixed ones too, so the
    idiom was refused on Hydra 1.4.
    """
    from hydra_zen import make_config

    if idiom == "resolver" and not hydra_at_least_14():
        pytest.skip("Hydra 1.3 has no `hydra_override_dirname` resolver")
    spelling, option = _WITHOUT_SWEPT[idiom]
    cwd = _fresh(tmp_path)
    sweep = dict(
        seed=multirun([0, 1, 2]),
        lr=0.5,
        working_dir=f"runs/{spelling.format('seed')}",
        overrides=[option.format("seed")] if option else [],
        resume=True,
    )
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        ran = []
        for _ in range(2):
            _COUNTED_LR.clear()
            wf = _CountedLr(make_config(seed=0, lr=0.0))
            wf.run(**sweep)
            ran.append((wf.working_dir, sorted(_COUNTED_LR)))
    (first, cells), (resumed, again) = ran
    assert first == resumed == (cwd / "runs" / "lr=0.5").resolve()
    assert cells == [(0, 0.5), (1, 0.5), (2, 0.5)]
    assert again == []


@pytest.mark.parametrize("idiom", list(_WITHOUT_SWEPT))
def test_a_working_dir_named_by_overrides_that_keep_a_swept_key_is_refused(
    tmp_path, idiom
):
    """The same idiom leaving out only some of the swept keys names a dir
    per job: it is refused before anything is written, naming what it
    reads."""
    import re

    if idiom == "resolver" and not hydra_at_least_14():
        pytest.skip("Hydra 1.3 has no `hydra_override_dirname` resolver")
    spelling, option = _WITHOUT_SWEPT[idiom]
    reads = (
        "`hydra.overrides.task`"
        if idiom == "resolver"
        else "`hydra.job.override_dirname`"
    )
    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match=re.escape(f"reads {reads}")):
            _CountedLr().run(
                seed=multirun([0, 1]),
                lr=multirun([0.5, 0.6]),
                working_dir=f"runs/{spelling.format('seed')}",
                overrides=[option.format("seed")] if option else [],
            )
    assert list(cwd.iterdir()) == []


#: A working_dir that writes out each job's overrides, or a swept key,
#: changed (hashed, cut short, upper-cased: its placeholder shows in it
#: changed, if at all), and the Hydra it needs (None for either).
_CHANGED_PER_JOB = {
    "hashed overrides": ("${mushin_regress_hash:${hydra:overrides.task}}", None),
    "cut overrides": ("${mushin_regress_cut:${hydra:overrides.task}}", None),
    "upper-cased overrides": (
        "${mushin_regress_upper:${hydra:overrides.task}}",
        None,
    ),
    "hashed swept key": ("${mushin_regress_hash:${seed}}", None),
    "cached hash of overrides": (
        "${mushin_regress_cached_hash:${hydra:overrides.task}}",
        None,
    ),
    "upper-cased override dirname": (
        "${mushin_regress_upper:${hydra:job.override_dirname}}",
        None,
    ),
    "element resolver": (
        "${hydra_override_dirname:{element_resolver:mushin_regress_hash}}",
        "1.4",
    ),
    "hashed resolver": ("${mushin_regress_hash:${hydra_override_dirname:}}", "1.4"),
}


@pytest.mark.parametrize("case", list(_CHANGED_PER_JOB))
def test_a_working_dir_that_changes_a_per_job_value_names_one_stable_dir(
    tmp_path, case
):
    """A working_dir that writes out what only each job's config holds
    changed (hashed, cut short, upper-cased, through a resolver of the
    caller's own or Hydra 1.4's `element_resolver`) names one dir for the
    whole sweep, as Hydra names `hydra.sweep.dir` from the sweep's own
    config: each job's value is a fixed placeholder there. The run and its
    resume name the same dir, every cell runs once under it, and the
    resume reuses every cell.

    Regression: unreleased (found in review of 36bbdc8, then of 6e71dce):
    marked with random text, such a dir was pinned to another dir on each
    call, and a resume re-ran every cell; resolved twice to catch that, a
    clock, or a resolver making the dir it names, was read several times
    and refused, and a resolver caching its results got past it.
    """
    from hydra_zen import make_config

    spelling, needs = _CHANGED_PER_JOB[case]
    if needs == "1.4" and not hydra_at_least_14():
        pytest.skip("Hydra 1.3 has no `hydra_override_dirname` resolver")
    cwd = _fresh(tmp_path)
    ran = []
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        for _ in range(2):
            _COUNTED_LR.clear()
            wf = _CountedLr(make_config(seed=0, lr=0.0))
            wf.run(
                seed=multirun([0, 1, 2]),
                lr=0.5,
                working_dir=f"runs/{spelling}",
                resume=True,
            )
            ran.append((wf.working_dir, sorted(_COUNTED_LR)))
    (first, cells), (resumed, again) = ran
    assert first == resumed
    assert first.is_relative_to(cwd.resolve() / "runs")
    assert cells == [(0, 0.5), (1, 0.5), (2, 0.5)]
    assert again == []


def test_a_working_dir_is_resolved_once(tmp_path):
    """A working_dir's resolver of the caller's own is called once per
    run(): a clock that reads another second each time it is read names
    the dir of its first reading, and a resolver that names a new dir
    where its first choice exists (and makes it) runs the sweep there,
    leaving no other dir made.

    Regression: unreleased (found in review of 6e71dce): resolved twice to
    tell per-job reads, a dir that changed between the two readings was
    refused as reading every per-job value, a resolver making the dir it
    names was called many times, and a dir of each kind was left behind.
    """
    from omegaconf import OmegaConf

    cwd = _fresh(tmp_path)
    readings = iter(range(120000, 120100))
    calls: list[str] = []

    def stamp():
        calls.append("stamp")
        return str(next(readings))

    def fresh(path):
        calls.append(path)
        made = Path(path if not Path(path).exists() else f"{path}-new")
        made.mkdir(parents=True)
        return str(made)

    OmegaConf.register_new_resolver("mushin_regress_stamp", stamp)
    OmegaConf.register_new_resolver("mushin_regress_fresh", fresh)
    try:
        with pytest.MonkeyPatch.context() as mp:
            mp.chdir(cwd)
            stamped = _Seed()
            stamped.run(
                seed=multirun([0, 1]), working_dir="runs/${mushin_regress_stamp:}"
            )
            assert calls == ["stamp"]
            assert stamped.working_dir == (cwd / "runs" / "120000").resolve()
            calls.clear()
            made = _Seed()
            made.run(
                seed=multirun([0, 1]), working_dir="${mushin_regress_fresh:exp/sweep}"
            )
            assert calls == ["exp/sweep"]
            assert made.working_dir == (cwd / "exp" / "sweep").resolve()
            assert sorted(p.name for p in (cwd / "exp").iterdir()) == ["sweep"]
    finally:
        OmegaConf.clear_resolver("mushin_regress_stamp")
        OmegaConf.clear_resolver("mushin_regress_fresh")


def test_a_resolver_leaving_the_swept_overrides_out_names_one_dir(tmp_path):
    """A resolver of the caller's own that writes out the sweep's overrides
    but the swept ones (iterating `${hydra:overrides.task}`, as Hydra's
    `exclude_keys` does), or picks a fixed one, names the same dir in
    every job: run() accepts it, and a resume reuses every cell.

    Regression: unreleased (found in review of 6e71dce): the swept entries
    were marked with interpolations, which iterating the list resolved, so
    such a resolver was refused as reading each job's overrides.
    """
    from hydra_zen import make_config
    from omegaconf import OmegaConf

    def without(task, key):
        return ",".join(o for o in task if o.partition("=")[0].lstrip("+") != key)

    def pick(task, key):
        return next(o for o in task if o.startswith(key + "="))

    OmegaConf.register_new_resolver("mushin_regress_without", without)
    OmegaConf.register_new_resolver("mushin_regress_pick_override", pick)
    try:
        for spelling in [
            "${mushin_regress_without:${hydra:overrides.task},seed}",
            "${mushin_regress_pick_override:${hydra:overrides.task},lr}",
        ]:
            cwd = _fresh(tmp_path)
            ran = []
            with pytest.MonkeyPatch.context() as mp:
                mp.chdir(cwd)
                for _ in range(2):
                    _COUNTED_LR.clear()
                    wf = _CountedLr(make_config(seed=0, lr=0.0))
                    wf.run(
                        seed=multirun([0, 1]),
                        lr=0.5,
                        working_dir=f"runs/{spelling}",
                        resume=True,
                    )
                    ran.append((wf.working_dir, sorted(_COUNTED_LR)))
            (first, cells), (resumed, again) = ran
            assert first == resumed == (cwd / "runs" / "lr=0.5").resolve()
            assert cells == [(0, 0.5), (1, 0.5)]
            assert again == []
    finally:
        OmegaConf.clear_resolver("mushin_regress_without")
        OmegaConf.clear_resolver("mushin_regress_pick_override")


def test_a_working_dir_naming_a_swept_value_as_it_is_is_refused(tmp_path):
    """`out/lr_${lr}`, with `lr` swept, names each cell's own dir: run()
    refuses it, naming `lr`, before anything is written (per-cell naming
    is `hydra.sweep.subdir`'s)."""
    from hydra_zen import make_config

    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match="reads `lr`, which only each job's"):
            _CountedLr(make_config(seed=0, lr=0.0)).run(
                seed=0, lr=multirun([0.1, 0.2]), working_dir="out/lr_${lr}"
            )
    assert list(cwd.iterdir()) == []


#: A working_dir the same in every job, through a resolver that changes
#: what it reads, with the dir each names under `runs/` (`now` under a
#: stopped clock, `_FrozenNow`), and the Hydra it needs.
_SAME_IN_EVERY_JOB = {
    "hashed idiom": (
        "${mushin_regress_hash:${hydra:job.override_dirname}}",
        ["hydra.job.config.override_dirname.exclude_keys=[seed]"],
        hashlib_md5("lr=0.5"),
        None,
    ),
    "hashed resolver idiom": (
        "${mushin_regress_hash:${hydra_override_dirname:{exclude_keys:[seed]}}}",
        [],
        hashlib_md5("lr=0.5"),
        "1.4",
    ),
    "upper-cased fixed value": ("${mushin_regress_upper:${lr}}", [], "0.5", None),
    "year": ("${now:%Y}", [], "1999", None),
}


class _FrozenNow(datetime.datetime):
    """A clock stopped at noon on 15 June 1999, for Hydra's `now` resolver:
    a fresh run and its resume then name the same year by construction,
    whenever the test runs."""

    @classmethod
    def now(cls, tz=None):
        return cls(1999, 6, 15, 12, 0, 0, tzinfo=tz)


@pytest.mark.parametrize("case", list(_SAME_IN_EVERY_JOB))
def test_a_working_dir_that_changes_only_the_sweeps_values_is_one_dir(tmp_path, case):
    """A working_dir that writes out changed only what is the same in every
    job (Hydra's idiom leaving out every swept key, hashed; a fixed value,
    upper-cased), or Hydra's `now`, which it caches, resolves the same each
    time: run() accepts it, every cell runs under the one dir, and a resume
    reuses every cell. Hydra's clock is stopped (`_FrozenNow`), so that the
    run and its resume read the same year."""
    import hydra.core.utils
    from hydra_zen import make_config

    spelling, overrides, name, needs = _SAME_IN_EVERY_JOB[case]
    if needs == "1.4" and not hydra_at_least_14():
        pytest.skip("Hydra 1.3 has no `hydra_override_dirname` resolver")
    cwd = _fresh(tmp_path)
    ran = []
    with pytest.MonkeyPatch.context() as mp, _test_resolvers(cwd):
        mp.chdir(cwd)
        # `now` reads `datetime` from Hydra's module when it is called, on
        # every Hydra (`setup_globals`).
        mp.setattr(hydra.core.utils, "datetime", _FrozenNow)
        for _ in range(2):
            _COUNTED_LR.clear()
            wf = _CountedLr(make_config(seed=0, lr=0.0))
            wf.run(
                seed=multirun([0, 1, 2]),
                lr=0.5,
                working_dir=f"runs/{spelling}",
                overrides=overrides,
                resume=True,
            )
            ran.append((wf.working_dir, sorted(_COUNTED_LR)))
    (first, cells), (resumed, again) = ran
    assert first == resumed == (cwd / "runs" / name).resolve()
    assert cells == [(0, 0.5), (1, 0.5), (2, 0.5)]
    assert again == []


@pytest.mark.parametrize(
    "spelling",
    [
        "${hydra:overrides.task}",
        "${hydra_override_dirname:}",
        "${hydra:job.override_dirname}",
    ],
)
def test_a_working_dir_reading_the_jobs_overrides_is_refused(tmp_path, spelling):
    """A working_dir that reads each job's overrides (`hydra.overrides.task`,
    which Hydra 1.4's `${hydra_override_dirname:}` reads too, or
    `hydra.job.override_dirname`) is refused before anything is written:
    in the sweep's config they hold the sweep's spec, `+seed=choice(0,1)`.
    On Hydra 1.3, which has no `hydra_override_dirname` resolver, that
    spelling cannot be resolved at all.

    Regression: unreleased (found in review of 29dcfb5): only
    `hydra.job.override_dirname` was marked as each job's own, so on Hydra
    1.4 `${hydra_override_dirname:}` (which that key's deprecation
    recommends) and `${hydra:overrides.task}` named the dir after the
    sweep's spec, and every cell ran in `+seed=choice(0,1)`.
    """
    import re

    cwd = _fresh(tmp_path)
    if spelling == "${hydra_override_dirname:}" and not hydra_at_least_14():
        why = "cannot be resolved against the sweep's config"
    elif spelling == "${hydra:job.override_dirname}":
        why = "reads `hydra.job.override_dirname`"
    else:
        why = "reads `hydra.overrides.task`"
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        with pytest.raises(ValueError, match=re.escape(why)):
            _Seed().run(seed=multirun([0, 1]), working_dir=f"runs/{spelling}")
    assert list(cwd.iterdir()) == []


@_SWEEP
@given(
    name=st.text(string.ascii_uppercase, min_size=1, max_size=6),
    suffix=st.sampled_from(["", "/d", "/a/b"]),
    resume=st.booleans(),
)
def test_a_working_dir_that_cannot_resolve_is_refused_naming_why(
    tmp_path, name, suffix, resume
):
    """For any working_dir reading an environment variable that is not set,
    run() refuses it before writing anything, and names the variable.

    Regression: unreleased (29c13b7, #441): such a dir was refused as one
    that "resolves only inside the launch", which names `${hydra:...}` only.
    """
    variable = f"MUSHIN_REGRESS_UNSET_{name}"
    cwd = _fresh(tmp_path)
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(cwd)
        mp.delenv(variable, raising=False)
        with pytest.raises(ValueError, match=f"cannot be resolved .*{variable}"):
            _Seed().run(
                seed=multirun([0]),
                working_dir=f"${{oc.env:{variable}}}{suffix}",
                resume=resume,
            )
    assert list(cwd.iterdir()) == []


#: The cells `_Counted` ran, by seed.
_COUNTED: list[int] = []


class _Counted(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        _COUNTED.append(seed)
        return dict(val=float(seed) * 2)


@_SWEEP
@given(
    seeds=st.lists(st.integers(0, 9), min_size=1, max_size=3, unique=True),
    first=st.sampled_from(["literal", "interpolated"]),
    second=st.sampled_from(["interpolated", "nested"]),
)
@example(seeds=[0, 1, 2], first="interpolated", second="interpolated").via(
    "#441: a resume through ${oc.env:SWEEP_ROOT} re-ran every cell"
)
def test_a_resume_reuses_the_cells_of_the_dir_its_working_dir_names(
    tmp_path, seeds, first, second
):
    """For any grid, a resume whose working_dir names the earlier sweep's dir
    through an interpolation (one variable, or two) reuses every cell, as a
    resume of the dir's literal path does, and gives the same dataset.

    Regression: unreleased (29c13b7, #441): a resume read the earlier cells
    from the working_dir's text, so one holding `${oc.env:...}` found none
    and re-ran every cell.
    """
    root = _fresh(tmp_path)
    spelled = {
        "literal": str(root / "d"),
        "interpolated": "${oc.env:MUSHIN_REGRESS_ROOT}/d",
        "nested": "${oc.env:MUSHIN_REGRESS_PARENT}/${oc.env:MUSHIN_REGRESS_LEAF}/d",
    }
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("MUSHIN_REGRESS_ROOT", str(root))
        mp.setenv("MUSHIN_REGRESS_PARENT", str(root.parent))
        mp.setenv("MUSHIN_REGRESS_LEAF", root.name)
        _COUNTED.clear()
        fresh = _Counted()
        fresh.run(seed=multirun(seeds), working_dir=spelled[first], resume=True)
        assert sorted(_COUNTED) == sorted(seeds)
        _COUNTED.clear()
        resumed = _Counted()
        resumed.run(seed=multirun(seeds), working_dir=spelled[second], resume=True)
    assert _COUNTED == []
    assert resumed.to_xarray().equals(fresh.to_xarray())


#: How a working_dir may spell its dir, and the dir each names under the
#: directory run() is called in (None where it differs each time it is
#: resolved). Each resolves against the sweep's own config, whatever the
#: process holds: a resolver whose argument names a key under `hydra`
#: (`oc.select`, one of the test's own), Hydra's `hydra` resolver, one that
#: gives another value each time (`now`, on a clock that moves on each
#: time it is read, `_ticking_clock`), a resolver of the test's own, an
#: environment variable, and a plain path.
_SPELLINGS = {
    "oc.select of a hydra key": (
        "${oc.select:hydra.job.name,fallback}/sweep",
        "mushin_workflow/sweep",
    ),
    "hydra resolver": ("${hydra:job.name}/sweep", "mushin_workflow/sweep"),
    "hydra runtime.cwd": ("${hydra:runtime.cwd}/sweep", "sweep"),
    "own resolver of a hydra key": (
        "${mushin_regress_pick:hydra.job.name}/sweep",
        "mushin_workflow/sweep",
    ),
    "own resolver": ("${mushin_regress_root:}/sweep", "root/sweep"),
    "oc.env": ("${oc.env:MUSHIN_REGRESS_SWEEP_ROOT}/sweep", "root/sweep"),
    "now": ("${now:%H-%M-%S-%f}/sweep", None),
    "plain": ("sweep", "sweep"),
}


@contextlib.contextmanager
def _test_resolvers(root: Path):
    """The test's own resolvers, registered while it runs: one giving
    ``root``, one reading a key of the config it resolves in, and three
    that write a value out changed, as a user's resolver shortening a long
    dir name does: hashed, cut to its first 16 characters, upper-cased; and
    a hash of a dict as such, which takes a config node, not text."""
    import hashlib
    import json

    from omegaconf import OmegaConf

    for name, cached in [("mushin_regress_cached_hash", True)]:
        OmegaConf.register_new_resolver(
            name,
            lambda v: hashlib.md5(str(v).encode()).hexdigest()[:8],
            use_cache=cached,
        )
    resolvers = {
        "mushin_regress_root": lambda: str(root),
        "mushin_regress_pick": lambda key, _root_: OmegaConf.select(_root_, key),
        "mushin_regress_hash": lambda v: hashlib.md5(str(v).encode()).hexdigest()[:8],
        "mushin_regress_cut": lambda v: str(v)[:16],
        "mushin_regress_upper": lambda v: str(v).upper(),
        "mushin_regress_dict_hash": lambda node: hashlib.md5(
            json.dumps(
                OmegaConf.to_container(node, resolve=True), sort_keys=True
            ).encode()
        ).hexdigest()[:8],
    }
    for name, resolver in resolvers.items():
        OmegaConf.register_new_resolver(name, resolver)
    try:
        yield
    finally:
        for name in [*resolvers, "mushin_regress_cached_hash"]:
            OmegaConf.clear_resolver(name)


def _ticking_clock() -> type[datetime.datetime]:
    """A clock for Hydra's `now` resolver that reads a second later each
    time it is read, from noon on 15 June 1999: two resolutions of a
    `${now:...}` give two dirs by construction, not because the real clock
    moved (which a coarse clock, or one stepped back, would not)."""
    ticks = itertools.count(1)

    class TickingNow(datetime.datetime):
        @classmethod
        def now(cls, tz=None):
            start = datetime.datetime(1999, 6, 15, 12, 0, 0, tzinfo=tz)
            return start + datetime.timedelta(seconds=next(ticks))

    return TickingNow


@pytest.mark.parametrize("stale", [False, True], ids=["fresh", "in_an_app"])
@pytest.mark.parametrize("spelling", list(_SPELLINGS))
def test_run_reads_the_dir_its_launch_writes_and_a_resume_reuses_it(
    tmp_path, spelling, stale
):
    """For each way a working_dir may name its dir (a resolver whose
    argument names a key under `hydra`, Hydra's `hydra` resolver, `now`, a
    resolver of the caller's own, an environment variable, a plain path),
    with or without a HydraConfig left in the process (a Hydra app's job's
    own, whose job name is another): the dir run() reads before the launch
    (to refuse a second driver, and to resume) is the dir the launch
    writes, which is the one the spelling names in the sweep's own config;
    and a resume then reuses every cell, where the spelling names the same
    dir each time.

    Regression: unreleased (found in review of 2cb33fc): run() refused only
    a `working_dir` that calls Hydra's `hydra` resolver, and resolved any
    other before the launch apart from the sweep's config, so
    `${oc.select:hydra.job.name,fallback}/sweep` (or a resolver of the
    caller's own reading such a key) was read as `fallback/sweep` and
    written as `mushin_workflow/sweep`: a resume found no cell and re-ran
    them all. And a dir resolved twice (`${now:...}`) is not the same dir.
    """
    import hydra.core.utils

    from mushin import _jobs

    cwd = _fresh(tmp_path)
    root = cwd / "root"
    working_dir, names = _SPELLINGS[spelling]
    read: list[str] = []
    real = _jobs.refuse_live_launches

    def spy(working_dir, *args, **kwargs):
        read.append(str(working_dir))
        return real(working_dir, *args, **kwargs)

    with (
        pytest.MonkeyPatch.context() as mp,
        _test_resolvers(root),
        _stale_hydra_config() if stale else contextlib.nullcontext(),
    ):
        mp.chdir(cwd)
        mp.setenv("MUSHIN_REGRESS_SWEEP_ROOT", str(root))
        mp.setattr(_jobs, "refuse_live_launches", spy)
        # `now` reads `datetime` from Hydra's module when it is called, on
        # every Hydra (`setup_globals`).
        mp.setattr(hydra.core.utils, "datetime", _ticking_clock())
        runs = []
        for _ in range(2):
            _COUNTED.clear()
            wf = _Counted()
            wf.run(seed=multirun([0, 1, 2]), working_dir=working_dir, resume=True)
            runs.append((wf, sorted(_COUNTED)))
    for (wf, _), dir_read in zip(runs, read, strict=True):
        written = wf.working_dir
        assert Path(cwd, dir_read).resolve() == written
        assert {d.parent for d in wf.multirun_working_dirs} == {written}
        if names is not None:
            assert written == (cwd / names).resolve()
    (first, ran_first), (resumed, ran_resumed) = runs
    assert ran_first == [0, 1, 2]
    if names is None:
        # Another dir each time (the clock moved on): the resume starts
        # afresh, in its own, each a time the ticking clock gave.
        assert resumed.working_dir != first.working_dir
        for wf in (first, resumed):
            assert re.fullmatch(r"12-0\d-\d\d-000000", wf.working_dir.parent.name)
        assert ran_resumed == [0, 1, 2]
    else:
        assert ran_resumed == []
        assert resumed.to_xarray().equals(first.to_xarray())


#: The `on_multirun_end` calls `_EndOfSweep` saw.
_ENDS: list[str] = []


class _EndOfSweep(Callback):
    """A Hydra callback that notes each sweep's end."""

    def on_multirun_end(self, config, **kwargs):
        _ENDS.append(config.hydra.job.name)


class _Fails(MultiRunMetricsWorkflow):
    FAILING: frozenset = frozenset()

    @staticmethod
    def task(seed):
        if seed in _Fails.FAILING:
            raise RuntimeError(f"cell {seed} fails")
        return dict(val=float(seed))


@pytest.mark.skipif(
    not hydra_at_least_14(),
    reason="Hydra 1.3's own multirun calls on_multirun_end only when the "
    "sweep returns; mushin launches through it on every Hydra",
)
@_SWEEP
@given(
    seeds=st.lists(st.integers(0, 9), min_size=1, max_size=4, unique=True),
    data=st.data(),
)
def test_on_multirun_end_runs_once_whichever_cells_raise(tmp_path, seeds, data):
    """For any grid and any of its cells raising (none, some, all), a Hydra
    callback's ``on_multirun_end`` runs exactly once per run(), as it does
    under ``--multirun`` on the command line (Hydra 1.4).

    Regression: unreleased (29c13b7, #441): run() launched through
    hydra-zen's copy of Hydra's multirun, which skipped ``on_multirun_end``
    when a cell raised, so a callback holding what ``on_multirun_start``
    took never released it.
    """
    failing = data.draw(st.sets(st.sampled_from(seeds)), label="failing")
    _Fails.FAILING = frozenset(failing)
    _ENDS.clear()
    target = f"{__name__}._EndOfSweep"
    with (
        _hydra.execution_whitelist(target),
        pytest.raises(RuntimeError) if failing else contextlib.nullcontext(),
    ):
        _Fails().run(
            seed=multirun(seeds),
            working_dir=str(_fresh(tmp_path)),
            overrides=[f"+hydra.callbacks.end._target_={target}"],
        )
    assert _ENDS == ["mushin_workflow"]


# --- the config-group refusal ------------------------------------------------------

_GROUP = "mushin_regress_db"


class _Grouped(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed, mushin_regress_db=None):
        return dict(w=float(mushin_regress_db["width"]))


# Resolver interpolations a choice may hold, alone or inside other text.
_RESOLVERS = st.builds(
    lambda pre, body, post: f"{pre}${{{body}}}{post}",
    st.sampled_from(["", "s", "x_"]),
    st.sampled_from(
        [
            "oc.env:MUSHIN_REGRESS_DB",
            "oc.env:MUSHIN_REGRESS_DB,small",
            "oc.decode:small",
            "oc.select:nowhere,small",
        ]
    ),
    st.sampled_from(["", "mall"]),
)


@pytest.mark.config_group(_GROUP)
@_SWEEP
@given(
    choice=_RESOLVERS,
    others=st.lists(st.sampled_from(["small", "big"]), max_size=2, unique=True),
    swept=st.booleans(),
    dry_run=st.booleans(),
)
@example(
    choice="${oc.env:MUSHIN_REGRESS_DB}", others=["big"], swept=True, dry_run=False
).via("#437: swept, it failed the launch after multirun.yaml was written")
def test_a_group_choice_through_a_resolver_is_refused_before_anything_is_written(
    tmp_path, restore_config_group, choice, others, swept, dry_run
):
    """For any config-group choice that holds a resolver (``${name:...}``),
    fixed or as any element of a sweep beside plain option names, a dry run
    or not, run() refuses it under Hydra 1.4's rule, naming the group,
    before it writes anything.

    Regression: unreleased (77312ef, #437): Hydra 1.4 resolves no resolver
    in a config-group choice; swept, the choice failed the launch after
    multirun.yaml was written (and after earlier batches ran), even under
    on_error="nan".
    """
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    cs = ConfigStore.instance()
    # The group is stored afresh in each example: a name stored again warns
    # on Hydra 1.4 (raises under HYDRA_DEPRECATION_WARNINGS_AS_ERRORS, and
    # on Hydra 1.5).
    cs.repo.pop(_GROUP, None)
    cs.store(group=_GROUP, name="small", node={"width": 4})
    cs.store(group=_GROUP, name="big", node={"width": 8})
    value = multirun([*others, choice]) if swept else choice
    working_dir = _fresh(tmp_path) / "s"
    with pytest.MonkeyPatch.context() as mp:
        # The refusal is Hydra 1.4's rule; on 1.3 it is switched on.
        mp.setattr("mushin.workflows.hydra_at_least_14", lambda: True)
        mp.setenv("MUSHIN_REGRESS_DB", "small")
        with pytest.raises(ValueError, match=f"`{_GROUP}` is a config group"):
            _Grouped(make_config(**{_GROUP: None})).run(
                **{_GROUP: value},
                seed=multirun([0, 1]),
                working_dir=str(working_dir),
                dry_run=dry_run,
            )
    assert not working_dir.exists()


@pytest.mark.parametrize("swept", [False, True], ids=["fixed", "swept"])
def test_a_group_only_on_a_search_path_chosen_through_a_resolver_is_refused(
    tmp_path, swept
):
    """A config group whose options are files in a config dir a
    `hydra.searchpath` override adds, chosen through a resolver, fixed or
    swept, is refused under Hydra 1.4's rule before anything is written, as
    a group in the ConfigStore is.

    Regression: unreleased (#448): run() asked Hydra's config loader which
    keys name a group without the run's search path, so the choice was taken
    for a field's value and its job failed to compose on Hydra 1.4."""
    from hydra_zen import make_config

    conf = _fresh(tmp_path)
    (conf / _GROUP).mkdir()
    (conf / _GROUP / "small.yaml").write_text("width: 4\n", encoding="utf-8")
    (conf / _GROUP / "big.yaml").write_text("width: 8\n", encoding="utf-8")
    choice = "${oc.env:MUSHIN_REGRESS_DB}"
    working_dir = _fresh(tmp_path) / "s"
    with pytest.MonkeyPatch.context() as mp:
        # The refusal is Hydra 1.4's rule; on 1.3 it is switched on.
        mp.setattr("mushin.workflows.hydra_at_least_14", lambda: True)
        mp.setenv("MUSHIN_REGRESS_DB", "small")
        with pytest.raises(ValueError, match=f"`{_GROUP}` is a config group"):
            _Grouped(make_config(**{_GROUP: None})).run(
                **{_GROUP: multirun(["big", choice]) if swept else choice},
                seed=multirun([0, 1]),
                working_dir=str(working_dir),
                overrides=[f"hydra.searchpath=[file://{conf.as_posix()}]"],
            )
    assert not working_dir.exists()


# --- hydra.job.chdir ----------------------------------------------------------------


#: Each cell's working directory, by seed.
_CWDS: dict[int, str] = {}


class _Where(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        import os

        _CWDS[seed] = os.getcwd()
        return dict(val=float(seed))


@_SWEEP
@given(
    # Each version_base the installed Hydra takes without objection. Hydra
    # 1.4 deprecates passing one at all (it warns, and raises under
    # HYDRA_DEPRECATION_WARNINGS_AS_ERRORS) and refuses 1.1 and 1.2, so there
    # only the two run() leaves out: None and its default.
    version_base=st.sampled_from(
        [None, VERSION_BASE_DEFAULT]
        + ([] if hydra_at_least_14() else ["1.1", "1.2", "1.3"])
    ),
    seeds=st.lists(st.integers(0, 9), min_size=1, max_size=3, unique=True),
    callers=st.sampled_from([None, "hydra.job.chdir=True", "hydra.job.chdir=true"]),
)
@example(
    version_base=VERSION_BASE_DEFAULT if hydra_at_least_14() else "1.1",
    seeds=[0, 1],
    callers=None,
).via("#82: Hydra's job-chdir deprecation warning fired in every sweep")
def test_each_cell_runs_in_its_own_dir_without_hydras_chdir_warning(
    tmp_path, version_base, seeds, callers
):
    """For any version_base the installed Hydra takes and any grid, each
    cell runs in its own job dir and writes its metrics there (nothing in
    the process's own working directory), no warning about the job's
    working directory is shown, and a caller's own ``hydra.job.chdir`` is
    the one Hydra receives.

    Regression: 0.4.0 (66fb7dd, #82): run() left ``hydra.job.chdir`` unset,
    which under version_base "1.1" made Hydra warn in every sweep that it
    would stop changing the job's directory (and, from 1.2, stopped it).
    """
    cwd = _fresh(tmp_path)
    launched = []
    real_launch = _hydra.launch

    def spy(*args, **kwargs):
        launched.append(list(kwargs["overrides"]))
        return real_launch(*args, **kwargs)

    _CWDS.clear()
    with (
        pytest.MonkeyPatch.context() as mp,
        warnings.catch_warnings(record=True) as seen,
    ):
        warnings.simplefilter("always")
        mp.chdir(cwd)
        mp.setattr("mushin.workflows.launch", spy)
        wf = _Where()
        wf.run(
            seed=multirun(seeds),
            working_dir="s",
            version_base=version_base,
            overrides=[callers] if callers else None,
        )
    assert not [w for w in seen if "working directory" in str(w.message)]
    jobs = {Path(d).resolve() for d in _CWDS.values()}
    assert len(jobs) == len(seeds)
    for d in jobs:
        assert d.parent == (cwd / "s").resolve()
        assert (d / "mushin_metrics.json").exists()
    assert sorted(p.name for p in cwd.iterdir()) == ["s"]
    assert wf.to_xarray()["val"].values.tolist() == [float(seed) for seed in seeds]
    (overrides,) = launched
    chdir = [o for o in overrides if o.split("=", 1)[0] == "hydra.job.chdir"]
    assert chdir == [callers or "hydra.job.chdir=True"]


# --- the HydraDDP child's node limit ----------------------------------------------------


def _child_rank_env(tmp_path: Path) -> dict:
    """The environment `HydraDDP` gives a child rank: the real
    ``_subprocess_call`` run inside a Hydra job (whose config.yaml holds the
    ``trainer`` and ``module`` it checks for), with ``Popen`` captured."""
    import subprocess

    from hydra_zen import launch, make_config

    from mushin.lightning import launchers

    captured = {}

    def popen(command, env=None, cwd=None):
        captured["env"] = dict(env or {})
        return object()

    def task(cfg):
        launchers._subprocess_call(
            local_rank=1, global_rank=1, testing=False, predicting=False
        )

    # hydra-zen's launch configures Hydra's logging and puts nothing back.
    with pytest.MonkeyPatch.context() as mp, logging_kept():
        mp.chdir(tmp_path)
        mp.setattr(subprocess, "Popen", popen)
        forget_config("zen_launch")  # hydra-zen stores it without replace=
        job = launch(
            make_config(trainer=1, module=2),
            task,
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        )
        forget_config("zen_launch")
    assert job.return_value is None  # raises the task's error, if any
    return captured["env"]


@_SWEEP
@given(
    user=st.one_of(
        st.none(),
        # From 1,000: on OmegaConf 2.4.1 the variable also limits the reads
        # of Hydra's own config files in this process, the launch's.
        st.integers(1_000, 10**9).map(str),
        st.sampled_from(["none", "None", " 50000 "]),
    )
)
@example(user=None).via(
    "#437 review: rank 0 read config.yaml past 10,000 nodes, the other ranks died"
)
def test_a_child_rank_reads_config_yaml_under_the_limit_rank_0_read_it_with(
    tmp_path, user
):
    """For any setting of ``OMEGACONF_MAX_YAML_EXPANDED_NODES`` (unset, any
    number, ``none``), a HydraDDP child rank, which reads the job's
    config.yaml through Hydra's own loader, gets the limit rank 0 read it
    with: the user's, as written, or else mushin's.

    Regression: unreleased (77312ef, #437 review): rank 0 read config.yaml
    with mushin's node limit and the child ranks with OmegaConf 2.4.1's
    default, so a config holding a long list killed every other rank and
    left rank 0 waiting at the rendezvous.
    """
    import pytorch_lightning  # noqa: F401 - declared: must import, not skip

    with pytest.MonkeyPatch.context() as mp:
        if user is None:
            mp.delenv(_hydra.NODE_LIMIT_ENV, raising=False)
        else:
            mp.setenv(_hydra.NODE_LIMIT_ENV, user)
        env = _child_rank_env(_fresh(tmp_path))
    expected = str(_hydra.YAML_READ_NODE_LIMIT) if user is None else user
    assert env[_hydra.NODE_LIMIT_ENV] == expected


# --- torch.load ----------------------------------------------------------------------

_metric_values = st.one_of(
    hnp.arrays(
        dtype=st.sampled_from([np.float32, np.float64, np.int64, np.int32, np.bool_]),
        shape=hnp.array_shapes(min_dims=0, max_dims=2, max_side=3),
        elements={"allow_nan": False},
    ),
    st.floats(allow_nan=False, allow_infinity=False).map(np.float64),
    st.integers(-5, 5).map(np.int64),
    st.lists(st.floats(allow_nan=False, allow_infinity=False), max_size=3),
)


def _same(a, b) -> bool:
    return repr(type(a)) == repr(type(b)) and np.array_equal(
        np.asarray(a), np.asarray(b)
    )


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    metrics=st.dictionaries(
        st.text(string.ascii_lowercase, min_size=1, max_size=5),
        _metric_values,
        min_size=1,
        max_size=3,
    )
)
@example(metrics={"acc": np.arange(3)}).via(
    "0.1.0: torch 2.6's weights_only default refused a numpy array"
)
def test_a_metrics_file_of_numpy_values_loads_back_as_saved(tmp_path, metrics):
    """For any metrics a task saves with ``torch.save`` (numpy arrays of any
    dtype and shape, numpy scalars, lists), the default metric loader and
    `load_experiment` read back exactly what was saved, and a checkpoint
    holding them beside the weights loads.

    Regression: 0.1.0 (474f797): torch 2.6 made ``weights_only=True`` the
    default of ``torch.load``, which refuses numpy values, so mushin's own
    metric and checkpoint files no longer loaded.
    """
    import torch

    from mushin import load_experiment, load_from_checkpoint

    job = _fresh(tmp_path) / "0"
    (job / ".hydra").mkdir(parents=True)
    (job / ".hydra" / "config.yaml").write_text("a: 1\n", encoding="utf-8")
    for name, value in metrics.items():
        torch.save({name: value}, job / f"{name}.pt")
    for name, value in metrics.items():
        loaded = MultiRunMetricsWorkflow.metric_load_fn(job / f"{name}.pt")
        assert _same(loaded[name], value), name
    experiment = load_experiment(job.parent)
    for name, value in metrics.items():
        assert _same(experiment.metrics[name][name], value), name

    model = torch.nn.Linear(2, 2)
    weights = {k: torch.randn_like(v) for k, v in model.state_dict().items()}
    torch.save({"state_dict": weights, **metrics}, job / "last.ckpt")
    load_from_checkpoint(model, ckpt=job / "last.ckpt", weights_key="state_dict")
    for k, v in model.state_dict().items():
        assert torch.equal(v, weights[k]), k
