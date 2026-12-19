# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What `run()` takes back from a sweep: each task's result as its cell's
metrics, and each job's result from the sweeper. A task that returns
something other than a dict of metrics fails its cell with an error that
says what to return; a sweeper that picks each next job from the results of
the last (Optuna, Nevergrad, Ax) is refused before any job runs; and a
sweeper that returns no job results is named as the cause."""

from __future__ import annotations

import json
import re
from collections import UserDict
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from hydra_zen import make_config
from omegaconf import OmegaConf

from mushin import multirun
from mushin._hydra import ADAPTIVE_SWEEPERS, BASIC_SWEEPER, refuse_adaptive_sweeper
from mushin.workflows import BaseWorkflow, MultiRunMetricsWorkflow

_CALLS: list = []


def _returning(result):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            _CALLS.append(x)
            return result

    return W


def _statuses(root: Path) -> dict[str, str]:
    return {
        path.parent.name: json.loads(path.read_text())["status"]
        for path in root.glob("*/mushin_cell_status.json")
    }


_NOT_METRICS = [
    pytest.param(2.5, "float", id="float"),
    pytest.param(np.float64(2.5), "float64", id="numpy-float"),
    pytest.param([1.0, 2.0], "list", id="list"),
    pytest.param((1.0,), "tuple", id="tuple"),
    pytest.param("0.9", "str", id="str"),
    # A Series has `items`: taken as it was, it wrote no metrics file,
    # recorded its cell completed, and the dataset kept none of it.
    pytest.param(pd.Series({"score": 0.9}), "Series", id="pandas-series"),
]


@pytest.mark.parametrize("result, kind", _NOT_METRICS)
def test_a_task_that_returns_no_dict_fails_its_cells_and_says_what_to_return(
    tmp_path, result, kind
):
    """Under on_error="raise", the run raises a TypeError that names what
    the task returned and what it returns instead, and every cell is
    recorded failed, with no metrics file.

    Regression: a number or a list wrote no metrics file and recorded each
    cell completed; once every cell had run, the run raised
    ``AttributeError: 'float' object has no attribute 'items'``. A pandas
    Series raised nothing and the dataset held no variable."""
    _CALLS.clear()
    with pytest.raises(TypeError) as err:
        _returning(result)().run(x=multirun([1, 2]), working_dir=tmp_path)
    message = str(err.value)
    assert message.startswith(f"The task returned a {kind} (")
    assert "a task returns a dict of metric names to numbers" in message
    assert "{'score': value}" in message
    assert _CALLS == [1, 2]
    assert _statuses(tmp_path) == {"0": "failed", "1": "failed"}
    assert list(tmp_path.glob("*/mushin_metrics.json")) == []


@pytest.mark.parametrize("result, kind", _NOT_METRICS)
def test_under_on_error_nan_a_task_that_returns_no_dict_records_failed_cells(
    tmp_path, result, kind
):
    """Under on_error="nan", each such cell is a failure the run reports and
    the dataset leaves empty, as for any failure of the task."""
    wf = _returning(result)()
    with pytest.warns(UserWarning, match=r"2 run\(s\) failed: .*; " + _NO_METRIC):
        wf.run(x=multirun([1, 2]), working_dir=tmp_path, on_error="nan")
    assert [f["combo"] for f in wf.failures] == ["x=1", "x=2"]
    assert all(
        f["exception"].startswith(f"TypeError('The task returned a {kind} (")
        or f["exception"].startswith(f'TypeError("The task returned a {kind} (')
        for f in wf.failures
    )
    assert list(wf.to_xarray().data_vars) == []
    assert _statuses(tmp_path) == {"0": "failed", "1": "failed"}


class _FailsFrom(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, fail_from):
        if x >= fail_from:
            raise RuntimeError(f"x={x} fails on purpose")
        return {"score": float(x)}


_NO_METRIC = re.escape(
    "no cell reported a metric, so the dataset has no data variables."
)


@pytest.mark.parametrize(
    "fail_from, said, metrics",
    [
        pytest.param(2, re.escape("grid cells set to NaN."), ["score"], id="some"),
        pytest.param(0, _NO_METRIC, [], id="every"),
    ],
)
def test_the_failure_warning_says_whether_any_cell_reported_a_metric(
    tmp_path, fail_from, said, metrics
):
    """A failed cell's value is NaN only in a dataset that has a metric to
    hold it. Regression (#419, T16): a sweep whose every cell failed warned
    "grid cells set to NaN", and its dataset had no data variables, so
    ``ds["score"]`` raised a KeyError the warning did not prepare for."""
    wf = _FailsFrom()
    with pytest.warns(UserWarning, match=r"run\(s\) failed: .*; " + said) as caught:
        wf.run(
            x=multirun([1, 2]),
            fail_from=fail_from,
            working_dir=tmp_path,
            on_error="nan",
        )
    assert list(wf.to_xarray().data_vars) == metrics
    assert len([w for w in caught if "run(s) failed" in str(w.message)]) == 1


def test_a_metric_from_a_reused_cell_is_one_the_dataset_has(tmp_path):
    """On a resume, a cell the earlier run completed gives the dataset its
    metric, though every cell this run ran failed."""
    with pytest.warns(UserWarning, match=r"1 run\(s\) failed"):
        _FailsFrom().run(
            x=multirun([1, 2]), fail_from=2, working_dir=tmp_path, on_error="nan"
        )
    wf = _FailsFrom()
    with pytest.warns(
        UserWarning, match=r"1 run\(s\) failed: .*grid cells set to NaN\."
    ):
        wf.run(
            x=multirun([1, 2]),
            fail_from=2,
            working_dir=tmp_path,
            on_error="nan",
            resume=True,
        )
    assert list(wf.to_xarray().data_vars) == ["score"]


@pytest.mark.parametrize(
    "fail_from, said",
    [
        pytest.param(99, re.escape("their grid cells are set to NaN."), id="completed"),
        pytest.param(0, _NO_METRIC, id="failed"),
    ],
)
def test_the_skipped_warning_says_whether_any_cell_reported_a_metric(
    tmp_path, fail_from, said
):
    """The same for the cells a sampled sweep leaves out: their values are
    NaN only when the cell it ran reported a metric."""
    wf = _FailsFrom()
    with pytest.warns(UserWarning) as caught:
        wf.run(
            x=multirun([1, 2]),
            fail_from=fail_from,
            working_dir=tmp_path,
            on_error="nan",
            sample=1,
        )
    said_by = {str(w.message).split(" ", 2)[1]: str(w.message) for w in caught}
    assert re.search(
        r"^1 cell\(s\) were not run \(skipped\); " + said, said_by["cell(s)"]
    )
    if fail_from == 0:
        assert re.search(r"^1 run\(s\) failed: .*; " + _NO_METRIC, said_by["run(s)"])


def test_a_long_result_is_shortened_in_the_error(tmp_path):
    with pytest.raises(TypeError) as err:
        _returning(list(range(100)))().run(x=multirun([1]), working_dir=tmp_path)
    shown = str(err.value).split("(", 1)[1].split("), which")[0]
    assert len(shown) == 80
    assert shown.endswith("...")


@pytest.mark.parametrize(
    "result",
    [None, {"score": 0.5}, UserDict(score=0.5), OmegaConf.create({"score": 0.5})],
    ids=["none", "dict", "userdict", "dictconfig"],
)
def test_a_task_may_return_any_mapping_or_none(tmp_path, result):
    wf = _returning(result)()
    wf.run(x=multirun([1, 2]), working_dir=tmp_path)
    ds = wf.to_xarray()
    assert wf.failures == []
    assert _statuses(tmp_path) == {"0": "completed", "1": "completed"}
    if result is None:
        assert list(ds.data_vars) == []
    else:
        assert ds["score"].values.tolist() == [0.5, 0.5]


def test_a_base_workflow_still_gets_whatever_its_task_returns(tmp_path):
    """Only a workflow that takes each result as its metrics checks it: a
    BaseWorkflow subclass's own `jobs_post_process` reads the results."""
    seen = []

    class W(BaseWorkflow):
        @staticmethod
        def task(x):
            return float(x) * 2

        def jobs_post_process(self):
            seen.extend(job.return_value for job in self.jobs)

    W().run(x=multirun([1, 2]), working_dir=tmp_path)
    assert seen == [2.0, 4.0]


@pytest.mark.parametrize("target, name", sorted(ADAPTIVE_SWEEPERS.items()))
def test_each_adaptive_sweeper_is_refused_by_its_target(target, name):
    cfg = OmegaConf.create({"hydra": {"sweeper": {"_target_": target}}})
    with pytest.raises(ValueError) as err:
        refuse_adaptive_sweeper(cfg)
    message = str(err.value)
    assert message.startswith(f"run() cannot sweep with Hydra's {name} sweeper")
    assert f"(hydra/sweeper={name})" in message
    assert "'Hyperparameter search' in the workflows guide" in message


@pytest.mark.parametrize(
    "cfg",
    [
        {"hydra": {"sweeper": {"_target_": BASIC_SWEEPER}}},
        {"hydra": {"sweeper": {"_target_": "my_plugins.MySweeper"}}},
        {"hydra": {"sweeper": {}}},
        {"hydra": {}},
        {},
    ],
    ids=["basic", "another", "no-target", "no-sweeper", "no-hydra"],
)
def test_another_sweeper_is_not_refused(cfg):
    refuse_adaptive_sweeper(OmegaConf.create(cfg))


_OPTUNA = "hydra_plugins.hydra_optuna_sweeper.optuna_sweeper.OptunaSweeper"


_STAND_IN = "mushin_stand_in"


@pytest.fixture
def stand_in_optuna(restore_config_group):
    """A sweeper option, ``mushin_stand_in``, whose ``_target_`` is Optuna's
    sweeper, which need not be installed: the refusal reads the composed
    config, before Hydra imports the sweeper. `restore_config_group`
    removes it afterwards, by the test's `config_group` mark."""
    from hydra.core.config_store import ConfigStore

    ConfigStore.instance().store(
        group="hydra/sweeper", name=_STAND_IN, node={"_target_": _OPTUNA}
    )
    return _STAND_IN


@pytest.mark.config_group(f"hydra/sweeper/{_STAND_IN}")
@pytest.mark.parametrize("how", ["keyword", "override", "defaults-list"])
def test_an_adaptive_sweeper_is_refused_before_any_job_runs(
    tmp_path, stand_in_optuna, how
):
    """Chosen by `sweeper=`, a raw ``hydra/sweeper=`` override or the
    config's own defaults list, alike.

    Regression: Optuna's sweeper with a task returning a dict failed every
    trial (it reads one number back) and then raised that no trial had
    completed; with a task returning a number, the trials ran (4 picked
    from a grid of 6, one of them twice), and run() then failed with
    ``TypeError: object of type 'NoneType' has no len()`` on the None the
    sweeper returns in place of its jobs' results."""
    cfg = None
    kwargs = {}
    if how == "keyword":
        kwargs["sweeper"] = stand_in_optuna
    elif how == "override":
        kwargs["overrides"] = [f"hydra/sweeper={stand_in_optuna}"]
    else:
        cfg = make_config(
            hydra_defaults=["_self_", {"override hydra/sweeper": stand_in_optuna}]
        )
    _CALLS.clear()
    working_dir = tmp_path / "s"
    with pytest.raises(ValueError, match=r"cannot sweep with Hydra's optuna sweeper"):
        _returning({"v": 1.0})(cfg).run(
            x=multirun([1, 2]), working_dir=working_dir, **kwargs
        )
    assert _CALLS == []
    assert not working_dir.exists()


_PARAMS_OPTION = "mushin_with_params"


@pytest.mark.config_group(f"hydra/sweeper/{_PARAMS_OPTION}")
@pytest.mark.parametrize("how", ["primary-config", "sweeper-option"])
def test_a_sweep_in_the_sweepers_params_is_refused_before_any_job_runs(
    tmp_path, restore_config_group, how
):
    """Hydra's own way to write a sweep into a config, its sweeper's
    ``params`` (in the primary config, as Hydra's multirun tutorial writes
    it, or in a ``hydra/sweeper`` option), is refused before any job runs,
    naming the key and the way out.

    Regression: the basic sweeper launched each of its values beside the
    overrides' axes, but run() reads a sweep's grid from its overrides: with
    ``a: 3,4`` there beside ``b=multirun([1, 2])``, four jobs ran, the
    dataset held two cells, a=4's results (a=3's were lost), and `show`
    counted 2 of 2 cells done."""
    from hydra.core.config_store import ConfigStore

    cfg = None
    kwargs = {}
    if how == "primary-config":
        cfg = make_config(x=0, hydra=dict(sweeper=dict(params=dict(a="3,4"))))
    else:
        ConfigStore.instance().store(
            group="hydra/sweeper",
            name=_PARAMS_OPTION,
            node={
                "_target_": BASIC_SWEEPER,
                "max_batch_size": None,
                "params": {"a": "3,4"},
            },
        )
        kwargs["sweeper"] = _PARAMS_OPTION
    _CALLS.clear()
    working_dir = tmp_path / "s"
    with pytest.raises(ValueError) as err:
        _returning({"v": 1.0})(cfg).run(
            x=multirun([1, 2]), working_dir=working_dir, **kwargs
        )
    message = str(err.value)
    assert message.startswith(
        "run() cannot sweep `a` through `hydra.sweeper.params` ('a=3,4')"
    )
    assert "Sweep it as a keyword of run()" in message
    assert _CALLS == []
    assert not working_dir.exists()


@pytest.mark.parametrize(
    "params",
    [None, {}, {"a": 3}, {"a": "x"}, {"a": "${b}"}, {"a": "choice("}],
    ids=["none", "empty", "fixed-number", "fixed-string", "interpolation", "unparsed"],
)
def test_a_fixed_value_in_the_sweepers_params_is_not_refused(params):
    """A key the sweeper's ``params`` sets to one value is a fixed
    override, which every reader takes from its job's own config; one Hydra
    cannot parse fails in Hydra, with its error."""
    from mushin._hydra import refuse_sweeper_params

    sweeper = {"_target_": BASIC_SWEEPER, "params": params}
    refuse_sweeper_params(OmegaConf.create({"hydra": {"sweeper": sweeper}}))


@pytest.mark.parametrize(
    "params, named",
    [
        ({"a": "3,4"}, "`a`"),
        ({"a": "range(3)", "b": 1}, "`a`"),
        ({"+c": "choice(x,y)", "d": "e,f"}, "`+c`, `d`"),
    ],
)
def test_each_key_the_sweepers_params_sweep_is_named(params, named):
    from mushin._hydra import refuse_sweeper_params

    cfg = OmegaConf.create({"hydra": {"sweeper": {"params": params}}})
    with pytest.raises(ValueError) as err:
        refuse_sweeper_params(cfg)
    assert str(err.value).startswith(f"run() cannot sweep {named} through")


@pytest.mark.parametrize(
    "task, refused",
    [
        (["a=5,6"], None),
        (["a=5"], None),
        (["x=1,2", "a=choice(5,6)"], None),
        (["+a=5"], "`a`"),
        (["b=1,2"], "`a`"),
        (["a=("], "`a`"),
    ],
    ids=["swept", "fixed", "choice", "added", "another-key", "unparsed"],
)
def test_a_key_the_overrides_set_too_is_not_refused(task, refused):
    """A key of the sweeper's ``params`` that the sweep's overrides set too
    is launched with the overrides' values alone, as Hydra keys them:
    ``+a`` is another key than ``a``, and both are launched.

    Regression (Codex review of #566): such a key was refused, though the
    basic sweeper takes the override in place of its params entry, so no
    axis of the sweep was missing from its overrides."""
    from mushin._hydra import refuse_sweeper_params

    cfg = OmegaConf.create(
        {"hydra": {"sweeper": {"params": {"a": "3,4"}}, "overrides": {"task": task}}}
    )
    if refused is None:
        refuse_sweeper_params(cfg)
    else:
        with pytest.raises(ValueError) as err:
            refuse_sweeper_params(cfg)
        assert str(err.value).startswith(f"run() cannot sweep {refused} through")


def test_a_sweep_of_a_key_the_sweepers_params_sweep_too_runs_the_sweeps_values(
    tmp_path,
):
    """``a: 3,4`` in the sweeper's ``params`` beside ``a=multirun([5, 6])``
    runs a=5 and a=6, the cells the dataset holds."""
    calls = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a, x):
            calls.append((a, x))
            return {"v": float(a * 10 + x)}

    cfg = make_config(a=0, x=0, hydra=dict(sweeper=dict(params=dict(a="3,4"))))
    wf = W(cfg)
    wf.run(a=multirun([5, 6]), x=multirun([1, 2]), working_dir=tmp_path / "s")
    assert sorted(calls) == [(5, 1), (5, 2), (6, 1), (6, 2)]
    ds = wf.to_xarray()
    assert list(ds["a"].values) == [5, 6]
    assert ds["v"].sel(a=6, x=1).item() == 61.0


def test_a_sweeper_that_returns_no_job_results_is_named_as_the_cause(tmp_path):
    """`local_test` (tests/plugins) returns a dict, not its jobs' results.

    Regression: run() failed on ``assert isinstance(self.jobs[0],
    JobReturn)``, which named nothing."""
    with pytest.raises(RuntimeError) as err:
        _returning({"v": 1.0})().run(
            x=multirun([1, 2]),
            working_dir=tmp_path / "s",
            overrides=["hydra/sweeper=local_test"],
        )
    assert str(err.value).startswith(
        "The sweeper returned a dict rather than its jobs' results"
    )


@pytest.mark.parametrize(
    "returned, given",
    [(None, "None"), ([["a", "b"]], "a list"), ({"hi": 1}, "a dict")],
    ids=["none", "list-of-others", "dict"],
)
def test_a_launch_that_returns_no_job_results_is_named_as_the_cause(
    tmp_path, monkeypatch, returned, given
):
    """Whatever the sweeper returned in their place: None (as Optuna's,
    Nevergrad's and Ax's do), or a list of something else, which run()
    leaves unsorted rather than reading a job number off it."""
    import mushin.workflows as w

    monkeypatch.setattr(w, "launch", lambda *args, **kwargs: returned)
    with pytest.raises(RuntimeError) as err:
        _returning({"v": 1.0})().run(x=multirun([1, 2]), working_dir=tmp_path / "s")
    assert str(err.value).startswith(
        f"The sweeper returned {given} rather than its jobs' results"
    )


def test_a_base_workflow_gets_a_list_of_other_results_as_it_came(tmp_path, monkeypatch):
    import mushin.workflows as w

    seen = []

    class W(BaseWorkflow):
        @staticmethod
        def task(x):
            return None

        def jobs_post_process(self):
            seen.append(self.jobs)

    monkeypatch.setattr(w, "launch", lambda *args, **kwargs: [["b", "a"], "c"])
    W().run(x=multirun([1, 2]), working_dir=tmp_path / "s")
    assert seen == [["b", "a", "c"]]
