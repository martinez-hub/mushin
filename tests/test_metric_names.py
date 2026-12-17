# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A metric's name is the name of its variable in the dataset, and a dataset
holds one variable per name, coordinates included. A metric whose name the
dataset gives a coordinate or another variable is refused, naming it, and the
cells' records are kept for `show`."""

from __future__ import annotations

import json

import numpy as np
import pytest

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _score(lr, seed):
    return {"lr": lr * 2, "acc": lr + seed}


def test_a_metric_named_like_a_swept_parameter_is_refused_naming_it(tmp_path):
    """Regression: the dataset failed with xarray's own "variables {'lr'} are
    found in both data_vars and coords", after every cell had run, naming
    neither the metric nor what to do. A reload failed the same way."""
    with pytest.raises(ValueError) as caught:
        mushin.sweep(_score).run(
            lr=multirun([0.1, 0.2]), seed=multirun([0, 1]), working_dir=tmp_path
        )
    message = str(caught.value)
    assert "a metric named like a parameter of the sweep: 'lr' (swept)" in message
    assert "'lr_out'" in message
    assert f"mushin.show({str(tmp_path)!r})" in message
    # every cell ran and kept its record, which `show` reads
    table = str(mushin.show(tmp_path))
    assert table.count("completed") == 4
    assert "lr (metric)" in table
    reloaded = MultiRunMetricsWorkflow()
    reloaded.load_from_dir(tmp_path, "mushin_metrics.json")
    with pytest.raises(ValueError, match=r"'lr' \(swept\)"):
        reloaded.to_xarray()


def test_a_metric_named_like_a_fixed_parameter_is_kept(tmp_path):
    """A parameter the sweep does not vary is an attribute of the dataset,
    not a coordinate, so a metric of its name is a variable as before."""
    ds = mushin.sweep(_score).run(lr=0.1, seed=multirun([0, 1]), working_dir=tmp_path)
    assert ds["lr"].values.tolist() == [0.2, 0.2]
    assert ds.attrs["lr"] == 0.1


class _Logs(MultiRunMetricsWorkflow):
    """Each cell returns `step` (a coordinate a metric can take), `loss`,
    one value per step, and `working_subdir`."""

    @staticmethod
    def task(step, x):
        return dict(
            step=np.array([10, 11]),
            loss=np.array([x, x + 1.0]),
            working_subdir=x * 100,
        )


def _logs(tmp_path, **swept):
    wf = _Logs()
    wf.run(**swept, working_dir=tmp_path)  # a workflow's run builds no dataset
    return wf


def test_a_coordinate_from_metrics_named_like_a_swept_parameter_is_refused(
    tmp_path,
):
    """Regression: the metric's values replaced the swept parameter's as the
    coordinate, silently: the cells swept at step 0 and 1 were labelled 10
    and 11."""
    wf = _logs(tmp_path, step=multirun([0, 1]), x=multirun([1, 2]))
    with pytest.raises(ValueError, match=r"'step' \(swept\)"):
        wf.to_xarray(coord_from_metrics="step")


def test_a_metric_named_like_a_parameter_kept_as_a_dimension_is_refused(tmp_path):
    wf = _logs(tmp_path, step=0, x=multirun([1, 2]))
    ds = wf.to_xarray()  # `step` is an attribute: no clash
    assert ds["step"].shape == (2, 2)
    with pytest.raises(
        ValueError,
        match=r"'step' \(kept as a length-1 dimension by "
        r"`non_multirun_params_as_singleton_dims`\)",
    ):
        wf.to_xarray(non_multirun_params_as_singleton_dims=True)


def test_a_metric_named_working_subdir_is_refused_only_where_that_variable_is_added(
    tmp_path,
):
    """Regression: the data variable `include_working_subdirs_as_data_var`
    adds replaced the metric of its name, silently."""
    wf = _logs(tmp_path, step=0, x=multirun([1, 2]))
    assert wf.to_xarray()["working_subdir"].values.tolist() == [100, 200]
    with pytest.raises(ValueError, match="a metric named 'working_subdir'"):
        wf.to_xarray(include_working_subdirs_as_data_var=True)


class _OwnDimNamedLikeAParameter(MultiRunMetricsWorkflow):
    @staticmethod
    def task(loss_dim0, x):
        return dict(loss=np.array([x, x + 1.0, x + 2.0]))


class _OwnDimNamedLikeAMetric(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(loss=np.array([x, x + 1.0]), loss_dim0=x * 10)


@pytest.mark.parametrize(
    "workflow, swept, taken_by",
    [
        (
            _OwnDimNamedLikeAParameter,
            dict(loss_dim0=multirun([5, 6]), x=multirun([1, 2])),
            "parameter",
        ),
        (_OwnDimNamedLikeAMetric, dict(x=multirun([1, 2])), "metric"),
    ],
)
def test_a_metrics_own_dimension_named_like_another_variable_is_refused(
    tmp_path, workflow, swept, taken_by
):
    """A metric with dimensions of its own names them `<metric>_dim<n>`.
    Regression: where a parameter or another metric had that name, the
    dataset failed with xarray's own "conflicting sizes for dimension" or
    "found in both data_vars and coords"."""
    wf = workflow()
    wf.run(**swept, working_dir=tmp_path)
    with pytest.raises(
        ValueError,
        match=rf"'loss_dim0' is already the name of a {taken_by}\. Rename",
    ):
        wf.to_xarray()


class _Sourced(MultiRunMetricsWorkflow):
    """A task with parameters named like attrs the dataset has of its own."""

    calls = 0

    @staticmethod
    def task(x, provenance="none", mushin_tags="none"):
        _Sourced.calls += 1
        return dict(score=float(x))


@pytest.fixture
def _no_sourced_calls():
    _Sourced.calls = 0
    yield
    _Sourced.calls = 0


@pytest.mark.usefixtures("_no_sourced_calls")
@pytest.mark.parametrize("name", ["provenance", "mushin_tags"])
@pytest.mark.parametrize("given", ["keyword", "raw override"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_a_fixed_value_named_like_an_attr_of_the_dataset_is_refused(
    tmp_path, name, given, dry_run
):
    """The dataset keeps a fixed parameter's value in its attrs under its
    name, beside the attrs it has of its own (`provenance`, `mushin_tags`,
    ...), which readers rely on: run() refuses the clash before launch,
    naming the parameter and what to do.

    Regression: the dataset's own attr was written over the parameter's, so
    `ds.attrs["provenance"]` held mushin's record, and the value the sweep
    fixed was in no part of the dataset."""
    kwargs = (
        {name: "imagenet-v2"}
        if given == "keyword"
        else {"overrides": [f"+{name}=imagenet-v2"]}
    )
    with pytest.raises(ValueError) as caught:
        _Sourced().run(
            x=multirun([1, 2]), working_dir=tmp_path / "s", dry_run=dry_run, **kwargs
        )
    message = str(caught.value)
    assert message.startswith(f"`{name}` is given a fixed value")
    assert f"sweep it (`{name}=multirun([...])`" in message
    assert _Sourced.calls == 0
    assert not (tmp_path / "s").exists()


@pytest.mark.usefixtures("_no_sourced_calls")
def test_a_value_swept_under_the_name_of_an_attr_of_the_dataset_runs(tmp_path):
    """Swept, even as one value, the parameter is a coordinate, which the
    dataset's attr of that name does not touch."""
    wf = _Sourced()
    wf.run(
        x=multirun([1, 2]), provenance=multirun(["imagenet-v2"]), working_dir=tmp_path
    )
    reloaded = MultiRunMetricsWorkflow().load_from_dir(tmp_path, "mushin_metrics.json")
    for ds in (wf.to_xarray(), reloaded.to_xarray()):
        assert ds["provenance"].values.tolist() == ["imagenet-v2"]
        assert "python" in json.loads(ds.attrs["provenance"])


def test_a_sweep_run_before_the_refusal_reloads_and_says_where_the_value_is(
    tmp_path, monkeypatch
):
    """A sweep an earlier mushin ran with such a parameter reloads: the
    attr is the dataset's own, as every reader takes it, and a warning names
    the parameter, its value and where to read it."""
    from mushin import workflows

    with monkeypatch.context() as patched:  # as before run() refused it
        patched.setattr(workflows, "_refuse_own_attr_names", lambda *_: None)
        _Sourced().run(
            x=multirun([1, 2]), provenance="imagenet-v2", working_dir=tmp_path
        )
    reloaded = MultiRunMetricsWorkflow().load_from_dir(tmp_path, "mushin_metrics.json")
    with pytest.warns(UserWarning, match=r"fixed parameter `provenance` the value "):
        ds = reloaded.to_xarray()
    assert "python" in json.loads(ds.attrs["provenance"])
    assert reloaded.multirun_task_overrides["provenance"] == "imagenet-v2"
