# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A swept config group whose options are stored outside the group's own
key: in the root (``package="_global_"``) or under another key. Hydra
chooses an option for each job by the group's name, but puts nothing at
that key, or something the same for every option; each cell is still
named by its option, in the run, a reload, `show`, a resume and a sample.

Regression: main read the swept value at the group's key, which raised
KeyError inside every job where the options put nothing there (no cell
ran), and named every cell by the one value the task config held there
(``speed: 0``), so the cells were one, a single result kept; a group's
name near a task parameter's (``speed`` for ``seed``) was refused before
launch as a typo.
"""

from __future__ import annotations

import warnings

import pytest

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

# Each layout: the package the options are stored in, the two options, and
# the task config the sweep runs over.
_LAYOUTS = {
    "in the root": ("_global_", {"lr": 0.1}, {"lr": 0.2}, {"lr": 0.0}),
    "under another key": ("opt", {"lr": 0.1}, {"lr": 0.2}, {"opt": {"lr": 0.0}}),
    "writing a value at the key": (
        "_global_",
        {"speed": 1, "lr": 0.1},
        {"speed": 2, "lr": 0.2},
        {"lr": 0.0},
    ),
    "beside the task config's value at the key": (
        "_global_",
        {"lr": 0.1},
        {"lr": 0.2},
        {"lr": 0.0, "speed": 0},
    ),
}

_FAIL: set = set()


class _Rate(MultiRunMetricsWorkflow):
    """Takes ``seed``, a name near the group's ``speed``."""

    @staticmethod
    def task(lr=0.0, opt=None, seed=0):
        rate = lr if opt is None else opt["lr"]
        if (rate, seed) in _FAIL:
            raise RuntimeError(f"boom {rate} {seed}")
        return dict(v=float(rate) + seed)


def _store(package, fast, slow, mid=None):
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="speed", name="fast", node=fast, package=package)
    store.store(group="speed", name="slow", node=slow, package=package)
    if mid is not None:
        store.store(group="speed", name="mid", node=mid, package=package)


def _shown(wd) -> list[tuple]:
    rows = mushin.show(wd).rows
    return sorted(
        (r["speed"], r.get("seed"), r["status"], r.get("v"))
        for r in rows
        if "speed" in r
    )


@pytest.mark.config_group("speed")
@pytest.mark.parametrize("layout", list(_LAYOUTS))
def test_a_group_stored_outside_its_key_names_each_cell_by_its_option(
    tmp_path, restore_config_group, layout
):
    from mushin._sweep_io import METRICS_FILE

    package, fast, slow, cfg = _LAYOUTS[layout]
    _store(package, fast, slow)
    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = _Rate(cfg)
        wf.run(speed=multirun(["fast", "slow"]), working_dir=str(wd))
        ds = wf.to_xarray()
        reloaded = _Rate().load_from_dir(str(wd), METRICS_FILE).to_xarray()
    assert ds["speed"].values.tolist() == ["fast", "slow"]
    assert ds["v"].values.tolist() == [0.1, 0.2]
    assert reloaded.identical(ds)
    assert _shown(wd) == [
        ("fast", None, "completed", 0.1),
        ("slow", None, "completed", 0.2),
    ]


@pytest.mark.config_group("speed")
def test_a_group_stored_in_the_root_resumes_and_samples_by_its_option(
    tmp_path, restore_config_group
):
    """A resume reruns only the failed cell, which it finds by its option,
    and a sample's skipped cells are named by theirs."""
    from mushin._sweep_io import METRICS_FILE

    _store("_global_", {"lr": 0.1}, {"lr": 0.2}, mid={"lr": 0.15})
    wd = tmp_path / "s"
    ran = []

    class Counted(_Rate):
        @staticmethod
        def task(lr=0.0, seed=0):
            ran.append((lr, seed))
            return _Rate.task(lr=lr, seed=seed)

    grid = dict(speed=multirun(["fast", "slow"]), seed=multirun([0, 1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _FAIL.add((0.2, 1))
        try:
            with pytest.raises(RuntimeError, match="boom 0.2 1"):
                Counted({"lr": 0.0}).run(**grid, working_dir=str(wd), on_error="raise")
        finally:
            _FAIL.clear()
        assert [s for *_, s, _ in _shown(wd)].count("failed") == 1
        ran.clear()
        resumed = Counted({"lr": 0.0})
        resumed.run(**grid, working_dir=str(wd), resume=True)
        assert ran == [(0.2, 1)]
        ds = resumed.to_xarray()
        assert ds["speed"].values.tolist() == ["fast", "slow"]
        assert ds["v"].values.tolist() == [[0.1, 1.1], [0.2, 1.2]]
        assert _Rate().load_from_dir(str(wd), METRICS_FILE).to_xarray().identical(ds)

        sampled = tmp_path / "sampled"
        ran.clear()
        wf = Counted({"lr": 0.0})
        wf.run(
            speed=multirun(["fast", "slow", "mid"]),
            seed=multirun([0, 1]),
            working_dir=str(sampled),
            sample=3,
            sample_seed=0,
        )
        ds = wf.to_xarray()
    rates = {"fast": 0.1, "slow": 0.2, "mid": 0.15}
    shown = _shown(sampled)
    assert len(shown) == 6
    done = [(name, seed) for name, seed, status, _ in shown if status == "completed"]
    assert sorted(ran) == sorted((rates[name], seed) for name, seed in done)
    assert len(done) == 3
    assert all(status == "skipped" for *_, status, _ in shown if status != "completed")
    for name, seed, status, v in shown:
        cell = float(ds["v"].sel(speed=name, seed=seed))
        if status == "completed":
            assert v == cell == rates[name] + seed
        else:
            assert cell != cell  # NaN: not run


class _Plain(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr=0.0):
        return dict(v=float(lr))


class _Kwargs(MultiRunMetricsWorkflow):
    """Takes any name, so the near-miss check reads the config's fields."""

    @staticmethod
    def task(lr=0.0, **kwargs):
        return dict(v=float(lr))


@pytest.mark.config_group("lrate")
@pytest.mark.parametrize("workflow", [_Plain, _Kwargs])
@pytest.mark.parametrize("passed", [multirun(["fast", "slow"]), "slow"])
def test_a_group_named_near_a_parameter_is_no_typo(
    tmp_path, restore_config_group, passed, workflow
):
    """``lrate`` is a near-miss of ``lr``, which a parameter's name is
    refused for; a config group of that name is chosen, swept or fixed,
    whether the task names its parameters or also takes ``**kwargs``."""
    from hydra.core.config_store import ConfigStore

    store = ConfigStore.instance()
    store.store(group="lrate", name="fast", node={"lr": 0.1}, package="_global_")
    store.store(group="lrate", name="slow", node={"lr": 0.2}, package="_global_")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = workflow({"lr": 0.0})
        wf.run(lrate=passed, working_dir=str(tmp_path / "s"))
        ds = wf.to_xarray()
    if isinstance(passed, str):
        assert float(ds["v"]) == 0.2
    else:
        assert ds["lrate"].values.tolist() == ["fast", "slow"]
        assert ds["v"].values.tolist() == [0.1, 0.2]


def test_a_yaml_group_on_a_search_path_stored_in_the_root_is_swept(tmp_path):
    """The options are YAML files declaring ``# @package _global_``, in a
    config dir a ``hydra.searchpath`` override adds: the group is found
    there (its name, near ``seed``, is no typo) and names each cell."""
    conf = tmp_path / "conf" / "speed"
    conf.mkdir(parents=True)
    for name, lr in (("fast", 0.1), ("slow", 0.2)):
        (conf / f"{name}.yaml").write_text(f"# @package _global_\nlr: {lr}\n")
    wd = tmp_path / "s"
    # `file://` and the path, not `Path.as_uri()`: Hydra drops only the
    # `file://`, so on Windows a URI's `file:///C:/...` leaves `/C:/...`,
    # a dir that does not exist, and the group is never found.
    searchpath = f"hydra.searchpath=[file://{(tmp_path / 'conf').as_posix()}]"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = _Rate({"lr": 0.0})
        wf.run(
            speed=multirun(["fast", "slow"]),
            working_dir=str(wd),
            overrides=[searchpath],
        )
        ds = wf.to_xarray()
    assert ds["speed"].values.tolist() == ["fast", "slow"]
    assert ds["v"].values.tolist() == [0.1, 0.2]
    assert _shown(wd) == [
        ("fast", None, "completed", 0.1),
        ("slow", None, "completed", 0.2),
    ]
