# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin._hydra.job_context`, the one place mushin reads the Hydra job a
process runs (the Hydra inventory's step 1). `tests/test_upstream_internals.py`
checks that nothing else under `src/mushin` reads ``HydraConfig``; these tests
check what the context reads, outside a job, in a single run, and in a
sweep's job."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from omegaconf import OmegaConf

from mushin import MultiRunMetricsWorkflow, multirun
from mushin._hydra import JobContext, job_context


@pytest.fixture
def running(monkeypatch):
    """Install ``cfg`` (a config holding a ``hydra`` node) as the job this
    process runs, as Hydra does for a job; undone after the test."""
    from hydra.core.hydra_config import HydraConfig

    def install(cfg):
        monkeypatch.setattr(HydraConfig.instance(), "cfg", OmegaConf.create(cfg))

    return install


def _composed_single_run() -> dict:
    """The ``hydra`` node Hydra composes for a single run (no sweep), as a
    plain dict: its ``job.num`` and ``job.id`` are MISSING."""
    from hydra import compose, initialize
    from hydra.core.config_store import ConfigStore
    from hydra.core.global_hydra import GlobalHydra

    from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs

    store = ConfigStore.instance()
    store.store(name="job_context_probe", node={"a": 1})
    try:
        # "1.3" on Hydra 1.3; left out on 1.4, which deprecates the parameter.
        with initialize(config_path=None, **version_base_kwargs(VERSION_BASE_DEFAULT)):
            cfg = compose("job_context_probe", return_hydra_config=True)
    finally:
        store.repo.pop("job_context_probe.yaml", None)
        GlobalHydra.instance().clear()
    return OmegaConf.to_container(cfg, resolve=False)


def test_outside_a_job_there_is_no_context():
    assert job_context() is None


def test_a_single_run_has_no_number_and_no_id(running):
    cfg = _composed_single_run()
    running(cfg)
    job = job_context()
    assert job is not None
    assert job.num is None
    assert job.id is None
    assert job.multirun is False
    assert job.choices["hydra/sweeper"] == "basic"
    assert job.output_subdir == ".hydra"
    assert job.subdir_depth == 1  # Hydra's default, ${hydra.job.num}


@given(num=st.integers(min_value=0, max_value=10**6))
def test_a_numbered_job_reads_its_number(num):
    assert JobContext(OmegaConf.create({"job": {"num": num}})).num == num


@pytest.mark.parametrize(
    "num",
    [
        pytest.param("???", id="missing"),
        pytest.param(None, id="null"),
        pytest.param("3", id="text"),
        pytest.param(True, id="bool"),
        pytest.param(1.0, id="float"),
    ],
)
def test_a_job_without_an_int_number_has_none(num):
    assert JobContext(OmegaConf.create({"job": {"num": num}})).num is None


def test_a_job_without_a_job_node_has_no_number_and_no_id():
    job = JobContext(OmegaConf.create({}))
    assert job.num is None and job.id is None and job.choices is None


# Text OmegaConf holds as it is. One with `${` in it is an interpolation,
# which OmegaConf resolves when it is read, or refuses to hold when it does
# not parse (the nightly drew `\x00\x82${`, #553). `???` is OmegaConf's
# missing value, which reads as no id (`test_a_job_without_a_text_id_has_none`;
# the nightly drew it too). Hydra writes `hydra.job.id` into a config like
# any other value, so no job has either as its id.
_IDS = st.text(min_size=1).filter(lambda text: "${" not in text and text != "???")


@given(value=_IDS)
@example(value="$ {")
@example(value="{$}")
def test_a_job_reads_a_non_empty_id(value):
    assert JobContext(OmegaConf.create({"job": {"id": value}})).id == value


@pytest.mark.parametrize(
    "value",
    [
        pytest.param("", id="empty"),
        pytest.param("???", id="missing"),
        pytest.param(None, id="null"),
        pytest.param(7, id="int"),
        pytest.param("${nowhere}", id="unresolvable"),
    ],
)
def test_a_job_without_a_text_id_has_none(value):
    assert JobContext(OmegaConf.create({"job": {"id": value}})).id is None


@pytest.mark.parametrize(
    ("subdir", "depth"),
    [
        pytest.param("${hydra.job.num}", 1, id="default"),
        pytest.param("a_${a}/b_${b}", 2, id="nested-unresolvable"),
        pytest.param("x/y/z", 3, id="nested-plain"),
        pytest.param("", 1, id="empty"),
    ],
)
def test_the_subdir_depth_counts_the_levels_under_the_root(subdir, depth):
    hydra = OmegaConf.create(
        {"job": {"num": 4}, "sweep": {"dir": "s", "subdir": subdir}}
    )
    assert JobContext(hydra).subdir_depth == depth


def test_a_sweep_job_reads_its_own_context(tmp_path):
    """Inside a job `run()` launches, the context names that job: its
    number and id (the basic launcher sets the id to the number), its own
    dir, the launch dir and the snapshot folder."""
    launched_from = os.getcwd()
    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            job = job_context()
            seen.append(
                dict(
                    a=a,
                    num=job.num,
                    id=job.id,
                    original_cwd=job.original_cwd,
                    output_dir=job.output_dir,
                    output_subdir=job.output_subdir,
                    name=job.name,
                    depth=job.subdir_depth,
                    sweeper=job.choices["hydra/sweeper"],
                )
            )
            return dict(v=float(a))

    root = tmp_path / "s"
    W().run(a=multirun([5, 6]), working_dir=str(root), job_name="probe")
    assert seen == [
        dict(
            a=a,
            num=n,
            id=str(n),
            original_cwd=launched_from,
            output_dir=str(root / str(n)),
            output_subdir=".hydra",
            name="probe",
            depth=1,
            sweeper="basic",
        )
        for n, a in enumerate([5, 6])
    ]
    assert job_context() is None  # the driver, between and after jobs


def test_original_cwd_refuses_a_launch_dir_that_is_no_text(running):
    """``python -O`` strips the assert Hydra's ``get_original_cwd`` used, so
    the type is checked by a raise: the process cwd is no fallback inside a
    run (it is the job's own dir)."""
    from mushin._utils import original_cwd

    running({"hydra": {"runtime": {"cwd": None}}})
    with pytest.raises(ValueError, match="hydra.runtime.cwd"):
        original_cwd()


def test_original_cwd_reads_the_launch_dir_inside_a_run(running, tmp_path):
    from mushin._utils import original_cwd

    running({"hydra": {"runtime": {"cwd": str(tmp_path)}}})
    assert original_cwd() == tmp_path


def test_hydra_ddp_outside_a_hydra_job_says_where_to_train():
    """HydraDDP starts each rank past the first from its job's saved config;
    with no job running it names where to train, rather than Hydra's bare
    "HydraConfig was not set"."""
    from mushin.lightning.launchers import _subprocess_call

    with pytest.raises(RuntimeError, match=r"mushin\.run\(\)"):
        _subprocess_call(1, 1, testing=False, predicting=False)


def test_the_job_dir_is_not_the_cwd_without_chdir(running, tmp_path):
    """`output_dir` is the job's own dir, read from the job, which a reader
    must use rather than the cwd: from ``version_base`` 1.2, Hydra does not
    chdir into it."""
    job_dir = tmp_path / "job"
    running({"hydra": {"runtime": {"output_dir": str(job_dir), "cwd": "/x"}}})
    job = job_context()
    assert job.output_dir == str(job_dir) != os.getcwd()
    assert Path(job.output_dir) == job_dir


@pytest.mark.parametrize(
    ("hydra", "multirun_"),
    [
        pytest.param({"mode": "MULTIRUN"}, True, id="mode"),
        # Hydra 1.3, in a sweep that composes its own config (mushin's
        # launch): no mode, but a numbered job.
        pytest.param({"mode": None, "job": {"num": 0}}, True, id="numbered"),
        pytest.param({"mode": "RUN", "job": {"num": "???"}}, False, id="single"),
        pytest.param({"mode": None, "job": {"num": "???"}}, False, id="no-mode"),
    ],
)
def test_a_numbered_job_is_one_of_a_multirun(hydra, multirun_):
    from hydra.types import RunMode

    if isinstance(hydra.get("mode"), str):
        hydra = {**hydra, "mode": RunMode[hydra["mode"]]}
    assert JobContext(OmegaConf.create(hydra)).multirun is multirun_


def test_a_job_of_run_is_one_of_a_multirun(tmp_path):
    """On Hydra 1.3, mushin's launch leaves ``hydra.mode`` None in each job;
    the job is one of a multirun all the same."""
    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            seen.append(job_context().multirun)
            return dict(v=float(a))

    W().run(a=multirun([1, 2]), working_dir=str(tmp_path / "s"))
    assert seen == [True, True]
