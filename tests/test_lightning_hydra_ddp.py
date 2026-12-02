# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""HydraDDP end to end: each test launches a real second rank as a child
process (`python -m mushin.lightning._pl_main`), from the job's saved config.

The two ranks run on two GPUs where the host has them, and otherwise on the
CPU, where Lightning runs DDP over gloo; mushin's launcher has no CUDA code,
so the CPU run checks the same launch, reattach and teardown.
"""

import os
from pathlib import Path
from typing import Any

import pytest
import torch
from hydra.core.utils import JobReturn
from hydra_zen import builds, instantiate, launch, load_from_yaml, make_config
from omegaconf.errors import ConfigAttributeError
from pytorch_lightning import Trainer

from mushin import multirun
from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs
from mushin.lightning import HydraDDP
from mushin.lightning._pl_main import task as pl_main_task
from mushin.lightning.callbacks import MetricsCallback
from mushin.testing.lightning import (
    SimpleDataModule,
    SimpleLightningModule,
    SimpleLightningModuleNoData,
)
from mushin.workflows import MultiRunMetricsWorkflow

ACCELERATOR = "gpu" if torch.cuda.device_count() >= 2 else "cpu"

TESTS = Path(__file__).resolve().parent


@pytest.fixture(autouse=True)
def _ranks_can_import_the_test_callbacks(monkeypatch):
    """A child rank imports `_ddp_tasks` by name. It inherits os.environ but
    not pytest's `pythonpath`, so put tests/ on its PYTHONPATH."""
    path = [str(TESTS), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in path if p))


TrainerConfig = builds(
    Trainer,
    max_epochs=1,
    accelerator=ACCELERATOR,
    devices="${devices}",
    strategy=builds(HydraDDP),
    fast_dev_run=True,
)


def _output_dir(job: JobReturn) -> Path:
    """The job's output directory, where Hydra saves its config and HydraDDP
    starts the other ranks: its working directory only where Hydra changes
    into it, which Hydra 1.3 does without a version_base (its deprecated 1.1
    default), and no Hydra does with the version_base these tests pass."""
    assert job.hydra_cfg is not None
    return Path(job.hydra_cfg.hydra.runtime.output_dir)


def _child_exit_codes(trainer: Trainer) -> list[int | None]:
    """The exit code each child rank's `Popen` holds when the stage returns
    on rank 0: None for one that nothing has reaped."""
    return [proc.returncode for proc in trainer.strategy.launcher.procs]


def task_fn(cfg: Any):
    trainer: Trainer = instantiate(cfg.trainer)
    module = instantiate(cfg.module)
    if "run_test" in cfg and cfg.run_test:
        trainer.test(module)
    elif "run_predict" in cfg and cfg.run_predict:
        trainer.predict(module)
    else:
        trainer.fit(module)
    return _child_exit_codes(trainer)


def task_fn_with_datamodule(cfg: Any):
    trainer: Trainer = instantiate(cfg.trainer)
    module = instantiate(cfg.module)
    datamodule = instantiate(cfg.datamodule)
    if "run_test" in cfg and cfg.run_test:
        trainer.test(module, datamodule=datamodule)
    elif "run_predict" in cfg and cfg.run_predict:
        trainer.predict(module, datamodule=datamodule)
    else:
        trainer.fit(module, datamodule=datamodule)


def task_fn_raises(cfg: Any):
    trainer: Trainer = instantiate(cfg.trainer)
    module = instantiate(cfg.wrong_config_name)
    if "run_test" in cfg and cfg.run_test:
        trainer.test(module)
    else:
        trainer.fit(module)


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "testing, predicting", [(True, False), (False, True), (False, False)]
)
@pytest.mark.usefixtures("cleandir")
def test_ddp_with_hydra_pl_main(testing, predicting):
    trainer = Trainer(max_epochs=1, fast_dev_run=True, callbacks=[MetricsCallback()])
    module = SimpleLightningModule()
    pl_main_task(trainer, module, None, testing, predicting)

    if not testing and not predicting:
        # makes sure Trainer.fit ws executed
        assert len(list(Path.cwd().glob("**/fit_metrics.pt"))) == 1
    elif testing:
        # makes sure Trainer.test ws executed
        assert len(list(Path.cwd().glob("**/test_metrics.pt"))) == 1
    else:
        # makes sure Trainer.predict ws executed
        assert len(list(Path.cwd().glob("**/fit_metrics.pt"))) == 0
        assert len(list(Path.cwd().glob("**/test_metrics.pt"))) == 0


@pytest.mark.usefixtures("cleandir")
def test_ddp_with_hydra_raises_misconfiguration():
    module = builds(SimpleLightningModule)
    Config = make_config(trainer=TrainerConfig, wrong_config_name=module, devices=2)
    with pytest.raises(ConfigAttributeError):
        launch(
            Config,
            task_fn_raises,
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        )


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("subdir", [None, ".hydra", "dksa"])
@pytest.mark.usefixtures("cleandir")
def test_ddp_with_hydra_output_subdir(subdir):
    overrides = []

    if subdir is not None:
        overrides += [f"hydra.output_subdir={subdir}"]

    module = builds(SimpleLightningModule)
    Config = make_config(trainer=TrainerConfig, module=module, devices=2)
    job = launch(
        Config, task_fn, overrides, **version_base_kwargs(VERSION_BASE_DEFAULT)
    )

    if subdir is None:
        subdir = ".hydra"

    cfg_file = _output_dir(job) / subdir / "config.yaml"
    assert cfg_file.exists()


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "testing, predicting", [(True, False), (False, True), (False, False)]
)
@pytest.mark.usefixtures("cleandir")
def test_ddp_with_hydra_subprocess_runs_correct_mode(testing, predicting):
    overrides = [f"+run_test={testing}", f"+run_predict={predicting}"]
    module = builds(SimpleLightningModule)
    Config = make_config(trainer=TrainerConfig, module=module, devices=2)
    job = launch(
        Config,
        task_fn,
        overrides=overrides,
        **version_base_kwargs(VERSION_BASE_DEFAULT),
    )

    cfg_file_run = _output_dir(job) / ".hydra/config.yaml"
    assert cfg_file_run.exists()
    cfg_run = load_from_yaml(cfg_file_run)

    assert "run_test" in cfg_run
    assert cfg_run.run_test == testing
    assert "run_predict" in cfg_run
    assert cfg_run.run_predict == predicting

    cfg_file_subprocess = _output_dir(job) / ".pl_hydra_rank_1/config.yaml"
    assert cfg_file_subprocess.exists()
    cfg_subprocess = load_from_yaml(cfg_file_subprocess)

    assert "pl_testing" in cfg_subprocess
    assert cfg_subprocess.pl_testing == testing
    assert cfg_subprocess.pl_testing == cfg_run.run_test
    assert "pl_predicting" in cfg_subprocess
    assert cfg_subprocess.pl_predicting == predicting
    assert cfg_subprocess.pl_predicting == cfg_run.run_predict

    # Whichever stage it ran, rank 1 has exited cleanly and been reaped when
    # the stage returns on rank 0. Nothing but Lightning's observer, which
    # polls every 5 s, waited on it: it stayed a zombie until then, and a
    # process that ended first warned that it was "still running".
    assert job.return_value == [0]


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore:The dataloader")
@pytest.mark.filterwarnings("ignore:It is recommended to use")
@pytest.mark.filterwarnings("ignore:The number of training batches")
def test_ddp_with_hydra_with_datamodule():
    module = builds(SimpleLightningModuleNoData)
    datamodule = builds(SimpleDataModule)
    Config = make_config(
        trainer=TrainerConfig, module=module, datamodule=datamodule, devices=2
    )
    launch(
        Config,
        task_fn_with_datamodule,
        **version_base_kwargs(VERSION_BASE_DEFAULT),
    )


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize("num_jobs", [1, 2])
def test_ddp_with_hydra_runjob(num_jobs):
    overrides = []
    multirun = False
    if num_jobs > 1:
        multirun = True
        # create fake multirun params based on `num_jobs`
        fake_param = "+foo="
        for i in range(num_jobs):
            fake_param += f"{i}"
            if i < num_jobs - 1:
                fake_param += ","

        overrides += [fake_param]

    module = builds(SimpleLightningModule)
    Config = make_config(trainer=TrainerConfig, module=module, devices=2)
    launch_job = launch(
        Config,
        task_fn,
        overrides,
        multirun=multirun,
        **version_base_kwargs(VERSION_BASE_DEFAULT),
    )

    if multirun:
        assert isinstance(launch_job, list)
        assert len(launch_job) == 1
        assert isinstance(launch_job[0], list)
        assert isinstance(launch_job[0][0], JobReturn)
        jobs: list[JobReturn] = launch_job[0]
    else:
        assert isinstance(launch_job, JobReturn)
        jobs: list[JobReturn] = [launch_job]

    # Make sure the parameter was set and used
    for job in jobs:
        assert job.cfg is not None
        assert "devices" in job.cfg
        assert job.cfg.devices == 2
        if num_jobs > 1:
            assert "foo" in job.cfg
            assert job.hydra_cfg is not None
            assert job.cfg.foo == job.hydra_cfg.hydra.job.num

    # Make sure config.yaml was created for each job
    yamls = list(Path.cwd().glob("**/.hydra/config.yaml"))
    assert len(yamls) == num_jobs

    subrocess_yamls = list(Path.cwd().glob("**/.pl_hydra_rank_1/config.yaml"))
    assert len(subrocess_yamls) == num_jobs


class _TrainsOnTwoRanks(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        torch.manual_seed(seed)
        trainer.fit(module)
        return dict(
            val=float(trainer.callback_metrics["val_number_metric"]),
            world_size=float(trainer.world_size),
            ranks_reaped=float(_child_exit_codes(trainer) == [0]),
        )


def test_a_sweep_trains_each_cell_on_two_ranks_and_reloads(tmp_path):
    """A mushin sweep whose task trains with HydraDDP on two ranks: each cell
    completes with both ranks in its process group, rank 1 is started from
    that cell's own saved config and has exited and been reaped when the
    cell's fit returns (the next cell starts in this process, the driver's),
    the metrics file is written once, by rank 0, no process group is left
    once the sweep returns, and the sweep reloads from its directory as it
    ran."""
    from _ddp_tasks import RankNamedMetricsCallback

    trainer = builds(
        Trainer,
        max_epochs=1,
        accelerator=ACCELERATOR,
        devices="${devices}",
        strategy=builds(HydraDDP),
        fast_dev_run=True,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[builds(RankNamedMetricsCallback)],
        # Lightning adds its own callbacks to the list it is given, while
        # Hydra 1.4 hands a target the config's own containers read-only
        # (ReadonlyConfigError): a plain list is the Trainer's own.
        hydra_convert="all",
    )
    wd = tmp_path / "sweep"
    # HydraDDP starts rank 1 from the job's saved config, so `trainer` and
    # `module` are declarative config keys, not values given to run().
    config = make_config(
        trainer=trainer, module=builds(SimpleLightningModule), devices=2
    )
    wf = _TrainsOnTwoRanks(config)
    wf.run(seed=multirun([0, 1]), working_dir=str(wd))
    # Rank 1 exited with each cell; the group must not outlive it in this
    # process, the driver's, where a later collective (the torchmetrics sync
    # in `compare`) failed on the exited peer.
    assert not torch.distributed.is_initialized()
    ran = wf.to_xarray()
    assert ran["world_size"].values.tolist() == [2.0, 2.0]
    assert ran["ranks_reaped"].values.tolist() == [1.0, 1.0]
    assert ran["val"].values.tolist() == [1.0, 1.0]
    for job in wf.multirun_working_dirs:
        job = Path(job)
        written = sorted(p.name for p in job.glob("fit_*metrics.pt"))
        assert written == ["fit_rank0_metrics.pt"], job
        rank_1 = load_from_yaml(job / ".pl_hydra_rank_1" / "config.yaml")
        assert rank_1.seed == load_from_yaml(job / ".hydra" / "config.yaml").seed

    reloaded = _TrainsOnTwoRanks().load_from_dir(wd, "mushin_metrics.json")
    assert reloaded.to_xarray().equals(ran)
