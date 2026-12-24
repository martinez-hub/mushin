# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

"""HydraDDP end to end: each test launches a real second rank as a child
process (a Python running `mushin.lightning._pl_main`), from the job's
saved config.

The two ranks run on two GPUs where the host has them, and otherwise on the
CPU, where Lightning runs DDP over gloo; mushin's launcher has no CUDA code,
so the CPU run checks the same launch, reattach and teardown.
"""

import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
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

# Each test here runs Hydra's own launch, or a child rank's entry point, in
# this process: Hydra configures logging and puts nothing back.
pytestmark = pytest.mark.usefixtures("logging_put_back")

ACCELERATOR = "gpu" if torch.cuda.device_count() >= 2 else "cpu"

TESTS = Path(__file__).resolve().parent

# A process group's `timeout` in tests whose group must form within it, as
# the strategy's `timeout` bounds its rendezvous too. That waits for a
# rank's start (seconds, more on a loaded machine) and its connect to rank
# 0's store, which took more than 30 s on CI's macOS runners while they ran
# the python.org Python, whose lookups of a name each waited 35 s there (the
# tests' default, 60 s, held; see `Use uv's own Python` in ci.yml).
FORMS_WITHIN = 90


@pytest.fixture(autouse=True)
def _ranks_can_import_the_test_callbacks(monkeypatch):
    """A driver a test runs as a process of its own imports `_ddp_tasks` by
    name. It inherits os.environ but not pytest's `pythonpath`, so put
    tests/ on its PYTHONPATH (a child rank has tests/ through rank 0's
    sys.path too)."""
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


# The flag of rank 1's saved config that names the stage it ran (fit sets none).
_STAGE_FLAGS = {"validate": "pl_validating", "test": "pl_testing"}


def task_runs_stages(cfg: Any):
    """Runs ``cfg.stages`` in turn on the one Trainer the task builds, or, with
    ``cfg.trainers == "each"``, each on a Trainer of its own (the module is the
    same). After each stage it records rank 1's exit code as its `Popen`
    holds it then, the stage rank 1 ran (from the config it was started
    with), whether rank 1 started the stage with rank 0's module weights,
    and their sum on rank 0."""
    from hydra.core.hydra_config import HydraConfig

    job_dir = Path(HydraConfig.get().runtime.output_dir)
    module = instantiate(cfg.module)
    trainer = None
    ran = []
    for stage in cfg.stages:
        if trainer is None or cfg.trainers == "each":
            trainer = instantiate(cfg.trainer)
        getattr(trainer, stage)(module)
        rank_1 = load_from_yaml(job_dir / ".pl_hydra_rank_1" / "config.yaml")
        mode = [s for s, flag in _STAGE_FLAGS.items() if rank_1[flag]] or ["fit"]
        rank_0, rank_1_weights = (
            torch.load(job_dir / f"weights_rank{rank}.pt")["weights"] for rank in (0, 1)
        )
        ran.append(
            dict(
                stage=stage,
                exits=_child_exit_codes(trainer),
                rank_1_ran=mode,
                same_weights=all(map(torch.equal, rank_0, rank_1_weights)),
                weights_sum=float(sum(w.sum() for w in rank_0)),
            )
        )
    return ran


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize(
    "stages, trainers, sweep",
    [
        pytest.param(["fit", "test"], "one", False, id="fit-then-test"),
        pytest.param(["fit", "validate"], "one", False, id="fit-then-validate"),
        pytest.param(["fit", "fit"], "each", False, id="two-trainers-fit"),
        pytest.param(["fit", "test"], "one", True, id="fit-then-test-in-a-sweep"),
    ],
)
def test_a_task_runs_several_stages_on_two_ranks(stages, trainers, sweep):
    """A task that runs several stages, on one Trainer (fit, then test or
    validate) or on a Trainer each (two fits), in a run or in each cell of a
    sweep run in the driver's process, runs each on two ranks, as plain
    Lightning DDP does: each stage starts its own rank 1 in that stage's
    mode, which starts with rank 0's module weights (those the fit trained,
    for the stage after it) and has exited and been reaped when the stage
    returns.

    Regression: unreleased (found in review): a second stage on one Trainer
    raised Lightning's "The launcher can only create subprocesses once."."""
    from _ddp_tasks import WeightsAtStageStart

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
        callbacks=[builds(WeightsAtStageStart)],
        # A plain list, which Lightning adds its callbacks to (Hydra 1.4
        # hands a target the config's own containers read-only).
        hydra_convert="all",
    )
    Config = make_config(
        trainer=trainer,
        module=builds(SimpleLightningModule),
        devices=2,
        stages=stages,
        trainers=trainers,
    )
    launched = launch(
        Config,
        task_runs_stages,
        ["+cell=0,1"] if sweep else [],
        multirun=sweep,
        **version_base_kwargs(VERSION_BASE_DEFAULT),
    )
    jobs = launched[0] if sweep else [launched]
    assert len(jobs) == (2 if sweep else 1)
    for job in jobs:
        ran = job.return_value
        assert [r["stage"] for r in ran] == stages
        for r in ran:
            assert r["exits"] == [0], r
            assert r["rank_1_ran"] == [r["stage"]], r
            assert r["same_weights"], r
        # The fit moved the weights the next stage started from: rank 1
        # matching rank 0 there is rank 0's training, not a shared init.
        assert ran[1]["weights_sum"] != ran[0]["weights_sum"]
    assert not torch.distributed.is_initialized()


def _checkpoint_weights(path) -> list[torch.Tensor]:
    """A checkpoint's module weights, in the module's parameter order."""
    state = torch.load(path, weights_only=False)["state_dict"]
    return [state[name] for name, _ in SimpleLightningModule().named_parameters()]


def _rank_restored(job_dir: Path, rank: int, ckpt) -> dict:
    """What rank ``rank`` held as its last stage started: whether its weights
    were checkpoint ``ckpt``'s, the checkpoint it restored, and its step."""
    seen = torch.load(job_dir / f"weights_rank{rank}.pt")
    return dict(
        ckpt_weights=all(map(torch.equal, seen["weights"], _checkpoint_weights(ckpt))),
        restored=seen["ckpt_path"] and Path(seen["ckpt_path"]).name,
        global_step=seen["global_step"],
    )


def task_restores_checkpoints(cfg: Any):
    """Fits, saving a checkpoint each epoch and the last, then runs the
    stages ``cfg.pattern`` names, each from a checkpoint, and records what
    each rank held as each started. Before each later stage on the fitted
    Trainer, rank 0's weights are moved off every checkpoint's, so a rank
    holds a checkpoint's weights only by restoring it (or by Lightning's
    broadcast of what rank 0 restored)."""
    from hydra.core.hydra_config import HydraConfig

    job_dir = Path(HydraConfig.get().runtime.output_dir)
    module = instantiate(cfg.module)
    trainer = instantiate(cfg.trainer)
    trainer.fit(module)
    saved = trainer.checkpoint_callback
    first = str(sorted(Path(saved.dirpath).glob("epoch=*.ckpt"))[0])
    runs = {
        # (the stage, the Trainer it runs on, its arguments, the checkpoint
        # they name)
        "evaluate": [
            ("test", "fitted", dict(ckpt_path="best"), saved.best_model_path),
            ("test", "fitted", dict(ckpt_path="last"), saved.last_model_path),
            ("test", "fitted", dict(ckpt_path=first), first),
            ("validate", "fitted", dict(ckpt_path=first), first),
            ("predict", "fitted", dict(ckpt_path=first), first),
        ],
        # A Trainer of its own whose only stage tests a checkpoint.
        "fresh-test": [("test", "fresh", dict(ckpt_path=first), first)],
        # A Trainer of its own that resumes the fit from its first epoch.
        "resume-fit": [("fit", "fresh", dict(ckpt_path=first), first)],
        # With `default_root_dir="runs"`, relative to this rank's working
        # directory, which is not the job's output dir (these jobs do not
        # chdir): "best" resolves to a relative path, and a relative one is
        # given.
        "relative-best": [
            ("test", "fitted", dict(ckpt_path="best"), saved.best_model_path)
        ],
        "relative-path": [
            ("fit", "fresh", dict(ckpt_path=os.path.relpath(first)), first)
        ],
    }[cfg.pattern]
    ran = []
    for stage, on, arguments, ckpt in runs:
        if on == "fitted":
            with torch.no_grad():
                for p in module.parameters():
                    p.add_(10.0)
            getattr(trainer, stage)(**arguments)
            exits = _child_exit_codes(trainer)
        else:
            fresh = instantiate(cfg.trainer)
            getattr(fresh, stage)(instantiate(cfg.module), **arguments)
            exits = _child_exit_codes(fresh)
        ran.append(
            dict(
                stage=stage,
                ckpt=Path(ckpt).name,
                exits=exits,
                ranks=[_rank_restored(job_dir, rank, ckpt) for rank in (0, 1)],
            )
        )
    return ran


@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize(
    "pattern",
    ["evaluate", "fresh-test", "resume-fit", "relative-best", "relative-path"],
)
def test_every_rank_restores_the_checkpoint_its_stage_names(pattern):
    """A stage given a checkpoint (`ckpt_path` "best", "last" or a path;
    test, validate or predict after a fit, a fresh Trainer's only test, a
    fit resumed) restores it on every rank: each rank holds its weights as
    the stage starts, restored that same checkpoint (rank 0 resolves "best"
    and "last" from its Trainer's state, and the other ranks get the path),
    a resumed fit starts each at the checkpoint's step, and each has exited
    cleanly when the stage returns.

    Regression: unreleased (found in review): the other ranks ran their
    stage with no checkpoint. Lightning's broadcast of rank 0's module
    states covered the weights of an evaluation, but a resumed fit restored
    its loops and optimizers on rank 0 alone: rank 1 ran the epochs rank 0
    had done, waited in a collective rank 0 never joined, and was killed
    once the stage ended.

    A relative path (given, or "best" under a relative `default_root_dir`)
    names the file it names on rank 0, in a job that does not change into
    its output dir: rank 0 makes it absolute. Regression: unreleased (found
    in review): the other ranks, which then ran in the output dir, could not
    find it, and rank 0 failed on a closed peer."""
    from pytorch_lightning.callbacks import ModelCheckpoint

    from _ddp_tasks import WeightsAtStageStart

    trainer = builds(
        Trainer,
        max_epochs=2,
        limit_train_batches=2,
        limit_val_batches=1,
        limit_test_batches=2,
        limit_predict_batches=2,
        num_sanity_val_steps=0,
        accelerator=ACCELERATOR,
        devices="${devices}",
        strategy=builds(HydraDDP),
        logger=False,
        enable_progress_bar=False,
        default_root_dir="runs" if pattern.startswith("relative") else None,
        callbacks=[
            builds(WeightsAtStageStart),
            builds(ModelCheckpoint, save_top_k=-1, save_last=True),
        ],
        # A plain list, which Lightning adds its callbacks to (Hydra 1.4
        # hands a target the config's own containers read-only).
        hydra_convert="all",
    )
    Config = make_config(
        trainer=trainer,
        module=builds(SimpleLightningModule),
        devices=2,
        pattern=pattern,
    )
    job = launch(
        Config, task_restores_checkpoints, **version_base_kwargs(VERSION_BASE_DEFAULT)
    )
    for r in job.return_value:
        assert r["exits"] == [0], r
        for rank in r["ranks"]:
            assert rank["ckpt_weights"], r
            assert rank["restored"] == r["ckpt"], r
        if r["stage"] == "fit":
            # Both resume where the first epoch's two steps left the fit.
            assert [rank["global_step"] for rank in r["ranks"]] == [2, 2], r
    assert not torch.distributed.is_initialized()


def _rank_trainer(callbacks, timeout=60, **trainer):
    """A two-rank HydraDDP Trainer config with ``callbacks``, whose process
    group gives up on a collective after ``timeout`` seconds, so that a
    stage whose ranks do not meet fails a test rather than hang it."""
    from datetime import timedelta

    return builds(
        Trainer,
        accelerator=ACCELERATOR,
        devices=2,
        strategy=builds(HydraDDP, timeout=builds(timedelta, seconds=timeout)),
        logger=False,
        enable_progress_bar=False,
        callbacks=callbacks,
        # A plain list, which Lightning adds its callbacks to (Hydra 1.4
        # hands a target the config's own containers read-only).
        hydra_convert="all",
        **{"enable_checkpointing": False, **trainer},
    )


def task_predicts(cfg: Any):
    trainer = instantiate(cfg.trainer)
    trainer.predict(instantiate(cfg.module))
    return _child_exit_codes(trainer)


def task_fits(cfg: Any):
    trainer = instantiate(cfg.trainer)
    trainer.fit(instantiate(cfg.module))
    return _child_exit_codes(trainer)


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_slower_rank_ends_its_stage_before_it_is_reaped(monkeypatch):
    """Predict ends with no collective, and its ranks get uneven work: rank
    1, still predicting when rank 0 is done, ends its stage (its
    `on_predict_end` runs) and exits cleanly. Every rank meets the others at
    the stage's closing barrier before any is reaped: rank 0's wait on rank
    1's exit, and its bound, start only once rank 1 has ended its stage.

    That is read off the reap itself (rank 1's `on_predict_end` record is
    there when it starts), not off a short bound that rank 1's lag would
    outlast: the bound keeps its product value, since a process's exit
    after its stage (its teardown, the interpreter's with torch) takes
    seconds on a loaded machine, and a rank killed at the bound fails the
    stage.

    Regression: unreleased (found in review): rank 0 took the end of its
    own stage for every rank's, and killed rank 1 once the bound passed,
    with its predictions."""
    import warnings

    from hydra.core.hydra_config import HydraConfig

    import mushin.lightning.launchers as L
    from _ddp_tasks import SlowRank1Predict, WriteOnPredictEnd

    reaped_after = []
    reap = L._HydraReattachLauncher._reap_children

    def recording_reap(self, at_once):
        job = Path(HydraConfig.get().runtime.output_dir)
        reaped_after.append((job / "pred_rank1.done").exists())
        return reap(self, at_once)

    monkeypatch.setattr(L._HydraReattachLauncher, "_reap_children", recording_reap)
    Config = make_config(
        trainer=_rank_trainer([builds(WriteOnPredictEnd)], limit_predict_batches=2),
        module=builds(SlowRank1Predict, delay=6.0),
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        job = launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]
    assert reaped_after == [True]  # rank 1 had ended its stage
    done = sorted(p.name for p in _output_dir(job).glob("pred_rank*.done"))
    assert done == ["pred_rank0.done", "pred_rank1.done"]
    assert not [w for w in seen if "was killed" in str(w.message)]


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("delay", [0.05, 0.5])
def test_a_child_slow_to_its_closing_wait_still_ends_the_stage(delay):
    """A child rank held up at the closing step (descheduled on a loaded
    node, a garbage collector's pause) still ends a stage that ended on
    every rank: it waits for rank 0's key before it sets its own, so rank
    0, which destroys its group and the store once it has seen every
    child's key, cannot do so while the child still needs the store.

    Regression: unreleased (found in review): the child set its key first;
    held up 20 ms or more before its wait, it found the store gone, and the
    stage was recorded failed after 40-60 s."""
    from _ddp_tasks import SlowClosingWaitInChild, WriteOnPredictEnd

    Config = make_config(
        trainer=_rank_trainer([builds(WriteOnPredictEnd)], limit_predict_batches=2),
        module=builds(SlowClosingWaitInChild, delay=delay),
    )
    job = launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]
    done = sorted(p.name for p in _output_dir(job).glob("pred_rank*.done"))
    assert done == ["pred_rank0.done", "pred_rank1.done"]


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_child_rank_imports_a_module_found_on_rank_0s_path(tmp_path, monkeypatch):
    """A module rank 0 imports from its own sys.path (a file next to the
    user's script, not installed) is imported by the child ranks too, each
    a Python of its own: they get rank 0's sys.path.

    Regression: unreleased (found in review): the child could not import
    it, failed before it joined the process group, and rank 0 waited in
    the rendezvous for the strategy's ``timeout`` (30 minutes by default)."""
    import importlib

    lib = tmp_path / "userlib"
    lib.mkdir()
    (lib / "mushin_r12_user_models.py").write_text(
        "from mushin.testing.lightning import SimpleLightningModule\n\n\n"
        "class UserModule(SimpleLightningModule):\n"
        "    pass\n",
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(lib))
    user_module = importlib.import_module("mushin_r12_user_models").UserModule
    Config = make_config(
        trainer=_rank_trainer([], timeout=FORMS_WITHIN, limit_predict_batches=2),
        module=builds(user_module),
    )
    job = launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]


_FAILS_BEFORE_THE_GROUP = """
import warnings
from datetime import timedelta

from hydra_zen import builds, instantiate, launch, make_config
from pytorch_lightning import Trainer

from mushin._hydra import VERSION_BASE_DEFAULT, version_base_kwargs
from mushin.lightning import HydraDDP
from _ddp_tasks import FailsToBuildInChild


def task(cfg):
    instantiate(cfg.trainer).predict(instantiate(cfg.module))


Config = make_config(
    trainer=builds(
        Trainer,
        accelerator="cpu",
        devices=2,
        strategy=builds(HydraDDP, timeout=builds(timedelta, seconds=TIMEOUT)),
        logger=False,
        enable_progress_bar=False,
        enable_checkpointing=False,
        limit_predict_batches=2,
        hydra_convert="all",
    ),
    module=builds(FailsToBuildInChild),
)
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter("always")
    try:
        launch(Config, task, **version_base_kwargs(VERSION_BASE_DEFAULT))
    except Exception as exc:
        print("RAISED", type(exc).__name__)
for w in seen:
    if "rendezvous" in str(w.message):
        print("SAID", str(w.message))
"""


def test_a_child_that_fails_before_the_group_exists_is_said_at_once(tmp_path):
    """A child rank that fails before it joins the process group (its module
    fails as it builds) leaves rank 0 in the group's rendezvous until the
    strategy's ``timeout``, which nothing can cut short: mushin's observer
    says so, naming the rank and the bound, and the stage then fails.

    It runs in a process of its own: torch names a process group by a count
    it takes before the rendezvous, so a failed one leaves this process's
    next group named apart from its ranks', and later DDP tests here would
    wait out their timeout.

    Regression: unreleased (found in review): rank 0 waited out the
    `timeout` (30 minutes by default) in silence."""
    import subprocess

    script = tmp_path / "fails_before_the_group.py"
    # The rank's start has to end before the rendezvous does for its failure
    # to be said, and rank 0 waits all of the `timeout`: a short one, and
    # again with a long one where the machine was too loaded for it.
    for timeout in (20, FORMS_WITHIN):
        source = f"TIMEOUT = {timeout}\n" + _FAILS_BEFORE_THE_GROUP
        script.write_text(source, encoding="utf-8")
        done = subprocess.run(
            [sys.executable, str(script)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=600,
        )
        out = done.stdout.splitlines()
        assert any(x.startswith("RAISED") for x in out), done.stdout + done.stderr
        said = [line for line in out if line.startswith("SAID")]
        if said:
            break
    assert len(said) == 1, done.stdout + done.stderr
    assert "rank 1 (pid" in said[0] and f"`timeout` ({timeout} s)" in said[0]


_A_CELL_AFTER_A_FAILED_RENDEZVOUS = """
import json
import math

from hydra_zen import builds, make_config
from pytorch_lightning import Trainer

from mushin import multirun
from mushin.lightning import HydraDDP
from mushin.workflows import MultiRunMetricsWorkflow
from _ddp_tasks import module_cell_0s_child_cannot_import, timeout_of_the_cell


class Predicts(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        trainer.predict(module)
        return dict(val=float(seed))


trainer = builds(
    Trainer,
    accelerator="cpu",
    devices=2,
    # Cell 0's group never forms, and rank 0 waits all of its `timeout`;
    # cell 1's must form within its own (FORMS_WITHIN in the tests).
    strategy=builds(
        HydraDDP,
        timeout=builds(timeout_of_the_cell, seed="${seed}", short=15, long=90),
    ),
    logger=False,
    enable_progress_bar=False,
    enable_checkpointing=False,
    limit_predict_batches=2,
    hydra_convert="all",
)
module = builds(module_cell_0s_child_cannot_import, seed="${seed}")
wf = Predicts(make_config(trainer=trainer, module=module))
wf.run(seed=multirun([0, 1]), working_dir="sweep", on_error="nan")
val = wf.to_xarray()["val"].values.tolist()
print("VAL", json.dumps([None if math.isnan(v) else v for v in val]))
"""


def test_a_cell_after_one_whose_rank_never_joined_runs(tmp_path):
    """In a two-cell sweep run in the driver's process, cell 0's child rank
    cannot import its module and fails before it joins the process group:
    rank 0's rendezvous fails at the strategy's `timeout`, and cell 0 is
    recorded failed. Cell 1, healthy, then forms its group and completes:
    torch's count of process groups, which the failed rendezvous advanced,
    was put back, so rank 0's group is named as its fresh child's is. In a
    process of its own, as the driver.

    Regression: unreleased (found in review): cell 1's rank 0 named its
    group apart from its child's, the group never formed, and cell 1, and
    every later one, failed at the `timeout`."""
    import json
    import subprocess

    script = tmp_path / "sweep_after_a_failed_rendezvous.py"
    script.write_text(_A_CELL_AFTER_A_FAILED_RENDEZVOUS, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=900,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("VAL")]
    assert lines, done.stdout + done.stderr
    val = json.loads(lines[0][len("VAL ") :])
    assert val == [None, 1.0], done.stdout + done.stderr  # cell 0 failed


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_rank_that_fails_after_rank_0_ends_its_stage_fails_the_job():
    """A rank that fails in its own stage after rank 0 has ended its own
    fails the stage, and the job: rank 0 waits for it at the stage's closing
    step, and fails at once on the failure that rank reports (or on its
    exit), naming it.

    Regression: unreleased (found in review): rank 0 ended the stage on its
    own, so the failure was a warning, and the job completed."""
    from _ddp_tasks import Rank1FailsLateInPredict, WriteOnPredictEnd

    Config = make_config(
        trainer=_rank_trainer([builds(WriteOnPredictEnd)], limit_predict_batches=2),
        module=builds(Rank1FailsLateInPredict),
    )
    with pytest.raises(
        RuntimeError,
        match=r"rank 1 \(pid \d+\) failed before it ended the stage \(RuntimeError: "
        r"rank 1 failed late in its predict loop\)",
    ):
        launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert not torch.distributed.is_initialized()


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("hook", ["on_fit_end", "teardown"])
def test_a_stages_end_hooks_run_on_every_rank_in_its_group(hook):
    """A collective in a stage's end hooks (an `all_gather` in `on_fit_end`,
    a barrier in a callback's `teardown(stage)`) runs on every rank, with
    the group whole: they run after the closing barrier, and rank 0 reaps
    the others, and destroys the group, only after its stage returns.

    Regression: unreleased (found in review): rank 0 reaped in the
    strategy's teardown, which Lightning runs before those hooks: rank 1,
    waiting in the collective, was killed once the bound passed, and rank
    0's all_gather, on the destroyed group, returned its own value alone."""
    from _ddp_tasks import BarrierOnTeardown, GatherOnFitEnd

    callback = GatherOnFitEnd if hook == "on_fit_end" else BarrierOnTeardown
    Config = make_config(
        trainer=_rank_trainer([builds(callback)], max_epochs=1, fast_dev_run=True),
        module=builds(SimpleLightningModule),
    )
    job = launch(Config, task_fits, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]
    out = _output_dir(job)
    if hook == "on_fit_end":
        for rank in (0, 1):
            gathered = (out / f"gathered_rank{rank}.txt").read_text(encoding="utf-8")
            assert gathered == "[[0.0], [1.0]]"
    else:
        for rank in (0, 1):
            assert (out / f"teardown_rank{rank}.done").read_text(
                encoding="utf-8"
            ) == "fit"


def task_seeds_then_fits(cfg: Any):
    """`seed_everything_per_rank(cfg.base)` in the task (on rank 0 alone,
    under HydraDDP on one node) where ``cfg.base`` is set, then a fit."""
    from mushin.lightning import seed_everything_per_rank

    if cfg.base is not None:
        seed_everything_per_rank(cfg.base)
    return task_fits(cfg)


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize(
    "where",
    [
        "task",
        # In a callback's `setup`, which every rank runs, in an interactive
        # SLURM shell (`srun --pty bash`): Lightning does not take it for a
        # SLURM job, so HydraDDP starts the other rank, which inherits
        # SLURM_PROCID=0.
        "setup-in-a-slurm-shell",
    ],
)
def test_seed_everything_per_rank_seeds_each_rank_by_its_own_rank(monkeypatch, where):
    """``seed_everything_per_rank(base)`` seeds each rank with ``base`` plus
    its global rank, called in the task (which the rank HydraDDP starts
    does not run) or in a callback's `setup`; each rank records its seed in
    the working directory, which is the same on both. The sampler Lightning
    injects is seeded with ``base`` on both ranks, so they split one
    shuffle of the data.

    Regression: found in an audit of the launchers: called in the task, it
    seeded rank 0 alone, and rank 1 took rank 0's seed from the
    ``PL_GLOBAL_SEED`` it inherits; in the SLURM shell, rank 1 read its
    rank from the ``SLURM_PROCID=0`` it inherits. Both ranks drew one
    random stream (dropout, augmentation). Then, seeded by rank, each
    rank's sampler shuffled by its own seed (found by review)."""
    import json

    from _ddp_tasks import RecordsItsSeed

    in_task = where == "task"
    if not in_task:
        monkeypatch.setenv("SLURM_PROCID", "0")
    # Lightning's seed_everything exports these, and mushin the call; set
    # through monkeypatch first, they are put back after the test.
    for name in ("PL_GLOBAL_SEED", "PL_SEED_WORKERS", "MUSHIN_SEED_PER_RANK"):
        monkeypatch.setenv(name, "")
        monkeypatch.delenv(name)
    Config = make_config(
        trainer=_rank_trainer(
            [builds(RecordsItsSeed, base=None if in_task else 1234)],
            timeout=FORMS_WITHIN,
            max_epochs=1,
            fast_dev_run=True,
        ),
        module=builds(SimpleLightningModule),
        base=1234 if in_task else None,
    )
    job = launch(
        Config, task_seeds_then_fits, **version_base_kwargs(VERSION_BASE_DEFAULT)
    )
    assert job.return_value == [0]
    out = _output_dir(job)
    seen = {
        rank: json.loads((out / f"seed_rank{rank}.json").read_text(encoding="utf-8"))
        for rank in (0, 1)
    }
    assert [seen[rank]["seed"] for rank in (0, 1)] == [1234, 1235]
    assert [seen[rank]["sampler_seed"] for rank in (0, 1)] == [1234, 1234]
    assert Path(seen[1]["cwd"]).resolve() == Path(seen[0]["cwd"]).resolve()
    recorded = {
        path.name: json.loads(path.read_text(encoding="utf-8"))
        for path in Path(seen[0]["cwd"]).glob("mushin_seed*.json")
    }
    assert recorded == {
        "mushin_seed.json": {"seed": 1234, "rank": 0},
        "mushin_seed_rank1.json": {"seed": 1235, "rank": 1},
    }


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_child_rank_destroys_its_group_before_it_exits():
    """A rank HydraDDP starts destroys its process group as its stage
    returns, after the stage's end hooks, whose collective still runs on
    every rank: its group is gone by the time its process exits. One left
    to the interpreter's shutdown can abort the rank or keep it from
    exiting (`launchers._destroy_rank_group`), which fails a stage that
    ended.

    Regression: unreleased: rank 1 exited with its group alive, and on
    torch 2.4 with Python 3.11 aborted at exit now and then ("terminate
    called without an active exception", exit code -6)."""
    from _ddp_tasks import RecordsItsGroupAtExit

    Config = make_config(
        trainer=_rank_trainer(
            [builds(RecordsItsGroupAtExit)], max_epochs=1, fast_dev_run=True
        ),
        module=builds(SimpleLightningModule),
    )
    job = launch(Config, task_fits, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]
    out = _output_dir(job)
    for rank in (0, 1):
        gathered = (out / f"gathered_rank{rank}.txt").read_text(encoding="utf-8")
        assert gathered == "[[0.0], [1.0]]"
    at_exit = (out / "group_at_exit_rank1.txt").read_text(encoding="utf-8")
    assert at_exit == "False"


@pytest.mark.skipif(
    not Path("/proc/self/task").is_dir(),
    reason="reads this process's threads from /proc (Linux)",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_a_child_ranks_task_ends_its_groups_threads(tmp_path):
    """`_pl_main.task`, a child rank's entry point, destroys the process
    group once its stage returns, and the destroy joins every thread the
    group started, though the Trainer that ran a DDP fit on it is still
    alive: none is left to free a tensor as the interpreter shuts down
    (`launchers._destroy_rank_group`). That holds only while nothing but
    torch's own tables holds the group (Lightning unwraps DDP's module in
    its teardown), which this pins on the installed torch and Lightning,
    their floors among them."""
    import torch.distributed as dist

    def threads() -> set[str]:
        return set(os.listdir("/proc/self/task"))

    # Lightning's launcher sets these for the ranks it would start.
    environ = dict(os.environ)
    before = threads()
    store = f"file://{(tmp_path / 'store').as_posix()}"
    dist.init_process_group("gloo", init_method=store, rank=0, world_size=1)
    try:
        group = threads() - before
        assert group, "the gloo group started no thread of its own"
        trainer = Trainer(
            accelerator="cpu",
            devices=1,
            strategy="ddp",
            fast_dev_run=True,
            logger=False,
            enable_checkpointing=False,
            enable_progress_bar=False,
            enable_model_summary=False,
            default_root_dir=str(tmp_path),
        )
        pl_main_task(trainer, SimpleLightningModule())
        assert not dist.is_initialized()
        # A joined thread can still be listed for a moment: as a thread
        # exits, Linux wakes `pthread_join` when it clears the thread's id,
        # and takes the thread off /proc/self/task only later, which a busy
        # CPU can delay. An immediate check saw the transport's loop thread,
        # joined last, there (#529's min-versions run, four workers on four
        # CPUs). A thread the destroy left running stays listed, so the wait
        # keeps the check's power.
        deadline = time.monotonic() + 10
        while group & threads() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not group & threads()
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
        os.environ.clear()
        os.environ.update(environ)


@pytest.mark.skipif(
    not Path("/proc/self/task").is_dir(),
    reason="torchrun's ranks over gloo were measured on Linux",
)
@pytest.mark.parametrize(
    "mode", ["ends", "fails", "fails_then_ends", "ends_then_fails", "fit_then_test"]
)
def test_a_rank_torchrun_starts_destroys_its_group_as_it_exits(tmp_path, mode):
    """Each rank of a `HydraDDP` fit that torchrun starts (it creates the
    processes; mushin starts none) destroys its process group as its process
    exits (`launchers._destroy_group_at_exit`), not before: an `atexit` hook
    registered after the stage still finds the group, and one registered
    before the Trainer, which runs after mushin's, finds it destroyed. So
    too when the process's last stage raised and its task caught the error:
    the rank exits 0. Every stage of the process, whether its Trainer's
    first or a later one's, runs in the group the first formed.

    Regression: unreleased (#528): such a rank exited with its group alive,
    which can abort it ("terminate called without an active exception") or
    keep it from exiting, on Python 3.13 or earlier with a torch before
    2.15; and, in this fix's first version, after a stage that raised (the
    `fails` mode aborted at the floors in #530's CI). And each stage
    destroyed the group the one before it formed and formed another, whose
    rendezvous could read the old group's addresses from torchrun's store:
    the later stage failed at random, with gloo's "Connection reset by
    peer" or "Connection refused"."""
    import subprocess

    script = Path(__file__).with_name("_torchrun_group_exit.py")
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node",
            "2",
            str(script),
            mode,
            str(tmp_path),
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    for rank in (0, 1):
        late = (tmp_path / f"late{rank}").read_text(encoding="utf-8")
        early = (tmp_path / f"early{rank}").read_text(encoding="utf-8")
        assert late == "True", done.stdout + done.stderr
        assert early == "False", done.stdout + done.stderr
        kept = (tmp_path / f"kept{rank}").read_text(encoding="utf-8")
        assert kept == "True", done.stdout + done.stderr


class _FitsOnTwoRanks(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        trainer.fit(module)
        return dict(val=float(seed))


@pytest.mark.parametrize("how", ["crash", "hang"])
def test_a_rank_that_ends_uncleanly_after_the_stage_fails_its_cell(
    tmp_path, monkeypatch, how
):
    """In a two-cell sweep run in the driver's process, cell 0's rank 1
    passes the stage's closing barrier, then does not end cleanly: it dies
    at exit with code 134, or does not exit and is killed at the bound,
    while rank 0 is still in its own `on_fit_end`, longer than Lightning's
    observer takes to poll. The cell fails (recorded, under `on_error="nan"`,
    with the rank's exit), and the driver goes on: cell 1 runs and
    completes.

    Regression: unreleased (found in review): the observer still watched
    rank 1 through rank 0's end hooks, so this driver was SIGKILLed when they
    took 5 s or more, and otherwise the exit was a warning and the cell
    completed."""
    import mushin.lightning.launchers as L
    from _ddp_tasks import EndsUncleanAfterTheStage

    if how == "hang":
        # Rank 1 never exits, so the reap waits out the bound before it
        # kills it: 5 s in that cell (set by the callback, and put back by
        # this), and the product's 60 s in cell 1, whose clean rank must
        # exit within it, however loaded the machine.
        monkeypatch.setattr(L, "_RANK_EXIT_TIMEOUT", L._RANK_EXIT_TIMEOUT)
    trainer = _rank_trainer(
        [
            builds(
                EndsUncleanAfterTheStage,
                seed="${seed}",
                failing_seed=0,
                how=how,
                rank0_delay=7.0 if how == "crash" else 0.0,
                exit_timeout=5.0 if how == "hang" else None,
            )
        ],
        max_epochs=1,
        fast_dev_run=True,
    )
    wd = tmp_path / "sweep"
    wf = _FitsOnTwoRanks(
        make_config(trainer=trainer, module=builds(SimpleLightningModule))
    )
    with pytest.warns(UserWarning, match="fail"):
        wf.run(seed=multirun([0, 1]), working_dir=str(wd), on_error="nan")
    ran = wf.to_xarray()
    val = ran["val"].values.tolist()
    assert np.isnan(val[0]) and val[1] == 1.0
    failed, completed = (Path(d) for d in wf.multirun_working_dirs)
    error = (failed / "mushin_error.txt").read_text(encoding="utf-8")
    expected = "exited with code 134" if how == "crash" else "was killed"
    assert "rank 1 (pid" in error and expected in error, error
    for job in (failed, completed):
        assert sorted(p.name for p in job.glob("fit_end_rank*.done")) == [
            "fit_end_rank0.done",
            "fit_end_rank1.done",
        ]
    assert not torch.distributed.is_initialized()


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_rank_whose_failure_syncs_on_its_way_out_still_fails_the_stage():
    """Rank 1 fails late in its predict loop, after rank 0 has reached the
    stage's closing step, with Lightning's `OnExceptionCheckpoint`, whose
    checkpoint ends in a barrier rank 0 is not in. The closing step is
    named keys in the c10d store, which no barrier completes, and rank 1
    says its stage failed before any other callback's `on_exception` runs:
    rank 0 fails the stage, and the job, at once, rather than wait out the
    strategy's timeout with rank 1 in that barrier.

    Regression: unreleased (found in review): the closing step was an
    anonymous barrier, which that one completed, and the failure was a
    warning: the job completed."""
    from pytorch_lightning.callbacks import OnExceptionCheckpoint

    from _ddp_tasks import Rank1FailsLateInPredict, WriteOnPredictEnd

    Config = make_config(
        trainer=_rank_trainer(
            [builds(WriteOnPredictEnd), builds(OnExceptionCheckpoint, dirpath=".")],
            limit_predict_batches=2,
            enable_checkpointing=True,  # OnExceptionCheckpoint is a checkpoint
        ),
        module=builds(Rank1FailsLateInPredict),
    )
    with pytest.raises(
        RuntimeError, match=r"rank 1 \(pid \d+\) failed before it ended the stage"
    ):
        launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert not torch.distributed.is_initialized()


@pytest.mark.usefixtures("cleandir")
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_rank_0_that_ends_its_stage_late_does_not_time_the_others_out():
    """Rank 0 ends its stage well after the strategy's `timeout` past the
    other ranks (rank-zero-only work in its `on_predict_end`): they wait for
    it at the closing step with no bound, while rank 0's process lives, and
    the stage completes.

    Regression: unreleased (found in review): the closing step was a
    barrier, whose wait the timeout bounded on every rank: rank 1 timed out,
    exited with an error, and Lightning's observer SIGKILLed rank 0's
    process, a sweep's driver.

    The `timeout` also bounds the process group's rendezvous, which waits
    for rank 1 to start and connect (`FORMS_WITHIN`), so the callback
    shortens it on every rank once the group has formed, and rank 0's lag
    is above that one."""
    from _ddp_tasks import Rank0LagsAtStageEnd, WriteOnPredictEnd

    Config = make_config(
        trainer=_rank_trainer(
            [
                builds(WriteOnPredictEnd),
                builds(Rank0LagsAtStageEnd, lag=15.0, timeout=8.0),
            ],
            timeout=FORMS_WITHIN,
            limit_predict_batches=2,
        ),
        module=builds(SimpleLightningModule),
    )
    job = launch(Config, task_predicts, **version_base_kwargs(VERSION_BASE_DEFAULT))
    assert job.return_value == [0]
    done = sorted(p.name for p in _output_dir(job).glob("pred_rank*.done"))
    assert done == ["pred_rank0.done", "pred_rank1.done"]


class _PredictsOnTwoRanks(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed):
        trainer.predict(module)
        return dict(val=float(seed))


def test_a_rank_that_fails_mid_stage_fails_its_cell_and_the_sweep_goes_on(tmp_path):
    """In a two-cell sweep run in the driver's process, cell 0's rank 1 fails
    on its first predict batch while rank 0 is busy, with no collective
    pending. mushin's observer records the failure (it would kill any other
    child, and abort an NCCL group), and rank 0 fails the stage at the
    closing step: cell 0 is recorded failed, naming rank 1, and the driver
    goes on, so cell 1 runs and completes.

    Regression: unreleased (found in review): Lightning's observer, on rank
    1's exit, SIGKILLed rank 0's process, the driver: nothing recorded, and
    no later cell run."""
    from _ddp_tasks import FailsEarlyInPredict

    trainer = _rank_trainer([], limit_predict_batches=2)
    module = builds(FailsEarlyInPredict, seed="${seed}", failing_seed=0, rank0_busy=8.0)
    wd = tmp_path / "sweep"
    wf = _PredictsOnTwoRanks(make_config(trainer=trainer, module=module))
    with pytest.warns(UserWarning, match="fail"):
        wf.run(seed=multirun([0, 1]), working_dir=str(wd), on_error="nan")
    val = wf.to_xarray()["val"].values.tolist()
    assert np.isnan(val[0]) and val[1] == 1.0
    failed = Path(wf.multirun_working_dirs[0])
    error = (failed / "mushin_error.txt").read_text(encoding="utf-8")
    assert "rank 1 (pid" in error and "first predict batch" in error, error
    assert not torch.distributed.is_initialized()


def test_a_rank_that_fails_while_rank_0_waits_in_a_collective_fails_its_cell(
    tmp_path,
):
    """In a two-cell sweep run in the driver's process, cell 0's rank 1 fails
    in a training step while rank 0 waits for it in DDP's gradient
    all-reduce. The collective fails rather than hang: over gloo, once the
    rank's process is gone (at once over its TCP transport, at the
    strategy's `timeout` over libuv's, `FORMS_WITHIN` here), and over NCCL because
    mushin's observer aborts rank 0's communicators (the GPU check, as
    runbook T1 says). Cell 0 is recorded failed, the driver goes
    on, and cell 1 runs and completes.

    Regression: unreleased (found in review): Lightning's observer SIGKILLed
    the driver on rank 1's exit."""
    from _ddp_tasks import FailsInTrainingStep

    trainer = _rank_trainer(
        [], timeout=FORMS_WITHIN, max_epochs=1, limit_train_batches=3
    )
    module = builds(FailsInTrainingStep, seed="${seed}", failing_seed=0)
    wd = tmp_path / "sweep"
    wf = _FitsOnTwoRanks(make_config(trainer=trainer, module=module))
    with pytest.warns(UserWarning, match="fail"):
        wf.run(seed=multirun([0, 1]), working_dir=str(wd), on_error="nan")
    val = wf.to_xarray()["val"].values.tolist()
    assert np.isnan(val[0]) and val[1] == 1.0
    assert not torch.distributed.is_initialized()
