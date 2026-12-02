# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from time import sleep
from typing import Any, TypeVar

from hydra.core.hydra_config import HydraConfig
from omegaconf.errors import ConfigAttributeError
from pytorch_lightning import Trainer
from pytorch_lightning.strategies.ddp import DDPStrategy
from pytorch_lightning.strategies.fsdp import FSDPStrategy
from pytorch_lightning.strategies.launchers.subprocess_script import (
    _SubprocessScriptLauncher,
)
from torch import distributed

from .._hydra import (
    NODE_LIMIT_ENV,
    YAML_MAX_NESTING,
    YAML_READ_NODE_LIMIT,
    YamlReadError,
)
from .._hydra import load_yaml as load_from_yaml
from ..workflows import _hydra_quoted

R = TypeVar("R")

# Env vars mushin itself set (single-node subprocess launcher). Under an external
# launcher (SLURM/torchrun) these are scheduler-owned and mushin sets none, so
# teardown leaves them alone.
_MUSHIN_SET_ENV: set[str] = set()


def _set_env(name: str, value: str) -> None:
    os.environ[name] = value
    _MUSHIN_SET_ENV.add(name)


def _setup_environment() -> None:
    if distributed.is_initialized():
        distributed.destroy_process_group()


def _destroy_launched_process_group(cluster_environment: Any) -> None:
    """Destroy the default process group if this rank launched the others
    (the single-node subprocess path). Those ranks run one stage and exit,
    so once the stage is over the group's peers are gone, while this
    process goes on: in a sweep whose launcher runs jobs in the driver's
    process, it is the driver. Lightning leaves the group in place, and a
    later collective there (the torchmetrics sync in `compare`) failed on
    the dead peer ("Connection closed by peer" over gloo).
    `_setup_environment` destroys a stale group when the next job starts;
    this does it when the job ends. Under an external
    launcher (SLURM, torchrun) every rank is a process of its own, which
    the scheduler ends, and the group is theirs."""
    if cluster_environment is not None and (
        cluster_environment.creates_processes_externally
    ):
        return
    if distributed.is_available() and distributed.is_initialized():
        distributed.destroy_process_group()


def _hydra_run_dir_override(cwd) -> str:
    """The ``hydra.run.dir=`` override value for a re-launched rank: quoted as
    Hydra's own writer quotes (``workflows._hydra_quoted``: a dir name may hold
    ``=``, a space or a quote), with forward slashes (#321). Not
    ``workflows._quoted``, whose ``${`` form doubles every backslash: an
    escaped ``\\${`` in a directory's name would become a live
    interpolation. A ``${`` a resolved directory's name holds is still read
    by OmegaConf as one, as before."""
    from pathlib import PurePath

    p = cwd if isinstance(cwd, PurePath) else Path(cwd)
    return _hydra_quoted(p.as_posix())


def _interrank_delay() -> float:
    """Seconds to stagger between spawning child ranks (avoids dataloader
    startup contention). Override with ``MUSHIN_DDP_LAUNCH_DELAY``, e.g. ``0``
    for short jobs in large sweeps, where the default 1s/rank compounds.
    Negative values clamp to 0; unparsable values fall back to the default."""
    raw = os.environ.get("MUSHIN_DDP_LAUNCH_DELAY", "1")
    try:
        return max(0.0, float(raw))
    except ValueError:
        return 1.0


def _validate_external_world_size(
    num_nodes, num_processes, cluster_environment
) -> None:
    """Under an external launcher (SLURM/torchrun), fail fast if the number of
    launched processes doesn't match num_nodes x devices-per-node: the #1
    multi-node footgun (a mismatch otherwise hangs at rendezvous, OOMs, or
    silently runs single-GPU). No-op for the single-node subprocess path."""
    if (
        cluster_environment is None
        or not cluster_environment.creates_processes_externally
    ):
        return
    expected = int(num_nodes) * int(num_processes)
    actual = int(cluster_environment.world_size())
    if actual != expected:
        raise RuntimeError(
            f"distributed world size mismatch: the launcher started {actual} process(es), "
            f"but the Trainer expects num_nodes={num_nodes} x devices={num_processes} "
            f"= {expected}. For DDP, set the launcher's tasks-per-node equal to "
            f"GPUs-per-node (== Trainer `devices`). See the multi-node guide."
        )


def _teardown() -> None:
    # Remove only the env vars mushin set itself, so consecutive multirun jobs
    # start fresh without stomping scheduler-owned vars under SLURM/torchrun.
    for name in list(_MUSHIN_SET_ENV):
        os.environ.pop(name, None)
    _MUSHIN_SET_ENV.clear()
    # PL_GLOBAL_SEED is Lightning's, not scheduler-owned; safe to reset each job.
    os.environ.pop("PL_GLOBAL_SEED", None)


def _global_rank(node_rank: int, num_processes: int, local_rank: int) -> int:
    """Global rank = node_rank * (GPUs per node) + local_rank."""
    return int(node_rank) * int(num_processes) + int(local_rank)


def _subprocess_call(
    local_rank: int,
    global_rank: int,
    testing: bool,
    predicting: bool,
    validating: bool = False,
) -> subprocess.Popen:
    env_copy = os.environ.copy()
    env_copy["LOCAL_RANK"] = f"{local_rank}"
    # The child reads config.yaml through Hydra's own loader, which on
    # OmegaConf 2.4.1 refuses a file past 10,000 nodes; this rank read it
    # with mushin's limit (`load_yaml`), so a config holding a long list
    # would pass here and fail in every other rank, leaving this one waiting
    # at the rendezvous. A limit the user set stands.
    env_copy.setdefault(NODE_LIMIT_ENV, str(YAML_READ_NODE_LIMIT))
    hydra_cfg = HydraConfig.get()
    # The job's output directory (== its working directory when chdir is on).
    # Resolved from HydraConfig rather than os.getcwd(): under version_base
    # >= 1.2 Hydra no longer chdirs into the job dir, so the CWD may still be
    # wherever the app was launched from.
    cwd = hydra_cfg.runtime.output_dir
    os_cwd = _hydra_run_dir_override(cwd)

    hydra_output = (
        os.path.join(cwd, hydra_cfg.output_subdir)
        if hydra_cfg.output_subdir is not None
        else cwd
    )

    # Validate that minimal configuration requirements
    config = Path(hydra_output) / "config.yaml"
    if not config.exists():
        raise FileNotFoundError(
            f"{config} not found; HydraDDP re-launches each rank from the "
            "job's saved Hydra config and cannot proceed without it."
        )
    try:
        cfg = load_from_yaml(config)
    # `load_yaml`'s contract: OSError when the file cannot be read,
    # YamlReadError when what it holds is no config. Either way no rank can
    # start from it, so none is started: a rank that did would fail, and
    # leave this one waiting at the rendezvous.
    except (OSError, YamlReadError) as exc:
        raise RuntimeError(
            "HydraDDP starts each rank past the first from the job's saved "
            f"config, {config}, which cannot be read back ({type(exc).__name__}: "
            f"{exc}), so no other rank was started. Hydra wrote it at the "
            "job's start: a file cut short (a full disk, say) is fixed by "
            "running the job again; a config nested more than "
            f"{YAML_MAX_NESTING} levels deep cannot be read back by any rank, "
            "and must be flattened."
        ) from exc
    if "trainer" not in cfg or "module" not in cfg:
        raise ConfigAttributeError(
            "Missing configurations `trainer` and `module` are required for use with HydraDDP.  See documentation for further details."
        )

    command = [
        sys.executable,
        "-m",
        "mushin.lightning._pl_main",
        "-cp",
        hydra_output,
        "-cn",
        "config.yaml",
        # Which Trainer entry point `_pl_main.py` runs on the child rank (fit
        # is the default when all are false).
        f"++pl_testing={'true' if testing else 'false'}",
        f"++pl_predicting={'true' if predicting else 'false'}",
        f"++pl_validating={'true' if validating else 'false'}",
        f"++pl_local_rank={local_rank}",
        f"hydra.run.dir={os_cwd}",
        f"hydra.output_subdir=.pl_hydra_rank_{global_rank}",
        # A job name from `run(job_name=...)` may hold `=`, `,` or a quote.
        f"hydra.job.name={_hydra_quoted(str(hydra_cfg.job.name))}",
    ]
    return subprocess.Popen(command, env=env_copy, cwd=cwd)


# Private Lightning helpers mirrored from the base launcher's lifecycle:
# the observer reaps child ranks if rank 0 dies (no orphaned GPU
# processes), and the thread cap stops N ranks from each spawning
# cpu_count() OMP/torch threads. Imported under a guard so that a Lightning
# release that moves one still imports mushin.lightning; the launcher then
# warns at launch (`_missing_lifecycle_helper`), and
# tests/test_lightning_launchers.py fails on that release, so the
# latest-deps job sees the move.
try:
    from pytorch_lightning.strategies.launchers.subprocess_script import (
        _launch_process_observer,
    )
except ImportError:
    _launch_process_observer = None
try:
    from lightning_fabric.utilities.distributed import (
        _set_num_threads_if_needed,
    )
except ImportError:
    _set_num_threads_if_needed = None

# The lifecycle helpers this process has already warned are missing.
_WARNED_MISSING: set[str] = set()


def _missing_lifecycle_helper(name: str, consequence: str) -> None:
    """Warn, once per process, that the installed Lightning has no ``name``
    where mushin imports it from, so the launcher runs without it."""
    if name in _WARNED_MISSING:
        return
    _WARNED_MISSING.add(name)
    from .._console import warn_best_effort

    warn_best_effort(
        f"HydraDDP/HydraFSDP: the installed Lightning has no `{name}` where "
        f"mushin imports it from, so {consequence}. Training goes on; please "
        "report the Lightning version to mushin."
    )


class _HydraReattachMixin:
    """Hydra-aware launcher behavior shared by ``HydraDDP`` and ``HydraFSDP``:
    reattach each rank via the job's saved ``config.yaml`` (not ``sys.argv``,
    which in a Hydra sweep would re-run the wrong job), fail fast on an external
    world-size mismatch, and scope env-var teardown to what mushin set so
    consecutive multirun jobs start clean without stomping scheduler-owned vars.
    """

    def setup_environment(self) -> None:
        _setup_environment()
        # Validate BEFORE super().setup_environment(): that is where Lightning
        # initializes the process group / rendezvous, which is exactly what
        # hangs when the launcher started the wrong number of ranks. Failing
        # fast here turns a hang into a legible error.
        _validate_external_world_size(
            self.num_nodes, self.num_processes, self.cluster_environment
        )
        super().setup_environment()

    def _configure_launcher(self) -> None:
        if self.cluster_environment is None:
            raise TypeError(f"{type(self).__name__}.cluster_environment is None")
        if not self.cluster_environment.creates_processes_externally:
            self._launcher = _HydraReattachLauncher(
                self.cluster_environment, self.num_processes, self.num_nodes
            )

    def teardown(self) -> None:
        """Additional teardown so consecutive Hydra multirun jobs start fresh,
        and no process group outlives the ranks this one launched."""
        super().teardown()
        _teardown()
        _destroy_launched_process_group(self.cluster_environment)


class HydraDDP(_HydraReattachMixin, DDPStrategy):
    """DDP Strategy that supports Hydra run and multirun jobs.

    This strategy assumes a PyTorch Lightning `Trainer.fit` or `Trainer.test` has been configured
    to execute via Hydra.  It requires that Hydra saves a `config.yaml` in the job's
    output directory (``hydra.runtime.output_dir``, under ``hydra.output_subdir``)
    with the following keys/properties set::

       ├── Config
       │    ├── trainer: A `pytorch_lightning.Trainer` configuration
       │    ├── module: A `pytorch_lightning.LightningModule` configuration
       │    ├── datamodule: [OPTIONAL] A `pytorch_lightning.LightningDataModule` configuration

    This strategy will launch a child subprocesses for additional GPU beyond the first using the following base command::

       python -m mushin.lightning._pl_main -cp <path to config.yaml> -cn config.yaml

    Examples
    --------

    First define a Hydra configuration using hydra-zen:

    >>> import pytorch_lightning as pl
    ... from hydra_zen import builds, make_config
    ... from mushin import HydraDDP
    ... from mushin.testing.lightning import SimpleLightningModule
    ...
    ... TrainerConfig = builds(
    ...     pl.Trainer,
    ...     accelerator="gpu",
    ...     devices=2,
    ...     max_epochs=1,
    ...     fast_dev_run=True,
    ...     strategy=builds(HydraDDP),
    ...     populate_full_signature=True
    ... )
    ...
    ... ModuleConfig = builds(SimpleLightningModule)
    ...
    ... Config = make_config(
    ...     trainer=TrainerConfig,
    ...     module=ModuleConfig
    ... )

    Next, define a task function to execute the Hydra job:

    >>> from hydra_zen import instantiate
    >>> def task_function(cfg):
    ...     obj = instantiate(cfg)
    ...     obj.trainer.fit(obj.module)

    Launch the Hydra+Lightning DDP job

    >>> from hydra_zen import launch
    >>> job = launch(Config, task_function)

    ``HydraDDP`` also supports ``LightningDataModule`` configuration.

    >>> DataModuleConfig = ... # A LightningDataModule config
    >>> Config = make_config(
    ...     trainer=TrainerConfig,
    ...     module=ModuleConfig
    ...     datamodule=DataModuleconfig
    ... )

    Next define a task function to execute the Hydra job:

    >>> from hydra_zen import instantiate
    >>> def task_function(cfg):
    ...     obj = instantiate(cfg)
    ...     obj.trainer.fit(obj.module, datamodule=obj.datamodule)

    Launch the Hydra+Lightning DDP job:

    >>> from hydra_zen import launch
    >>> job = launch(Config, task_function)
    """


class HydraFSDP(_HydraReattachMixin, FSDPStrategy):
    """Fully-Sharded Data Parallel strategy that works under Hydra ``--multirun``.

    Like ``HydraDDP``, but for sharded training: it replaces Lightning's
    stock ``FSDPStrategy`` subprocess launcher (which re-execs the script with
    ``sys.argv`` and, in a sweep, spawns the wrong job) with mushin's launcher,
    which reattaches each rank via the job's saved ``config.yaml``. FSDP shards
    parameters/gradients/optimizer state across ranks; mushin's results and
    significance analysis are unchanged from a single-GPU run.

    Requires Hydra to save a ``config.yaml`` (with ``trainer`` and ``module``
    keys) in the job's output dir: the same contract as ``HydraDDP``.
    Configure it with hydra-zen, e.g. ``strategy=builds(HydraFSDP)`` on a
    ``builds(pl.Trainer, ...)`` config.
    """


class _HydraReattachLauncher(_SubprocessScriptLauncher):
    @property
    def is_interactive_compatible(self) -> bool:
        return True

    def launch(
        self,
        function: Callable[..., R],
        *args: Any,
        trainer: Trainer,
        **kwargs: Any,
    ) -> R:
        """Creates new processes, then calls the given function.

        Parameters
        ----------
        function : Callable[[...], ReturnType]
            A callback function to execute after all processes have been created.
            It is up to the implementation of this function to synchronize the processes, e.g., with barriers.

        *args : Any
            Optional positional arguments to be passed to the given function.

        trainer : pytorch_lightning.Trainer
            Optional reference to the pytorch_lightning.Trainer`.

        **kwargs : Any
            Optional keyword arguments to be passed to the given function.

        Returns
        -------
        ReturnType
        """
        del trainer  # unused
        if not self.cluster_environment.creates_processes_externally:
            # Map PL's per-entry-point impl name to the child-rank mode. A
            # missing branch (validate) must NOT fall through to fit, or the
            # child ranks train while rank 0 validates -> collective hang.
            testing = function.__name__ == "_test_impl"
            predicting = function.__name__ == "_predict_impl"
            validating = function.__name__ == "_validate_impl"
            self._call_children_scripts(
                testing=testing, predicting=predicting, validating=validating
            )
            # Reap child ranks if this (rank 0) process dies, instead of
            # leaving them orphaned holding GPU memory.
            if _launch_process_observer is not None:
                _launch_process_observer(self.procs)
            else:
                _missing_lifecycle_helper(
                    "_launch_process_observer",
                    "the child ranks are not stopped if this rank dies: they "
                    "can keep running, holding their GPU memory",
                )
        # Cap intra-op threads so N ranks don't each spawn cpu_count()
        # thread pools (mirrors the base launcher).
        if _set_num_threads_if_needed is not None:
            _set_num_threads_if_needed(num_processes=self.num_processes)
        else:
            _missing_lifecycle_helper(
                "_set_num_threads_if_needed",
                "each rank's thread pools are not capped: every rank can start "
                "as many threads as the machine has CPUs",
            )

        return function(*args, **kwargs)

    def _call_children_scripts(
        self, testing: bool, predicting: bool, validating: bool = False
    ):
        # bookkeeping of spawned processes
        self._check_can_spawn_children()
        # Track the children like the base class: kill()/signal forwarding
        # iterate self.procs, and the process observer watches it.
        self.procs = []

        # DDP Environment variables (tracked so _teardown clears only these)
        _set_env("MASTER_ADDR", self.cluster_environment.main_address)
        _set_env("MASTER_PORT", str(self.cluster_environment.main_port))
        _set_env("NODE_RANK", str(self.cluster_environment.node_rank()))
        _set_env("LOCAL_RANK", str(self.cluster_environment.local_rank()))
        _set_env("WORLD_SIZE", f"{self.num_processes * self.num_nodes}")

        node_rank = self.cluster_environment.node_rank()
        for local_rank in range(1, self.num_processes):
            proc = _subprocess_call(
                local_rank,
                _global_rank(node_rank, self.num_processes, local_rank),
                testing,
                predicting,
                validating,
            )
            self.procs.append(proc)

            # Stagger rank startup (dataloader contention); tunable
            # via MUSHIN_DDP_LAUNCH_DELAY -- the old random 1-5s per rank
            # compounded into hours across a large multi-GPU sweep.
            sleep(_interrank_delay())
