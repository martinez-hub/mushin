# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The sweeps of the tests marked `slurm_gpu` (tests/test_slurm_gpu.py: T1
to T3, T6 and T7 of the cluster-validation runbook, on a real cluster's
GPUs), apart from `_slurm_tasks` so the CPU tests' drivers do not import
Lightning.

Its driver (``python -m _slurm_gpu SPEC``, which `_slurm_tasks.Driver` runs
with ``module="_slurm_gpu"``) runs one sweep and prints what ``run()``
returned or raised as `_slurm_tasks.main` does. What it runs is
``spec["kit"]``:

- ``"mode": "train"``: each cell trains `Watched` with `HydraDDP` or
  `HydraFSDP` (``"strategy"``: ``ddp`` or ``fsdp``) on ``"devices"``
  devices of ``"accelerator"`` on each of ``"nodes"`` nodes, then, with
  ``"test"``, tests it in the process group the fit formed. With
  ``spec["local"]`` the cells run in the driver, whose rank 0 starts the
  others (as in an interactive allocation); otherwise each is a job of
  ``spec["slurm"]``, a launcher config of a task per device.
- ``"mode": "pack"``: each cell pins itself to one of ``"gpus"`` GPUs with
  `pin_gpu_round_robin`, the cells run at once on the joblib launcher, and
  each writes the GPU it ran on.

Each rank of a trained cell writes what it saw into the cell's ``ranks/``
folder (`_write`), and a packed cell into ``gpu.json``: the test reads them.
"""

import json
import os
import socket
import sys
import time
from pathlib import Path

import pytorch_lightning as pl
import torch
from hydra_zen import builds, make_config

import mushin
from _ddp_tasks import RankNamedMetricsCallback
from _slurm_tasks import RESULT_PREFIX
from mushin import HydraDDP, HydraFSDP
from mushin.testing.lightning import SimpleLightningModule
from mushin.workflows import MultiRunMetricsWorkflow

# The cell's dir, where each rank writes what it saw. The task sets it before
# its Trainer starts a rank, so the ranks mushin starts inherit it.
SEEN_ENV = "MUSHIN_SLURM_GPU_SEEN"
# What rank 0's task sets each parameter of its module to before the fit,
# which the other ranks' modules (each built anew, with its own random
# weights) do not hold: a rank that trains rank 0's module sees, at its first
# step, the sum `FILLED_SUM` (`Watched.layer`, a Linear(32, 2), holds 66).
FILL = 0.25
FULL_NUMEL = 32 * 2 + 2
FILLED_SUM = FILL * FULL_NUMEL


class Watched(SimpleLightningModule):
    """`SimpleLightningModule`, which writes on each rank, at the end of each
    stage, what the rank ran on (`_write`)."""

    def on_train_start(self):
        # Outside a forward, after the strategy wrapped the module: FSDP
        # holds this rank's shard of the parameters, DDP all of them.
        self._local_numel = sum(
            p.numel() for p in self.trainer.strategy.model.parameters()
        )

    def training_step(self, batch, batch_idx):
        if batch_idx == 0:
            # Inside FSDP's forward, the layer's attributes are its whole
            # parameters (FSDP may unregister them as parameters, so read
            # them by name), before the first step changes them.
            with torch.no_grad():
                weight, bias = self.layer.weight, self.layer.bias
                self._first_sum = float(weight.sum() + bias.sum())
        return super().training_step(batch, batch_idx)

    def on_train_end(self):
        _write(self, "fit", local_numel=self._local_numel, first_sum=self._first_sum)

    def on_test_end(self):
        _write(self, "test")


def _gpu(device: torch.device) -> str | None:
    """The physical GPU of ``device``, by its UUID: the same on every
    process, whatever its ``CUDA_VISIBLE_DEVICES`` numbers it."""
    if device.type != "cuda":
        return None
    return str(torch.cuda.get_device_properties(device).uuid)


def _write(module, stage: str, **more) -> None:
    trainer = module.trainer
    where = os.environ.get(SEEN_ENV)
    if not where:
        return
    dist = torch.distributed
    seen = {
        "rank": trainer.global_rank,
        "local_rank": trainer.local_rank,
        "node_rank": trainer.node_rank,
        "host": socket.gethostname(),
        "world": trainer.world_size,
        "device": str(module.device),
        "gpu": _gpu(module.device),
        "backend": dist.get_backend() if dist.is_initialized() else None,
        "strategy": type(trainer.strategy).__name__,
        "visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        **more,
    }
    folder = Path(where, "ranks")
    folder.mkdir(exist_ok=True)
    (folder / f"{stage}-{trainer.global_rank}.json").write_text(json.dumps(seen))


def _config(kit: dict):
    strategy = {"ddp": HydraDDP, "fsdp": HydraFSDP}[kit["strategy"]]
    trainer = builds(
        pl.Trainer,
        accelerator=kit["accelerator"],
        devices="${devices}",
        num_nodes="${nodes}",
        strategy=builds(strategy),
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=1,
        limit_test_batches=1,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[builds(RankNamedMetricsCallback)],
        # Lightning adds its own callbacks to the list it is given, and
        # Hydra 1.4 hands a target the config's own containers read-only:
        # converted, the list is the Trainer's own.
        hydra_convert="all",
    )
    # HydraDDP and HydraFSDP build each rank they start from the job's saved
    # config, so `trainer` and `module` are config keys, not values given to
    # run(); `devices` and `nodes` are, so a test can ask for a count the
    # job's tasks do not match.
    return make_config(
        trainer=trainer,
        module=builds(Watched),
        devices=kit["devices"],
        nodes=kit["nodes"],
        test=kit["test"],
    )


class Trains(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer, module, seed, test):
        """Fit, then (``test``) test in the process group the fit formed.
        Rank 0 sets its module's parameters to `FILL` first: every rank
        trains rank 0's module only if the strategy shares it."""
        os.environ[SEEN_ENV] = os.getcwd()
        torch.manual_seed(seed)
        # Under SLURM each rank runs this task; on mushin's single-node
        # path, rank 0 alone.
        if int(os.environ.get("SLURM_PROCID", "0")) == 0:
            with torch.no_grad():
                for param in module.parameters():
                    param.fill_(FILL)
        trainer.fit(module)
        out = {"world_size": float(trainer.world_size)}
        if test:
            trainer.test(module)
            out["test"] = float(trainer.callback_metrics["test_number_metric"])
        return out


@mushin.sweep
def packed(seed: int, gpus: int, hold: float):
    """Pin this cell to one of ``gpus`` GPUs, write the GPU it then sees,
    and hold it ``hold`` seconds, so the cells overlap."""
    slot = mushin.pin_gpu_round_robin(num_gpus=gpus)
    started = time.time()
    seen = {
        "slot": slot,
        "visible": os.environ["CUDA_VISIBLE_DEVICES"],
        "gpu": _gpu(torch.device("cuda", 0)),
        "count": torch.cuda.device_count(),
        "host": socket.gethostname(),
        "pid": os.getpid(),
    }
    torch.ones(1, device="cuda").sum().item()  # the GPU takes work
    time.sleep(hold)
    Path("gpu.json").write_text(
        json.dumps({**seen, "started": started, "ended": time.time()})
    )
    return {"slot": float(slot)}


def _values(ds) -> dict:
    return {k: ds[k].values.tolist() for k in ds.data_vars}


def _trained(spec: dict) -> dict:
    kit = spec["kit"]
    wf = Trains(_config(kit))
    launch = (
        {}
        if spec.get("local")
        else {"launcher": "submitit_slurm", "launcher_config": spec["slurm"]}
    )
    wf.run(
        seed=mushin.multirun(spec["seeds"]),
        working_dir=spec["working_dir"],
        **launch,
        **spec.get("run", {}),
    )
    return {"values": _values(wf.to_xarray())}


def _packed(spec: dict) -> dict:
    kit = spec["kit"]
    cells = len(spec["seeds"])
    ds = packed.run(
        seed=mushin.multirun(spec["seeds"]),
        gpus=kit["gpus"],
        hold=kit.get("hold", 10),
        working_dir=spec["working_dir"],
        launcher="joblib",
        # A worker per cell, all at once: a worker that ran a cell is never
        # handed another (`pin_gpu_round_robin` refuses a reused worker).
        overrides=[f"hydra.launcher.n_jobs={cells}"],
        **spec.get("run", {}),
    )
    return {"values": _values(ds)}


def main(spec: dict) -> None:
    started = time.monotonic()
    try:
        if spec["kit"]["mode"] == "pack":
            outcome = _packed(spec)
        else:
            outcome = _trained(spec)
    except Exception as exc:  # noqa: BLE001 - reported to the test, which judges it
        outcome = {"raised": f"{type(exc).__name__}: {exc}"}
    outcome["elapsed"] = round(time.monotonic() - started, 1)
    print(RESULT_PREFIX + json.dumps(outcome, default=str), flush=True)


if __name__ == "__main__":
    # Through the module's own name, so a job unpickles the workflow's task
    # from `_slurm_gpu`, not `__main__`.
    import _slurm_gpu

    _slurm_gpu.main(json.loads(sys.argv[1]))
