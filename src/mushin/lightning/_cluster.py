# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Helpers for multi-node training on SLURM/Elastic clusters."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pytorch_lightning import seed_everything


def submitit_slurm_config(
    *,
    nodes: int,
    gpus_per_node: int,
    cpus_per_task: int = 1,
    partition: str | None = None,
    timeout_min: int = 60,
    mem_gb: int | None = None,
    **extra: Any,
) -> dict[str, Any]:
    """Build a ``hydra-submitit-launcher`` SLURM config for multi-node DDP.

    ``tasks_per_node`` is derived as ``gpus_per_node`` so the two can never desync
    (DDP needs one SLURM task per GPU). Returns a plain dict. Pass it to
    ``run(launcher="submitit_slurm", launcher_config=...)`` (see the multi-node
    guide); it submits nothing. Extra keyword args (e.g. ``account``, ``qos``,
    ``constraint``) pass through verbatim, including preemption knobs such as
    ``signal_delay_s`` (grace signal before the kill, time to checkpoint) and
    ``additional_parameters={"requeue": True}`` for SLURM auto-requeue.
    """
    if int(nodes) < 1 or int(gpus_per_node) < 1:
        raise ValueError(
            f"`nodes` and `gpus_per_node` must be >= 1; got nodes={nodes}, "
            f"gpus_per_node={gpus_per_node}"
        )
    if "tasks_per_node" in extra:
        raise ValueError(
            "`tasks_per_node` is derived from `gpus_per_node` (one DDP task per "
            "GPU) and must not be overridden: that desync is the footgun this "
            "helper exists to prevent."
        )
    cfg: dict[str, Any] = {
        "nodes": int(nodes),
        "gpus_per_node": int(gpus_per_node),
        "tasks_per_node": int(gpus_per_node),  # one DDP rank per GPU
        "cpus_per_task": int(cpus_per_task),
        "timeout_min": int(timeout_min),
    }
    if partition is not None:
        cfg["partition"] = partition
    if mem_gb is not None:
        cfg["mem_gb"] = int(mem_gb)
    cfg.update(extra)
    return cfg


#: Where a process's global rank comes from, in the order they are read.
#: The first is the global rank HydraDDP or HydraFSDP gives a rank it starts
#: (`launchers.CHILD_RANK_ENV`; not imported, as `launchers` imports this
#: module): such a rank inherits every other one of these from rank 0, so
#: one of them would give it rank 0's rank (an interactive SLURM shell's
#: ``SLURM_PROCID=0``, a local task's id).
_RANK_VARIABLES = (
    "MUSHIN_PL_CHILD_RANK",
    "RANK",
    "SLURM_PROCID",
    "LOCAL_RANK",
    "SUBMITIT_LOCAL_GLOBALID",
)

#: Set by `seed_everything_per_rank`, to its call (JSON: ``base``, ``seed``,
#: ``workers``). HydraDDP and HydraFSDP hand it to each rank they start while
#: the seed the call set is still this process's (`launchers._subprocess_call`),
#: and that rank makes the same call with its own rank before it builds its
#: Trainer (`_pl_main.main`): such a rank does not run the task, so a call in
#: the task would otherwise seed rank 0 alone, and the other ranks would take
#: rank 0's seed from the ``PL_GLOBAL_SEED`` they inherit.
SEED_PER_RANK_ENV = "MUSHIN_SEED_PER_RANK"


def _rank_from_env() -> int:
    """The global rank, from the first of these that is set, else 0:
    ``MUSHIN_PL_CHILD_RANK`` (a rank HydraDDP or HydraFSDP started on one
    node, which inherits the rest from rank 0), ``RANK`` (torchrun/external
    launchers), ``SLURM_PROCID``, ``LOCAL_RANK``, then
    ``SUBMITIT_LOCAL_GLOBALID``, the only one a task of a ``submitit_local``
    job of several sets (#371). That id comes last because any process a
    task starts inherits it.

    Raises ValueError when the variable that decides is not an integer >= 0
    (an empty one included): a launcher that exports a malformed rank is
    misconfigured, and reading past it to the next variable would give ranks
    on different nodes the same ``LOCAL_RANK``, so the same seed, with no
    word. Lightning refuses such a value too (``import pytorch_lightning``
    reads ``RANK``, ``LOCAL_RANK`` and ``SLURM_PROCID``)."""
    for name in _RANK_VARIABLES:
        raw = os.environ.get(name)
        if raw is None:
            continue
        try:
            rank = int(raw)
        except ValueError:
            rank = -1
        if rank < 0:
            raise ValueError(
                f"{name}={raw!r} is not an integer rank: seed_everything_per_rank "
                f"takes the global rank from the first of {', '.join(_RANK_VARIABLES)} "
                f"that is set. Set {name} to this process's rank (an integer >= 0), "
                "or unset it."
            )
        return rank
    return 0


def seed_everything_per_rank(base: int, workers: bool = True) -> int:
    """Seed each process with ``base + global_rank`` so a multi-GPU/-node run is as
    reproducible as a single-GPU run (each rank gets a distinct but deterministic
    seed). Reads the global rank from the first of ``MUSHIN_PL_CHILD_RANK`` (a
    rank HydraDDP or HydraFSDP started on one node), ``RANK``,
    ``SLURM_PROCID``, ``LOCAL_RANK`` and ``SUBMITIT_LOCAL_GLOBALID`` (a task
    of a ``submitit_local`` job of several) that is set, defaulting to 0.
    Returns the seed used, and records it in ``mushin_seed.json`` (rank 0) or
    ``mushin_seed_rank<rank>.json`` in the working directory.

    Call it in the task, or where every rank runs (a callback's ``setup``).
    On one node, HydraDDP and HydraFSDP start the other ranks from the job's
    config, and they do not run the task: a stage that starts them while
    this call's seed holds has each make the same call with its own rank.

    Lightning seeds the ``DistributedSampler`` it injects with the seed in
    ``PL_GLOBAL_SEED``, which this sets to ``base + global_rank``, and the
    ranks must share that sampler's seed to split one shuffle of the data
    between them. HydraDDP and HydraFSDP give it ``base`` while this call's
    seed holds. Under another strategy, each rank shuffles by its own seed,
    so an epoch gives some examples to two ranks and others to none: pass
    ``use_distributed_sampler=False`` to the Trainer and a
    ``DistributedSampler(dataset, seed=base)`` to the DataLoader.

    Raises
    ------
    ValueError
        When the rank variable that decides is not an integer >= 0 (an empty
        one included), before anything is seeded.

    Warns
    -----
    UserWarning
        When the seed cannot be recorded (a read-only working directory, say):
        training goes on, but the run's artifacts then do not hold its seed.
    """
    rank = _rank_from_env()
    seed = int(base) + rank
    seed_everything(seed, workers=workers)
    os.environ[SEED_PER_RANK_ENV] = json.dumps(
        {"base": int(base), "seed": seed, "workers": bool(workers)}
    )
    # Persist the effective seed: if it lives only in-process, the exact run
    # can never be re-seeded identically from its artifacts. A write that
    # fails warns and lets training go on: losing the record is worth a
    # warning, not the run. Rank in the filename so DDP ranks sharing a dir
    # don't clobber rank 0's record.
    path = Path("mushin_seed.json" if rank == 0 else f"mushin_seed_rank{rank}.json")
    try:
        path.write_text(json.dumps({"seed": seed, "rank": rank}), encoding="utf-8")
    except OSError as exc:
        from .._console import warn_best_effort

        warn_best_effort(
            f"seed_everything_per_rank: could not record seed {seed} (rank "
            f"{rank}) in {path.absolute()} ({type(exc).__name__}: {exc}); "
            "training goes on, but this run's artifacts do not hold its seed: "
            "note it to re-seed the run.",
            stacklevel=2,
        )
    return seed
