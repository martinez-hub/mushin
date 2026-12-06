# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Opt-in GPU packing: co-locate small sweep jobs on shared devices."""

from __future__ import annotations

import os
import sys

# The CUDA_VISIBLE_DEVICES this process had before its latest pin (None when
# unset), and the device that pin set. A launcher may run a later job in the
# same worker process (joblib's loky backend does, whenever a worker is
# free), where the variable still holds the earlier job's pin: read as an
# allocation, it would hold that one device. These tell such a process from
# a fresh one, and give back the allocation the earlier pin indexed into.
_ALLOCATION: str | None = None
_PINNED: str | None = None

# How many cells mushin's runner has started user code for in this process,
# the running one included (`_cell_started`). An earlier cell's task may
# have started CUDA's driver, which fixes the visible devices and leaves no
# trace a later pin can read (`torch.cuda.is_available()` starts it, and
# `is_initialized()` stays False): a worker joblib reused from an earlier
# sweep in the same Python process, say.
_CELLS_STARTED = 0


def _cell_started() -> None:
    """Count a cell whose user code (``pre_task``, then the task) starts in
    this process. Called by mushin's runner."""
    global _CELLS_STARTED
    _CELLS_STARTED += 1


def pin_gpu_round_robin(num_gpus: int, job_index: int | None = None) -> int:
    """Pin this process to a single GPU (round-robin) via ``CUDA_VISIBLE_DEVICES``.

    Call this at the TOP of your task function, before any CUDA use (importing
    torch is fine; the first CUDA op is not). It maps a job to one physical GPU
    with ``job_index % num_gpus`` and returns that round-robin slot.

    Parameters
    ----------
    num_gpus : int
        Number of physical GPUs to spread jobs across (must be >= 1). If
        ``CUDA_VISIBLE_DEVICES`` is already set (e.g. by SLURM/containers),
        ``num_gpus`` must not exceed the number of devices it exposes.
    job_index : int or None
        The job's index. Defaults to the current Hydra sweep index
        (``HydraConfig.get().job.num``); pass it explicitly outside Hydra.

    Returns
    -------
    int
        The round-robin slot ``job_index % num_gpus``. ``CUDA_VISIBLE_DEVICES``
        is set to the physical device for that slot: the slot number itself or, when an
        allocation is already present, the slot-th entry of that list.

    Raises
    ------
    ValueError
        If ``num_gpus < 1``, or if it exceeds an existing ``CUDA_VISIBLE_DEVICES``
        allocation.
    RuntimeError
        If ``job_index`` is None and no Hydra multirun index is available; if
        CUDA is already initialized in this process (pinning cannot take
        effect); if this process already ran a job pinned to another GPU (a
        worker the launcher reused, which cannot be moved); or if, with torch
        imported, it already ran another cell's task, which may have started
        CUDA's driver. Also if ``CUDA_VISIBLE_DEVICES`` is set but empty: that
        hides every GPU on purpose, and pinning would un-hide one.

    Notes
    -----
    This only maps a job to a device. Running ``num_gpus * jobs_per_gpu`` jobs
    concurrently (so ``jobs_per_gpu`` land on each GPU) is set by your launcher,
    e.g. ``hydra.launcher.n_jobs``. Placement does not change results, only
    scheduling.

    Each job must run in a *fresh* process: once CUDA, or only its driver
    (which ``torch.cuda.is_available()`` starts), is initialized, its visible
    devices are fixed, so a reused worker keeps the first job's GPU. A job that
    a launcher runs in a worker an earlier pinned job used goes ahead only when
    it maps to that same GPU, and raises otherwise rather than silently
    mispin; see the GPU-packing guide (Ray handles fractional-GPU packing
    without this constraint).
    """
    if num_gpus < 1:
        raise ValueError(f"num_gpus must be >= 1; got {num_gpus}")

    if job_index is None:
        from ._hydra import job_context

        # `job.num` is set only by a --multirun sweep's launcher; in a single
        # run (a plain @hydra.main) it stays MISSING although a job is running,
        # and `JobContext.num` is None for both that and no job at all. Either
        # way the user gets this message, not an opaque OmegaConf error.
        job = job_context()
        job_index = None if job is None else job.num
        if job_index is None:
            raise RuntimeError(
                "pin_gpu_round_robin: no Hydra multirun job index (hydra.job.num) "
                "is available; it is set only inside a Hydra --multirun sweep, not "
                "in single-run mode or outside Hydra. Pass job_index=... explicitly."
            )

    global _ALLOCATION, _PINNED

    # The variable as this process's own latest pin left it: an earlier job
    # ran here. Whether that job started CUDA's driver cannot be read back
    # (`is_available()` starts it, and `is_initialized()` stays False), so its
    # visible devices may be fixed: only the same device is safe. Its
    # allocation is the one that pin indexed into.
    current = os.environ.get("CUDA_VISIBLE_DEVICES")
    reused = _PINNED is not None and current == _PINNED

    # Only torch's own CUDA state is checked, and a torch this process never
    # imported cannot have initialized CUDA: so read it from sys.modules
    # rather than import it, which needs no `lightning` extra and costs no
    # import time.
    torch = sys.modules.get("torch")
    if not reused and torch is not None and torch.cuda.is_initialized():
        raise RuntimeError(
            "pin_gpu_round_robin: CUDA is already initialized in this process, "
            "so setting CUDA_VISIBLE_DEVICES now has no effect. Call it at the "
            "top of your task function, before any CUDA use. In a sweep, make "
            "sure each job runs in a fresh worker process, as reused workers keep "
            "the first job's GPU. See the GPU-packing guide."
        )
    if not reused and torch is not None and _CELLS_STARTED > 1:
        raise RuntimeError(
            "pin_gpu_round_robin: this process already ran another cell's task, "
            "with torch imported, and that task may have started CUDA's driver "
            "(torch.cuda.is_available() does), which fixes the visible devices: "
            "setting CUDA_VISIBLE_DEVICES now may have no effect. The launcher "
            "ran this job in a reused worker process (joblib's loky backend "
            "keeps its workers for later jobs, and for later sweeps in the same "
            "Python process). Run each job in a fresh process: the Ray launcher "
            "does (see the GPU-packing guide)."
        )

    slot = job_index % num_gpus

    # Respect an existing allocation: schedulers/containers often restrict this
    # process to a device subset (e.g. "4,5" or GPU UUIDs). Index into that pool
    # instead of overwriting it with a bare ordinal that would escape onto the
    # wrong physical devices. A *present* variable is honored even when empty — an
    # explicit "" hides all GPUs on purpose, so we refuse rather than un-hide one.
    existing = _ALLOCATION if reused else current  # None only if truly unset
    if existing is not None:
        visible = [d for d in existing.split(",") if d != ""]
        if not visible:
            raise RuntimeError(
                "pin_gpu_round_robin: CUDA_VISIBLE_DEVICES is set to an empty "
                "allocation (no GPUs visible); refusing to override it. Unset the "
                "variable to pin by ordinal, or allocate GPUs to this process."
            )
        if num_gpus > len(visible):
            raise ValueError(
                f"num_gpus={num_gpus} exceeds the {len(visible)} device(s) already "
                f"visible via CUDA_VISIBLE_DEVICES={existing!r}"
            )
        device = visible[slot]
    else:
        device = str(slot)

    if reused:
        if device == _PINNED:
            return slot  # the GPU this process is already pinned to
        raise RuntimeError(
            f"pin_gpu_round_robin: this process already ran a job pinned to GPU "
            f"{_PINNED!r}, and this job's slot {slot} is GPU {device!r}. The "
            "launcher ran it in a reused worker process (joblib's loky backend "
            "gives a job to whichever worker is free), and once CUDA or its "
            "driver has started in a process its visible devices are fixed, so "
            "the job cannot move. Run each job in a fresh process: the Ray "
            "launcher does (see the GPU-packing guide)."
        )

    _ALLOCATION, _PINNED = current, device
    os.environ["CUDA_VISIBLE_DEVICES"] = device
    return slot
