# Packing small jobs onto GPUs

When you sweep (Hydra `--multirun`) over **small** models that each fit
comfortably on one GPU, the default is **one job per GPU**: a model using ~10%
of a device still occupies the whole thing, wasting most of the cluster. Packing
runs **several small jobs per GPU** to use each device's full potential.

mushin does not assign GPUs; placement is decided by your **launcher** and by
Lightning/torch inside each job. So packing is a launcher/environment recipe.

!!! tip "Which tool: `pin_gpu_round_robin` or Ray?"
    - **`pin_gpu_round_robin`** (built in, no extra dependency): when your jobs are
      small and you just want to *spread* them one-per-GPU round-robin. Lightweight,
      but you size `jobs_per_gpu` yourself and an overpacked GPU OOMs.
    - **Ray:** when you want *true fractional-GPU sharing* with memory-aware
      scheduling (many jobs time-slicing a device). This is an **opt-in launcher
      plugin**, not a mushin dependency: `pip install hydra-ray-launcher` and pass
      `hydra/launcher=ray` (see [below](#ray-true-fractional-gpu-sharing-recommended-for-heavier-sharing)).
      mushin deliberately does not vendor Ray; it plugs in through Hydra like any
      other launcher.

## joblib launcher: `pin_gpu_round_robin`

Pin each job to one GPU round-robin, and run more jobs concurrently than you have
GPUs. Use a launcher that runs **each job in its own parallel process**: joblib
(below) or Ray. The default/basic launcher runs a sweep serially in one process,
so packing does not apply: the second job would hit already-initialized CUDA and
`pin_gpu_round_robin` raises. `pin_gpu_round_robin` sets `CUDA_VISIBLE_DEVICES` from the Hydra job index;
call it at the **top** of your task function, before any CUDA use:

```python
from mushin import pin_gpu_round_robin


def task(cfg):
    pin_gpu_round_robin(num_gpus=4)  # this job -> GPU (job_num % 4)
    # ... build the Trainer(devices=1, accelerator="gpu") and train ...
```

The joblib launcher is a separate Hydra plugin; install it first:

```bash
pip install hydra-joblib-launcher
```

Then run the sweep with the joblib launcher and enough concurrency to place
`jobs_per_gpu` jobs on each GPU (here 4 GPUs x 3 jobs/GPU = 12 concurrent):

```bash
python train.py --multirun \
    hydra/launcher=joblib hydra.launcher.n_jobs=12 \
    model=a,b,c,d,e,f,g,h,i,j,k,l
```

`pin_gpu_round_robin` only maps a job to a device; the concurrency
(`n_jobs = num_gpus * jobs_per_gpu`) is your launcher setting.

**Each job must run in a fresh process.** Pinning works by setting
`CUDA_VISIBLE_DEVICES` *before* CUDA starts in the process; once CUDA, or only
its driver (which `torch.cuda.is_available()` starts), has started, the
process's visible devices are fixed. joblib's loky backend does not promise a
fresh process per job. It gives each job to whichever worker is free, so a
worker whose job has ended takes the next one waiting, and it keeps its workers
for five idle minutes, for later sweeps in the same Python process (a notebook
re-running a cell, a script with two sweeps). In a worker that already ran a
job, `pin_gpu_round_robin` goes ahead only when the new job maps to the GPU that
worker's earlier pin chose. It **raises** otherwise, and when, with torch
imported, the worker ran another cell's task that pinned nothing, rather than
silently leave the job on the wrong GPU. So, with joblib:

- keep `n_jobs` at least the number of cells, so that each cell starts in a
  worker of its own: a cell then reaches a used worker only when another ended
  before it started (one that failed early, or one shorter than the workers'
  start-up), and fails with that error if its GPU differs;
- run the sweep in a Python process of its own (a script), or, in a notebook,
  stop loky's workers before it:

```python
from joblib.externals.loky import get_reusable_executor

get_reusable_executor().shutdown(wait=True, kill_workers=True)
```

For robust packing without these constraints, prefer Ray (below), which runs
each GPU job in a fresh worker process and can share a GPU fractionally.

If `CUDA_VISIBLE_DEVICES` is **already set** (e.g. SLURM or a container restricts
you to devices `4,5`), the helper indexes into that allocation (slot 0 → `4`,
slot 1 → `5`) instead of overwriting it, so packed jobs stay on their assigned
devices. `num_gpus` must not exceed the size of that allocation.

## A sweep inside one SLURM allocation

On a cluster, the same recipe packs a sweep into one allocation instead of a
SLURM job per cell (the [SLURM guide](slurm.md) covers that one, and its
[`cells_per_job`](slurm.md#many-small-cells) runs several cells in each job,
one after another in one process, so `pin_gpu_round_robin` does not suit it).
Request the GPUs once and run the sweep's script on the allocated node:

```bash
sbatch --nodes=1 --gpus-per-node=4 --cpus-per-task=16 --time=08:00:00 --wrap "python sweep.py"
```

(or interactively, in
`srun --nodes=1 --gpus-per-node=4 --cpus-per-task=16 --time=08:00:00 --pty bash`;
`--nodes=1` keeps the four GPUs on the node the script runs on), where
`sweep.py` runs a sweep of up to 8 cells with `launcher="joblib"` and
`launcher_config={"n_jobs": 8}`, and its task calls
`pin_gpu_round_robin(num_gpus=4)` first. Where SLURM sets `CUDA_VISIBLE_DEVICES`
to the allocation's GPUs (check with `echo $CUDA_VISIBLE_DEVICES` in the job),
the helper indexes into it. The fresh-process rules above still hold: keep
`n_jobs` at least the number of cells and run `sweep.py` in a process of its own
(as `sbatch --wrap` does), or use Ray.

## Ray: true fractional-GPU sharing (recommended for heavier sharing)

`hydra-ray-launcher` supports fractional GPUs natively: no mushin code needed.
Install the plugin first:

```bash
pip install hydra-ray-launcher
```

```bash
python train.py --multirun hydra/launcher=ray \
    +hydra.launcher.ray.remote.num_gpus=0.25   # 4 jobs share one GPU
```

The `+` adds the key: the plugin's `remote` options start empty, and Hydra
refuses to override a key that is not there yet ("Could not override ... To
append to your config use +").

Ray schedules the fractions for you; use it when you want many jobs truly
time-slicing a device rather than each pinned to a whole one.

## MPS and MIG

- **NVIDIA MPS** (Multi-Process Service, unrelated to Apple's MPS/Metal
  backend) improves compute overlap when several
  small processes share a GPU; start `nvidia-cuda-mps-control -d` before the
  sweep. Combine with the round-robin pinning above.
- **MIG** (A100/H100) partitions one physical GPU into isolated instances that
  appear as devices. Export the slice UUIDs as the visible pool
  (`CUDA_VISIBLE_DEVICES=MIG-<uuid-a>,MIG-<uuid-b>,...`) and `pin_gpu_round_robin`
  will round-robin across them like any other allocation.

## Caveats

- **Memory / compute contention:** co-located jobs share the device's memory and
  compute. Tune `jobs_per_gpu` down if you hit OOM.
- **Single-GPU-per-job only:** packing is for sweeps where each job uses one GPU.
  It is mutually exclusive with a job that itself claims multiple GPUs
  (`HydraDDP`, FSDP).
- **Reproducibility:** packing changes only *scheduling*, not results: a packed
  sweep produces the same numbers as one-job-per-GPU.
