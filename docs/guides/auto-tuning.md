# Auto-tuning batch size and learning rate

!!! warning "Deprecated"
    `tune_batch_size` and `tune_learning_rate` are deprecated in 0.22 and
    removed in 0.23; each warns when called. Run Lightning's `Tuner` once
    instead, outside the sweep, and set the values it finds in your config, so
    every run of the sweep uses the same ones:

    ```python
    from pytorch_lightning.tuner import Tuner

    tuner = Tuner(trainer)
    # The largest batch that fits; reads and sets a `batch_size` attribute
    # on the module or the datamodule.
    batch_size = tuner.scale_batch_size(module, datamodule=datamodule)
    lr = tuner.lr_find(module, datamodule=datamodule).suggestion()
    print(batch_size, lr)  # put both in the config the sweep runs
    ```

    `scale_batch_size` finds the largest **device** batch on the hardware it
    runs on. To compare runs at one effective batch on any hardware, choose
    the effective batch yourself and set `accumulate_grad_batches` (effective
    batch = device batch x `accumulate_grad_batches` x devices) in the config
    too.

PyTorch Lightning's `Tuner` can find the largest **device** batch that fits
(`scale_batch_size`) and a learning rate (`lr_find`). Used naively they hurt
reproducibility: the largest device batch depends on the GPU, so the same config
gives different results on a 24 GB vs an 80 GB card, and a sweep silently
compares methods at different batch sizes.

mushin adds two opt-in helpers that keep the convenience while protecting
reproducibility. Both **find once, then pin**: they write the found value to a
small sidecar YAML file and, on a later run, read it and skip the search.

## `tune_batch_size`: pin the effective batch

Pin the **effective** batch (`device_batch x accumulate_grad_batches x
num_devices`): the hardware-independent, scientifically meaningful quantity.
Call it before `fit`:

```python
from mushin import tune_batch_size

pin = tune_batch_size(trainer, module, datamodule, effective_batch_size=256)
print(pin.device_batch, pin.accumulate_grad_batches, pin.effective_batch_size)
trainer.fit(module, datamodule=datamodule)
```

The helper finds the largest device batch that fits, then reduces it to the
largest value that **divides the per-device target exactly**, so the realized
effective batch always equals your target on any hardware; there is no drift.
The raw hardware probe (the largest batch that fit) is written to
`<trainer.default_root_dir>/mushin_batch_pin.yaml` (override with `pin_path=`);
commit it to make re-runs deterministic. On a later run the probe is read, the
search is skipped, and `device_batch`/accumulation are re-derived for that run's
`effective_batch_size`/`num_devices`, so the same pin works unchanged on any
number of GPUs that divides `effective_batch_size` (any other number is refused
with a `ValueError`, pin or not). Pass `retune=True` to search again.

Pick a rounder `effective_batch_size` (256/512/1024, each with many divisors) for the best
GPU utilization; a near-prime target may force a small device batch, and the
helper warns when that happens.

Use `num_devices=` if it should not come from the trainer.

## `tune_learning_rate`: record-and-pin the LR finder

```python
from mushin import tune_learning_rate

pin = tune_learning_rate(trainer, module, datamodule)  # sets module.lr
trainer.fit(module, datamodule=datamodule)
```

Learning rate is hardware-independent, so there is no device math; pinning just
makes the stochastic range test skip on re-runs and reuse the exact found value.
The suggestion is written to `<trainer.default_root_dir>/mushin_lr_pin.yaml` and set on
`module.lr` (use `lr_attr=` for a different attribute).

A pin file is read back only as a tuner wrote it: a mapping holding the found
value (`found_max_device_batch`, an integer >= 1; `learning_rate`, a finite
number > 0). Any other file at `pin_path` (one edited by hand into something
else, or not YAML at all) is refused with an error that names it and says to
delete it or pass `retune=True`, before any search runs.

## Caveats

- **Opt-in and explicit.** Both run real training steps and mutate then reset
  trainer/model state: call them deliberately, not on by default.
- **Tune on a single device.** The pinned device batch and recomputed
  accumulation then apply at scale where every rank runs the task (a SLURM
  job of one task per GPU, torchrun); running the finder itself under DDP is
  not orchestrated for you. On one node, `HydraDDP` and `HydraFSDP` start
  the other ranks from the job's config, and those ranks do not run the
  task, so both tuners refuse a Trainer of theirs over more than one device
  with a `ValueError`: set the values the single-device run found (its
  `BatchPin` or `LRPin`) in the multi-device run's config.
- **Give each job of a sweep its own pin.** Without a `pin_path`, the pin goes
  under the trainer's `default_root_dir` (else its `log_dir`, else the working
  directory). In a job of a sweep that is the job's own directory, unless the
  config points `default_root_dir` somewhere else. A directory the sweep's jobs
  share would let distinct configs clobber each other's pins, so inside a job of
  a sweep the helpers refuse a default pin directory outside the job's own and
  ask for an explicit, per-config `pin_path=` (commit it) rather than guess one.
- **A pin in a job's directory belongs to the job's config.** A later run on
  the same `working_dir` reuses the job directories (its job `0` runs in `0/`
  again) whatever its configs are, and a pin found for one config is wrong for
  another: another model's largest batch, another learning rate. So a pin
  written inside the running job's own directory also records the job's config
  (the config fingerprint a resume checks, the same whether or not Hydra saves
  a snapshot of the config; in a Hydra app that `run()` did not launch, a hash
  of the snapshot Hydra saves for the job). A job of another config warns,
  searches again and rewrites the pin; a re-run or resume of the same config
  reuses it. A pin written by mushin 0.21.0 or earlier names no config, so in
  a job's directory it is searched again once, with the same warning. A pin
  outside the job's directory (an explicit `pin_path=` you commit) records no
  config: keeping it in step with the config is yours.
- **Reproducibility is preserved by the pin.** Re-runs reuse the recorded device
  batch regardless of hardware. A pinned batch that no longer fits on smaller
  hardware is a deliberate `retune=True` decision, not a silent change.
