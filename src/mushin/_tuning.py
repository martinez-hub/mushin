# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Opt-in, reproducibility-preserving auto-tuning: find once, then pin.

``tune_batch_size`` and ``tune_learning_rate`` run PyTorch Lightning's ``Tuner``
a single time, record the result to a sidecar YAML file, and apply it. On a
later run the sidecar is read and the (stochastic, real-step) search is skipped,
so the same config yields the same result regardless of hardware.

Both are deprecated in 0.22 and go in 0.23. They wrap Lightning's ``Tuner``,
which a user can run once and put the value it finds in the config, and keeping
a pin in step with the config each job runs costs more than that saves.
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path

from ._extras import require_lightning
from ._zen import _warn_from_caller


def _tuner_deprecation(name: str, finder: str, value: str) -> str:
    return (
        f"mushin.{name} is deprecated and will be removed in mushin 0.23. Run "
        f"Lightning's Tuner(trainer).{finder}(...) once, and set the "
        f"{value} it finds in your config, so every run uses that value."
    )


@dataclass(frozen=True)
class BatchPin:
    """Result of ``tune_batch_size``. The effective batch is always exact."""

    device_batch: int
    accumulate_grad_batches: int
    effective_batch_size: int  # always == the requested value (exact divisor selection)
    num_devices: int


@dataclass(frozen=True)
class LRPin:
    """Result of ``tune_learning_rate``."""

    learning_rate: float


def _default_pin_path(trainer, filename: str) -> Path:
    """Where a tuner keeps its pin when given no ``pin_path``: under the
    trainer's ``default_root_dir``, else its ``log_dir``, else the working
    directory.

    Inside a job of a sweep, that directory may be one every job shares (a
    fixed ``default_root_dir`` in the config), where distinct configs would
    overwrite and silently reuse each other's pins: refused unless it lies
    inside the job's own directory, which a trainer built in the job has by
    default (`run()` runs each job in its own directory)."""
    from ._hydra import job_context

    base = (
        getattr(trainer, "default_root_dir", None)
        or getattr(trainer, "log_dir", None)
        or "."
    )
    job = job_context()
    if job is not None and job.multirun and not _inside_job_dir(base, job):
        raise RuntimeError(
            "auto-tuning: no pin_path given inside a job of a Hydra multirun, "
            f"and the default pin directory {str(base)!r} is not the job's own "
            "directory, so the sweep's jobs may share it: different configs "
            "would overwrite and silently reuse each other's pins. Pass an "
            "explicit per-config pin_path=... (and commit it for "
            "reproducibility), or leave the trainer's default_root_dir to "
            "the job's own directory."
        )
    return Path(base) / filename


def _inside_job_dir(base, job) -> bool:
    """Whether the directory ``base`` (relative to the working directory)
    is the running job's own output directory or lies inside it; False when
    the job's directory cannot be read."""
    try:
        own = Path(job.output_dir).resolve()
    except Exception:  # noqa: BLE001 - unreadable: not known to be its own
        return False
    where = Path(base).resolve()
    return where == own or own in where.parents


# What `_pinned` gives when there is no pin file: a first run, which
# searches. Not None, which a pin can hold (`learning_rate: null`).
_NO_PIN = object()

# The key of a pin that names the config of the job it was tuned in.
_CONFIG_KEY = "config"


def _job_config(pin_path) -> str | None:
    """The identity of the config of the Hydra job whose own directory holds
    ``pin_path``, or None: outside a job, for a pin outside the job's
    directory, or when the job's config cannot be known.

    A job's directory outlives the job: a later run on the same
    ``working_dir`` puts its job ``0`` in the same directory, whatever that
    job's config (another grid, an edited default). A pin there records no
    hardware fact alone but one found for that config (a model's largest
    batch, its learning rate), so it is tied to the config. In a task
    mushin's runner runs, that is the fingerprint a resume checks
    (`mushin._resume._CURRENT_CONFIG`), the same whether or not Hydra saves
    a snapshot; in another Hydra app, the config Hydra saved as the job
    started (``<output_subdir>/config.yaml``). A pin elsewhere (an explicit
    ``pin_path`` the caller commits) is the caller's to keep or retune."""
    import hashlib

    from ._hydra import job_context
    from ._resume import _CURRENT_CONFIG
    from ._sweep_io import SNAPSHOT_CONFIG, snapshot_path

    job = job_context()
    if job is None or not _inside_job_dir(Path(pin_path).parent, job):
        return None
    fingerprint = _CURRENT_CONFIG.get()
    if fingerprint is not None:
        return f"mushin:{fingerprint}"
    try:
        saved = snapshot_path(job.output_dir, SNAPSHOT_CONFIG, job.output_subdir)
    except Exception:  # noqa: BLE001 - unreadable: not known
        return None
    if saved is None:  # hydra.output_subdir=null: no snapshot
        return None
    try:
        return "hydra:" + hashlib.sha256(saved.read_bytes()).hexdigest()[:16]
    except OSError:
        return None


def _unusable_pin(path, what: str) -> ValueError:
    """The error for a pin file no tuner wrote: what is wrong, and how to
    recover."""
    return ValueError(
        f"pin file {path} {what}; delete it or pass retune=True to re-tune."
    )


def _read_pin(path) -> dict | list | None:
    """The pin file's document as plain containers, or None when there is no
    file (a first run, which searches). A file that cannot be read, or holds
    no YAML mapping or list, raises `_unusable_pin`'s ValueError, chained
    from the cause."""
    from omegaconf import OmegaConf

    from ._hydra import YamlReadError, load_yaml

    try:
        config = load_yaml(path)
    except FileNotFoundError:
        return None
    # `load_yaml` raises OSError for a read that fails (a directory, no
    # permission) and YamlReadError for content that is no config: bytes
    # that are not UTF-8, YAML that does not parse, a bare value.
    except (OSError, YamlReadError) as exc:
        raise _unusable_pin(
            path, f"cannot be read as a pin ({type(exc).__name__}: {exc})"
        ) from exc
    # Unresolved: a tuner writes plain values, so an interpolation in a pin is
    # none of its own, and is refused by the caller as a value of the wrong
    # type rather than evaluated.
    return OmegaConf.to_container(config, resolve=False)


def _pinned(path, key: str, config: str | None = None):
    """The value the pin file at ``path`` records under ``key``, or `_NO_PIN`
    when there is no file. A file that is not a mapping holding ``key``
    raises `_unusable_pin`'s ValueError, as an unreadable one does
    (`_read_pin`); the caller checks the value itself.

    With ``config`` (`_job_config`), a pin that was not found for that
    config is `_NO_PIN` too, with a warning: one another config wrote in a
    job directory a later run reused, or one that names no config (written
    by mushin 0.21.0 or earlier), which cannot be told apart from it. The
    search then runs again and the pin is rewritten for this config. A file
    with no ``key`` is still refused first: it is no tuner's pin, so it is
    not the tuner's to overwrite."""
    pin = _read_pin(path)
    if pin is None:
        return _NO_PIN
    if not isinstance(pin, dict) or key not in pin:
        raise _unusable_pin(path, f"is missing {key!r}")
    if config is not None and pin.get(_CONFIG_KEY) != config:
        found_for = (
            "names no config, so it may have been tuned for another"
            if _CONFIG_KEY not in pin
            else "was tuned for another config"
        )
        warnings.warn(
            f"auto-tuning: the pin {str(path)!r} in this job's directory "
            f"{found_for} (a later run reuses a job's directory, whatever its "
            "config): searching again for this job's config, and pinning that.",
            UserWarning,
            stacklevel=3,
        )
        return _NO_PIN
    return pin[key]


def _pin_record(key: str, value, config: str | None) -> dict:
    """What a pin file holds: the value, and the config it was found for
    when the pin is a job's (`_job_config`)."""
    return {key: value} if config is None else {key: value, _CONFIG_KEY: config}


def _positive_finite(value) -> float | None:
    """``value`` as a float when it is a number (not a bool, which YAML's
    ``true`` gives) that is finite and > 0, else None. A string is not a
    number here, though float() would read one: a tuner writes numbers."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    try:
        number = float(value)
    except OverflowError:  # an int too large for a float
        return None
    return number if math.isfinite(number) and number > 0 else None


def _write_pin(path, mapping: dict) -> None:
    from omegaconf import OmegaConf

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(OmegaConf.create(dict(mapping)), p)


def _set_attr(target, name: str, value) -> None:
    """Set ``name`` on ``target``, also updating ``.hparams`` if it contains the key.

    ``pytorch_lightning.utilities.parsing.lightning_setattr`` requires a
    ``_trainer`` attribute (it is designed for attached modules); this helper
    provides the same hparams-awareness for standalone objects, used by
    ``tune_batch_size`` and ``tune_learning_rate`` when applying the
    found value before training begins.
    """
    setattr(target, name, value)
    hparams = getattr(target, "hparams", None)
    if isinstance(hparams, dict) and name in hparams:
        hparams[name] = value


def _has_attr(target, name: str) -> bool:
    """True if ``target`` exposes ``name`` directly or via a ``.hparams`` mapping.

    A datamodule that stores the batch size only through ``save_hyperparameters()``
    has no direct attribute, so a plain ``hasattr`` would miss it and the value
    would be applied to the wrong object.
    """
    if hasattr(target, name):
        return True
    hparams = getattr(target, "hparams", None)
    return isinstance(hparams, dict) and name in hparams


def _largest_divisor_leq(target: int, cap: int) -> int:
    """Largest ``d`` with ``d`` dividing ``target`` and ``1 <= d <= cap``.

    Used to pick a device batch that divides the per-device target exactly, so the
    realized effective batch equals the requested one with no drift. ``d == 1``
    always divides ``target``, so a value in ``[1, cap]`` always exists. For the
    round batch sizes researchers use (256/512/1024, many divisors) this returns a
    value at or just below ``cap``; only pathological (near-prime) targets fall far.
    """
    d = min(int(target), int(cap))
    while target % d != 0:
        d -= 1
    return d


def _refuse_ranks_from_config(trainer, tuner: str, sets: str) -> None:
    """Raise where ``trainer``'s stages start their other ranks from the
    job's config (`launchers._starts_ranks_from_config`): a tuner sets its
    values on the objects it is given, which only rank 0 trains, and before
    anything is searched, read or pinned. The other ranks would train with
    their config's values: a batch of another size or a different number
    of steps leaves the ranks' collectives unmatched (a hang until the
    strategy's ``timeout``), and a learning rate of their own trains apart
    with no error."""
    from .lightning.launchers import _starts_ranks_from_config

    if _starts_ranks_from_config(trainer):
        raise ValueError(
            f"{tuner} sets {sets} on the objects it is given, which only rank 0 "
            "trains here: on one node, HydraDDP and HydraFSDP start the other "
            "ranks from the job's config, and those ranks do not run the task. "
            "Tune with a Trainer on a single device (devices=1), then set the "
            "values it finds in the config of the multi-device run."
        )


def tune_batch_size(
    trainer,
    module,
    datamodule=None,
    *,
    effective_batch_size: int,
    pin_path=None,
    num_devices: int | None = None,
    batch_arg: str = "batch_size",
    retune: bool = False,
    **scale_kwargs,
) -> BatchPin:
    """Pin the effective batch; find the largest fitting device batch, set accumulation.

    Deprecated since 0.22 and removed in 0.23: run Lightning's
    ``Tuner(trainer).scale_batch_size(...)`` once and set the batch size it
    finds in your config.

    Runs ``Tuner.scale_batch_size`` once to find the largest device batch that
    fits (``found_max``), then chooses ``device_batch`` = the largest divisor of
    ``effective_batch_size / num_devices`` that is ``<= found_max`` and sets
    ``trainer.accumulate_grad_batches`` accordingly. Because ``device_batch``
    divides the per-device target exactly, the realized effective batch always
    equals ``effective_batch_size`` on any hardware: no drift.

    ``found_max`` (the raw hardware probe) is written to ``pin_path``; a later run
    reads it and skips the search, re-deriving ``device_batch``/accumulation for
    that run's ``effective_batch_size``/``num_devices``. ``retune=True`` forces a
    fresh search.

    Parameters
    ----------
    effective_batch_size : int
        The pinned, hardware-independent quantity
        ``device_batch * accumulate_grad_batches * num_devices``. Must be
        divisible by ``num_devices``.
    pin_path : str, Path, or None
        Sidecar YAML storing ``found_max_device_batch``. Defaults to
        ``<trainer.default_root_dir>/mushin_batch_pin.yaml``. Inside a job of
        a sweep the default must lie in the job's own directory (a trainer
        built in the job has it there); one the jobs may share is refused,
        and an explicit ``pin_path`` is required. A pin inside the running
        job's own directory also records the job's config, and is reused
        only by a job of that config: a later run reuses the job's
        directory whatever its config.
    num_devices : int or None
        Defaults to ``trainer.num_devices * trainer.num_nodes``.
    batch_arg : str
        Attribute on the module (or datamodule) the tuner scales and this helper
        sets; forwarded to the tuner as ``batch_arg_name``.
    retune : bool
        Ignore any existing pin and search again.
    **scale_kwargs
        Forwarded to ``Tuner.scale_batch_size`` (e.g. ``mode``, ``steps_per_trial``).

    Returns
    -------
    BatchPin

    Raises
    ------
    ValueError
        When the trainer's strategy is ``HydraDDP`` or ``HydraFSDP`` over
        more than one device on one node, whose other ranks are built from
        the job's config and do not run the task (tune on a single device
        and set what it finds in the config); when
        ``effective_batch_size`` or ``num_devices`` is below 1, or
        ``num_devices`` does not divide ``effective_batch_size``; when the
        trainer has a ``GradientAccumulationScheduler`` or
        ``BatchSizeFinder`` callback, which would overwrite what this sets;
        when neither the module nor the datamodule exposes ``batch_arg``;
        and when the file at ``pin_path`` is not a pin a tuner wrote
        (unreadable, not YAML, or not a mapping whose
        ``found_max_device_batch`` is an integer >= 1): that error names it
        and says to delete it or pass ``retune=True``.
    RuntimeError
        When no ``pin_path`` is given inside a job of a sweep and the
        default pin directory is not the job's own; and when
        ``Tuner.scale_batch_size`` finds no batch size >= 1.
    ImportError
        When torch or PyTorch Lightning is not installed: the `lightning`
        extra installs both (``pip install "mushin-py[lightning]"``).

    Warns
    -----
    DeprecationWarning
        On every call.
    UserWarning
        When the pin in the job's own directory was found for another
        config, or names none (one written by mushin 0.21.0 or earlier):
        the search runs again and the pin is rewritten. Also when the
        chosen ``device_batch`` is at most half of what fits, because no
        larger divisor of the per-device target does.
    """
    _warn_from_caller(
        _tuner_deprecation("tune_batch_size", "scale_batch_size", "batch size"),
        DeprecationWarning,
    )
    require_lightning("tune_batch_size")
    from pytorch_lightning.callbacks import (
        BatchSizeFinder,
        GradientAccumulationScheduler,
    )
    from pytorch_lightning.tuner.tuning import Tuner

    _refuse_ranks_from_config(
        trainer, "tune_batch_size", "the device batch and accumulate_grad_batches"
    )
    if effective_batch_size < 1:
        raise ValueError(
            f"effective_batch_size must be >= 1; got {effective_batch_size}"
        )
    # This helper owns trainer.accumulate_grad_batches for the exact-effective-batch
    # invariant. A GradientAccumulationScheduler overwrites it at epoch start, and a
    # BatchSizeFinder re-runs its own search at fit and overwrites the tuned batch —
    # either silently breaks the pinned/exact result. Reject the combination up front.
    callbacks = getattr(trainer, "callbacks", []) or []
    if any(isinstance(cb, GradientAccumulationScheduler) for cb in callbacks):
        raise ValueError(
            "tune_batch_size sets trainer.accumulate_grad_batches, which a "
            "GradientAccumulationScheduler callback overwrites at epoch start, "
            "breaking the exact effective batch. Remove that callback, or do not "
            "auto-tune the batch size for this run."
        )
    if any(isinstance(cb, BatchSizeFinder) for cb in callbacks):
        raise ValueError(
            "the Trainer already has a Lightning BatchSizeFinder callback, which "
            "would run its own search at fit and overwrite the tuned/pinned batch. "
            "Use tune_batch_size or that callback, not both."
        )
    if num_devices is None:
        per_node = int(getattr(trainer, "num_devices", 1) or 1)
        nodes = int(getattr(trainer, "num_nodes", 1) or 1)
        num_devices = max(1, per_node * nodes)
    if num_devices < 1:
        raise ValueError(f"num_devices must be >= 1; got {num_devices}")
    if effective_batch_size % num_devices != 0:
        raise ValueError(
            f"effective_batch_size={effective_batch_size} must be divisible by "
            f"num_devices={num_devices}; choose an effective batch that divides evenly."
        )
    per_device_total = effective_batch_size // num_devices

    # Validate the batch owner up front so we never write a pin for a call that
    # would then apply the value to a dead attribute.
    module_has = _has_attr(module, batch_arg)
    dm_has = datamodule is not None and _has_attr(datamodule, batch_arg)
    if not module_has and not dm_has:
        raise ValueError(
            f"neither the module nor the datamodule exposes '{batch_arg}', so the "
            "tuned batch size cannot be applied to anything the dataloader reads. "
            f"Expose '{batch_arg}' on your module (or datamodule), or set batch_arg=."
        )

    if pin_path is None:
        pin_path = _default_pin_path(trainer, "mushin_batch_pin.yaml")

    config = _job_config(pin_path)
    pinned = _NO_PIN if retune else _pinned(pin_path, "found_max_device_batch", config)
    if pinned is not _NO_PIN:
        # An integer, as the tuner writes it: int() of a float or a string
        # would truncate 64.5 or accept "64", neither of which a tuner wrote.
        if isinstance(pinned, bool) or not isinstance(pinned, int) or pinned < 1:
            raise _unusable_pin(
                pin_path,
                f"has found_max_device_batch={pinned!r}, not a batch size "
                "(an integer >= 1)",
            )
        found_max = pinned
    else:
        found_max = Tuner(trainer).scale_batch_size(
            module, datamodule=datamodule, batch_arg_name=batch_arg, **scale_kwargs
        )
        if found_max is None or int(found_max) < 1:
            raise RuntimeError(
                "tune_batch_size: Tuner.scale_batch_size returned no usable batch "
                f"size ({found_max}). Check that the model or datamodule exposes the "
                f"'{batch_arg}' attribute, or pass an explicit pin file."
            )
        found_max = int(found_max)
        _write_pin(pin_path, _pin_record("found_max_device_batch", found_max, config))

    device_batch = _largest_divisor_leq(per_device_total, found_max)
    accumulate = per_device_total // device_batch  # exact: device_batch divides target
    # Warn only when a bigger device batch WOULD have fit but no larger divisor of
    # the per-device target was available (wasted headroom). When
    # device_batch == per_device_total the choice is already optimal (accumulate=1).
    if device_batch < per_device_total and device_batch * 2 <= found_max:
        warnings.warn(
            f"tune_batch_size: chosen device_batch={device_batch} is well below the "
            f"{found_max} that fits, because effective_batch_size={effective_batch_size} "
            f"(per-device target {per_device_total}) has no larger divisor that fits. "
            "Pick a rounder effective_batch_size (more divisors) for better GPU use.",
            UserWarning,
            stacklevel=2,
        )

    # Apply to EVERY holder that exposes batch_arg (module and/or datamodule),
    # matching Lightning's lightning_setattr, which writes all holders. Applying to
    # only one would leave a stale value on the object the dataloader actually reads,
    # silently breaking the effective batch.
    if module_has:
        _set_attr(module, batch_arg, device_batch)
    if dm_has:
        _set_attr(datamodule, batch_arg, device_batch)
    trainer.accumulate_grad_batches = accumulate

    return BatchPin(
        device_batch=device_batch,
        accumulate_grad_batches=accumulate,
        effective_batch_size=effective_batch_size,
        num_devices=num_devices,
    )


def tune_learning_rate(
    trainer,
    module,
    datamodule=None,
    *,
    pin_path=None,
    lr_attr: str = "lr",
    retune: bool = False,
    **lr_find_kwargs,
) -> LRPin:
    """Record-and-pin Lightning's LR finder.

    Deprecated since 0.22 and removed in 0.23: run Lightning's
    ``Tuner(trainer).lr_find(...)`` once and set the learning rate it suggests
    in your config.

    Runs ``Tuner.lr_find`` once, writes the suggested learning rate to
    ``pin_path``, and sets ``module.<lr_attr>``. A later call reads the pin and
    skips the (stochastic) range test; ``retune=True`` forces a fresh search.
    Learning rate is hardware-independent, so there is no device math.

    Parameters
    ----------
    pin_path : str, Path, or None
        Sidecar YAML. Defaults to ``<trainer.default_root_dir>/mushin_lr_pin.yaml``,
        which inside a job of a sweep must lie in the job's own directory, as
        for `tune_batch_size`. A pin inside the running job's own directory
        also records the job's config, as for `tune_batch_size`.
    lr_attr : str
        Attribute on the module set to the found learning rate.
    retune : bool
        Ignore any existing pin and search again.
    **lr_find_kwargs
        Forwarded to ``Tuner.lr_find`` (e.g. ``min_lr``, ``max_lr``, ``num_training``).

    Returns
    -------
    LRPin

    Raises
    ------
    ValueError
        When the trainer's strategy is ``HydraDDP`` or ``HydraFSDP`` over
        more than one device on one node, as for `tune_batch_size`; when
        the trainer has a ``LearningRateFinder`` callback, which would
        re-run its range test at fit; when the module does not expose
        ``lr_attr``; and when the file at ``pin_path`` is not a pin a tuner
        wrote (unreadable, not YAML, or not a mapping whose
        ``learning_rate`` is a finite number > 0): that error names it and
        says to delete it or pass ``retune=True``.
    RuntimeError
        When no ``pin_path`` is given inside a job of a sweep and the
        default pin directory is not the job's own; and when
        ``Tuner.lr_find`` gives no suggestion (too few steps for its curve,
        for one).
    ImportError
        When torch or PyTorch Lightning is not installed: the `lightning`
        extra installs both (``pip install "mushin-py[lightning]"``).

    Warns
    -----
    DeprecationWarning
        On every call.
    UserWarning
        When the pin in the job's own directory was found for another
        config, or names none (one written by mushin 0.21.0 or earlier):
        the range test runs again and the pin is rewritten.
    """
    _warn_from_caller(
        _tuner_deprecation("tune_learning_rate", "lr_find", "learning rate"),
        DeprecationWarning,
    )
    require_lightning("tune_learning_rate")
    from pytorch_lightning.callbacks import LearningRateFinder
    from pytorch_lightning.tuner.tuning import Tuner

    _refuse_ranks_from_config(trainer, "tune_learning_rate", "the learning rate")
    # A LearningRateFinder callback re-runs its stochastic range test at fit and moves
    # the model off the tuned/pinned LR, silently breaking reproducibility. Reject it.
    if any(
        isinstance(cb, LearningRateFinder)
        for cb in getattr(trainer, "callbacks", []) or []
    ):
        raise ValueError(
            "the Trainer already has a Lightning LearningRateFinder callback, which "
            "would re-run its range test at fit and move the model off the tuned/"
            "pinned learning rate. Use tune_learning_rate or that callback, not both."
        )

    # Validate the LR owner up front: a misspelled/renamed lr_attr would otherwise
    # have _set_attr create a dead attribute while configure_optimizers keeps reading
    # the old field, so LRPin would report a value that never took effect.
    if not _has_attr(module, lr_attr):
        raise ValueError(
            f"the module does not expose '{lr_attr}', so the tuned learning rate "
            "cannot be applied to anything configure_optimizers reads. Define "
            f"self.{lr_attr} on the module, or pass lr_attr=."
        )

    if pin_path is None:
        pin_path = _default_pin_path(trainer, "mushin_lr_pin.yaml")

    config = _job_config(pin_path)
    pinned = _NO_PIN if retune else _pinned(pin_path, "learning_rate", config)
    if pinned is not _NO_PIN:
        lr = _positive_finite(pinned)
        if lr is None:
            raise _unusable_pin(
                pin_path,
                f"has learning_rate={pinned!r}, not a learning rate (a finite "
                "number > 0)",
            )
    else:
        # update_attr=False: we set the attribute ourselves, uniformly, whether
        # the value came from the finder or a pin.
        finder = Tuner(trainer).lr_find(
            module, datamodule=datamodule, update_attr=False, **lr_find_kwargs
        )
        lr = finder.suggestion() if finder is not None else None
        if lr is None:
            raise RuntimeError(
                "tune_learning_rate: Tuner.lr_find found no learning-rate suggestion. "
                "Widen the range (min_lr/max_lr) or increase num_training."
            )
        lr = float(lr)
        _write_pin(pin_path, _pin_record("learning_rate", lr, config))

    _set_attr(module, lr_attr, lr)
    return LRPin(learning_rate=lr)
