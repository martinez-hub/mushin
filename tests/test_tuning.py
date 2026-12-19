# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
from pathlib import Path

import pytest

from mushin._tuning import tune_batch_size, tune_learning_rate


def test_pin_roundtrip(tmp_path):
    from mushin._tuning import _read_pin, _write_pin

    path = tmp_path / "pin.yaml"
    assert _read_pin(path) is None  # absent -> None

    _write_pin(
        path, {"device_batch": 64, "effective_batch_size": 256, "num_devices": 1}
    )
    assert path.exists()
    got = _read_pin(path)
    assert got == {"device_batch": 64, "effective_batch_size": 256, "num_devices": 1}


def test_write_pin_creates_parent_dirs(tmp_path):
    from mushin._tuning import _read_pin, _write_pin

    path = tmp_path / "nested" / "dir" / "pin.yaml"
    _write_pin(path, {"learning_rate": 0.001})
    assert _read_pin(path) == {"learning_rate": 0.001}


def test_default_pin_path_prefers_default_root_dir():
    from types import SimpleNamespace

    from mushin._tuning import _default_pin_path

    trainer = SimpleNamespace(default_root_dir="/tmp/root", log_dir="/tmp/run7")
    assert (
        _default_pin_path(trainer, "mushin_batch_pin.yaml")
        == Path("/tmp/root") / "mushin_batch_pin.yaml"
    )


def test_default_pin_path_falls_back_to_log_dir():
    from types import SimpleNamespace

    from mushin._tuning import _default_pin_path

    trainer = SimpleNamespace(default_root_dir=None, log_dir="/tmp/run7")
    assert _default_pin_path(trainer, "x.yaml") == Path("/tmp/run7") / "x.yaml"


def test_default_pin_path_requires_explicit_in_multirun(monkeypatch):
    from types import SimpleNamespace

    import hydra.core.hydra_config as hc
    from hydra.types import RunMode

    from mushin._tuning import _default_pin_path

    class _FakeHC:
        @staticmethod
        def initialized():
            return True

        @staticmethod
        def get():
            return SimpleNamespace(
                mode=RunMode.MULTIRUN,
                runtime=SimpleNamespace(output_dir="/tmp/sweep/3"),
            )

    monkeypatch.setattr(hc, "HydraConfig", _FakeHC)
    trainer = SimpleNamespace(default_root_dir="/tmp/root", log_dir=None)
    with pytest.raises(RuntimeError, match="multirun"):
        _default_pin_path(trainer, "mushin_batch_pin.yaml")
    # The job's own dir, or one inside it, is no other job's.
    for own in ("/tmp/sweep/3", "/tmp/sweep/3/lightning_logs/version_0"):
        trainer = SimpleNamespace(default_root_dir=own, log_dir=None)
        assert _default_pin_path(trainer, "x.yaml") == Path(own) / "x.yaml"
    # Its sibling, or the sweep root above it, is shared.
    for shared in ("/tmp/sweep/4", "/tmp/sweep", "/tmp/sweep/30"):
        trainer = SimpleNamespace(default_root_dir=shared, log_dir=None)
        with pytest.raises(RuntimeError, match="not the job's own"):
            _default_pin_path(trainer, "x.yaml")


def test_default_pin_path_ok_in_single_run(monkeypatch):
    from types import SimpleNamespace

    import hydra.core.hydra_config as hc
    from hydra.types import RunMode

    from mushin._tuning import _default_pin_path

    class _FakeHC:
        @staticmethod
        def initialized():
            return True

        @staticmethod
        def get():
            return SimpleNamespace(mode=RunMode.RUN)

    monkeypatch.setattr(hc, "HydraConfig", _FakeHC)
    trainer = SimpleNamespace(default_root_dir="/tmp/root", log_dir=None)
    assert _default_pin_path(trainer, "x.yaml") == Path("/tmp/root") / "x.yaml"


def test_batchpin_and_lrpin_are_frozen_dataclasses():
    import dataclasses

    from mushin._tuning import BatchPin, LRPin

    bp = BatchPin(
        device_batch=64,
        accumulate_grad_batches=4,
        effective_batch_size=256,
        num_devices=1,
    )
    lp = LRPin(learning_rate=0.001)
    assert dataclasses.is_dataclass(bp) and dataclasses.is_dataclass(lp)
    assert {f.name for f in dataclasses.fields(bp)} == {
        "device_batch",
        "accumulate_grad_batches",
        "effective_batch_size",
        "num_devices",
    }
    assert not hasattr(bp, "drift")
    with pytest.raises(dataclasses.FrozenInstanceError):
        bp.device_batch = 1


def _make_trainer():
    import pytorch_lightning as pl
    from lightning_fabric.plugins.environments import LightningEnvironment

    # Lightning's own environment, not one it detects: on a host with SLURM
    # installed it warns (a PossibleUserWarning) that `srun` is there but
    # unused, which the tests that fail on any UserWarning took for the
    # tuner's.
    return pl.Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        plugins=[LightningEnvironment()],
    )


class _DM:
    def __init__(self, batch_size=2):
        self.batch_size = batch_size


def _patch_scale(monkeypatch, found_max, counter=None):
    """Patch Tuner.scale_batch_size to return a fixed found_max (no real search)."""
    from pytorch_lightning.tuner.tuning import Tuner

    def fake(self, *a, **k):
        if counter is not None:
            counter["n"] += 1
        return found_max

    monkeypatch.setattr(Tuner, "scale_batch_size", fake)


def test_batch_exact_when_max_meets_target(monkeypatch, tmp_path):
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 512)  # >= per_device_total(256)
    dm = _DM()
    pin = tune_batch_size(
        _make_trainer(),
        object(),
        dm,
        effective_batch_size=256,
        num_devices=1,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert (pin.device_batch, pin.accumulate_grad_batches) == (256, 1)
    assert pin.effective_batch_size == 256
    assert dm.batch_size == 256  # applied to the datamodule


def test_batch_exact_hparams_updated(monkeypatch, tmp_path):
    """tune_batch_size also updates .hparams when batch_size is stored there."""
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 512)

    class DMWithHparams:
        def __init__(self):
            self.batch_size = 2
            self.hparams = {"batch_size": 2}

    dm = DMWithHparams()
    tune_batch_size(
        _make_trainer(),
        object(),
        dm,
        effective_batch_size=256,
        num_devices=1,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert dm.batch_size == 256
    assert dm.hparams["batch_size"] == 256


def test_batch_hparams_only_datamodule_is_target(monkeypatch, tmp_path):
    """A datamodule exposing batch_size ONLY via .hparams (no direct attribute, as
    with save_hyperparameters()) is still the apply target, not skipped for the module."""
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 512)

    class DMHparamsOnly:
        def __init__(self):
            self.hparams = {"batch_size": 2}  # no direct self.batch_size

    class Mod:
        pass

    dm = DMHparamsOnly()
    module = Mod()
    tune_batch_size(
        _make_trainer(),
        module,
        dm,
        effective_batch_size=256,
        num_devices=1,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert dm.hparams["batch_size"] == 256  # applied to the datamodule's hparams
    assert not hasattr(module, "batch_size")  # not misapplied to the module


def test_batch_accumulation_clean_divisor(monkeypatch, tmp_path):
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 64)  # 256/64 == 4 exactly
    trainer = _make_trainer()
    pin = tune_batch_size(
        trainer,
        object(),
        _DM(),
        effective_batch_size=256,
        num_devices=1,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert (pin.device_batch, pin.accumulate_grad_batches) == (64, 4)
    assert pin.effective_batch_size == 256
    assert trainer.accumulate_grad_batches == 4  # applied to the trainer


def test_batch_num_devices_divides_effective(monkeypatch, tmp_path):
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 512)  # per_device_total = 256/4 = 64
    pin = tune_batch_size(
        _make_trainer(),
        object(),
        _DM(),
        effective_batch_size=256,
        num_devices=4,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert pin.device_batch == 64 and pin.accumulate_grad_batches == 1
    assert pin.num_devices == 4 and pin.effective_batch_size == 256


def test_batch_num_devices_multiplies_nodes(monkeypatch, tmp_path):
    """num_devices inference multiplies per-node devices by num_nodes."""
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 512)

    trainer = _make_trainer()
    # Patch num_devices and num_nodes as read-only properties on this trainer instance
    monkeypatch.setattr(type(trainer), "num_devices", property(lambda self: 2))
    monkeypatch.setattr(type(trainer), "num_nodes", property(lambda self: 2))

    pin = tune_batch_size(
        trainer,
        object(),
        _DM(),
        effective_batch_size=8,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    # 2 devices * 2 nodes = 4 total; per_device_total = 8 / 4 = 2
    assert pin.num_devices == 4
    assert pin.device_batch == 2


def test_batch_invalid_inputs(monkeypatch, tmp_path):
    from mushin._tuning import tune_batch_size

    # validation raises before any pin I/O, so the path is never written
    _patch_scale(monkeypatch, 128)
    t, dm, pin = _make_trainer(), _DM(), tmp_path / "p.yaml"
    with pytest.raises(ValueError, match="divisible by num_devices"):
        tune_batch_size(
            t,
            object(),
            dm,
            effective_batch_size=250,
            num_devices=4,
            pin_path=pin,
            retune=True,
        )
    with pytest.raises(ValueError, match="effective_batch_size"):
        tune_batch_size(
            t,
            object(),
            dm,
            effective_batch_size=0,
            num_devices=1,
            pin_path=pin,
            retune=True,
        )


@pytest.mark.parametrize("bad", [None, 0])
def test_batch_unusable_from_tuner_raises(monkeypatch, tmp_path, bad):
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, bad)
    with pytest.raises(RuntimeError, match="no usable batch size"):
        tune_batch_size(
            _make_trainer(),
            object(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=tmp_path / "p.yaml",
            retune=True,
        )


def test_batch_pin_invalid_found_max_raises(tmp_path):
    from mushin._tuning import _write_pin, tune_batch_size

    pin_path = tmp_path / "bad.yaml"
    _write_pin(pin_path, {"found_max_device_batch": 0})
    with pytest.raises(ValueError, match="found_max_device_batch=0, not a batch size"):
        tune_batch_size(
            _make_trainer(),
            object(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=pin_path,
        )


def test_batch_pin_no_owner_raises(tmp_path):
    # Reused pin but neither module nor datamodule exposes batch_arg: applying would
    # create a dead attribute and silently keep the stale batch. Reject instead.
    from mushin._tuning import _write_pin, tune_batch_size

    pin_path = tmp_path / "p.yaml"
    _write_pin(pin_path, {"found_max_device_batch": 8})

    class Bare:
        pass

    with pytest.raises(ValueError, match="neither the module nor the datamodule"):
        tune_batch_size(
            _make_trainer(),
            Bare(),
            None,
            effective_batch_size=8,
            num_devices=1,
            pin_path=pin_path,
        )


def test_lr_rejects_existing_lr_finder(tmp_path):
    # A Lightning LearningRateFinder callback would re-run its range test at fit
    # and move off the pinned LR; reject the combination.
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import LearningRateFinder

    class _M:
        def __init__(self):
            self.lr = 0.1

    trainer = pl.Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[LearningRateFinder()],
    )
    with pytest.raises(ValueError, match="LearningRateFinder"):
        tune_learning_rate(trainer, _M(), None, pin_path=tmp_path / "lr.yaml")


def test_batch_rejects_existing_accumulation_scheduler(monkeypatch, tmp_path):
    # A GradientAccumulationScheduler overwrites trainer.accumulate_grad_batches at
    # epoch start, breaking the exact effective batch. Fail early.
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import GradientAccumulationScheduler

    _patch_scale(monkeypatch, 128)
    trainer = pl.Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[GradientAccumulationScheduler(scheduling={0: 2})],
    )
    with pytest.raises(ValueError, match="GradientAccumulationScheduler"):
        tune_batch_size(
            trainer,
            object(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=tmp_path / "p.yaml",
            retune=True,
        )


def test_batch_rejects_existing_batch_size_finder(monkeypatch, tmp_path):
    # A Lightning BatchSizeFinder would run its own search at fit and overwrite the
    # tuned batch; reject the combination.
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import BatchSizeFinder

    _patch_scale(monkeypatch, 128)
    trainer = pl.Trainer(
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[BatchSizeFinder()],
    )
    with pytest.raises(ValueError, match="BatchSizeFinder"):
        tune_batch_size(
            trainer,
            object(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=tmp_path / "p.yaml",
            retune=True,
        )


def test_batch_applies_to_all_holders_that_expose_batch_arg(monkeypatch, tmp_path):
    """When BOTH module and datamodule expose batch_arg, the tuned value is written
    to BOTH (matching Lightning's lightning_setattr) — not just one — so the object
    the dataloader reads never keeps a stale value."""
    _patch_scale(monkeypatch, 512)

    class _Mod:
        def __init__(self):
            self.batch_size = 1

    module = _Mod()
    dm = _DM(batch_size=2)
    pin = tune_batch_size(
        _make_trainer(),
        module,
        dm,
        effective_batch_size=256,
        num_devices=1,
        pin_path=tmp_path / "p.yaml",
        retune=True,
    )
    assert module.batch_size == pin.device_batch  # module updated
    assert dm.batch_size == pin.device_batch  # datamodule ALSO updated (not stale)


def test_batch_explicit_num_devices_below_one_raises(tmp_path):
    with pytest.raises(ValueError, match="num_devices must be >= 1"):
        tune_batch_size(
            _make_trainer(),
            _DM(),
            effective_batch_size=256,
            num_devices=0,
            pin_path=tmp_path / "p.yaml",
            retune=True,
        )


def test_batch_pin_missing_key_raises(tmp_path):
    from mushin._tuning import _write_pin

    pin_path = tmp_path / "bad.yaml"
    _write_pin(pin_path, {"some_other_key": 4})  # not found_max_device_batch
    with pytest.raises(ValueError, match="missing 'found_max_device_batch'"):
        tune_batch_size(
            _make_trainer(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=pin_path,
        )


def test_batch_no_false_warning_when_headroom_used(monkeypatch, tmp_path):
    """When device_batch fully uses the fit (accumulate>1 but no larger divisor
    fits), do NOT emit the poor-utilization warning if the choice is optimal."""
    import warnings

    _patch_scale(monkeypatch, 64)  # per_device_total 256, divisor 64, accumulate 4
    with warnings.catch_warnings():
        # Any UserWarning fails the test (the tuner's DeprecationWarning is
        # not one).
        warnings.simplefilter("error", UserWarning)
        pin = tune_batch_size(
            _make_trainer(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=tmp_path / "p.yaml",
            retune=True,
        )
    assert (pin.device_batch, pin.accumulate_grad_batches) == (64, 4)


def test_batch_pin_roundtrip_skips_search(monkeypatch, tmp_path):
    from mushin._tuning import tune_batch_size

    counter = {"n": 0}
    _patch_scale(monkeypatch, 128, counter)
    pin_path = tmp_path / "batch.yaml"
    a1 = _make_trainer()
    r1 = tune_batch_size(
        a1, object(), _DM(), effective_batch_size=256, num_devices=1, pin_path=pin_path
    )
    assert counter["n"] == 1 and pin_path.exists()

    a2 = _make_trainer()
    r2 = tune_batch_size(
        a2, object(), _DM(), effective_batch_size=256, num_devices=1, pin_path=pin_path
    )
    assert counter["n"] == 1  # search NOT called again
    assert r2.device_batch == r1.device_batch
    assert a2.accumulate_grad_batches == r1.accumulate_grad_batches  # still applied

    r3 = tune_batch_size(
        _make_trainer(),
        object(),
        _DM(),
        effective_batch_size=256,
        num_devices=1,
        pin_path=pin_path,
        retune=True,
    )
    assert counter["n"] == 2  # retune forces a fresh search
    assert r3.device_batch == 128


class _Mod:
    def __init__(self):
        self.lr = 0.0


class _FakeFinder:
    def __init__(self, value):
        self._value = value

    def suggestion(self):
        return self._value


def _patch_lr_find(monkeypatch, suggestion, counter=None):
    from pytorch_lightning.tuner.tuning import Tuner

    def fake(self, *a, **k):
        if counter is not None:
            counter["n"] += 1
        return _FakeFinder(suggestion)

    monkeypatch.setattr(Tuner, "lr_find", fake)


def _ranks_trainer(strategy: str, devices: int):
    import pytorch_lightning as pl

    from mushin.lightning import HydraDDP, HydraFSDP

    return pl.Trainer(
        accelerator="cpu",
        devices=devices,
        strategy={"HydraDDP": HydraDDP, "HydraFSDP": HydraFSDP}[strategy](),
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )


class _Tunable:
    """What both tuners set: a learning rate and a batch size."""

    def __init__(self):
        self.lr = 0.1
        self.batch_size = 2


@pytest.mark.parametrize("strategy", ["HydraDDP", "HydraFSDP"])
@pytest.mark.parametrize("tuner", ["batch", "lr"])
@pytest.mark.parametrize("pinned", [False, True])
def test_a_tuner_refuses_a_trainer_whose_other_ranks_are_built_from_config(
    monkeypatch, tmp_path, strategy, tuner, pinned
):
    """On one node, HydraDDP and HydraFSDP start the other ranks from the
    job's config, and those ranks do not run the task: a tuner given such a
    Trainer over two devices refuses it, saying what to do, before it
    searches, reads or writes a pin, or sets anything; whether a pin exists
    or not. Over one device it tunes as on any Trainer.

    Regression: found in an audit of the launchers: the tuned values were
    set on rank 0's objects alone, the other rank trained with its config's,
    and the fit hung in a collective until the strategy's ``timeout``."""
    from mushin._tuning import tune_batch_size, tune_learning_rate

    monkeypatch.delenv("LOCAL_RANK", raising=False)  # no external launcher
    _patch_scale(monkeypatch, 128)
    _patch_lr_find(monkeypatch, 0.05)
    pin_path = tmp_path / "pin.yaml"
    if pinned:
        record = (
            "found_max_device_batch: 128" if tuner == "batch" else "learning_rate: 0.5"
        )
        pin_path.write_text(record + "\n", encoding="utf-8")
    before = pin_path.read_bytes() if pinned else None

    def tune(trainer, owner):
        if tuner == "batch":
            return tune_batch_size(
                trainer, owner, None, effective_batch_size=256, pin_path=pin_path
            )
        return tune_learning_rate(trainer, owner, None, pin_path=pin_path)

    trainer, owner = _ranks_trainer(strategy, devices=2), _Tunable()
    accumulate = trainer.accumulate_grad_batches
    with pytest.raises(ValueError, match=r"devices=1.*config of the multi-device"):
        tune(trainer, owner)
    assert (owner.lr, owner.batch_size) == (0.1, 2)
    assert trainer.accumulate_grad_batches == accumulate
    assert (pin_path.read_bytes() if pin_path.exists() else None) == before

    single = _Tunable()
    tune(_ranks_trainer(strategy, devices=1), single)
    assert (single.lr, single.batch_size) != (0.1, 2)


def test_lr_sets_attr_and_writes_pin(monkeypatch, tmp_path):
    from mushin._tuning import tune_learning_rate

    _patch_lr_find(monkeypatch, 0.0123)
    pin_path = tmp_path / "lr.yaml"
    mod = _Mod()
    pin = tune_learning_rate(_make_trainer(), mod, None, pin_path=pin_path)
    assert pin.learning_rate == 0.0123
    assert mod.lr == 0.0123
    assert pin_path.exists()


def test_lr_hparams_updated(monkeypatch, tmp_path):
    """tune_learning_rate also updates .hparams when lr is stored there."""
    from mushin._tuning import tune_learning_rate

    _patch_lr_find(monkeypatch, 0.0456)

    class ModWithHparams:
        def __init__(self):
            self.lr = 0.0
            self.hparams = {"lr": 0.0}

    mod = ModWithHparams()
    pin = tune_learning_rate(_make_trainer(), mod, None, pin_path=tmp_path / "lr.yaml")
    assert mod.lr == 0.0456
    assert mod.hparams["lr"] == 0.0456
    assert pin.learning_rate == 0.0456


def test_lr_pin_roundtrip_skips_search(monkeypatch, tmp_path):
    from mushin._tuning import tune_learning_rate

    counter = {"n": 0}
    _patch_lr_find(monkeypatch, 0.05, counter)
    pin_path = tmp_path / "lr.yaml"
    tune_learning_rate(_make_trainer(), _Mod(), None, pin_path=pin_path)
    assert counter["n"] == 1

    mod2 = _Mod()
    pin2 = tune_learning_rate(_make_trainer(), mod2, None, pin_path=pin_path)
    assert counter["n"] == 1  # search skipped
    assert mod2.lr == 0.05 and pin2.learning_rate == 0.05

    tune_learning_rate(_make_trainer(), _Mod(), None, pin_path=pin_path, retune=True)
    assert counter["n"] == 2  # retune forces a fresh search


def test_lr_custom_attr_name(monkeypatch, tmp_path):
    from mushin._tuning import tune_learning_rate

    _patch_lr_find(monkeypatch, 0.007)

    class M:
        learning_rate = 0.0

    m = M()
    tune_learning_rate(
        _make_trainer(), m, None, pin_path=tmp_path / "lr.yaml", lr_attr="learning_rate"
    )
    assert m.learning_rate == 0.007


def test_lr_none_suggestion_raises(monkeypatch, tmp_path):
    from mushin._tuning import tune_learning_rate

    _patch_lr_find(monkeypatch, None)
    with pytest.raises(RuntimeError, match="no learning-rate suggestion"):
        tune_learning_rate(_make_trainer(), _Mod(), None, pin_path=tmp_path / "lr.yaml")


def test_lr_pin_missing_key_raises(tmp_path):
    from mushin._tuning import _write_pin, tune_learning_rate

    pin_path = tmp_path / "lr.yaml"
    _write_pin(pin_path, {"some_other_key": 0.01})  # no learning_rate key
    with pytest.raises(ValueError, match="missing 'learning_rate'"):
        tune_learning_rate(_make_trainer(), _Mod(), None, pin_path=pin_path)


def test_lr_pin_invalid_learning_rate_raises(tmp_path):
    from mushin._tuning import _write_pin, tune_learning_rate

    pin_path = tmp_path / "lr.yaml"
    _write_pin(pin_path, {"learning_rate": 0.0})
    with pytest.raises(ValueError, match="learning_rate"):
        tune_learning_rate(
            _make_trainer(),
            _Mod(),
            None,
            pin_path=pin_path,
        )


def test_lr_pin_non_finite_learning_rate_raises(tmp_path):
    from mushin._tuning import _write_pin, tune_learning_rate

    pin_path = tmp_path / "lr.yaml"
    _write_pin(pin_path, {"learning_rate": float("inf")})
    with pytest.raises(ValueError, match="learning_rate"):
        tune_learning_rate(_make_trainer(), _Mod(), None, pin_path=pin_path)


def test_lr_missing_owner_raises(tmp_path):
    # lr_attr not present on the module (misspelled/renamed): reject rather than
    # create a dead attribute configure_optimizers never reads.
    from mushin._tuning import tune_learning_rate

    class Bare:
        pass

    with pytest.raises(ValueError, match="does not expose"):
        tune_learning_rate(_make_trainer(), Bare(), None, pin_path=tmp_path / "lr.yaml")


def test_batch_no_pin_written_when_owner_invalid(monkeypatch, tmp_path):
    # A call that fails owner validation must not leave a sidecar behind (deferred
    # write), or a later non-retune run would read an unverified pin.
    from mushin._tuning import tune_batch_size

    _patch_scale(monkeypatch, 128)

    class Bare:
        pass

    pin_path = tmp_path / "p.yaml"
    with pytest.raises(ValueError, match="neither the module nor the datamodule"):
        tune_batch_size(
            _make_trainer(),
            Bare(),
            None,
            effective_batch_size=256,
            num_devices=1,
            pin_path=pin_path,
            retune=True,
        )
    assert not pin_path.exists()


def test_exports():
    import mushin
    from mushin import tune_batch_size, tune_learning_rate

    assert "tune_batch_size" in mushin.__all__
    assert "tune_learning_rate" in mushin.__all__
    assert callable(tune_batch_size) and callable(tune_learning_rate)


@pytest.mark.parametrize(
    "target, cap, expected",
    [
        (128, 100, 64),  # divisors of 128 <=100 -> 64
        (128, 128, 128),  # cap == target -> target itself
        (512, 600, 512),  # cap > target -> target (accumulate would be 1)
        (512, 300, 256),  # largest power-of-two divisor <=300
        (100, 7, 5),  # divisors of 100 <=7 -> 5
        (17, 4, 1),  # prime target, small cap -> 1
        (1, 1, 1),  # degenerate
        (128, 1, 1),  # cap 1 -> 1 divides everything
    ],
)
def test_largest_divisor_leq(target, cap, expected):
    from mushin._tuning import _largest_divisor_leq

    d = _largest_divisor_leq(target, cap)
    assert d == expected
    assert target % d == 0  # it is always an exact divisor
    assert 1 <= d <= cap


class _Owner:
    """Minimal batch-size owner (module or datamodule stand-in)."""

    def __init__(self, batch_size=None):
        if batch_size is not None:
            self.batch_size = batch_size


class _FakeTrainer:
    def __init__(self):
        self.num_devices = 1
        self.num_nodes = 1
        self.default_root_dir = None
        self.accumulate_grad_batches = 1
        self.callbacks = []


@pytest.mark.parametrize(
    "effective, num_devices, found_max",
    [(512, 1, 300), (512, 4, 100), (256, 2, 50), (1024, 8, 33), (128, 1, 128)],
)
def test_batch_effective_is_always_exact(
    monkeypatch, tmp_path, effective, num_devices, found_max
):
    _patch_scale(monkeypatch, found_max=found_max)
    trainer = _FakeTrainer()
    trainer.num_devices = num_devices
    module = _Owner(batch_size=1)
    pin = tune_batch_size(
        trainer,
        module,
        effective_batch_size=effective,
        pin_path=tmp_path / "pin.yaml",
    )
    assert pin.device_batch * pin.accumulate_grad_batches * pin.num_devices == effective
    assert pin.device_batch <= found_max
    # device_batch is the LARGEST divisor of per_device_total that fits under
    # found_max (exact-divisor selection), not merely *some* divisor <= found_max.
    per_device_total = effective // num_devices
    assert per_device_total % pin.device_batch == 0
    assert not any(
        per_device_total % d == 0 and d <= found_max
        for d in range(pin.device_batch + 1, per_device_total + 1)
    )


def test_batch_pin_stores_found_max_and_rederives_on_reuse(monkeypatch, tmp_path):
    _patch_scale(monkeypatch, found_max=200)
    pin_path = tmp_path / "pin.yaml"
    t1 = _FakeTrainer()
    tune_batch_size(
        t1, _Owner(batch_size=1), effective_batch_size=512, pin_path=pin_path
    )

    from mushin._tuning import _read_pin

    stored = _read_pin(pin_path)
    assert stored == {"found_max_device_batch": 200}

    def _boom(self, *a, **k):  # pragma: no cover - must not be called
        raise AssertionError("scale_batch_size must not run on pin reuse")

    from pytorch_lightning.tuner.tuning import Tuner

    monkeypatch.setattr(Tuner, "scale_batch_size", _boom, raising=True)
    t4 = _FakeTrainer()
    t4.num_devices = 4
    m4 = _Owner(batch_size=1)
    pin = tune_batch_size(t4, m4, effective_batch_size=512, pin_path=pin_path)
    assert pin.device_batch == 128  # largest divisor of 128 <= 200
    assert pin.accumulate_grad_batches == 1
    assert pin.effective_batch_size == 512


def test_batch_poor_utilization_warns(monkeypatch, tmp_path):
    _patch_scale(monkeypatch, found_max=64)
    trainer = _FakeTrainer()
    module = _Owner(batch_size=1)
    with pytest.warns(UserWarning, match="below the .* that fits"):
        pin = tune_batch_size(
            trainer, module, effective_batch_size=130, pin_path=tmp_path / "pin.yaml"
        )
    assert pin.effective_batch_size == 130  # still exact


def test_batch_pin_non_numeric_found_max_raises_friendly(tmp_path):
    """A hand-edited pin with a non-numeric value must surface the same
    'delete it or retune' guidance, not a raw int() ValueError."""
    from mushin._tuning import _write_pin, tune_batch_size

    pin_path = tmp_path / "bad.yaml"
    _write_pin(pin_path, {"found_max_device_batch": "banana"})
    with pytest.raises(ValueError, match="retune=True"):
        tune_batch_size(
            _make_trainer(),
            object(),
            _DM(),
            effective_batch_size=256,
            num_devices=1,
            pin_path=pin_path,
        )


def test_default_pin_path_in_a_run_sweep(tmp_path):
    """Inside a job of `run()` (on Hydra 1.3, whose multirun mushin launches
    leaves ``hydra.mode`` None), the trainer's default dir, the job's own,
    is accepted, and a ``default_root_dir`` every job shares is refused.
    Before, 1.3 took no such job for a multirun's and let the jobs share a
    pin, while 1.4 refused the default dir too."""
    import os
    from types import SimpleNamespace

    from mushin import MultiRunMetricsWorkflow, multirun
    from mushin._tuning import _default_pin_path

    shared = str(tmp_path / "shared")
    outcomes = {}

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            own = SimpleNamespace(default_root_dir=os.getcwd(), log_dir=None)
            outcomes[(seed, "own")] = _default_pin_path(own, "x.yaml").parent
            one = SimpleNamespace(default_root_dir=shared, log_dir=None)
            try:
                _default_pin_path(one, "x.yaml")
            except RuntimeError as e:
                outcomes[(seed, "shared")] = str(e)
            return dict(val=float(seed))

    W().run(seed=multirun([0, 1]), working_dir=str(tmp_path / "s"))
    for seed in (0, 1):
        assert outcomes[(seed, "own")].resolve() == (tmp_path / "s" / str(seed))
        assert "not the job's own" in outcomes[(seed, "shared")]
