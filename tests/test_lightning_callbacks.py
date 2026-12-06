# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import math
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch
from pytorch_lightning import Trainer

from mushin.lightning import MetricsCallback
from mushin.testing.lightning import SimpleLightningModule


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize("testing", [True, False])
def test_metrics_callback(testing):
    trainer = Trainer(max_epochs=1, callbacks=[MetricsCallback()])
    module = SimpleLightningModule()

    if testing:
        trainer.test(module)
        metric_files = list(Path(".").glob("**/test_metrics.pt"))
    else:
        trainer.fit(module)
        metric_files = list(Path(".").glob("**/fit_metrics.pt"))

    assert len(metric_files) == 1
    metrics = torch.load(metric_files[0], weights_only=False)
    assert isinstance(metrics, dict)

    if testing:
        assert "test_tensor_metric" in metrics
    else:
        # The fit's file holds its validation rounds: training metrics are
        # not recorded (`test_a_round_records_only_what_it_logged`).
        assert "val_tensor_metric" in metrics
        assert "fit_tensor_metric" not in metrics

    for k, v in metrics.items():
        assert not isinstance(v, torch.Tensor)


def _make_fake_trainer(callback_metrics, sanity_checking=False, is_global_zero=True):
    """Return a minimal fake Trainer-like object for unit testing MetricsCallback."""
    trainer = MagicMock()
    trainer.sanity_checking = sanity_checking
    trainer.callback_metrics = callback_metrics
    trainer.is_global_zero = is_global_zero
    return trainer


def _make_fake_module(current_epoch):
    """Return a minimal fake LightningModule-like object."""
    module = MagicMock()
    module.current_epoch = current_epoch
    return module


@pytest.mark.usefixtures("cleandir")
def test_bug1_metric_series_alignment():
    """BUG 1: a metric absent in epoch 0 must be NaN-padded so all series stay
    the same length and list-index == epoch holds."""
    cb = MetricsCallback()

    # Epoch 0: only val_acc is logged
    trainer0 = _make_fake_trainer({"val_acc": torch.tensor(0.5)})
    cb.on_validation_end(trainer0, _make_fake_module(current_epoch=0))

    # Epoch 1: both val_acc and val_loss are logged
    trainer1 = _make_fake_trainer(
        {"val_acc": torch.tensor(0.6), "val_loss": torch.tensor(0.2)}
    )
    cb.on_validation_end(trainer1, _make_fake_module(current_epoch=1))

    val = cb.val_metrics

    # All series must have the same length == 2 (number of epochs recorded)
    lengths = {k: len(v) for k, v in val.items()}
    assert all(n == 2 for n in lengths.values()), (
        f"Series lengths are not equal — desync detected: {lengths}"
    )

    # epoch axis: must be [0, 1]
    assert val["epoch"] == [0, 1], f"epoch series wrong: {val['epoch']}"

    # val_acc: both values present
    assert val["val_acc"][0] == pytest.approx(0.5)
    assert val["val_acc"][1] == pytest.approx(0.6)

    # val_loss: first entry must be NaN (absent in epoch 0), second 0.2
    assert math.isnan(val["val_loss"][0]), (
        f"val_loss[0] should be NaN (metric absent in epoch 0), got {val['val_loss'][0]}"
    )
    assert val["val_loss"][1] == pytest.approx(0.2)


@pytest.mark.usefixtures("cleandir")
def test_bug2_user_epoch_key_does_not_double_append():
    """BUG 2: if a user logs a metric literally named 'epoch', the callback-owned
    epoch axis must not be double-appended; all series stay equal length == 1."""
    cb = MetricsCallback()

    trainer = _make_fake_trainer(
        {"epoch": torch.tensor(0.0), "val_acc": torch.tensor(0.9)}
    )
    cb.on_validation_end(trainer, _make_fake_module(current_epoch=0))

    val = cb.val_metrics

    # epoch axis must have exactly ONE entry (not two from double-append)
    assert len(val["epoch"]) == 1, (
        f"epoch series has {len(val['epoch'])} entries — double-append detected"
    )

    # All series must be the same length
    lengths = {k: len(v) for k, v in val.items()}
    assert all(n == 1 for n in lengths.values()), (
        f"Series lengths are not equal after user 'epoch' key: {lengths}"
    )


def test_metrics_callback_saves_only_on_global_zero(tmp_path):
    cb = MetricsCallback(save_dir=tmp_path)
    trainer = _make_fake_trainer(
        callback_metrics={"val_acc": torch.tensor(0.5)}, is_global_zero=False
    )
    module = _make_fake_module(current_epoch=0)

    cb.on_validation_end(trainer, module)
    # non-zero rank records in memory but writes NO file (avoids N ranks clobbering)
    assert not (tmp_path / "fit_metrics.pt").exists()
    assert cb.val_metrics["val_acc"] == [0.5]

    trainer0 = _make_fake_trainer(
        callback_metrics={"val_acc": torch.tensor(0.6)}, is_global_zero=True
    )
    cb.on_validation_end(trainer0, _make_fake_module(current_epoch=1))
    assert (tmp_path / "fit_metrics.pt").exists()  # rank 0 writes


def test_metrics_callback_test_end_saves_only_on_global_zero(tmp_path):
    cb = MetricsCallback(save_dir=tmp_path)
    cb.on_test_end(
        _make_fake_trainer(
            callback_metrics={"acc": torch.tensor(1.0)}, is_global_zero=False
        ),
        _make_fake_module(current_epoch=0),
    )
    assert not (tmp_path / "test_metrics.pt").exists()


def test_metrics_callback_standalone_validate_gets_own_file(tmp_path):
    """A standalone trainer.validate() run must write validate_metrics.pt —
    not masquerade as (or append onto) the fit-stage series."""
    from types import SimpleNamespace

    cb = MetricsCallback(save_dir=tmp_path)
    trainer = _make_fake_trainer(callback_metrics={"val_acc": torch.tensor(0.7)})
    trainer.state = SimpleNamespace(fn=SimpleNamespace(value="validate"))

    cb.on_validation_end(trainer, _make_fake_module(current_epoch=0))
    assert (tmp_path / "validate_metrics.pt").exists()
    assert not (tmp_path / "fit_metrics.pt").exists()
    assert cb.validate_metrics["val_acc"] == pytest.approx([0.7])
    assert cb.val_metrics == {}  # the fit series is untouched


@pytest.mark.parametrize("validates", [True, False])
def test_a_fit_without_a_validation_round_says_it_wrote_no_file(tmp_path, validates):
    """The callback records validation rounds: a fit that runs none writes no
    ``fit_`` file, and says so at its end, naming the file; a fit that
    validates writes it and says nothing."""
    import warnings

    cb = MetricsCallback(save_dir=tmp_path)
    trainer = Trainer(
        max_epochs=1,
        limit_train_batches=2,
        limit_val_batches=2 if validates else 0,
        num_sanity_val_steps=0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        callbacks=[cb],
    )
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        trainer.fit(SimpleLightningModule())
    said = [w for w in seen if "ran no validation round" in str(w.message)]
    if validates:
        assert (tmp_path / "fit_metrics.pt").exists()
        assert said == []
    else:
        assert not (tmp_path / "fit_metrics.pt").exists()
        assert len(said) == 1
        assert str(tmp_path / "fit_metrics.pt") in str(said[0].message)


def test_only_rank_zero_says_a_fit_wrote_no_file(tmp_path, recwarn):
    """Every rank runs the callback, and only rank 0 writes: only rank 0 says
    the fit wrote nothing."""
    cb = MetricsCallback(save_dir=tmp_path)
    module = _make_fake_module(current_epoch=0)
    other_rank = _make_fake_trainer({}, is_global_zero=False)
    cb.on_fit_start(other_rank, module)
    cb.on_fit_end(other_rank, module)
    assert not [w for w in recwarn if "ran no validation round" in str(w.message)]


def test_a_second_fit_counts_its_own_rounds(tmp_path):
    """A callback reused for a second fit says the second fit wrote nothing
    when it ran no validation round, though the first one did."""
    cb = MetricsCallback(save_dir=tmp_path)
    module = _make_fake_module(current_epoch=0)
    trainer = _make_fake_trainer({"val_acc": torch.tensor(0.5)})
    cb.on_fit_start(trainer, module)
    cb.on_validation_end(trainer, module)
    cb.on_fit_end(trainer, module)
    cb.on_fit_start(trainer, module)
    with pytest.warns(UserWarning, match="ran no validation round"):
        cb.on_fit_end(trainer, module)


def test_train_metrics_is_deprecated_and_empty():
    """`train_metrics` was never filled; it reads as empty, with a
    DeprecationWarning, for one release."""
    with pytest.warns(DeprecationWarning, match="train_metrics is deprecated") as w:
        assert MetricsCallback().train_metrics == {}
    assert w[0].filename == __file__  # the warning points at the reader


def _deprecated():
    return pytest.warns(DeprecationWarning, match="train_metrics is deprecated")


def test_train_metrics_keeps_working_as_the_attribute_it_was():
    """Deprecated, `train_metrics` still works for a release as the plain
    `defaultdict(list)` attribute it was, warning on each read and write.

    Regression: it became a getter-only property returning a fresh `{}`, so
    assigning it raised AttributeError, `train_metrics["loss"].append(v)`
    raised KeyError, and a write into what it returned was silently lost."""
    cb = MetricsCallback()
    with _deprecated():
        cb.train_metrics["loss"].append(1.0)
    with _deprecated():
        cb.train_metrics["loss"].append(2.0)
    with _deprecated():
        assert cb.train_metrics == {"loss": [1.0, 2.0]}

    mine = {"acc": [0.5]}
    with _deprecated() as w:
        cb.train_metrics = mine
    assert w[0].filename == __file__  # the warning points at the writer
    with _deprecated():
        assert cb.train_metrics is mine
    with _deprecated():
        assert MetricsCallback().train_metrics == {}  # each instance its own


@pytest.mark.parametrize("before_super", [False, True])
def test_a_subclass_that_fills_train_metrics_keeps_working(before_super):
    """A subclass that keeps its training series in `train_metrics`, set in
    its `__init__` before or after `super().__init__()`, still constructs and
    keeps what it writes, warning that the attribute is deprecated."""
    from collections import defaultdict

    class Mine(MetricsCallback):
        def __init__(self):
            if before_super:  # must survive super().__init__()
                self.train_metrics = defaultdict(list, loss=[0.25])
            super().__init__()
            if not before_super:
                self.train_metrics = defaultdict(list, loss=[0.25])

        def on_train_batch_end(self, *args, **kwargs):
            self.train_metrics["loss"].append(0.5)

    with _deprecated():
        cb = Mine()
    with _deprecated():
        cb.on_train_batch_end()
    with _deprecated():
        assert cb.train_metrics == {"loss": [0.25, 0.5]}


# --------------------------------------------------------------------------
# What a round records, on a real fit: what it logged, and nothing else.


class _Logs(SimpleLightningModule):
    """Logs, per epoch: a training metric on_epoch (its epoch) and one
    on_step, a validation metric (its epoch), one only in epoch 0's
    validation, and one of the same value every round."""

    def training_step(self, batch, batch_idx):
        loss = self.loss(batch, self(batch))
        self.log("train_ep", float(self.current_epoch), on_step=False, on_epoch=True)
        self.log("train_step", float(batch_idx), on_step=True, on_epoch=False)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.loss(batch, self(batch))
        self.log("val_ep", float(self.current_epoch))
        if self.current_epoch == 0:
            self.log("only_first", 5.0)
        self.log("same", 1.0)
        return loss

    def test_step(self, batch, batch_idx):
        self.log("test_x", 7.0)

    def test_dataloader(self):
        return self.val_dataloader()


def _trainer(cb, **kwargs):
    return Trainer(
        callbacks=[cb],
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
        limit_train_batches=3,
        limit_val_batches=2,
        limit_test_batches=2,
        **kwargs,
    )


def _nan_safe(series):
    return ["nan" if isinstance(v, float) and math.isnan(v) else v for v in series]


def test_a_round_records_only_what_it_logged(tmp_path):
    """Regression: a fit's rounds held the training metrics too, an epoch
    metric one epoch late (``train_ep`` read ``[nan, 0, 1]`` against epochs
    ``[0, 1, 2]``), and a metric only round 0 logged kept its value in
    rounds 1 and 2. This also pins the Lightning behaviour `_logged` rests
    on, so a release that changes it fails here."""
    cb = MetricsCallback(save_dir=tmp_path)
    module = _Logs()
    trainer = _trainer(cb, max_epochs=3)
    trainer.fit(module)
    fit = torch.load(tmp_path / "fit_metrics.pt")  # torch's defaults
    assert type(fit) is dict
    assert set(fit) == {"epoch", "val_ep", "only_first", "same"}
    assert fit["epoch"] == [0, 1, 2]
    assert fit["val_ep"] == [0.0, 1.0, 2.0]
    assert _nan_safe(fit["only_first"]) == [5.0, "nan", "nan"]
    assert fit["same"] == [1.0, 1.0, 1.0]

    # A test, then a validate, by the same trainer after the fit (at epoch
    # 3, so no `only_first`): each holds its own metrics.
    trainer.test(module)
    assert torch.load(tmp_path / "test_metrics.pt") == {"test_x": [7.0]}
    trainer.validate(module)
    validate = torch.load(tmp_path / "validate_metrics.pt")
    assert validate == {"epoch": [3], "val_ep": [3.0], "same": [1.0]}


def test_rounds_every_other_epoch_hold_no_training_metric(tmp_path):
    """With ``check_val_every_n_epoch=2`` the training metric of the epoch
    before was read (``train_ep: [0.0, 2.0]`` against ``epoch: [1, 3]``)."""
    cb = MetricsCallback(save_dir=tmp_path)
    _trainer(cb, max_epochs=4, check_val_every_n_epoch=2).fit(_Logs())
    fit = torch.load(tmp_path / "fit_metrics.pt")
    assert fit["epoch"] == [1, 3]
    assert fit["val_ep"] == [1.0, 3.0]
    assert "train_ep" not in fit and "train_step" not in fit


def test_a_saved_file_loads_with_torchs_defaults(tmp_path):
    """The file was the in-memory defaultdict, which ``torch.load``'s
    default ``weights_only=True`` refuses (torch 2.6 and later); a
    non-scalar value was a numpy array, refused too."""
    cb = MetricsCallback(save_dir=tmp_path)
    trainer = _make_fake_trainer(
        {"val_acc": torch.tensor(0.5), "per_class": torch.tensor([0.25, 0.75])}
    )
    cb.on_validation_end(trainer, _make_fake_module(current_epoch=0))
    loaded = torch.load(tmp_path / "fit_metrics.pt", weights_only=True)
    assert loaded == {"epoch": [0], "val_acc": [0.5], "per_class": [[0.25, 0.75]]}
