# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# Subject to FAR 52.227-11 – Patent Rights – Ownership by the Contractor (May 2014).
# SPDX-License-Identifier: MIT

import warnings
from collections import defaultdict
from pathlib import Path

import torch
from pytorch_lightning import Callback, LightningModule, Trainer

from .._validate import value_check

#: The attribute holding each stage's series, by the stage that names its
#: file (``fit_``, ``validate_``, ``test_``).
_STAGE_SERIES = {
    "fit": "val_metrics",
    "validate": "validate_metrics",
    "test": "test_metrics",
}


def _warn_train_metrics() -> None:
    warnings.warn(
        "MetricsCallback.train_metrics is deprecated and will be removed in "
        "a later release: the callback never fills it, as it records "
        "validation and test rounds only. Keep series of your own in an "
        "attribute of your own.",
        DeprecationWarning,
        stacklevel=3,  # this, the property, its caller
    )


class MetricsCallback(Callback):
    """Saves the metrics each validation and test round logs.

    Parameters
    ----------
    save_dir : str, optional (default=".")

    filename : str, optional (default="metrics.pt")
        The base filename used to store metrics.  For `FITTING` the file is prepended
        with "fit_", for `TESTING` with "test_", and for a standalone
        ``trainer.validate(...)`` run with "validate_".

    Notes
    -----
    The callback records a round when a validation or test round ends: a fit's
    file holds its validation rounds, and a fit that runs no validation round
    writes no ``fit_`` file (it warns at the end of the fit). A round holds the
    metrics logged during it (``self.log`` in ``validation_step``,
    ``on_validation_epoch_end``, ``test_step`` and the like), not those of
    training or of an earlier round or stage: Lightning's
    ``trainer.callback_metrics`` keeps every metric logged so far, and a
    training metric logged ``on_epoch`` holds there the previous epoch's
    value while a fit's validation round runs, as Lightning aggregates the
    epoch after it. To keep training metrics, use a Lightning logger
    (``CSVLogger`` writes them per epoch) or log the quantity in
    ``validation_step``.

    Each file is a plain ``dict`` (``torch.load`` reads it with its
    defaults) mapping a metric's name to its series, one entry per round,
    NaN for a round that did not log it; the ``fit_`` and ``validate_``
    files also hold the epoch of each round as ``epoch``. Under DDP only
    global rank 0 writes.

    Examples
    --------
    >>> from pytorch_lightning import Trainer
    >>> from mushin import MetricsCallback

    >>> metrics_callback = MetricsCallback()
    >>> trainer = Trainer(callbacks=[metrics_callback])
    """

    def __init__(
        self,
        save_dir: Path | str = ".",
        filename: Path | str = "metrics.pt",
    ):
        super().__init__()
        self.save_dir = Path(save_dir)
        self.filename = value_check("filename", filename, type_=(str, Path))
        self.val_metrics = defaultdict(list)
        self.test_metrics = defaultdict(list)
        # Standalone `trainer.validate(...)` rounds — kept apart from the
        # fit-stage validation series so a post-hoc validate neither appends
        # onto nor overwrites `fit_<filename>`.
        self.validate_metrics = defaultdict(list)
        # The rounds each stage has recorded, counted rather than read off the
        # longest series: a round that logs no metric lengthens no series, so
        # a count taken from them lost it, and the series that started later
        # were not backfilled for it.
        self._rounds = dict.fromkeys(_STAGE_SERIES, 0)
        self._fit_rounds_at_start = 0
        # `trainer.callback_metrics` as a round starts: what it holds then
        # was logged before the round (`_logged`).
        self._before: dict | None = None

    @property
    def train_metrics(self) -> dict:
        """Deprecated: the callback never fills it; it records validation and
        test rounds only.

        Until it is removed it works as the plain attribute it was, warning
        on each read and assignment: it starts as an empty
        ``defaultdict(list)``, keeps what is written into it, and takes what
        is assigned to it (a subclass that fills its own series there keeps
        working, before or after ``super().__init__()``)."""
        _warn_train_metrics()
        # setdefault, not a value set in __init__: an assignment made before
        # super().__init__() must not be replaced by an empty one.
        return self.__dict__.setdefault("_train_metrics", defaultdict(list))

    @train_metrics.setter
    def train_metrics(self, value) -> None:
        _warn_train_metrics()
        self.__dict__["_train_metrics"] = value

    def _get_filename(self, stage: str):
        return self.save_dir / f"{stage}_{self.filename}"

    def _record(self, stage: str, metrics, epoch=None):
        """Append one round of metrics to ``stage``'s series, keeping every
        series aligned to the same length (== number of rounds recorded). With
        one validation per epoch (the default) `list index == epoch`; with
        intra-epoch or every-N-epoch validation the saved `epoch` series is
        the authoritative round -> epoch mapping (e.g. `val_check_interval=0.5`
        records `epoch == [0, 0, 1, 1, ...]`). A metric absent this round is
        padded with NaN; a newly-seen metric is backfilled with NaN for prior
        rounds, those that logged nothing included. When `epoch` is given the
        callback owns the `epoch` series, so a user metric literally named
        `epoch` is skipped (it must not collide with the epoch axis). Returns
        the stage's series."""
        stored = getattr(self, _STAGE_SERIES[stage])
        incoming = {}
        if epoch is not None:
            incoming["epoch"] = epoch
        for k, v in metrics.items():
            if epoch is not None and k == "epoch":
                continue  # reserved: the callback owns the epoch axis
            if isinstance(v, torch.Tensor):
                v = v.item() if v.ndim == 0 else v.cpu().numpy()
            incoming[k] = v

        n_rounds = self._rounds[stage]
        for k in set(stored) | set(incoming):
            series = stored[k]
            while len(series) < n_rounds:  # backfill a newly-seen key
                series.append(float("nan"))
            series.append(incoming.get(k, float("nan")))  # value, or NaN if absent
        self._rounds[stage] = n_rounds + 1
        return stored

    def _start_round(self, trainer: Trainer) -> None:
        self._before = dict(trainer.callback_metrics)

    def _logged(self, trainer: Trainer) -> dict:
        """The metrics the round ending now logged: those of
        ``trainer.callback_metrics`` whose value is not the one it held as
        the round started (`_start_round`).

        ``callback_metrics`` keeps every metric logged in the trainer's
        life, so read whole it gave a validation round the training metrics
        too (a step metric's last value, an epoch metric's value from the
        epoch before, which Lightning aggregates only after the epoch's
        validation), a metric of the round before that this one did not log
        (its old value, not NaN), and a test after a fit the fit's. While a
        round runs, Lightning merges into it only that round's results, each
        computed afresh (a new tensor, even for an unchanged value), so a
        value that is still the object it held at the start was logged
        before the round. `tests/test_lightning_callbacks.py` pins this on
        a real fit, so a Lightning release that changes it fails there.
        Without a start seen (a round driven by hand), every metric is the
        round's, as before."""
        before = self._before or {}
        self._before = None
        return {
            k: v for k, v in trainer.callback_metrics.items() if before.get(k) is not v
        }

    @staticmethod
    def _portable(value):
        """A series entry as ``torch.load``'s defaults read it back: a numpy
        array (a non-scalar tensor's value) as a list, a numpy scalar as a
        Python number. ``weights_only=True``, the default since torch 2.6,
        refuses numpy's types, as it refused the defaultdict saved before."""
        if hasattr(value, "tolist"):
            return value.tolist()
        return value

    def _save(self, trainer: Trainer, stored, stage: str) -> None:
        # Under (multi-node) DDP every rank fires this callback; only rank 0 writes
        # so N ranks don't clobber the same file on a shared filesystem.
        if trainer.is_global_zero:
            # A plain dict of lists, not the defaultdict kept in memory.
            plain = {
                k: [self._portable(v) for v in series] for k, series in stored.items()
            }
            torch.save(plain, self._get_filename(stage))

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule):
        self._fit_rounds_at_start = self._rounds["fit"]

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule):
        # A fit whose validation never ran (no val_dataloader, limit_val_batches
        # of 0, check_val_every_n_epoch past max_epochs) recorded nothing: say
        # so where the file would have been written, rather than leave the
        # user to find it missing.
        if self._rounds["fit"] == self._fit_rounds_at_start and trainer.is_global_zero:
            from .._console import warn_best_effort

            warn_best_effort(
                "MetricsCallback: this fit ran no validation round, so it wrote no "
                f"{self._get_filename('fit')}. The callback records when a "
                "validation or test round ends; give the fit a validation loop "
                "(a val_dataloader, limit_val_batches > 0) to record its metrics."
            )

    def on_validation_start(self, trainer: Trainer, pl_module: LightningModule):
        self._start_round(trainer)

    def on_test_start(self, trainer: Trainer, pl_module: LightningModule):
        self._start_round(trainer)

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule):
        # Make sure PL is not doing its sanity check run
        if trainer.sanity_checking:
            self._before = None
            return
        # A standalone `trainer.validate(...)` fires this same hook; route it
        # to its own series/file so it can't masquerade as fit-stage history.
        fn = getattr(getattr(trainer, "state", None), "fn", None)
        stage = "validate" if str(getattr(fn, "value", fn)) == "validate" else "fit"
        stored = self._record(stage, self._logged(trainer), pl_module.current_epoch)
        self._save(trainer, stored, stage)

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule):
        self._save(trainer, self._record("test", self._logged(trainer)), "test")
