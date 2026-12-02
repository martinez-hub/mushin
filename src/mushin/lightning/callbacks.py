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
    """Saves validation and test metrics stored in `trainer.callback_metrics`.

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
    writes no ``fit_`` file (it warns at the end of the fit). Each file maps a
    metric's name to its series, one entry per round, NaN for a round that
    did not log it; the ``fit_`` and ``validate_`` files also hold the epoch
    of each round as ``epoch``. Under DDP only global rank 0 writes.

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

    def _save(self, trainer: Trainer, stored, stage: str) -> None:
        # Under (multi-node) DDP every rank fires this callback; only rank 0 writes
        # so N ranks don't clobber the same file on a shared filesystem.
        if trainer.is_global_zero:
            torch.save(stored, self._get_filename(stage))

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

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule):
        # Make sure PL is not doing its sanity check run
        if trainer.sanity_checking:
            return
        # A standalone `trainer.validate(...)` fires this same hook; route it
        # to its own series/file so it can't masquerade as fit-stage history.
        fn = getattr(getattr(trainer, "state", None), "fn", None)
        stage = "validate" if str(getattr(fn, "value", fn)) == "validate" else "fit"
        stored = self._record(stage, trainer.callback_metrics, pl_module.current_epoch)
        self._save(trainer, stored, stage)

    def on_test_end(self, trainer: Trainer, pl_module: LightningModule):
        self._save(trainer, self._record("test", trainer.callback_metrics), "test")
