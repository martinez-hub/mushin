# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The Study class: train-sweep -> compare, plus from_checkpoints eval-only."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from ._load import evaluate_checkpoints
from ._sweep import TrainFn, run_training_sweep

if TYPE_CHECKING:
    # Deferred: keep `import mushin` from pulling in the benchmark subsystem.
    # Safe here because `from __future__ import annotations` (above) means these
    # names are only ever needed at type-check time, never at runtime.
    from mushin.benchmark import BenchmarkResult, Task


def _fresh_working_dir() -> Path:
    """The directory a training Study given no ``working_dir`` runs in:
    where Hydra puts a sweep by default (``multirun/<date>/<time>`` under
    the current directory), resolved, and made on the spot so that a
    second Study started in the same second takes ``<time>-1`` instead of
    sharing it. Chosen here, not by Hydra, so the checkpoints go inside it
    and ``Study.working_dir`` names it: they went to
    ``./study_checkpoints``, shared by every such Study in the directory, so
    one overwrote another's, and ``working_dir`` named the current
    directory, not the sweep's."""
    now = datetime.now()
    day = Path("multirun", now.strftime("%Y-%m-%d")).resolve()
    stamp = now.strftime("%H-%M-%S")
    n = 0
    while True:
        candidate = day / (stamp if n == 0 else f"{stamp}-{n}")
        try:
            candidate.mkdir(parents=True)
        except FileExistsError:
            n += 1
            continue
        return candidate


class Study:
    """Run a method x seed training sweep and compare the trained models.

    Use the constructor for the full motion (train + compare), or
    ``Study.from_checkpoints`` to compare already-trained checkpoints.
    Nothing runs until `run`.

    Parameters
    ----------
    methods : dict[str, callable] or None
        ``{method_name: train_fn}``, where ``train_fn(seed: int)`` trains a
        model, saves it and returns the checkpoint's path (a ``str`` or
        ``os.PathLike``; returning ``None`` raises ``ValueError``). Each
        checkpoint is put at
        ``<working_dir>/study_checkpoints/m<i>__seed<seed>.ckpt`` (``i``
        the method's position): moved there if it was saved under the run's
        own directory (the current directory while ``train_fn`` runs), and
        copied, leaving the original, if it was saved anywhere else, so a
        method may return the same file for every seed (a pretrained
        baseline).
    load_fn : callable
        ``load_fn(path) -> torch.nn.Module``: loads one checkpoint for
        evaluation.
    seeds : Sequence[int] or None
        The seeds to train each method on; required to train.
    data : Iterable
        A re-iterable batch source (e.g. a ``DataLoader``), streamed once per
        model.
    num_classes : int or None
        Required (when ``metrics`` is not provided) only for tasks whose
        battery needs it (``"classification"`` and ``"segmentation"``).
    task : str or Task
        A registered task name or a ``Task`` object, as for `compare`.
    test : str
        Statistical test for the pairwise comparisons, as for `compare`
        (default ``"wilcoxon"``).
    alpha : float
        Significance level for the corrected comparisons.
    correction : str
        Multiple-comparison correction, as for `compare` (default
        ``"holm"``).
    ignore_index : int or None
        Label to exclude from segmentation metrics.
    predict_fn : callable or None
        ``(model, x) -> (preds, probs)``; defaults to the task's.
    metrics : dict[str, torchmetrics.Metric] or None
        Replaces the task's battery, as for `compare`.
    prob_metrics : frozenset[str] or None
        Battery entries fed probabilities, as for `compare`.
    working_dir : str or None
        The directory the training sweep runs in, with the checkpoints in
        its ``study_checkpoints`` subdirectory. ``None`` (the default) runs
        it in a new ``multirun/<date>/<time>`` directory under the current
        directory; after `run` starts training, ``study.working_dir`` names
        the directory, which a resume then takes.
    on_error : str
        ``"raise"`` (the default) or ``"nan"``. Under either, every run of
        the sweep trains, as Hydra's launchers run each job to its end:
        ``"raise"`` then raises the first failed run's error, and ``"nan"``
        records the failures, after which `run` raises
        ``IncompleteSweepError``.
    resume : bool
        Re-run only the runs of the sweep in ``working_dir`` (required) that
        failed or never ran, and reuse the checkpoints of the rest. A change
        to the methods (a method's code, a name, their order, one added or
        removed) re-runs every run, with a warning, as does a change to a
        project file their modules import: the sweep's fingerprint covers
        the methods together, not each one.
    capture_env : bool
        Write a full dependency snapshot alongside each run's provenance.

    Attributes
    ----------
    checkpoints : dict[str, list[str]] or None
        ``{method_name: [path_per_seed]}``: after a training `run`, the paths
        under ``study_checkpoints``; for `from_checkpoints`, the paths given.
    working_dir : str or None
        The directory of the training sweep, resolved, once `run` starts
        training.
    """

    def __init__(
        self,
        methods: dict[str, TrainFn] | None,
        load_fn: Callable[[str], Any],
        seeds: Sequence[int] | None,
        data,
        *,
        num_classes: int | None = None,
        task: str | Task = "classification",
        test: str = "wilcoxon",
        alpha: float = 0.05,
        correction: str = "holm",
        ignore_index: int | None = None,
        predict_fn=None,
        metrics: dict | None = None,
        prob_metrics: frozenset[str] | None = None,
        working_dir: str | None = None,
        on_error: str = "raise",
        resume: bool = False,
        capture_env: bool = False,
    ):
        # `methods` and `seeds` are both None for `from_checkpoints`, which
        # evaluates the checkpoints it is given instead of training. Training
        # needs seeds: `list(seeds)` raises TypeError here for `seeds=None`.
        self._methods = methods
        self._seeds = None if methods is None and seeds is None else list(seeds)
        self._load_fn = load_fn
        self._data = data
        self._num_classes = num_classes
        self._task = task
        self._test = test
        self._alpha = alpha
        self._correction = correction
        self._ignore_index = ignore_index
        self._predict_fn = predict_fn
        self._metrics = metrics
        self._prob_metrics = prob_metrics
        self.working_dir = working_dir
        self._on_error = on_error
        self._resume = resume
        self._capture_env = capture_env
        self.checkpoints: dict[str, list[str]] | None = None

    @classmethod
    def from_checkpoints(
        cls,
        checkpoints: dict[str, Sequence[str]],
        load_fn: Callable[[str], Any],
        data,
        *,
        num_classes: int | None = None,
        task: str | Task = "classification",
        test: str = "wilcoxon",
        alpha: float = 0.05,
        correction: str = "holm",
        ignore_index: int | None = None,
        predict_fn=None,
        metrics: dict | None = None,
        prob_metrics: frozenset[str] | None = None,
    ) -> Study:
        """Build a Study that compares already-trained checkpoints (no training).

        The parameters other than ``checkpoints`` are those of `Study`.

        Parameters
        ----------
        checkpoints : dict[str, Sequence[str]]
            ``{method_name: [path_per_seed]}``; every method needs one path per
            seed. Must not be empty.

        Returns
        -------
        Study
            A study whose `run` evaluates and compares the checkpoints.
        """
        if not checkpoints:
            raise ValueError("checkpoints must not be empty")
        study = cls(
            None,
            load_fn,
            None,
            data,
            num_classes=num_classes,
            task=task,
            test=test,
            alpha=alpha,
            correction=correction,
            ignore_index=ignore_index,
            predict_fn=predict_fn,
            metrics=metrics,
            prob_metrics=prob_metrics,
        )
        study.checkpoints = {m: list(p) for m, p in checkpoints.items()}
        return study

    def run(self) -> BenchmarkResult:
        """Train every method on every seed (unless built by
        `from_checkpoints`), then evaluate and compare the checkpoints.

        The comparison's settings (method names, task, test, correction,
        ``num_classes``) are checked before any training.

        Returns
        -------
        BenchmarkResult
            As `compare` returns, with the ``seed`` coordinate holding the
            seeds trained on.

        Raises
        ------
        IncompleteSweepError
            Under ``on_error="nan"``, when a training run failed; re-run with
            ``resume=True`` and the same ``working_dir``.
        ValueError
            ``resume=True`` without a ``working_dir``; a ``train_fn`` that
            returned no path; a comparison setting `compare` would refuse.
        FileNotFoundError
            A ``train_fn`` that returned a path where there is nothing.
        """
        # Local imports: keep `import mushin` from pulling in the benchmark
        # subsystem (see mushin/study/_load.py for the same pattern).
        from mushin.benchmark._aggregate import check_method_names
        from mushin.benchmark.compare import _prepare

        if self._methods is not None:
            if self._resume and self.working_dir is None:
                # Before any training, and before a directory is chosen: a
                # new one would hold nothing to resume.
                raise ValueError(
                    "`resume=True` requires `working_dir`: the directory of the "
                    "study to resume (`study.working_dir` of the run that failed)."
                )
            # Before any training: `compare` refuses names that would share a
            # `method` label, a typo'd test, correction or task, a missing
            # num_classes or a one-shot `data` too, but only once every method
            # has trained.
            check_method_names(self._methods)
            _prepare(
                self._data,
                self._task,
                num_classes=self._num_classes,
                predict_fn=self._predict_fn,
                metrics=self._metrics,
                prob_metrics=self._prob_metrics,
                test=self._test,
                correction=self._correction,
                ignore_index=self._ignore_index,
            )
            base = (
                _fresh_working_dir()
                if self.working_dir is None
                else Path(self.working_dir).resolve()
            )
            # Set before the sweep, so that after a failed one it names the
            # directory to resume.
            self.working_dir = str(base)
            ckpt_dir = base / "study_checkpoints"
            # `run_training_sweep` raises `IncompleteSweepError` itself (see
            # mushin/study/_sweep.py) when the underlying MultiRunMetricsWorkflow
            # finishes with `is_complete` False (recorded failures under
            # `on_error="nan"`), so an incomplete training sweep never reaches
            # `evaluate_checkpoints`/`compare` below.
            self.checkpoints = run_training_sweep(
                self._methods,
                self._seeds,
                ckpt_dir,
                self.working_dir,
                on_error=self._on_error,
                resume=self._resume,
                capture_env=self._capture_env,
            )
        if self.checkpoints is None:
            raise RuntimeError(
                "no checkpoints to evaluate; provide `methods` or use "
                "Study.from_checkpoints(...)"
            )
        result = evaluate_checkpoints(
            self.checkpoints,
            self._load_fn,
            self._data,
            self._task,
            self._num_classes,
            self._test,
            self._alpha,
            ignore_index=self._ignore_index,
            predict_fn=self._predict_fn,
            metrics=self._metrics,
            prob_metrics=self._prob_metrics,
            correction=self._correction,
        )
        if self._seeds is not None:
            result.data = result.data.assign_coords(seed=list(self._seeds))
        return result
