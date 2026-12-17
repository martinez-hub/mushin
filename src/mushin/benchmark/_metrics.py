# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Metric batteries (classification, segmentation, detection, regression, image
quality, audio, retrieval), delegated to torchmetrics.

The detection, image quality, audio and retrieval batteries are deprecated in
0.22 and go in 0.23: each is a few torchmetrics metrics a user can build into a
`Task` in a few lines, and the first three need an extra of their own
(torchvision, pycocotools, lpips, pystoi) that every CI leg installs. Their
public factories warn; the built-in tasks call the private ones below, and
`get_task` warns for those instead, so a `compare(task="audio")` warns once.
"""

from __future__ import annotations

import functools
import threading
import warnings
import weakref
from pathlib import Path
from typing import Any

import torch
import torchmetrics
from torchmetrics import Metric
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassAUROC,
    MulticlassCalibrationError,
    MulticlassF1Score,
    MulticlassJaccardIndex,
    MulticlassPrecision,
    MulticlassRecall,
)
from torchmetrics.regression import (
    MeanAbsoluteError,
    MeanSquaredError,
    PearsonCorrCoef,
    R2Score,
    SpearmanCorrCoef,
)
from torchmetrics.retrieval import (
    RetrievalMAP,
    RetrievalMRR,
    RetrievalNormalizedDCG,
    RetrievalPrecision,
    RetrievalRecall,
)

# The batteries deprecated in 0.22 and removed in 0.23, each with the extra it
# needs (retrieval needs none), which goes with it.
_DEPRECATED_EXTRAS = {
    "detection": "detection",
    "image_quality": "image",
    "audio": "audio",
    "retrieval": None,
}


def battery_deprecation(task: str, *, via_task: bool = False) -> str:
    """The warning for a deprecated battery, used through its factory or,
    with ``via_task``, through the built-in task of its name."""
    if via_task:
        used, other = f"task={task!r}", f"{task}_battery"
    else:
        used, other = f"{task}_battery", f"the built-in {task!r} task"
    extra = _DEPRECATED_EXTRAS[task]
    also = other if extra is None else f"{other} and the `{extra}` extra"
    return (
        f"{used} is deprecated and will be removed in mushin 0.23, as will "
        f"{also}. Build the torchmetrics metrics you want into a "
        "mushin.benchmark.Task and pass it as task=; see 'Bring your own "
        "torchmetrics' in mushin's custom metrics guide."
    )


def _warn_deprecated(task: str) -> None:
    from .._zen import _warn_from_caller

    _warn_from_caller(battery_deprecation(task), DeprecationWarning)


#: What torchmetrics warns, computing a class's ROC curve, when the targets
#: hold no sample of the class or no other: `_DefinedClassAUROC` leaves such
#: a class out of its average, so the zero these say it scores is not used.
_UNDEFINED_ROC = ("No positive samples in targets", "No negative samples in targets")


class _DefinedClassAUROC(MulticlassAUROC):
    """Multiclass one-vs-rest AUROC, macro-averaged over the classes whose
    AUROC is defined: those the targets hold at least one sample of, and at
    least one sample of another class (``ignore_index``'s samples left out).
    NaN when no class is (the targets hold a single class).

    torchmetrics' ``MulticlassAUROC`` scores a class with no positive sample
    0 and averages it in, so a perfect classifier on an eval set missing one
    of three classes scored 0.67, scaled by the share of classes present,
    while the battery's macro f1, precision and recall leave such a class
    out and scored 1.0 (scikit-learn refuses the case). The other classes'
    AUROC is torchmetrics' own."""

    def __init__(self, num_classes: int, ignore_index: int | None = None, **kwargs):
        super().__init__(
            num_classes=num_classes, average=None, ignore_index=ignore_index, **kwargs
        )
        # Each class's samples among the targets, summed across processes.
        self.add_state(
            "class_counts",
            default=torch.zeros(num_classes, dtype=torch.long),
            dist_reduce_fx="sum",
        )

    def update(self, preds: torch.Tensor, target: torch.Tensor) -> None:
        super().update(preds, target)  # validates the target's class ids
        kept = target.reshape(-1)
        if self.ignore_index is not None:
            kept = kept[kept != self.ignore_index]
        self.class_counts += torch.bincount(kept.long(), minlength=self.num_classes)

    def compute(self) -> torch.Tensor:
        with warnings.catch_warnings():
            for message in _UNDEFINED_ROC:
                warnings.filterwarnings("ignore", message=message)
            per_class = super().compute()
        counts = self.class_counts
        defined = (counts > 0) & (counts < counts.sum())
        if not bool(defined.any()):
            return torch.tensor(float("nan"), device=per_class.device)
        return per_class[defined].mean()


def classification_battery(
    num_classes: int, ignore_index: int | None = None
) -> dict[str, Metric]:
    """The standard multiclass classification battery. Every metric leaves
    out the samples whose target is ``ignore_index`` (a void or unlabeled
    class), as it would score the rest alone. ``auroc`` is the one-vs-rest
    AUROC averaged over the classes the targets hold alongside another (a
    class absent from the eval targets has none to rank), as macro ``f1``,
    ``precision`` and ``recall`` leave out a class nothing is of; NaN when
    the targets hold a single class."""
    # Each of the six takes `ignore_index` (AUROC and ECE too, since
    # torchmetrics 0.11, below the >= 1.0 floor). It was once accepted and
    # not applied, with a warning that said AUROC and ECE could not take it.
    kw = {"num_classes": num_classes, "ignore_index": ignore_index}
    return {
        "accuracy": MulticlassAccuracy(average="micro", **kw),
        "f1": MulticlassF1Score(average="macro", **kw),
        "precision": MulticlassPrecision(average="macro", **kw),
        "recall": MulticlassRecall(average="macro", **kw),
        "auroc": _DefinedClassAUROC(**kw),
        "ece": MulticlassCalibrationError(**kw),
    }


def segmentation_battery(
    num_classes: int, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Semantic-segmentation battery over per-pixel class labels. ``dice`` is the
    macro F1 (the Dice coefficient); all metrics are confusion-matrix based, so
    streaming evaluation uses O(C^2) memory."""
    return {
        "miou": MulticlassJaccardIndex(num_classes, ignore_index=ignore_index),
        "dice": MulticlassF1Score(
            num_classes, average="macro", ignore_index=ignore_index
        ),
        "pixel_acc": MulticlassAccuracy(
            num_classes, average="micro", ignore_index=ignore_index
        ),
        "precision": MulticlassPrecision(
            num_classes, average="macro", ignore_index=ignore_index
        ),
        "recall": MulticlassRecall(
            num_classes, average="macro", ignore_index=ignore_index
        ),
    }


def regression_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Scalar-regression battery. ``num_classes``/``ignore_index`` are accepted for
    the uniform task interface but unused. This is a SINGLE-TARGET battery:
    predictions and targets are continuous tensors of shape ``(N,)`` or ``(N, 1)``.
    Multi-output targets ``(N, D>1)`` are not supported here; ``pearson``/
    ``spearman`` are built with ``num_outputs=1`` and raise on ``D>1``; use a custom
    Task with ``num_outputs=D`` for multi-output regression."""
    return {
        "mse": MeanSquaredError(),
        "mae": MeanAbsoluteError(),
        "rmse": MeanSquaredError(squared=False),
        "r2": R2Score(),
        "pearson": PearsonCorrCoef(),
        "spearman": SpearmanCorrCoef(),
    }


def _retrieval_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """What `retrieval_battery` returns, without its warning: the
    built-in ``"retrieval"`` task calls this."""
    return {
        "retrieval_map": RetrievalMAP(),
        "ndcg": RetrievalNormalizedDCG(),
        "mrr": RetrievalMRR(),
        "precision": RetrievalPrecision(),
        "recall": RetrievalRecall(),
    }


def retrieval_update(battery, preds, probs, target):
    """update_fn for the retrieval task: ``target`` is a ``(relevance, indexes)``
    tuple, and every retrieval metric takes ``(preds, relevance, indexes=...)``.

    torchmetrics 1.8.1 and later count a candidate scored 0 or below as not
    retrieved, in average precision, reciprocal rank, precision and recall
    (not in nDCG). A model that scores by cosine similarity, a logit or a
    negative distance then gets, from a ranking it orders correctly, a MAP
    and MRR that are not the ranking's, 0 where every score is negative. So
    the first batch with such a score, for each battery, warns which of its
    metrics it changes."""
    relevance, indexes = target
    for metric in battery.values():
        metric.update(preds, relevance, indexes=indexes)
    changed = [
        name
        for name, metric in battery.items()
        if isinstance(metric, _drops_non_positive()) and id(metric) not in _WARNED
    ]
    if not changed or not bool((preds <= 0).any()):
        return
    for name in changed:
        _WARNED[id(battery[name])] = battery[name]
    warnings.warn(
        f"retrieval: a model scored {int((preds <= 0).sum())} of "
        f"{preds.numel()} candidates in a batch 0 or below. torchmetrics "
        f"{torchmetrics.__version__} (1.8.1 and later) counts such a candidate "
        f"as not retrieved, so in {', '.join(map(repr, changed))} a relevant "
        "candidate scored 0 or below counts for nothing, whatever its rank "
        "(where every score is 0 or below, each is 0). To rank every "
        "candidate, score each above 0 with a map that keeps their order: "
        "`torch.where(s >= 0, 1 + s, 1 / (1 - s))`. `s.exp()` keeps it only "
        "while every score is between about -87 and 88 (in float32): beyond, "
        "it underflows to 0 or overflows to inf, and those scores tie.",
        UserWarning,
        stacklevel=2,
    )


#: The metrics of a battery that has warned of a score of 0 or below, by
#: `id`: a torchmetrics `Metric` hashes its state, which each update
#: changes. Weak, so a battery that is gone frees its entry, and its id with
#: it.
_WARNED: weakref.WeakValueDictionary[int, Metric] = weakref.WeakValueDictionary()


@functools.cache
def _drops_non_positive() -> tuple[type[Metric], ...]:
    """The retrieval metrics that, in the installed torchmetrics, count a
    candidate scored 0 or below as not retrieved (1.8.1 and later, its PR
    #3160). Found by asking each, rather than by version, so a release that
    reverts the change, or a backport of it, is read as it is.

    Ranked as given, the relevant candidate below is second, for an average
    precision, reciprocal rank and precision of 0.5 and a recall of 1. Not
    retrieved, it scores 0 in each."""
    from torchmetrics.functional.retrieval import (
        retrieval_average_precision,
        retrieval_precision,
        retrieval_recall,
        retrieval_reciprocal_rank,
    )

    scores = torch.tensor([1.0, 0.0])
    relevant = torch.tensor([False, True])
    checks = {
        RetrievalMAP: retrieval_average_precision,
        RetrievalMRR: retrieval_reciprocal_rank,
        RetrievalPrecision: retrieval_precision,
        RetrievalRecall: retrieval_recall,
    }
    return tuple(
        cls for cls, metric in checks.items() if float(metric(scores, relevant)) == 0
    )


_MAP_DROP = frozenset({"classes", "map_per_class", "mar_100_per_class"})


def _detection_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """What `detection_battery` returns, without its warning: the
    built-in ``"detection"`` task calls this."""
    try:
        from torchmetrics.detection import (
            CompleteIntersectionOverUnion,
            DistanceIntersectionOverUnion,
            GeneralizedIntersectionOverUnion,
            IntersectionOverUnion,
            MeanAveragePrecision,
        )

        class _DetectionMAP(MeanAveragePrecision):
            """``MeanAveragePrecision`` minus its non-scalar bookkeeping keys
            (``classes``/``*_per_class``), which are not single comparable scores.

            Also normalizes the COCO ``-1.0`` 'not applicable' sentinel (a size
            bucket with no matching ground truth) to ``NaN`` so it is excluded from
            significance. Scoped to mAP/mAR here on purpose: the IoU-variant metrics
            legitimately range into ``-1`` and must not be sentinel-converted."""

            def compute(self):
                out = {}
                for k, v in super().compute().items():
                    if k in _MAP_DROP:
                        continue
                    if (
                        isinstance(v, torch.Tensor)
                        and v.numel() == 1
                        and v.item() == -1.0
                    ):
                        v = torch.tensor(float("nan"))
                    out[k] = v
                return out

        # Build the metrics inside the try: torchvision may be importable while
        # pycocotools is not, in which case MeanAveragePrecision raises a
        # ModuleNotFoundError at *construction* — caught here and reported as the
        # same clear missing-extra error rather than leaking from torchmetrics.
        return {
            "map": _DetectionMAP(box_format="xyxy"),
            "iou": IntersectionOverUnion(),
            "giou": GeneralizedIntersectionOverUnion(),
            "ciou": CompleteIntersectionOverUnion(),
            "diou": DistanceIntersectionOverUnion(),
        }
    except ImportError as e:
        raise ImportError(
            "the detection battery requires the optional detection extra; install "
            "it with `pip install mushin-py[detection]` (torchvision + pycocotools)."
        ) from e


#: Held while `_lpips` builds torchmetrics' LPIPS metric with `_lpips_net`
#: in place of the network class torchmetrics names: one build at a time,
#: so no build puts back another's stand-in as torchmetrics' own class.
_LPIPS_BUILD = threading.Lock()


def _lpips_net(net: str, **kwargs: Any) -> Any:
    """torchmetrics' LPIPS network (``_NoTrainLpips``) for backbone ``net``,
    its linear layers loaded from the weights torchmetrics ships for it
    (``lpips_models/<net>.pth``, beside the module that defines the
    network), as torchmetrics loads them, but read with
    ``weights_only=False``.

    torchmetrics (1.0 to 1.9.0, the newest) ships those weights in torch's
    format from before 1.6, not a zip file, and reads them with
    ``torch.load``'s default, ``weights_only=True`` since torch 2.6. torch
    2.16 refuses that format under ``weights_only=True``
    (``UnpicklingError``), so the metric could not be built at all, and the
    image_quality battery failed with it. The files ship inside torchmetrics,
    so reading them in full trusts nothing its import did not."""
    from torchmetrics.functional.image import lpips

    model = lpips._NoTrainLpips(net=net, pretrained=False, **kwargs)
    weights = Path(lpips.__file__).parent / "lpips_models" / f"{net}.pth"
    state = torch.load(weights, map_location="cpu", weights_only=False)
    model.load_state_dict(state, strict=False)
    return model


def _lpips(**kwargs: Any) -> Metric:
    """torchmetrics' ``LearnedPerceptualImagePatchSimilarity(**kwargs)``,
    with the network `_lpips_net` makes, which torch 2.16 can load, in
    place of the one torchmetrics makes, which it cannot. The metric builds
    the network class its module names (``_NoTrainLpips``), so the build
    names `_lpips_net` there and then puts torchmetrics' class back. Every
    torch builds it this way, so the metric is the same on each: the one
    the tests check against torchmetrics' own (``test_image_quality.py``)."""
    from torchmetrics.image import lpip

    with _LPIPS_BUILD:
        own = lpip._NoTrainLpips
        lpip._NoTrainLpips = _lpips_net
        try:
            return lpip.LearnedPerceptualImagePatchSimilarity(**kwargs)
        finally:
            lpip._NoTrainLpips = own


def _image_quality_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """What `image_quality_battery` returns, without its warning: the
    built-in ``"image_quality"`` task calls this."""
    try:
        from torchmetrics.image import (
            MultiScaleStructuralSimilarityIndexMeasure,
            PeakSignalNoiseRatio,
            StructuralSimilarityIndexMeasure,
        )

        return {
            "ssim": StructuralSimilarityIndexMeasure(data_range=1.0),
            "psnr": PeakSignalNoiseRatio(data_range=1.0),
            "ms_ssim": MultiScaleStructuralSimilarityIndexMeasure(data_range=1.0),
            # From its submodule (`_lpips`), not the top-level
            # ``torchmetrics.image`` namespace: torchmetrics only re-exports it
            # there when its deps (torchvision + lpips) are present, so a clean
            # env without the ``image`` extra would AttributeError rather than
            # reach the construction-time check.
            "lpips": _lpips(normalize=True),
        }
    except ImportError as e:
        raise ImportError(
            "the image_quality battery requires the optional image extra; install "
            "it with `pip install mushin-py[image]` (torchvision + lpips)."
        ) from e


def _audio_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """What `audio_battery` returns, without its warning: the
    built-in ``"audio"`` task calls this."""
    try:
        from torchmetrics.audio import (
            ScaleInvariantSignalDistortionRatio,
            ScaleInvariantSignalNoiseRatio,
        )
        from torchmetrics.audio.stoi import ShortTimeObjectiveIntelligibility

        return {
            "si_sdr": ScaleInvariantSignalDistortionRatio(),
            "si_snr": ScaleInvariantSignalNoiseRatio(),
            "stoi": ShortTimeObjectiveIntelligibility(fs=16000),
        }
    except ImportError as e:
        raise ImportError(
            "the audio battery requires the optional audio extra; install it with "
            "`pip install mushin-py[audio]` (pystoi)."
        ) from e


def retrieval_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Information-retrieval battery over grouped (per-query) predictions.
    ``num_classes``/``ignore_index`` are accepted for the uniform interface but
    unused. Batches must yield ``y = (relevance, indexes)``; see
    ``retrieval_update``. ``relevance`` must be BINARY (0/1) for ``retrieval_map``/
    ``mrr``/``precision``/``recall`` (they raise on graded values); only ``ndcg``
    accepts graded relevance. For graded judgments, use a custom Task with just the
    graded-capable metrics (e.g. ``RetrievalNormalizedDCG``).

    Score every candidate above 0, by a map that keeps their order such as
    ``torch.where(s >= 0, 1 + s, 1 / (1 - s))`` (``s.exp()`` keeps it only
    between about -87 and 88 in float32, where it neither underflows to 0
    nor overflows): torchmetrics 1.8.1 and later count a candidate scored 0
    or below as not retrieved in ``retrieval_map``, ``mrr``, ``precision``
    and ``recall``, and ``compare`` warns when a model's scores include one.
    With no cutoff,
    ``precision`` and ``recall`` count every candidate scored above 0 as
    retrieved.

    Deprecated since 0.22 and removed in 0.23, with the built-in ``"retrieval"``
    task: build the torchmetrics metrics you want into a `Task` instead.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    _warn_deprecated("retrieval")
    return _retrieval_battery(num_classes, ignore_index)


def detection_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """The bounding-box detection battery: mean-average-precision plus the IoU
    variants, every scalar output surfaced as its own metric. ``num_classes`` and
    ``ignore_index`` are accepted for the uniform task interface but unused (mAP
    infers classes from the labels). Requires the optional ``detection`` extra.

    Deprecated since 0.22 and removed in 0.23, with the built-in ``"detection"``
    task and the ``detection`` extra: build the torchmetrics metrics you want
    into a `Task` instead.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    _warn_deprecated("detection")
    return _detection_battery(num_classes, ignore_index)


def image_quality_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Paired image-quality battery (generated vs reference image). Requires the
    optional ``image`` extra (LPIPS pulls in torchvision + lpips). ``num_classes``/
    ``ignore_index`` are accepted for the uniform interface but unused. Images are
    ``(N, C, H, W)``; ``data_range=1.0`` assumes inputs in ``[0, 1]`` and
    ``LearnedPerceptualImagePatchSimilarity(normalize=True)`` accepts that range.
    Note ``ms_ssim`` requires ``H, W >= 176`` (torchmetrics' default 5 scales and
    kernel 11 need ``H // 16 > 10``); for smaller images drop ``ms_ssim`` or pass
    a custom ``MultiScaleStructuralSimilarityIndexMeasure`` with fewer
    ``betas``.

    Deprecated since 0.22 and removed in 0.23, with the built-in
    ``"image_quality"`` task and the ``image`` extra: build the torchmetrics
    metrics you want into a `Task` instead.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    _warn_deprecated("image_quality")
    return _image_quality_battery(num_classes, ignore_index)


def audio_battery(
    num_classes: int | None = None, ignore_index: int | None = None
) -> dict[str, Metric]:
    """Speech/audio battery (estimated vs reference waveform). Requires the optional
    ``audio`` extra (STOI needs ``pystoi``). SI-SDR/SI-SNR are core, but the battery
    is all-or-nothing. ``num_classes``/``ignore_index`` are accepted for the uniform
    interface but unused. Waveforms are ``(N, T)``; STOI assumes a 16 kHz sample
    rate (override via a custom Task for other rates).

    PESQ is intentionally omitted: every ``pesq`` release (the latest is 0.0.4,
    2022) is source-only and needs a C compiler to install, so it cannot be
    bundled reliably. With a compiler it builds and runs under NumPy 2; add it
    via a custom Task if needed.

    Deprecated since 0.22 and removed in 0.23, with the built-in ``"audio"``
    task and the ``audio`` extra: build the torchmetrics metrics you want into a
    `Task` instead.

    Warns
    -----
    DeprecationWarning
        On every call.
    """
    _warn_deprecated("audio")
    return _audio_battery(num_classes, ignore_index)
