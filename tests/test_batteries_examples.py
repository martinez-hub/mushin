# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Tests for the runnable per-battery toys in ``examples/batteries.py``.

Each test calls the corresponding ``run_<task>()`` toy and asserts the returned
object is a ``BenchmarkResult`` carrying the expected metric keys. Toys whose
battery needs an optional extra (detection, image_quality, audio) are guarded
with ``pytest.importorskip`` so they skip cleanly when the extra is absent.

``pythonpath = ["examples"]`` (see pyproject ``[tool.pytest.ini_options]``) makes
``import batteries`` resolve.
"""

import warnings

import batteries
import pytest

from mushin.benchmark import BenchmarkResult


def test_run_walkthrough():
    result = batteries.run_walkthrough()
    assert isinstance(result, BenchmarkResult)
    for name in ["accuracy", "f1", "precision", "recall", "auroc", "ece"]:
        assert name in result.data.data_vars
    # Lock the "reliably significant" property the doc's pasted output depends on:
    # at least one metric must be a real (non-NaN p-value) significant verdict.
    comps = result.comparisons
    sig = comps[comps["significant"]]
    assert not sig.empty, "walkthrough produced no significant comparison"
    assert sig["p_value"].notna().any(), "significant rows have NaN p_value"


def test_run_classification():
    result = batteries.run_classification()
    assert isinstance(result, BenchmarkResult)
    for name in ["accuracy", "f1", "precision", "recall", "auroc", "ece"]:
        assert name in result.data.data_vars


def test_run_segmentation():
    result = batteries.run_segmentation()
    assert isinstance(result, BenchmarkResult)
    for name in ["miou", "dice", "pixel_acc", "precision", "recall"]:
        assert name in result.data.data_vars


def test_run_detection():
    pytest.importorskip("torchvision")
    pytest.importorskip("pycocotools")
    result = batteries.run_detection()
    assert isinstance(result, BenchmarkResult)
    for name in ["map", "map_50", "map_75", "mar_100", "iou", "giou", "ciou", "diou"]:
        assert name in result.data.data_vars


def test_run_regression():
    result = batteries.run_regression()
    assert isinstance(result, BenchmarkResult)
    for name in ["mse", "mae", "rmse", "r2", "pearson", "spearman"]:
        assert name in result.data.data_vars


def test_run_retrieval():
    """The values the batteries guide quotes. Every score is above 0, so they
    are the same under every torchmetrics release: 1.8.1 and later count a
    candidate scored 0 or below as not retrieved, and the toy's reversed
    model, which negated the scores, printed a MAP of 0 there and 0.75 on
    earlier releases."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        result = batteries.run_retrieval()
    assert not [w for w in record if str(w.message).startswith("retrieval:")]
    assert isinstance(result, BenchmarkResult)
    expected = {
        "identity": dict(
            retrieval_map=0.75, ndcg=0.815465, mrr=0.75, precision=1 / 3, recall=1
        ),
        "reversed": dict(
            retrieval_map=5 / 12, ndcg=0.565465, mrr=5 / 12, precision=1 / 3, recall=1
        ),
    }
    for method, values in expected.items():
        for name, value in values.items():
            got = result.data[name].sel({"method": method}).values
            assert got.tolist() == pytest.approx([value] * 3, abs=1e-6), (method, name)


def test_run_image_quality(alexnet_weights):
    pytest.importorskip("torchvision")
    pytest.importorskip("lpips")
    result = batteries.run_image_quality()
    assert isinstance(result, BenchmarkResult)
    for name in ["ssim", "psnr", "ms_ssim", "lpips"]:
        assert name in result.data.data_vars


def test_run_audio():
    pytest.importorskip("pystoi")
    result = batteries.run_audio()
    assert isinstance(result, BenchmarkResult)
    for name in ["si_sdr", "si_snr", "stoi"]:
        assert name in result.data.data_vars
