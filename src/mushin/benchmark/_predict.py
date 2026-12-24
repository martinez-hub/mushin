# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The default predict steps of the built-in tasks."""

from __future__ import annotations

import torch


def default_classification_predict_fn(
    model: torch.nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a classification model on ``x`` and return ``(preds, probs)``.

    Assumes ``model(x)`` returns class logits of shape ``(N, num_classes)``.
    ``probs`` is the softmax over the last dim; ``preds`` is its argmax.
    """
    logits = model(x)
    probs = torch.softmax(logits, dim=-1)
    preds = probs.argmax(dim=-1)
    return preds, probs


def default_segmentation_predict_fn(
    model: torch.nn.Module, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a segmentation model on ``x`` and return ``(preds, probs)``.

    Assumes ``model(x)`` returns per-pixel logits of shape ``(N, C, H, W)``.
    ``probs`` is the softmax over the channel dim; ``preds`` is its argmax,
    shape ``(N, H, W)``.
    """
    logits = model(x)
    probs = torch.softmax(logits, dim=1)
    preds = probs.argmax(dim=1)
    return preds, probs


def default_passthrough_predict_fn(model: torch.nn.Module, x):
    """Return ``(model(x), None)``: the model's raw output is the prediction and
    there are no probabilities. Used by the regression task, whose metrics take
    the raw output directly against the target."""
    return model(x), None
