# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Train several methods across seeds, then compare the trained models.

These are the two steps `mushin.Study` ran for you, written out; `Study` is
deprecated in 0.22 and removed in 0.23.

1. A sweep over ``method`` x ``seed`` whose task trains one model and saves it
   at a path named by its method and seed.
2. `mushin.compare` on the saved models, which is what `Study` and
   `Study.from_checkpoints` called. It gives the same `BenchmarkResult`.

The sweep is an ordinary one, so ``on_error="nan"`` records a failed training
run and ``resume=True`` trains only what is missing, as they did for `Study`;
`run` refuses to compare while a training run is missing, as `Study.run` did.

Run it (CPU, a few seconds, synthetic data)::

    pip install "mushin-py[eval]"
    python examples/train_then_compare.py
"""

from __future__ import annotations

import tempfile
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import mushin
from mushin.benchmark import BenchmarkResult, IncompleteSweepError

NUM_CLASSES = 3
METHODS = {
    "linear": lambda: nn.Linear(4, NUM_CLASSES),
    "mlp": lambda: nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, NUM_CLASSES)),
}


def synthetic_data(seed: int, n: int = 64) -> TensorDataset:
    """Four features; the class counts how many of the first two are positive."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(n, 4, generator=g)
    y = (x[:, 0] > 0).long() + (x[:, 1] > 0).long()
    return TensorDataset(x, y)


def fit(method: str, seed: int, steps: int = 20) -> nn.Module:
    """Train one model: deterministic for a method and seed, on CPU."""
    torch.manual_seed(seed)
    model = METHODS[method]()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    x, y = synthetic_data(seed=0).tensors
    for _ in range(steps):
        optimizer.zero_grad()
        nn.functional.cross_entropy(model(x), y).backward()
        optimizer.step()
    return model.eval()


# --8<-- [start:train]
def checkpoint(checkpoints: str, method: str, seed: int) -> Path:
    """Where the model of a method and seed is saved: named by both, so the
    comparison finds it without reading the sweep."""
    return Path(checkpoints) / f"{method}_seed{seed}.pt"


@mushin.sweep
def train(method: str, seed: int, checkpoints: str):
    model = fit(method, seed)  # your training code
    path = checkpoint(checkpoints, method, seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model, path)
    return {"trained": 1.0}  # a sweep task returns numbers; the model is on disk


# --8<-- [end:train]


# --8<-- [start:lazy]
class LoadedOnAccess(Sequence):
    """The models of one method, each loaded when `compare` reaches it.
    `compare` evaluates one model at a time, so only one is in memory."""

    def __init__(self, paths: Sequence[Path]):
        self.paths = list(paths)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int) -> nn.Module:
        return torch.load(self.paths[i], weights_only=False)


# --8<-- [end:lazy]


# --8<-- [start:run]
def run(
    working_dir: str | Path,
    data: DataLoader,
    seeds: Sequence[int] = range(6),
    **sweep_options,  # on_error="nan", resume=True, capture_env=True, ...
) -> BenchmarkResult:
    # Absolute: each cell runs in its own directory.
    checkpoints = str(Path(working_dir).resolve() / "checkpoints")
    train.run(
        method=mushin.multirun(list(METHODS)),
        seed=mushin.multirun(list(seeds)),
        checkpoints=checkpoints,
        working_dir=str(working_dir),
        **sweep_options,
    )
    if not train.workflow.is_complete:
        # A training run that failed under on_error="nan" saved no model, so
        # comparing now would compare the methods on the seeds that trained.
        failed = [failure["combo"] for failure in train.workflow.failures]
        raise IncompleteSweepError(
            f"{len(failed)} training run(s) failed ({failed}); fix the cause "
            "and run again with resume=True before comparing."
        )
    models = {
        method: LoadedOnAccess([checkpoint(checkpoints, method, s) for s in seeds])
        for method in METHODS
    }
    result = mushin.compare(models, data, num_classes=NUM_CLASSES)
    # compare numbers each method's models 0, 1, ...; label them by seed.
    result.data = result.data.assign_coords(seed=list(seeds))
    return result


# --8<-- [end:run]


def held_out() -> DataLoader:
    return DataLoader(synthetic_data(seed=1), batch_size=16)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        result = run(tmp, held_out())
        print(result.summary().to_string(index=False))
