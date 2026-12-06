"""Compare two fake LLM systems with statistical significance.

Run it (no network, no real LLM):  python examples/compare_llms_demo.py
Requires the eval extra:  pip install "mushin-py[eval]"

`run_with_scores(data)` scores each item and compares the scores with
`compare_scores`. `run(data)` makes the same comparison through `compare_llms`,
which is deprecated in 0.22 and removed in 0.23, so it warns; the two give the
same result (in general, up to floating-point rounding in the means). `run_corpus_metric` compares the systems on a metric with no
per-item scores, a corpus-level one, through a sweep and `compare_methods`.
The test suite runs each on a small synthetic eval set, so CI never needs a
real model or API key.
"""

from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

import mushin
from mushin.benchmark import BenchmarkResult, compare_methods
from mushin.llm import compare_llms, compare_scores


# --8<-- [start:systems]
# Both systems are fakes: no network, no real model. Each wires the trial
# `seed` to a little stochasticity (the way a real temperature>0 model would),
# so the per-seed scores form a genuine sampling distribution and the
# significance test is meaningful. Replace them with your own callables to run
# a real evaluation.
def strong(inputs, seed):
    """Mostly correct, with a small seed-driven error rate."""
    rng = random.Random(seed)
    out = []
    for i in inputs:
        label = "even" if i % 2 == 0 else "odd"
        if rng.random() < 0.15:  # occasional slip -> score varies across seeds
            label = "odd" if label == "even" else "even"
        out.append(label)
    return out


def biased(inputs, seed):
    """Leans toward 'even', with a little seed-driven noise of its own."""
    rng = random.Random(1000 + seed)
    return ["even" if rng.random() < 0.85 else "odd" for _ in inputs]


def exact_match(output: str, reference: str) -> float:
    return float(output.strip() == reference.strip())


def build_data(n: int = 20) -> list[dict]:
    """A toy eval set: is the number even or odd?"""
    return [
        {"input": i, "reference": "even" if i % 2 == 0 else "odd"} for i in range(n)
    ]


SYSTEMS = {"strong": strong, "biased": biased}
SEEDS = range(5)


# --8<-- [end:systems]


# --8<-- [start:scores]
def score_items(data: list[dict]) -> dict[str, list[list[float]]]:
    """Run each system once per seed and score every item: one row per seed,
    one score per item, the items in the order of `data`."""
    inputs = [example["input"] for example in data]
    references = [example["reference"] for example in data]
    return {
        name: [
            [
                exact_match(output, reference)
                for output, reference in zip(
                    system(inputs, seed), references, strict=True
                )
            ]
            for seed in SEEDS
        ]
        for name, system in SYSTEMS.items()
    }


def run_with_scores(data: list[dict]) -> BenchmarkResult:
    """Compare a strong system against a biased one on `data`."""
    # Keep the scores apart from the comparison (or save them), so a mistake
    # in compare_scores' arguments costs no calls to the systems.
    scores = score_items(data)
    result = compare_scores(scores, test="welch")
    # compare_scores numbers the runs 0, 1, ...; label them with the seeds.
    result.data = result.data.assign_coords(seed=list(SEEDS))
    return result


# --8<-- [end:scores]


# --8<-- [start:run]
def run(data: list[dict]) -> BenchmarkResult:
    """The same comparison through `compare_llms` (deprecated in 0.22)."""
    return compare_llms(
        systems=SYSTEMS,
        data=data,
        metric=exact_match,
        seeds=SEEDS,
        test="welch",
    )


# --8<-- [end:run]


# --8<-- [start:corpus]
@mushin.sweep
def corpus_score(method: str, seed: int, n_items: int):
    """One system's character error rate over the whole eval set, for one
    seed: a corpus-level metric, which has no per-item scores to bootstrap."""
    from torchmetrics.text import CharErrorRate

    data = build_data(n_items)
    outputs = SYSTEMS[method]([example["input"] for example in data], seed)
    metric = CharErrorRate()
    metric.update(outputs, [example["reference"] for example in data])
    return {"char_error_rate": float(metric.compute())}


def run_corpus_metric(n_items: int, working_dir: str | Path) -> pd.DataFrame:
    """Compare the systems across seeds on the corpus-level metric."""
    corpus_score.run(
        method=mushin.multirun(list(SYSTEMS)),  # `method`, as compare_methods names it
        seed=mushin.multirun(list(SEEDS)),
        n_items=n_items,
        working_dir=str(working_dir),
    )
    ds = corpus_score.workflow.to_xarray()  # dims (method, seed)
    return compare_methods(ds, test="welch")


# --8<-- [end:corpus]


if __name__ == "__main__":
    data = build_data()
    result = run_with_scores(data)
    print(result.summary().to_string(index=False))
