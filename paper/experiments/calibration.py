# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""How often the comparison finds a difference where there is none.

Each replicate draws every method's scores from one distribution, so any
"significant" pair is a false positive, and a valid test at alpha = 0.05 finds
one in at most 5% of replicates. Four questions:

- `pairs`: the four tests over 2 methods, on normal scores and on accuracies
  over a small evaluation set, which tie. scipy's own rank tests, called with
  their defaults on the same scores, stand beside mushin's.
- `families`: the chance of any false positive among k methods' pairs, with
  Holm's correction and without.
- `power`: how often a real difference, of one or two standard deviations of a
  method's scores over seeds, is found.
- `items`: two systems whose expected scores over all items are equal, each
  better on some items, scored on a sample of items: how often a test over
  seeds alone, and the bootstrap over items, call one better.

    python calibration.py [--replicates 10000] [--jobs 4]
"""

from __future__ import annotations

import argparse
import math
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import xarray as xr
from common import save
from scipy import stats

from mushin.benchmark import compare_methods
from mushin.llm import compare_scores

ALPHA = 0.05
#: Replicates per call: compare_methods corrects within one metric, so each
#: data variable is a replicate of its own.
BATCH = 500


def draw(kind: str, rng, shape) -> np.ndarray:
    if kind == "normal":
        return rng.normal(0.9, 0.01, shape)
    if kind == "accuracy":  # over 100 items, each right with probability 0.9
        return rng.binomial(100, 0.9, shape) / 100
    raise ValueError(kind)


def significant(scores: np.ndarray, test: str, correction: str) -> int:
    """Replicates with any significant pair; ``scores`` is (replicate, method,
    seed)."""
    found = 0
    for start in range(0, len(scores), BATCH):
        batch = scores[start : start + BATCH]
        ds = xr.Dataset(
            {f"m{i}": (("method", "seed"), x) for i, x in enumerate(batch)},
            coords={
                "method": [f"method{j}" for j in range(batch.shape[1])],
                "seed": range(batch.shape[2]),
            },
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # too few seeds, constant methods
            table = compare_methods(ds, test=test, correction=correction, alpha=ALPHA)
        found += int(table.groupby("metric")["significant"].any().sum())
    return found


def scipy_significant(scores: np.ndarray, test: str) -> int:
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        a, b = scores[:, 0], scores[:, 1]
        call = {"mannwhitney": stats.mannwhitneyu, "wilcoxon": stats.wilcoxon}[test]
        p = np.array([call(x, y).pvalue for x, y in zip(a, b, strict=True)])
    return int(np.nansum(p < ALPHA))


def rate(found: int, n: int) -> dict:
    p = found / n
    return {"found": found, "n": n, "rate": p, "se": math.sqrt(p * (1 - p) / n)}


def pairs(kind: str, seeds: int, n: int) -> dict:
    rng = np.random.default_rng([1, seeds, len(kind)])
    scores = draw(kind, rng, (n, 2, seeds))
    row = {"scores": kind, "seeds": seeds}
    for test in ("welch", "ttest_rel", "wilcoxon", "mannwhitney"):
        row[test] = rate(significant(scores, test, "holm"), n)
    for test in ("wilcoxon", "mannwhitney"):
        row[f"scipy_{test}"] = rate(scipy_significant(scores, test), n)
    return row


def families(methods: int, n: int) -> dict:
    rng = np.random.default_rng([2, methods])
    scores = draw("normal", rng, (n, methods, 10))
    return {
        "methods": methods,
        "seeds": 10,
        "none": rate(significant(scores, "wilcoxon", "none"), n),
        "holm": rate(significant(scores, "wilcoxon", "holm"), n),
    }


def power(difference: int, seeds: int, n: int) -> dict:
    rng = np.random.default_rng([3, difference, seeds])
    scores = rng.normal(0, 1, (n, 2, seeds))
    scores[:, 1] += difference
    row = {"difference_in_sd": difference, "seeds": seeds}
    for test in ("welch", "wilcoxon"):
        row[test] = rate(significant(scores, test, "holm"), n)
    return row


def items(noise: float, chunk: int, n: int) -> dict:
    """An effect of 0 over all items; on each item, one system is better by a
    draw from N(0, 1). A seed moves an item's score by a draw from
    N(0, noise^2)."""
    rng = np.random.default_rng([4, round(10 * noise), chunk])
    seeds, sample = 5, 100
    by_seed = by_item = 0
    for _ in range(n):
        effect = rng.normal(0, 1, sample)
        difficulty = rng.normal(0, 1, sample)
        a = difficulty + effect / 2 + rng.normal(0, noise, (seeds, sample))
        b = difficulty - effect / 2 + rng.normal(0, noise, (seeds, sample))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = compare_scores({"a": a, "b": b})
        row = result.comparisons.iloc[0]
        by_seed += bool(row["p_corrected"] < ALPHA)
        by_item += bool(row["item_p_corrected"] < ALPHA)
    return {
        "noise": noise,
        "seeds": seeds,
        "items": sample,
        "n": n,
        "seed": by_seed,
        "item": by_item,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--replicates", type=int, default=10_000)
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    n = args.replicates
    with ProcessPoolExecutor(args.jobs) as pool:
        jobs = {
            "pairs": [
                pool.submit(pairs, kind, seeds, n)
                for kind in ("normal", "accuracy")
                for seeds in (3, 5, 6, 8, 10)
            ],
            "families": [pool.submit(families, m, n) for m in (2, 3, 4, 6)],
            "power": [
                pool.submit(power, d, seeds, n)
                for d in (1, 2)
                for seeds in (3, 4, 5, 6, 7, 8, 10, 12, 15, 20)
            ],
            "items": [
                pool.submit(items, noise, chunk, n // 8)
                for noise in (0.1, 0.3, 1.0)
                for chunk in range(8)
            ],
        }
        results = {name: [job.result() for job in todo] for name, todo in jobs.items()}
    chunks = results.pop("items")
    results["items"] = []
    for noise in sorted({c["noise"] for c in chunks}):
        mine = [c for c in chunks if c["noise"] == noise]
        total = sum(c["n"] for c in mine)
        results["items"].append(
            {
                "noise": noise,
                "seeds": mine[0]["seeds"],
                "items": mine[0]["items"],
                "by_seed": rate(sum(c["seed"] for c in mine), total),
                "by_item": rate(sum(c["item"] for c in mine), total),
            }
        )
    for name in ("pairs", "families", "power", "items"):
        for row in results[name]:
            print(*(v["rate"] if type(v) is dict else v for v in row.values()))
    save("calibration", {"alpha": ALPHA, **results})


if __name__ == "__main__":
    main()
