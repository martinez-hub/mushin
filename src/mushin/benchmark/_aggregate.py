# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Stack per-(method, seed) metric dicts into a labeled xarray Dataset."""

from __future__ import annotations

from collections.abc import Hashable, Iterable

import numpy as np
import xarray as xr


def _read_alike(labels: Iterable) -> dict[str, list[int]]:
    """The positions of labels that read the same as text, by that text, for
    every text more than one label reads as. The comparison table and
    ``BenchmarkResult.summary`` name methods and metrics by ``str()``, so two
    such labels are one method (or metric) to them."""
    groups: dict[str, list[int]] = {}
    for i, label in enumerate(labels):
        groups.setdefault(str(label), []).append(i)
    return {text: where for text, where in groups.items() if len(where) > 1}


def check_method_names(names: Iterable[Hashable]) -> None:
    """Raise ``ValueError`` if two method names would share a label.

    The ``method`` coordinate holds what numpy makes of the names: it drops a
    string's trailing NUL characters (``"a"`` and ``"a\\x00"`` both become
    ``"a"``), and turns a mix of name types into strings (``1`` and ``"1"``
    both become ``"1"``). Methods sharing a label could not be told apart, so
    the error names every group of colliding names. ``compare``,
    ``compare_llms`` and ``Study.run`` call it before any model is evaluated,
    system called or method trained."""
    names = list(names)
    labels = xr.Dataset(coords={"method": names})["method"].values
    clashes = _read_alike(labels)
    if clashes:
        detail = "; ".join(
            " and ".join(repr(names[i]) for i in where) + f" become {text!r}"
            for text, where in clashes.items()
        )
        raise ValueError(
            f"method names collide as the dataset's `method` labels: {detail}. "
            "numpy drops trailing NUL characters from strings and turns names of "
            "mixed types into strings, so these methods could not be told apart; "
            "rename them."
        )


def check_metric_names(names: Iterable[Hashable]) -> None:
    """Raise ``ValueError`` if two metric names read the same as text (``1``
    and ``"1"``): the comparison table names each metric by ``str()``, so
    their rows could not be told apart."""
    names = list(names)
    clashes = _read_alike(names)
    if clashes:
        detail = "; ".join(
            " and ".join(repr(names[i]) for i in where) + f" read {text!r}"
            for text, where in clashes.items()
        )
        raise ValueError(
            f"metric names collide as text: {detail}. The comparison table "
            "names metrics by str(), so their rows could not be told apart; "
            "rename them."
        )


def check_dataset_labels(ds: xr.Dataset) -> None:
    """Raise ``ValueError`` if two of ``ds``'s ``method`` labels, or two of its
    data variable names, read the same as text: the comparison table names
    both by ``str()``, so it could not tell them apart."""
    clashes = _read_alike(ds["method"].values)
    if clashes:
        detail = ", ".join(
            f"{text!r} ({len(where)} labels)" for text, where in clashes.items()
        )
        raise ValueError(
            "the dataset's `method` coordinate holds labels that read the same "
            f"as text: {detail}. The comparison table names methods by str(), "
            "so it could not tell them apart; give each method its own label."
        )
    check_metric_names(ds.data_vars)


def to_dataset(results: dict[str, list[dict[str, float]]]) -> xr.Dataset:
    """``results`` maps method name -> list (over seeds) of metric dicts.

    Returns a Dataset with dims ``(method, seed)`` and one data variable per
    metric. All methods must have the same seeds and metric keys, and the
    method and metric names must stay distinct as labels
    (``check_method_names``, ``check_metric_names``).

    Note: the ``method`` dimension shadows xarray's reserved ``.sel(method=...)``
    keyword, so select along it with the dict form: ``ds.sel({"method": name})``.
    """
    methods = list(results)
    if not methods:
        raise ValueError("`results` is empty")
    check_method_names(methods)

    # All methods must have at least one seed; fail early if any are empty.
    for m in methods:
        if len(results[m]) == 0:
            raise ValueError(
                f"ragged `results`: method {m!r} has no seeds (empty list)"
            )

    n_seeds = len(results[methods[0]])
    metric_names = list(results[methods[0]][0])
    check_metric_names(metric_names)
    metric_keys = set(metric_names)

    # All methods must share the same seed count and metric keys, or the stacked
    # array would be ragged. Fail with a legible error naming the offender.
    for m in methods:
        if len(results[m]) != n_seeds:
            raise ValueError(
                f"ragged `results`: method {m!r} has {len(results[m])} seed(s), "
                f"but method {methods[0]!r} has {n_seeds}"
            )
        for s, metric_dict in enumerate(results[m]):
            if set(metric_dict) != metric_keys:
                raise ValueError(
                    f"ragged `results`: method {m!r} seed {s} has metric keys "
                    f"{sorted(metric_dict)}, expected {sorted(metric_keys)}"
                )

    data_vars = {}
    for metric in metric_names:
        arr = np.array(
            [[results[m][s][metric] for s in range(n_seeds)] for m in methods],
            dtype=float,
        )
        data_vars[metric] = (("method", "seed"), arr)

    return xr.Dataset(
        data_vars,
        coords={"method": methods, "seed": np.arange(n_seeds)},
    )
