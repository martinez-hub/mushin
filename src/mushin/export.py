# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Dependency-free exports of a sweep directory. ``mushin.export.table`` renders
the per-cell sidecars (swept params, status, metrics) as CSV: a durable,
pandas-/spreadsheet-friendly substrate that needs neither Hydra nor xarray."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path
from typing import Any

from ._show import _cell_rows, _read_cells, _sortable


def _csv_cell(v: Any, *, unwrap: bool = True):
    """A CSV-friendly value: scalars pass through (so pandas parses numbers
    numerically), None becomes empty, a length-1 list is unwrapped once, as
    ``to_xarray`` unwraps it (``[[0.5]]`` is the dataset's one-value array,
    written ``[0.5]``; unwrapped at every depth, it was written as the
    scalar ``0.5``), and any other value (a per-epoch series, a dict) is
    written as its JSON text, so the file keeps it: it was written as
    ``[3 values]``, which ``show`` prints but an export meant to keep a
    sweep's results cannot. Non-finite floats are written as Python's
    ``json`` writes them (``NaN``, ``Infinity``), which ``json.loads`` and
    pandas read back."""
    if v is None:
        return ""
    if isinstance(v, bool | int | float | str):
        return v
    if unwrap and isinstance(v, list | tuple) and len(v) == 1:
        return _csv_cell(v[0], unwrap=False)
    return json.dumps(v, default=str)


def table(root, *, path=None, metrics: list[str] | None = None):
    """Export a sweep's cells as CSV: one row per cell with its swept params,
    ``status``, and metrics.

    The cells are the latest run's, as ``mushin.best`` reads them: a record
    another run wrote in one of its dirs (a late job of an earlier run,
    which ``mushin.show`` lists as that run's row) is not exported.

    Each value is written as the dataset (``to_xarray``) holds it: a number
    or text as it is, a one-value list as its value, and any other list
    (``[[0.5]]``'s ``[0.5]`` among them) or dict as its JSON text.

    Parameters
    ----------
    root :
        A sweep ``working_dir``.
    path :
        If given, write the CSV there, in UTF-8 on every platform, and return
        the ``Path``. Otherwise return the CSV as a string.
    metrics : list[str] | None
        Restrict the metric columns to these names, in this order (default:
        every metric found, discovery order); repeats are deduplicated. A
        metric sharing a swept param's name, or ``status``, is emitted as
        ``"<name> (metric)"``, and a swept param named ``status`` as
        ``"status (param)"`` (``status`` is the cell status).

    Raises
    ------
    FileNotFoundError
        If ``root`` is not a directory.
    ValueError
        If ``metrics`` contains a name that is not a metric of this sweep.
    """
    param_cols, columns, rows = _cell_rows(_read_cells(root), metrics)
    if param_cols:
        rows.sort(key=lambda r: tuple(_sortable(r.get(p)) for p in param_cols))

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(columns)
    for row in rows:
        writer.writerow([_csv_cell(row.get(col)) for col in columns])
    text = buf.getvalue()

    if path is not None:
        path = Path(path)
        # UTF-8, not the locale's encoding: a cp1252 locale cannot encode
        # every metric name or value (the write raised), and one file reads
        # the same on every machine.
        path.write_text(text, encoding="utf-8", newline="")
        return path
    return text
