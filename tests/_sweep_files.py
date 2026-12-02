# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Hand edits of a finished sweep's cell dirs that leave them as the cell's
own writes would: a test that needs a metric value no task in it returns
writes it with these."""

from __future__ import annotations

import json
import os
from pathlib import Path

from mushin._resume import STATUS_FILE
from mushin._sweep_io import METRICS_FILE, _digest


def rewrite_metrics(cell_dir, text: str) -> None:
    """Give the completed cell in ``cell_dir`` the metrics file ``text`` as
    if its task had returned it: its record names the new file's digest, so
    every reader takes the file for the cell's result
    (`mushin._sweep_io.metrics_not_recorded`), where a file its record did
    not write is no result. The record keeps its time, so a view that
    compares records' ages with the manifest's sees the run as it was."""
    cell_dir = Path(cell_dir)
    (cell_dir / METRICS_FILE).write_text(text, encoding="utf-8")
    status = cell_dir / STATUS_FILE
    times = status.stat()
    record = json.loads(status.read_text(encoding="utf-8"))
    record["metrics"] = _digest(text)
    status.write_text(json.dumps(record), encoding="utf-8")
    os.utime(status, ns=(times.st_atime_ns, times.st_mtime_ns))
