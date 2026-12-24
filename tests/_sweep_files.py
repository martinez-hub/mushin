# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Hand edits of a finished sweep's cell dirs that leave them as the cell's
own writes would: a test that needs a metric value no task in it returns
writes it with these; a sweep made to look as an earlier mushin left it
(`as_before_records`); and the two parts of a cell's error file
(`split_error_file`)."""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from mushin._resume import STATUS_FILE
from mushin._sweep_io import (
    _ERROR_RUN,
    ERROR_FILE,
    MANIFEST_FILE,
    METRICS_FILE,
    _digest,
)


def split_error_file(text: str) -> tuple[str | None, str]:
    """``(run, error)`` of an `ERROR_FILE`'s text: the run its first line
    names (`mushin._sweep_io.error_file_text`), and the error after it;
    ``(None, text)`` for a file from before the line was written."""
    first, sep, rest = text.partition("\n")
    if sep and first.startswith(_ERROR_RUN):
        return first[len(_ERROR_RUN) :].strip(), rest
    return None, text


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


def as_before_records(wd) -> None:
    """``wd``'s sweep as a mushin from before cell records left it: no
    records, no run named in its snapshots, multirun.yaml or manifest (nor
    the override that names it there, which came with the name), and error
    files without the line naming their run. Each file rewritten keeps its
    time: the run wrote it when it did."""
    wd = Path(wd)

    def rewrite(path: Path, text: str) -> None:
        t = path.stat().st_mtime_ns
        path.write_text(text, encoding="utf-8")
        os.utime(path, ns=(t, t))

    for path in [wd / "multirun.yaml", *wd.glob("*/.hydra/hydra.yaml")]:
        text = path.read_text(encoding="utf-8")
        rewrite(path, re.sub(r"(?m)^.*mushin_run_id.*\n", "", text))
    for record in wd.glob(f"*/{STATUS_FILE}"):
        record.unlink()
    for error in wd.glob(f"*/{ERROR_FILE}"):
        rewrite(error, error.read_text(encoding="utf-8").split("\n", 1)[1])
    manifest = wd / MANIFEST_FILE
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload.pop("run_id", None)
    rewrite(manifest, json.dumps(payload))


def as_mushin_0_20(wd) -> None:
    """``wd``'s finished sweep as mushin 0.20 left it: its records and
    snapshots name their run, but its manifest names none (``run_id``
    arrived in 0.21), and its error files have no line naming their run
    (it arrived after 0.21). Each file rewritten keeps its time."""
    wd = Path(wd)
    for error in wd.glob(f"*/{ERROR_FILE}"):
        t = error.stat().st_mtime_ns
        error.write_text(
            error.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8"
        )
        os.utime(error, ns=(t, t))
    manifest = wd / MANIFEST_FILE
    t = manifest.stat().st_mtime_ns
    payload = json.loads(manifest.read_text(encoding="utf-8"))
    payload.pop("run_id", None)
    manifest.write_text(json.dumps(payload), encoding="utf-8")
    os.utime(manifest, ns=(t, t))


def as_mushin_0_21(wd) -> None:
    """``wd``'s finished sweep as mushin 0.21 left it: its records, snapshots
    and manifest name their run, but its error files have no line naming
    their run. Each file rewritten keeps its time."""
    wd = Path(wd)
    for error in wd.glob(f"*/{ERROR_FILE}"):
        t = error.stat().st_mtime_ns
        error.write_text(
            error.read_text(encoding="utf-8").split("\n", 1)[1], encoding="utf-8"
        )
        os.utime(error, ns=(t, t))


def copied_without_times(wd) -> None:
    """``wd`` as a copy that did not keep its files' times (``cp -r``, ``scp
    -r`` without ``-p``) can leave it: each file dated by when it was
    copied, here the sweep's own files (its manifest first) before its cell
    dirs', so the manifest is older than every cell's files."""
    wd = Path(wd)
    files = [p for p in wd.iterdir() if p.is_file()]
    files += sorted(p for p in wd.rglob("*") if p.is_file() and p.parent != wd)
    t = time.time_ns()
    for i, path in enumerate(files):
        os.utime(path, ns=(t + i * 10**6, t + i * 10**6))
