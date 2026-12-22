# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the bugs fixed in the offline views of a sweep directory
(`mushin.show`, `best`, `diff` and `mushin.export.table`).

Each test quantifies over the inputs its bug lived in and asserts the
invariant its fix restored: every view lists the same cells, with the same
values, as every other view, as the run itself returned and as
`load_from_dir` reads them back; the views are scoped to the latest sweep
whatever earlier sweeps left in the directory; and no column is ever
overwritten, whatever the swept params and metrics are called. Most build a
sweep directory from mushin's own record writers (pure JSON, so an example
costs milliseconds); the ones that compare with a run or a reload run real
sweeps, under ``tmp_path``.

`load_from_dir` and the views scope a reused working_dir to its latest run
by one rule (`mushin._sweep_io.latest_run_dirs`)."""

from __future__ import annotations

import contextlib
import csv
import dataclasses
import enum
import io
import itertools
import json
import math
import os
import re
import shutil
import tempfile
import threading
import warnings
from dataclasses import dataclass, make_dataclass
from pathlib import Path
from typing import Any

import hypothesis.strategies as st
import pytest
import yaml
from hypothesis import HealthCheck, assume, example, given, settings
from omegaconf import MISSING, OmegaConf

import mushin
from mushin import export, multirun
from mushin._resume import STATUS_FILE, write_cell_status
from mushin._sweep_io import MANIFEST_FILE, combo_key, write_metrics_sidecar
from mushin.workflows import (
    BaseWorkflow,
    MultiRunMetricsWorkflow,
    _refuse_unreadable_interpolation,
    _to_override_element,
)

# Each example builds its own directory under the test's tmp_path, so the
# function-scoped fixture is shared on purpose.
_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
_STATUSES = ("completed", "failed", "running", "skipped")
# The columns the views add beside the swept params and metrics (`status`;
# `run` in `show` beside a row of another run; with ``show(jobs=True)``
# `job`, `host` and `logs`; `deltas` in `diff`): the names a param or metric
# may share with them.
_ADDED = ("status", "run", "deltas", "job", "host", "logs")
# A Hydra key: no space or parenthesis, which the renamed columns rely on.
_IDENT = st.from_regex(r"[a-z_][a-z0-9_]{0,5}", fullmatch=True)
_PARAM_NAMES = st.one_of(st.sampled_from([*_ADDED, "lr", "seed"]), _IDENT)
# Printable text: a CSV reader refuses a NUL, and a lone surrogate has no
# UTF-8 form to write.
_TEXT = st.text(st.characters(exclude_categories=("Cs", "Cc")), max_size=6)
# Values a cell's combo and metrics hold. Not NaN (it equals nothing, and
# the column properties compare values); ints within a float's exact range,
# so a numeric order is the one `show` sorts by.
_VALUES = st.one_of(
    st.integers(-(2**53), 2**53), st.floats(allow_nan=False), _TEXT, st.booleans()
)


def _fresh(tmp_path) -> Path:
    """A new directory per Hypothesis example: ``tmp_path`` is shared by
    every example of one test."""
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _write_cell(
    root: Path,
    name: str,
    combo: dict,
    status="completed",
    metrics=None,
    *,
    run: tuple[str, str] | None = None,
) -> Path:
    """One cell as a sweep leaves it: its record, and its metrics file when
    it has metrics, written by mushin's own writers. A numeric ``name`` is
    the cell's job number too, as Hydra names a job's dir: two cells of one
    sweep can share a combo (an interpolated axis, #386) and stay two cells
    by their job numbers, where dirs with one combo and no job number are
    copies of one cell, of which the views read one. ``run`` is ``(the run
    the record names, the run its Hydra snapshot names)``, the record
    written after the snapshot; None writes neither run nor snapshot. The
    snapshot holds the job's own overrides (``hydra.overrides.task``), as
    Hydra writes them: what keys a dir whose record does not stand (a late
    one's), so a reader names its cell rather than warning that it cannot."""
    d = root / name
    d.mkdir(parents=True, exist_ok=True)
    # A sweep's job records its number with its config-group choices
    # (none here), never one without the other.
    job = {"job_num": int(name), "choices": {}} if name.isdigit() else {}
    if run is not None:
        (d / ".hydra").mkdir(exist_ok=True)
        snapshot = d / ".hydra" / "hydra.yaml"
        # Each value as run() writes it into its override, so any text it
        # writes parses back as itself (`_sweeps` draws no other); dumped as
        # YAML, so any text is quoted.
        task = [f"{k}={_to_override_element(v)}" for k, v in combo.items()]
        hydra = {"job": {"mushin_run_id": run[1]}, "overrides": {"task": task}}
        snapshot.write_text(
            yaml.safe_dump({"hydra": hydra}, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )
        job["run_id"] = run[0]
    write_cell_status(d, status=status, combo=combo, attempt=1, **job)
    if metrics:
        write_metrics_sidecar(d, metrics)
    if run is not None:
        t = snapshot.stat().st_mtime_ns + 10**9
        os.utime(d / STATUS_FILE, ns=(t, t))
    return d


def _canon(value):
    """A value as its type and text, so 1, 1.0 and True stay apart and a
    multiset of rows can be sorted whatever it holds."""
    if isinstance(value, tuple | list):
        return tuple(_canon(v) for v in value)
    return (type(value).__name__, repr(value))


def _union(dicts) -> list:
    return list(dict.fromkeys(k for d in dicts for k in d))


def _csv_rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text, newline="")))


def _csv_text(value) -> str:
    # What `export.table` writes for a scalar: the csv module's str(), and
    # an empty field for a value the cell does not have.
    return "" if value is None else str(value)


# --- No column is ever overwritten -------------------------------------------


@st.composite
def _metric_names(draw, params: list[str]) -> list[str]:
    """Metric names that collide with the params, with the added columns and
    with each other's renamed forms (``lr`` beside ``lr (metric)``), which
    random text would almost never do."""
    base = st.one_of(st.sampled_from([*params, *_ADDED]), _IDENT, _TEXT.filter(bool))
    suffix = st.sampled_from(["", " (metric)", " (param)", " (metric) (metric)"])
    named = st.tuples(base, suffix).map("".join)
    return draw(st.lists(named, max_size=5, unique=True))


@st.composite
def _sweeps(draw):
    """``(cells, jobs, late)``: cells as ``(combo, status, metrics)``, each
    in its own numbered dir, all over the same swept params; ``jobs`` is
    `show`'s; ``late``, None or the index of the cell whose record an
    earlier run wrote late, in a dir of the latest run (`_write_sweep`)."""
    params = draw(st.lists(_PARAM_NAMES, min_size=1, max_size=4, unique=True))
    metrics = draw(_metric_names(params))
    count = draw(st.integers(1, 4))
    late = draw(st.none() | st.integers(0, count - 1))
    # With a late cell every dir holds a Hydra snapshot of its overrides,
    # which holds only what run() writes there: no text with a `${` that
    # OmegaConf cannot read, which run() refuses. Regression: such a value
    # left the snapshot unreadable, so the dirs were read as ones whose
    # snapshot names no cell, not the late-job path this sets up.
    combos = _VALUES if late is None else _VALUES.filter(_a_run_writes)
    cells = []
    for _ in range(count):
        combo = {p: draw(combos) for p in params}
        names = draw(st.lists(st.sampled_from(metrics), unique=True)) if metrics else []
        cells.append(
            (combo, draw(st.sampled_from(_STATUSES)), {m: draw(_VALUES) for m in names})
        )
    return cells, draw(st.booleans()), late


def _a_run_writes(value) -> bool:
    """Whether run() writes ``value`` into a job's override: not text
    holding a `${` OmegaConf's grammar cannot read, which it refuses
    (`_refuse_unreadable_interpolation`)."""
    try:
        _refuse_unreadable_interpolation("p", value, _to_override_element(value))
    except ValueError:
        return False
    return True


#: The runs `_write_sweep` names: the latest, and an earlier one.
_LATEST, _EARLIER = "a1b2c3d4e5f6", "0f9e8d7c6b5a"


def _write_sweep(root: Path, cells, late) -> list:
    """``cells`` (`_sweeps`') in ``root``, and the `run` each row of `show`
    then has, by cell (None for a table without that column). With ``late``
    an index, the sweep's multirun.yaml names run `_LATEST`, whose Hydra
    snapshot every dir holds, and the records name it too, but the late
    one's, which `_EARLIER` wrote after that snapshot: a late job's."""
    if late is not None:
        (root / "multirun.yaml").write_text(
            f"hydra:\n  job:\n    mushin_run_id: {_LATEST}\n"
        )
    labels = []
    for i, (combo, status, ms) in enumerate(cells):
        run = None if late is None else (_EARLIER if i == late else _LATEST, _LATEST)
        _write_cell(root, str(i), combo, status, ms, run=run)
        labels.append(None if run is None else run[0][:8])
    return labels


def _assert_rows_keep_every_value(
    rows: list[dict], cells, jobs: bool, runs: list | None = None
) -> list:
    """Every row holds one column per swept param, then ``status`` (then
    ``run``, given ``runs``, each cell's; and the job columns with
    ``jobs``), then one per metric, each named after what it holds (its own
    name, or that name with a suffix), so no value was written over
    another; and the rows hold the cells' values, as a multiset. Returns the
    column names."""
    params = _union(c[0] for c in cells)
    metrics = _union(c[2] for c in cells)
    added = [
        "status",
        *(("run",) if runs is not None else ()),
        *(("job", "host", "logs") if jobs else ()),
    ]
    width = len(params) + len(added) + len(metrics)
    got = []
    for row in rows:
        keys = list(row)
        assert len(keys) == width, f"a column was overwritten: {keys}"
        assert keys[len(params) : len(params) + len(added)] == added
        metric_keys = keys[len(params) + len(added) :]
        assert all(k.startswith(p) for k, p in zip(keys, params, strict=False))
        assert all(k.startswith(m) for k, m in zip(metric_keys, metrics, strict=True))
        got.append(
            _canon(
                (
                    tuple(row[k] for k in keys[: len(params)]),
                    row["status"],
                    row.get("run") if runs is not None else None,
                    tuple(row[k] for k in metric_keys),
                )
            )
        )
    expected = [
        _canon(
            (
                tuple(combo.get(p) for p in params),
                status,
                runs[i] if runs is not None else None,
                tuple(ms.get(m) for m in metrics),
            )
        )
        for i, (combo, status, ms) in enumerate(cells)
    ]
    assert sorted(got) == sorted(expected)
    return list(rows[0]) if rows else []


@_SETTINGS
@given(sweep=_sweeps())
# Two cells of one combo, as an interpolated axis gives them (#386), in a
# dir whose multirun.yaml does not say what was swept: two rows (round 13).
@example(
    sweep=(
        [({"status": 0}, "completed", {}), ({"status": 0}, "completed", {})],
        False,
        None,
    )
)
# The reported inputs: a swept param named `status` (#317), a metric named
# like a swept param (#147), and a metric already named as the renamed one
# (`lr` beside `lr (metric)`, the review of #317).
@example(
    sweep=(
        [
            ({"status": "bb"}, "completed", {"status": -2.0}),
            ({"status": "a"}, "running", {"status": -1.0}),
        ],
        False,
        None,
    )
)
@example(
    sweep=(
        [
            ({"lr": 0.001}, "completed", {"lr": 0.002, "loss": 1.0}),
            ({"lr": 0.01}, "completed", {"lr": 0.02, "loss": 1.0}),
        ],
        False,
        None,
    )
)
@example(
    sweep=(
        [({"lr": 0.1}, "completed", {"lr": 4.0, "lr (metric)": 3.0})],
        True,
        None,
    )
)
# A late record of an earlier run beside a param and a metric named `run`
# (L4): `show`'s `run` column moves them aside, and the export, which leaves
# the late record out, has no `run` column to move them for.
@example(
    sweep=(
        [
            ({"run": 1}, "completed", {"run": 2.0}),
            ({"run": 3}, "completed", {"run": 4.0, "run (metric)": 5.0}),
        ],
        True,
        0,
    )
)
def test_show_and_export_never_overwrite_a_column(tmp_path, sweep):
    """`show` (with or without its job columns, and with the `run` column
    it adds beside a row of another run) and the CSV export give each swept
    param, the cell status and each metric a column of its own, whatever
    they are called, so every value of every cell survives; and the
    export's header and rows are `show`'s, but for a late record of an
    earlier run, which `show` lists as that run's row and the export leaves
    out: they are those of `show` of the sweep without it.

    Regression: 0.18.1 (#317): a swept param named `status` was overwritten
    by the cell status, and a metric already named `<name> (metric)` by the
    renamed metric; 0.10.1 (#147): a metric named like a swept param
    overwrote the param."""
    cells, jobs, late = sweep
    root = _fresh(tmp_path)
    labels = _write_sweep(root, cells, late)
    runs = None if late is None else labels

    _assert_rows_keep_every_value(mushin.show(root, jobs=jobs).rows, cells, jobs, runs)
    _assert_rows_keep_every_value(mushin.show(root).rows, cells, False, runs)
    if late is not None:
        # The sweep as the latest run alone left it: no late record.
        without = _fresh(tmp_path)
        rest = [c for i, c in enumerate(cells) if i != late]
        _write_sweep(without, rest, None)
        shown = mushin.show(without).rows
        columns = _assert_rows_keep_every_value(shown, rest, jobs=False)
    else:
        shown = mushin.show(root).rows
        columns = _assert_rows_keep_every_value(shown, cells, jobs=False)
    header, *body = _csv_rows(export.table(root))
    if shown:
        assert header == columns
    assert body == [[_csv_text(row[c]) for c in columns] for row in shown]


@st.composite
def _diff_sweeps(draw):
    """Two sweeps of the same distinct combos, completed, each with a metric
    `acc`, plus one combo only the first one ran."""
    params = draw(st.lists(_PARAM_NAMES, min_size=1, max_size=3, unique=True))
    # Built in the params' order (a record keeps its combo's order, and so
    # does a row), distinct as `diff` aligns them.
    combos = draw(
        st.lists(
            st.tuples(*(_VALUES for _ in params)).map(
                lambda values: dict(zip(params, values, strict=True))
            ),
            min_size=2,
            max_size=4,
            unique_by=combo_key,
        )
    )
    finite = st.floats(-1e6, 1e6)
    accs = [(draw(finite), draw(finite)) for _ in combos[1:]]
    return combos[1:], accs, combos[0]


@_SETTINGS
@given(sweeps=_diff_sweeps())
# The reported input: a swept param named `deltas` (#317).
@example(
    sweeps=(
        [{"deltas": "a", "lr": 0.1}, {"deltas": "b", "lr": 0.1}],
        [(1.0, 2.0), (3.0, 3.5)],
        {"deltas": "c", "lr": 0.1},
    )
)
def test_diff_keeps_every_param_beside_its_deltas(tmp_path, sweeps):
    """Each `diff` row holds every swept param of its cell, in a column named
    after it, and the cell's `deltas`, whatever the params are called; and
    the combos only one sweep has keep the params' own names.

    Regression: 0.18.1 (#317): a swept param named `deltas` was overwritten
    by the row's deltas."""
    shared, accs, only_a = sweeps
    a, b = _fresh(tmp_path), _fresh(tmp_path)
    for i, (combo, (va, vb)) in enumerate(zip(shared, accs, strict=True)):
        _write_cell(a, str(i), combo, metrics={"acc": va})
        _write_cell(b, str(i), combo, metrics={"acc": vb})
    _write_cell(a, str(len(shared)), only_a, metrics={"acc": 0.0})

    result = mushin.diff(a, b)
    params = list(only_a)
    assert result.only_in_a == [only_a] and result.only_in_b == []
    got = []
    for row in result.rows:
        keys = list(row)
        assert len(keys) == len(params) + 1, f"a column was overwritten: {keys}"
        assert all(k.startswith(p) for k, p in zip(keys, params, strict=False))
        assert keys[-1] == "deltas"
        got.append((_canon(tuple(row[k] for k in keys[:-1])), row["deltas"]))
    expected = [
        (_canon(tuple(combo.values())), {"acc": (va, vb, vb - va)})
        for combo, (va, vb) in zip(shared, accs, strict=True)
    ]
    assert sorted(got, key=repr) == sorted(expected, key=repr)


@st.composite
def _metric_requests(draw):
    """``(found, requested)``: a sweep's metric names, and a `metrics=`
    argument naming some of them, in any order, with repeats, and perhaps a
    name the sweep does not have (a typo)."""
    names = st.one_of(_IDENT, _TEXT.filter(bool), st.sampled_from(["x", "status"]))
    found = draw(st.lists(names, min_size=1, max_size=4, unique=True))
    typos = st.sampled_from(found).map(lambda m: m[:-1] or m + "_")
    requested = draw(
        st.lists(st.one_of(st.sampled_from(found), typos, names), max_size=5)
    )
    return found, requested


@_SETTINGS
@given(request=_metric_requests())
# The reported inputs: a typo'd name, and a request out of discovery order
# with a repeat (#147).
@example(request=(["acc", "loss"], ["acc", "los"]))
@example(request=(["acc", "loss"], ["loss", "acc", "loss"]))
def test_a_metrics_request_is_honoured_or_refused(tmp_path, request):
    """`show(metrics=)` and `export.table(metrics=)` list exactly the
    requested metrics, once each, in the requested order, with their values;
    a name the sweep has no metric of is refused, by both, naming it, rather
    than leaving its column out.

    Regression: 0.10.1 (#147): an unknown name was silently dropped, and the
    columns kept the discovery order."""
    found, requested = request
    root = _fresh(tmp_path)
    for i in range(2):
        _write_cell(
            root, str(i), {"x": i}, metrics={m: j + i for j, m in enumerate(found)}
        )

    unknown = [m for m in requested if m not in found]
    if unknown:
        for view in (mushin.show, export.table):
            with pytest.raises(ValueError, match=re.escape(repr(unknown[0]))):
                view(root, metrics=requested)
        return
    wanted = list(dict.fromkeys(requested))
    rows = mushin.show(root, metrics=requested).rows
    header, *body = _csv_rows(export.table(root, metrics=requested))
    for row in rows:
        metric_keys = list(row)[2:]  # after `x` and `status`
        assert len(metric_keys) == len(wanted)
        assert all(k.startswith(m) for k, m in zip(metric_keys, wanted, strict=True))
        assert [row[k] for k in metric_keys] == [
            found.index(m) + row["x"] for m in wanted
        ]
    assert header == list(rows[0])
    assert len(body) == 2


# --- Sorting -------------------------------------------------------------------


def _bucket(value) -> int:
    """The documented sort order: numbers (in numeric order), then other
    values (by their text), then NaN, then a value the cell does not have."""
    if value is None:
        return 3
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 1
    return 2 if value != value else 0


def _assert_sorted(values: list) -> None:
    for a, b in zip(values, values[1:], strict=False):
        assert _bucket(a) <= _bucket(b), f"out of order: {values}"
        if _bucket(a) == _bucket(b) == 0:
            assert a <= b, f"out of order: {values}"
        elif _bucket(a) == _bucket(b) == 1:
            assert str(a) <= str(b), f"out of order: {values}"


@_SETTINGS
@given(
    values=st.lists(
        st.one_of(
            st.none(),
            st.floats(),
            st.integers(-(2**53), 2**53),
            _TEXT,
            st.booleans(),
        ),
        min_size=1,
        max_size=6,
    ),
    by=st.sampled_from(["m", "p"]),
)
# The reported input: NaN beside numbers (#140).
@example(values=[math.nan, 1.0, 0.5], by="m")
def test_show_sorts_any_values_into_the_documented_order(tmp_path, values, by):
    """`show(sort=)` orders the rows by a metric or a swept param, whatever
    values it holds and whatever order the cells' dirs are in: numbers in
    numeric order, then other values by their text, then NaN, then cells
    without the value.

    Regression: 0.10.0 (#140): a NaN sorted as a number, which no
    comparison orders, so the rows came out in an order that depended on the
    dirs' and was not sorted."""
    # A metric no cell has is no column to sort by (the next test).
    assume(by == "p" or any(v is not None for v in values))
    root = _fresh(tmp_path)
    for i, v in enumerate(values):
        if by == "m":  # None: the cell has no such metric
            _write_cell(root, str(i), {"i": i}, metrics={} if v is None else {"m": v})
        else:
            _write_cell(root, str(i), {"p": v, "i": i}, metrics={"acc": 0.0})
    rows = mushin.show(root, sort=by).rows
    assert len(rows) == len(values)
    _assert_sorted([row.get(by) for row in rows])


@_SETTINGS
@given(
    name=st.one_of(
        st.sampled_from(["lr", "seed", "status", "acc", "loss"]).map(lambda c: c + " "),
        _TEXT,
        _IDENT,
    )
)
# The reported input (#140).
@example(name="does_not_exist")
def test_show_sorts_by_its_own_columns_and_refuses_any_other(tmp_path, name):
    """`show(sort=)` sorts by any column of its table, and refuses any other
    name, naming it, rather than leaving the rows unsorted.

    Regression: 0.10.0 (#140): an unknown sort column was silently ignored."""
    root = _fresh(tmp_path)
    for i, (lr, seed) in enumerate([(0.2, 1), (0.1, 0), (0.2, 0), (0.1, 1)]):
        _write_cell(
            root,
            str(i),
            {"lr": lr, "seed": seed},
            metrics={"acc": lr + seed, "loss": -i},
        )
    columns = list(mushin.show(root).rows[0])
    for column in columns:
        _assert_sorted([row[column] for row in mushin.show(root, sort=column).rows])
    if name in columns:
        return
    with pytest.raises(ValueError, match=re.escape(repr(name))):
        mushin.show(root, sort=name)


# --- Scoped to the latest sweep ----------------------------------------------


class _Grid(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, k):
        # `k` is fixed per run, so a value tells which run wrote it.
        return dict(v=float(x) + 100.0 * k)


def _views(root: Path) -> dict:
    """What each view lists of ``root``: show's and the export's completed
    cells as ``{x: v}`` (and every other row as ``{x: status}``), best's max
    and min, and the cells diff aligns. Show's rows of another run than the
    latest are apart, as ``late`` (sorted ``(x, status, run)``), with
    whether its table has the ``run`` column and its progress line's
    ``earlier`` count."""
    shown = mushin.show(root)
    latest = None if shown.progress is None else shown.progress.run_id[:8]
    rows = [r for r in shown.rows if r.get("run", latest) == latest]
    late = [r for r in shown.rows if r.get("run", latest) != latest]
    header, *body = _csv_rows(export.table(root))
    exported = [dict(zip(header, line, strict=True)) for line in body]
    out = {
        "show": {r["x"]: r["v"] for r in rows if r["status"] == "completed"},
        "show_other": {r["x"]: r["status"] for r in rows if r["status"] != "completed"},
        "late": sorted((r["x"], r["status"], r["run"]) for r in late),
        "run_column": any("run" in r for r in shown.rows),
        "earlier": 0 if shown.progress is None else shown.progress.earlier,
        "export": {
            int(r["x"]): float(r["v"]) for r in exported if r["status"] == "completed"
        },
        "export_other": {
            int(r["x"]): r["status"] for r in exported if r["status"] != "completed"
        },
        "diff": sorted(r["x"] for r in mushin.diff(root, root).rows),
    }
    for mode in ("max", "min"):
        try:
            out[mode] = mushin.best(root, "v", mode=mode).value
        except ValueError:  # no completed cell
            out[mode] = None
    return out


def _values(ds) -> dict:
    """A dataset's value per cell of its grid ({x: v}, NaN for one without)."""
    v = ds["v"].values.tolist() if "v" in ds else [math.nan] * ds.sizes["x"]
    return dict(zip(ds["x"].values.tolist(), v, strict=True))


def _reloaded(root: Path) -> dict:
    """`load_from_dir`'s value per cell of the grid (NaN for one without)."""
    return _values(_Grid().load_from_dir(root, "mushin_metrics.json").to_xarray())


def _assert_views_list(
    root: Path, live: dict, grid: list, other=None, *, reload=True
) -> None:
    """Every view lists the completed cells ``live`` ({x: v}) and nothing
    else completed, ``other`` ({x: status}) as its other rows, and, with
    ``reload``, agrees with `load_from_dir`, whose grid is ``grid`` (NaN
    where ``live`` has none)."""
    other = other or {}
    views = _views(root)
    assert views["late"] == [] and not views["run_column"]
    assert views["show"] == live and views["export"] == live
    assert views["show_other"] == other and views["export_other"] == other
    assert views["max"] == (max(live.values()) if live else None)
    assert views["min"] == (min(live.values()) if live else None)
    assert views["diff"] == sorted([*live, *other])
    if reload:
        reloaded = _reloaded(root)
        assert sorted(reloaded) == sorted(grid)
        assert {x: v for x, v in reloaded.items() if v == v} == live


_GRIDS = st.lists(st.integers(0, 5), min_size=1, max_size=4, unique=True)


def _two_sweeps(base: Path, earlier: list, later: list) -> tuple[Path, dict]:
    """A working_dir that a sweep over ``earlier`` and then one over
    ``later`` (with another fixed value) ran in, and the later run's own
    result, as it holds it in-process ({x: v})."""
    wd = base / "s"
    _Grid().run(x=multirun(earlier), k=0, working_dir=str(wd))
    wf = _Grid()
    wf.run(x=multirun(later), k=1, working_dir=str(wd))
    own = _values(wf.to_xarray())
    assert own == {x: x + 100.0 for x in later}
    return wd, own


@_SETTINGS
@given(earlier=_GRIDS, later=_GRIDS)
# The reported input: a narrowed re-run in the same working_dir (#145).
@example(earlier=[1, 2, 3], later=[1, 2])
# Two dirs claim one combo: the earlier run left x=1 in dir 1, the later one
# put it in dir 0; the later run's dir is listed, whatever the dirs' order.
@example(earlier=[3, 1], later=[1])
def test_views_list_only_the_latest_sweep_of_a_reused_dir(tmp_path, earlier, later):
    """Whatever grid an earlier sweep ran in a working_dir, after a later
    sweep there `show`, `best`, `diff` and the CSV export list exactly the
    later sweep's cells with the values that run returned.

    Regression: 0.10.1 (#145): the views listed every cell dir, so an
    earlier, wider sweep's cells (and a dir the manifest does not assign its
    combo to) came back with the earlier run's values."""
    wd, live = _two_sweeps(_fresh(tmp_path), earlier, later)
    _assert_views_list(wd, live, later)


class _Killed(BaseException):
    """A kill: nothing in mushin or Hydra catches it, so the run stops."""


#: What the sweep running now does at a cell, by ``(k, x)``: `_Steps.task`
#: reads these, set for one run at a time.
_KILL: set = set()
_FAIL: set = set()
_WATCH: dict = {}  # (k, x) -> the working_dir, whose views it records
_SEEN: list = []
_WARNED: list = []  # what the readers warned, as `_snapshot` records it


class _Steps(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, k):
        if (k, x) in _WATCH:
            # What a reader sees while this cell runs: the views, and a
            # reload, of the run in flight.
            _SEEN.append(_snapshot(_WATCH[(k, x)]))
        if (k, x) in _KILL:
            raise _Killed
        if (k, x) in _FAIL:
            # Its text names the cell and the run's fixed value, so an error
            # and a traceback of two runs, or two cells, tell apart.
            raise RuntimeError(f"boom x={x} k={k}")
        return dict(v=float(x) + 100.0 * k)


def _snapshot(root: Path) -> tuple[dict, dict, list, list]:
    """``(views, reloaded, failed, not_run)``: `_views` of ``root`` (with
    the MCP server's failures), and what `load_from_dir` reads of it: its
    value per grid cell (NaN for one without), and the cells it records as
    failed and as not run."""
    from mushin.mcp.server import _get_failures

    # A reload of failed cells warns: kept in `_WARNED`, not shown.
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        views = _views(root)
        failures = _get_failures(root)["failures"]
        views["mcp_failures"] = sorted(f["combo"] for f in failures)
        # Each traceback shown beside an error, by its last line.
        views["mcp_tracebacks"] = [
            (f["error"], f["traceback"].strip().splitlines()[-1])
            for f in failures
            if f.get("error") and f.get("traceback", "").strip()
        ]
        wf = _Grid().load_from_dir(root, "mushin_metrics.json")
        reloaded = _values(wf.to_xarray())
    _WARNED.extend(str(w.message) for w in warned)
    failed = sorted(f["combo"] for f in wf.failures)
    not_run = sorted(s["combo"] for s in wf.skipped)
    return views, reloaded, failed, not_run


def _assert_agree(snapshot) -> None:
    """The views list the cells a reload reads, each as the reload has it:
    the completed ones with its values, the failed ones as it records them
    failed (as the MCP server's `get_failures` lists them), and the running ones (a killed cell, or the cell running now)
    as cells it records as not run; and no other row, but `show`'s rows of
    another run (a late record), which come with the `run` column and are
    counted as earlier, and which no other view lists."""
    views, reloaded, failed, not_run = snapshot
    assert views["run_column"] == bool(views["late"])
    assert views["earlier"] == len(views["late"])
    done = {x: v for x, v in reloaded.items() if v == v}
    assert views["show"] == views["export"] == done
    assert views["show_other"] == views["export_other"]
    other = views["show_other"]
    assert sorted(f"x={x}" for x, s in other.items() if s == "failed") == failed
    assert views["mcp_failures"] == failed
    # A traceback the MCP server shows is the failure's own, never another
    # run's that a late job wrote (round 9, F17): its last line is the error.
    for error, last in views["mcp_tracebacks"]:
        assert error.startswith("RuntimeError('") and error.endswith("')"), error
        assert last == f"RuntimeError: {error[len('RuntimeError(') + 1 : -2]}"
    running = [f"x={x}" for x, s in other.items() if s == "running"]
    assert set(running) <= set(not_run), (running, not_run)
    assert set(other.values()) <= {"failed", "running"}
    assert views["max"] == (max(done.values()) if done else None)
    assert views["min"] == (min(done.values()) if done else None)
    assert views["diff"] == sorted([*done, *other])


_STEPS = st.lists(
    st.fixed_dictionaries(
        {
            "grid": st.lists(st.integers(0, 4), min_size=1, max_size=3, unique=True),
            "k": st.integers(0, 1),
            "resume": st.booleans(),
            "end": st.sampled_from(["finish", "kill", "fail"]),
            "at": st.integers(0, 2),
            "watch": st.none() | st.integers(0, 2),
            # A dir whose earlier record a late job of that run writes
            # again once this run has taken the dir (`_write_late`).
            "late": st.none() | st.integers(0, 2),
        }
    ),
    min_size=1,
    max_size=3,
)


def _nan_as_none(values: dict) -> dict:
    """``values`` comparable with ``==``: NaN (a cell without a value) as None."""
    return {x: None if v != v else v for x, v in values.items()}


def _step(grid, k, *, resume=False, end="finish", at=0, watch=None, late=None):
    return dict(grid=grid, k=k, resume=resume, end=end, at=at, watch=watch, late=late)


def _held(wd: Path, late) -> tuple[Path, dict] | None:
    """The dir ``late`` picks among ``wd``'s cell dirs, by its order, and
    the record, metrics file and error file in it now (None for no record
    to hold)."""
    from mushin._sweep_io import ERROR_FILE, METRICS_FILE

    dirs = sorted(
        (d for d in wd.glob("[0-9]*") if d.is_dir()), key=lambda d: int(d.name)
    )
    if late is None or not dirs:
        return None
    d = dirs[late % len(dirs)]
    files = {
        name: (d / name).read_bytes()
        for name in (STATUS_FILE, METRICS_FILE, ERROR_FILE)
        if (d / name).is_file()
    }
    return (d, files) if STATUS_FILE in files else None


def _write_late(wd: Path, held) -> tuple | None:
    """Write ``held`` (`_held`, taken before the latest run) back in its
    dir, after the latest run's snapshot there: what a job of the earlier
    run that ended late writes, over a record of the latest run (completed,
    failed, or running). Returns ``(x of the cell whose record the dir
    held, the row show then lists)``, or None when nothing was written."""
    from mushin._hydra import load_yaml
    from mushin._hydra_yaml import hydra_run_stamp
    from mushin._resume import read_cell_status, snapshot_run_stamp
    from mushin._sweep_io import ERROR_FILE, METRICS_FILE

    if held is None:
        return None
    d, files = held
    latest = hydra_run_stamp(load_yaml(wd / "multirun.yaml"))
    snapshot = d / ".hydra" / "hydra.yaml"
    record = read_cell_status(d) or {}
    if not (
        snapshot.is_file()
        and snapshot_run_stamp(snapshot) == latest
        and record.get("run_id") == latest
    ):
        return None
    earlier = json.loads(files[STATUS_FILE])
    t = snapshot.stat().st_mtime_ns + 10**9
    for name in (STATUS_FILE, METRICS_FILE, ERROR_FILE):
        if name == ERROR_FILE and name not in files:
            continue  # a job that did not fail writes none
        # Unlinked first: a resume's files may be hard links to what it set
        # aside, which a write in place would change too.
        (d / name).unlink(missing_ok=True)
        if name in files:
            (d / name).write_bytes(files[name])
            os.utime(d / name, ns=(t, t))
    run = earlier.get("run_id")
    row = (earlier["combo"]["x"], earlier["status"], run[:8] if run else None)
    return record["combo"]["x"], row


@_SETTINGS
@given(steps=_STEPS)
# A narrowed re-run (#145), and an earlier run's cell of the latest grid in
# a dir of its own (N12).
@example(steps=[_step([1, 2, 3], 0), _step([1, 2], 1)])
@example(steps=[_step([3, 1], 0), _step([1], 1)])
# A newer sweep in flight, seen from its second cell: the views list the
# cells it has recorded, and none of the earlier sweep's (#145).
@example(steps=[_step([1, 2], 0), _step([2, 3, 4], 1, watch=1)])
# Killed mid-run in a reused dir, then resumed with a failure.
@example(
    steps=[
        _step([0, 1, 2], 0),
        _step([1, 3, 4], 1, end="kill", at=1, watch=1),
        _step([0, 1, 3], 1, resume=True, end="fail", at=2, watch=0),
    ]
)
# A late job of the first run writes its record of x=1 (101.0) in the dir
# the second run gave x=2 (L4), over its result or its failure (which only
# its manifest then states, round 8c), and one of a killed run's dir over a
# resume.
@example(steps=[_step([1, 2], 1), _step([2, 1], 0, late=0)])
@example(steps=[_step([1, 2], 1), _step([2, 1], 0, end="fail", at=0, late=0)])
# Round 9 (F17): the late job failed too, and wrote its own traceback there.
@example(
    steps=[
        _step([1, 2], 1, end="fail", at=0),
        _step([1, 2], 0, end="fail", at=0, late=0),
    ]
)
@example(
    steps=[
        _step([0, 1], 0, end="kill", at=1),
        _step([0, 1], 1, resume=True, late=1),
    ]
)
def test_views_and_a_reload_agree_on_any_sequence_of_sweeps(tmp_path, steps):
    """Run any sequence of sweeps into one working_dir: fresh, then reused
    with another grid or fixed value, killed at a cell, with a failed cell
    (`on_error="nan"`), resumed, and a job of the run before it that ends
    late, writing its record again in a dir the run took. After each one,
    and from inside any cell while it runs, `show`, the CSV export, `best`,
    `diff` and the MCP server's `get_failures` list exactly the cells
    `load_from_dir` reads, with its values, but for the late record, which
    `show` lists as the earlier run's row alone; and after a run that
    finished, both give the values that run returned in-process, but for
    the cell whose dir the late record took, which has none.

    Regression: unreleased: the views scoped a reused dir by its manifest,
    which a run writes last, so mid-run (and after a run that was killed or
    raised) they listed an earlier run's cells beside the latest run's, or
    in place of them, where a reload read the latest run's only.
    Regression: unreleased (L4): `best`, `diff` and the export took a late
    record for one of the latest run's cells, which a reload gives no
    result."""
    wd = _fresh(tmp_path) / "s"
    for i, step in enumerate(steps):
        grid, k = step["grid"], step["k"]
        hit = grid[step["at"] % len(grid)]
        _KILL.clear(), _FAIL.clear(), _WATCH.clear(), _SEEN.clear()
        {"kill": _KILL, "fail": _FAIL}.get(step["end"], set()).add((k, hit))
        if step["watch"] is not None:
            _WATCH[(k, grid[step["watch"] % len(grid)])] = wd
        held = _held(wd, step["late"])
        wf = _Steps()
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                wf.run(
                    x=multirun(grid),
                    k=k,
                    working_dir=str(wd),
                    resume=step["resume"] and i > 0,
                    on_error="nan",
                )
            finished = True
        except _Killed:
            finished = False
        finally:
            _KILL.clear(), _FAIL.clear(), _WATCH.clear()
        for seen in _SEEN:
            _assert_agree(seen)
        wrote = _write_late(wd, held)
        snapshot = _snapshot(wd)
        _assert_agree(snapshot)
        if wrote is not None:
            # Listed as the earlier run's row; its dir holds no result.
            assert snapshot[0]["late"] == [wrote[1]]
        if finished:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                own = _values(wf.to_xarray())
            if wrote is not None:
                own[wrote[0]] = math.nan
            assert _nan_as_none(snapshot[1]) == _nan_as_none(own)


@_SETTINGS
@given(earlier=_GRIDS, later=_GRIDS)
# Minimal reproducer: x=1 is in dir 1 from the earlier run, dir 0 from the
# later one; the reload gave the earlier run's 1.0, not the later's 101.0.
@example(earlier=[3, 1], later=[1])
def test_a_reload_of_a_reused_dir_agrees_with_the_run_and_the_views(
    tmp_path, earlier, later
):
    """After two sweeps in one working_dir, `load_from_dir` gives the later
    sweep's cells the values that run returned in-process, as the views list
    them.

    Regression: unreleased (found by this property): a reload paired each
    grid cell with the last job dir whose config had its combo, an earlier
    run's included."""
    wd, own = _two_sweeps(_fresh(tmp_path), earlier, later)
    assert _views(wd)["show"] == own
    assert _reloaded(wd) == own


@pytest.fixture(scope="module")
def _templates(tmp_path_factory):
    """Sweeps to copy from: ``earlier`` (x in 1, 2, 3, run 0), and two later
    runs: ``other`` over other cells, ``same`` over the same cells with
    another fixed value. Run once: each example copies them."""
    base = tmp_path_factory.mktemp("views_templates")
    runs = {
        "earlier": dict(x=multirun([1, 2, 3]), k=0),
        "other": dict(x=multirun([4, 5, 6]), k=1),
        "same": dict(x=multirun([1, 2, 3]), k=1),
    }
    for name, kwargs in runs.items():
        _Grid().run(working_dir=str(base / name), **kwargs)
    return base


@_SETTINGS
@given(
    payload=st.one_of(
        # Valid JSON of the wrong shape: not an object, cells not an object,
        # or a cell entry that is not an object beside ones that are.
        st.recursive(
            st.none() | st.booleans() | st.integers() | _TEXT,
            lambda inner: (
                st.lists(inner, max_size=3) | st.dictionaries(_TEXT, inner, max_size=3)
            ),
            max_leaves=6,
        ).filter(lambda v: not isinstance(v, dict)),
        st.builds(
            lambda cells: {"cells": cells},
            st.one_of(st.lists(st.integers(), max_size=2), _TEXT, st.integers()),
        ),
        st.builds(
            lambda bad: {"cells": {"x=1": {"dir": "0", "status": "completed"}, **bad}},
            st.dictionaries(
                _TEXT.filter(lambda k: k != "x=1"),
                st.one_of(st.integers(), _TEXT, st.lists(st.integers(), max_size=2)),
                min_size=1,
                max_size=2,
            ),
        ),
    )
)
# The reported inputs (#145).
@example(payload=[])
@example(payload={"cells": []})
@example(payload={"cells": {"k": 5}})
def test_a_wrong_shape_manifest_reads_as_none(tmp_path, _templates, payload):
    """A manifest that is valid JSON of the wrong shape scopes nothing: every
    view lists what it lists of the same directory without a manifest, and
    none of them raises.

    Regression: 0.10.1 (#145): such a manifest crashed `show`, `best`,
    `diff` and the export, or scoped the views to the entries it did hold."""
    base = _fresh(tmp_path)
    with_it, without = base / "with", base / "without"
    shutil.copytree(_templates / "same", with_it)
    shutil.copytree(_templates / "same", without)
    (with_it / MANIFEST_FILE).write_text(json.dumps(payload), encoding="utf-8")
    (without / MANIFEST_FILE).unlink()
    views = _views(with_it)
    assert views == _views(without)
    assert views["show"] == {1: 101.0, 2: 102.0, 3: 103.0}


def _a_job_died(
    base: Path,
    templates: Path,
    later: str,
    dead,
    *,
    run_id,
    manifest,
    fresh=False,
    earlier_failed=False,
    tick=False,
):
    """The earlier sweep's directory as the ``later`` sweep leaves it when
    the jobs of the cells in ``dead`` die after Hydra wrote their ``.hydra/``
    snapshot and before they recorded anything: the later sweep's
    multirun.yaml and other cells, and in each dead dir its snapshot over the
    earlier run's record and metrics, or, with ``fresh``, over nothing (a
    dir no earlier run had used). ``run_id=False`` drops the earlier
    record's run id, as a release before it wrote; ``manifest`` brings the
    later sweep's manifest, which says those cells failed. Without it, the
    dir keeps the earlier sweep's manifest, which with ``earlier_failed``
    says the cells it ran in the dead dirs failed (its own failures), and
    with ``tick`` is dated as late as the later sweep's snapshots (a copy
    that lost its files' times, or a coarse clock)."""
    wd = base / "s"
    shutil.copytree(templates / "earlier", wd)
    source = templates / later
    shutil.copy(source / "multirun.yaml", wd / "multirun.yaml")
    for cell in source.glob("[0-9]*"):
        if cell.name in dead:
            shutil.rmtree(wd / cell.name / ".hydra")
            shutil.copytree(cell / ".hydra", wd / cell.name / ".hydra")
        else:
            shutil.rmtree(wd / cell.name)
            shutil.copytree(cell, wd / cell.name)
    snapshots_at = 0
    for name in dead:
        record = wd / name / STATUS_FILE
        if not run_id:
            payload = json.loads(record.read_text())
            del payload["run_id"]
            record.write_text(json.dumps(payload))
        # Hydra wrote the snapshot after the earlier run ended (its record,
        # then its manifest), whatever times the copy kept.
        t = max(record.stat().st_mtime_ns, (wd / MANIFEST_FILE).stat().st_mtime_ns)
        t += 10**9
        for f in (wd / name / ".hydra").iterdir():
            os.utime(f, ns=(t, t))
        snapshots_at = max(snapshots_at, t)
        if fresh:
            for f in (wd / name).iterdir():
                if f.name != ".hydra":
                    f.unlink()
    if manifest:
        payload = json.loads((source / MANIFEST_FILE).read_text())
        for key, entry in payload["cells"].items():
            if entry["dir"] in dead:
                payload["cells"][key] = dict(entry, status="failed", error="died")
        (wd / MANIFEST_FILE).write_text(json.dumps(payload))
        t = snapshots_at + 10**9  # written after the snapshots
        os.utime(wd / MANIFEST_FILE, ns=(t, t))
    else:
        earlier = wd / MANIFEST_FILE
        t = earlier.stat().st_mtime_ns
        if earlier_failed:
            payload = json.loads(earlier.read_text())
            for key, entry in payload["cells"].items():
                if entry["dir"] in dead:
                    payload["cells"][key] = dict(entry, status="failed", error="its")
            earlier.write_text(json.dumps(payload))
        t = snapshots_at if tick else t
        os.utime(earlier, ns=(t, t))
    return wd


@_SETTINGS
@given(
    later=st.sampled_from(["other", "same"]),
    dead=st.lists(st.sampled_from(["0", "1", "2"]), min_size=1, unique=True),
    run_id=st.booleans(),
    manifest=st.booleans(),
    fresh=st.booleans(),
    earlier_failed=st.booleans(),
    tick=st.booleans(),
)
# The reported input (#363): the first cell's job died, in a dir an earlier
# sweep of other cells left.
@example(
    later="other",
    dead=["0"],
    run_id=True,
    manifest=False,
    fresh=False,
    earlier_failed=False,
    tick=False,
)
# Round 8c: the manifest says it failed; and in a dir with no record at all.
@example(
    later="same",
    dead=["1"],
    run_id=True,
    manifest=True,
    fresh=False,
    earlier_failed=False,
    tick=False,
)
@example(
    later="other",
    dead=["0"],
    run_id=True,
    manifest=True,
    fresh=True,
    earlier_failed=False,
    tick=False,
)
@example(
    later="other",
    dead=["2"],
    run_id=True,
    manifest=False,
    fresh=True,
    earlier_failed=False,
    tick=False,
)
# Round 9 (F15): the earlier sweep's manifest says its cell there failed,
# dated with the later sweep's snapshots.
@example(
    later="same",
    dead=["1"],
    run_id=True,
    manifest=False,
    fresh=False,
    earlier_failed=True,
    tick=True,
)
def test_views_list_a_cell_whose_job_died_before_its_record_as_a_reload_does(
    tmp_path, _templates, later, dead, run_id, manifest, fresh, earlier_failed, tick
):
    """In a directory a later sweep reused, a cell whose job died after
    Hydra's snapshot and before it recorded anything has no row of the
    earlier sweep's record in `show`, `best`, `diff` or the CSV export,
    which list the later sweep's other cells with its values, as
    `load_from_dir` does; where the later sweep's manifest says the cell
    failed, every one of them, and the MCP server's `get_failures`, lists it
    failed, as the reload does, with the manifest's error; else none lists
    it, and the reload counts it not run. Whatever the earlier sweep's
    cells, whichever jobs died, and whether the dir kept the earlier
    sweep's record or holds none (``fresh``); and the earlier sweep's
    manifest, which may say its own cells there failed and be dated with
    the later sweep's snapshots, is never the later sweep's word.

    Regression: 0.20.0 (#363): the views listed the earlier sweep's record
    and metrics for such a cell, as if this run's. Regression: unreleased
    (round 8c): the views and `get_failures` left out a cell the reload
    listed failed by its manifest; and a reload raised `FileNotFoundError`
    for a dir with no record at all. Regression: unreleased (round 9, F15):
    an earlier sweep's manifest dated with the snapshots was taken for the
    later sweep's, by its time alone."""
    from mushin.mcp.server import _get_failures

    wd = _a_job_died(
        _fresh(tmp_path),
        _templates,
        later,
        dead,
        run_id=run_id,
        manifest=manifest,
        fresh=fresh,
        earlier_failed=earlier_failed,
        tick=tick,
    )
    grid = [4, 5, 6] if later == "other" else [1, 2, 3]
    died = {grid[int(name)] for name in dead}
    live = {x: x + 100.0 for x in grid if x not in died}
    other = {x: "failed" for x in died} if manifest else {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a reload of failed cells warns
        _assert_views_list(wd, live, grid, other)
        # Beside the later sweep, the dead cells are the only difference.
        compared = mushin.diff(wd, _templates / later)
        loaded = _Grid().load_from_dir(wd, "mushin_metrics.json")
        failures = _get_failures(wd)["failures"]
    assert compared.only_in_a == []
    gone = [] if manifest else [{"x": x} for x in sorted(died)]
    assert compared.only_in_b == gone
    assert all(d == 0 for r in compared.rows for _, _, d in r["deltas"].values())
    expected = sorted((f"x={x}", "died") for x in died) if manifest else []
    assert sorted((f["combo"], f["exception"]) for f in loaded.failures) == expected
    assert sorted((f["combo"], f["error"]) for f in failures) == expected


#: The (z, a) cells `_Pair`'s task fails, set per example.
_PAIR_FAILS: set = set()


class _Pair(MultiRunMetricsWorkflow):
    @staticmethod
    def task(z, a):
        if (z, a) in _PAIR_FAILS:
            raise RuntimeError(f"boom z={z} a={a}")
        return dict(v=float(10 * z + a))


def _dataset_values(ds, params: list) -> dict:
    """``{combo key: v}`` of each cell of ``ds`` that has a value, each cell
    taken by its position. xarray holds a None coordinate as NaN: none of
    these tests sweeps a NaN, so a NaN coordinate is the cell of None."""
    values = {}
    if "v" not in ds:
        return values
    labels = [
        [None if isinstance(c, float) and c != c else c for c in ds[p].values.tolist()]
        for p in params
    ]
    for at in itertools.product(*(range(len(axis)) for axis in labels)):
        value = float(ds["v"].isel(dict(zip(params, at, strict=True))))
        if value == value:
            point = {p: labels[n][i] for n, (p, i) in enumerate(zip(params, at))}
            values[combo_key(point)] = value
    return values


def _as_coordinate(values: list) -> list:
    """``values``, one axis's, as the dataset's coordinate holds them: run()
    passes an axis's values to xarray as one list, which types them together
    (an int beside a float is the float, `1` beside `1000.0` is `1.0`;
    beside a text, the text `'1'`). A NaN is None, as `_dataset_values`
    reads it."""
    import xarray as xr

    held = xr.Dataset(coords={"x": values})["x"].values.tolist()
    return [None if isinstance(c, float) and c != c else c for c in held]


def _exported_value(text: str):
    """A value of the export's CSV as its reader reads it back: None for an
    empty cell (none of these tests sweeps ''), and a dict or list from the
    JSON text the export writes one as, where it writes one so."""
    if text == "":
        return None
    if text[:1] in "[{":
        try:
            return json.loads(text)
        except ValueError:  # not JSON: a value the export writes as text
            pass
    return text


def _every_reader(wd: Path, workflow, params: list) -> dict:
    """What every reader gives of ``wd``'s cells, by combo key: `show`'s,
    the export's and `diff`'s cells with their status (and value), the
    reload's values and failures (with its error), and the MCP server's
    failures (with its error, and whether its traceback is the error's)."""
    from mushin.mcp.server import _get_failures

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
        header, *body = _csv_rows(export.table(wd))
        compared = mushin.diff(wd, wd)
        loaded = workflow().load_from_dir(wd, "mushin_metrics.json")
        ds = loaded.to_xarray()
        failures = _get_failures(wd)["failures"]

    def key(row: dict) -> str:
        return combo_key({p: row[p] for p in params})

    exported = [
        {k: _exported_value(v) for k, v in zip(header, line, strict=True)}
        for line in body
    ]
    values = _dataset_values(ds, params)
    # The latest run's rows, and those `show` lists as another run's.
    latest = None if shown.progress is None else shown.progress.run_id[:8]
    own = [r for r in shown.rows if r.get("run", latest) == latest]
    others = [r for r in shown.rows if r.get("run", latest) != latest]
    return {
        "show": {key(r): (r["status"], r.get("v")) for r in own},
        "show_others": {key(r): (r["status"], r.get("v")) for r in others},
        "show_columns": {tuple(list(r)[: len(params)]) for r in shown.rows},
        "export_header": header[: len(params)],
        "export": {key(r): r["status"] for r in exported},
        "diff": sorted(key(r) for r in compared.rows),
        "reload": values,
        "reload_failed": {f["combo"]: f["exception"] for f in loaded.failures},
        "mcp": {f["combo"]: f["error"] for f in failures},
        "mcp_tracebacks": {
            f["combo"]: f["traceback"].strip().splitlines()[-1]
            for f in failures
            if "traceback" in f
        },
        "mcp_hidden": {
            f["combo"]: f["traceback_error"] for f in failures if "traceback_error" in f
        },
    }


@_SETTINGS
@given(
    zs=st.lists(st.integers(1, 3), min_size=1, max_size=2, unique=True),
    as_=st.lists(st.integers(1, 3), min_size=1, max_size=2, unique=True),
    fails=st.sets(st.tuples(st.integers(1, 3), st.integers(1, 3)), max_size=2),
    layout=st.sampled_from(["before records", "0.20", "0.21", "0.21, copied"]),
)
# F18: one failed, one completed; G10: as 0.20 left them; H8, J13: as 0.21
# left them, as written and copied without its files' times.
@example(zs=[2, 1], as_=[1], fails={(2, 1)}, layout="before records")
@example(zs=[2, 1], as_=[1], fails={(2, 1)}, layout="0.20")
@example(zs=[2, 1], as_=[1], fails={(2, 1)}, layout="0.21")
@example(zs=[2, 1], as_=[1], fails={(2, 1)}, layout="0.21, copied")
def test_a_sweep_an_earlier_mushin_left_reads_alike_in_every_reader(
    tmp_path, zs, as_, fails, layout
):
    """A sweep as an earlier mushin left it: from before cell records (no
    records, no run named anywhere), as 0.20 did (records and snapshots
    name their run, the manifest none), or as 0.21 did (all name their
    run), as written or copied without its files' times; either way its
    error files have no line naming their run. Every reader takes each cell
    alike, as a reload reads it: `show`, the export and `diff` list the
    completed cells with the reload's values and the failed ones failed, as
    the reload and the MCP server's `get_failures` do, with the manifest's
    error and the cell's own traceback, by its age alone (it dates between
    its snapshot and the manifest, which a copy that lost the times no
    longer shows: then no traceback is shown, saying why); and the views
    keep the grid's column order (z, a).

    Regression: unreleased (round 9, F18): the views listed only the failed
    cells of a sweep from before records, which only the manifest's failure
    rule reached; (F19) a row only the manifest gives had its combo in the
    key's (alphabetical) order; (round 10, G10) a 0.20 sweep's failed
    records had their tracebacks hidden as another run's."""
    from _sweep_files import (
        as_before_records,
        as_mushin_0_20,
        as_mushin_0_21,
        copied_without_times,
    )

    wd = _fresh(tmp_path) / "s"
    _PAIR_FAILS.clear()
    _PAIR_FAILS.update(fails)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _Pair().run(
                z=multirun(zs), a=multirun(as_), working_dir=str(wd), on_error="nan"
            )
    finally:
        _PAIR_FAILS.clear()
    if layout == "before records":
        as_before_records(wd)
    elif layout == "0.20":
        as_mushin_0_20(wd)
    else:
        as_mushin_0_21(wd)
    if layout.endswith("copied"):
        copied_without_times(wd)

    said = _every_reader(wd, _Pair, ["z", "a"])
    cells = [{"z": z, "a": a} for z in zs for a in as_]
    failed = {combo_key(c) for c in cells if (c["z"], c["a"]) in fails}
    done = {
        combo_key(c): float(10 * c["z"] + c["a"])
        for c in cells
        if combo_key(c) not in failed
    }
    assert said["reload"] == done
    assert set(said["reload_failed"]) == failed
    assert said["mcp"] == said["reload_failed"]
    assert all(e and e.startswith("RuntimeError('boom") for e in said["mcp"].values())
    # An error file names no run here: it is the failure's by its age alone,
    # which a copy that lost the files' times leaves undated (J13).
    copied = layout.endswith("copied")
    assert said["mcp_tracebacks"] == {
        k: f"RuntimeError: {e[len('RuntimeError(') + 1 : -2]}"
        for k, e in said["mcp"].items()
        if not copied
    }
    assert set(said["mcp_hidden"]) == (set(said["mcp"]) if copied else set())
    assert all("names no run" in why for why in said["mcp_hidden"].values())
    assert said["show"] == {
        **{k: ("completed", v) for k, v in done.items()},
        **{k: ("failed", None) for k in failed},
    }
    assert said["export"] == {k: s for k, (s, _) in said["show"].items()}
    assert said["diff"] == sorted(said["show"])
    assert said["show_columns"] == {("z", "a")}
    assert said["export_header"] == ["z", "a"]


#: The x `_Shuffled`'s task fails at, set per example.
_SHUFFLED_FAILS: set = set()
#: Strings a `str` field sweeps that Hydra's choice() and shuffle() write
#: bare, so each job's override reads back as another type, which the field
#: takes back as the string ("1" as 1, "True" as True), beside one that
#: reads back as itself; and two that do not reach the task as written that
#: way ("1e3" as "1000.0"; "null" fails in its job). run()'s own `multirun`
#: writes those two quoted, in a comma sweep, so each job gets every one of
#: them as written. "0" is what an earlier run swept, in the `late` layout.
_STRINGS = ("0", "1", "1.0", "True", "a1", "1e3", "null")
_BARE_MISREAD = ("1e3", "null")


def _shuffled_value(x) -> float:
    """The metric `_Shuffled`'s task reports for ``x``: its own number, or,
    for a string, one of its own."""
    return float(x) if isinstance(x, int) else float(_STRINGS.index(x))


class _Shuffled(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        if x in _SHUFFLED_FAILS:
            raise RuntimeError(f"boom x={x}")
        return dict(v=_shuffled_value(x))


@dataclass
class _StrX:
    x: str = "z"


class _ShuffledStr(_Shuffled):
    """`_Shuffled` over a ``str`` field, which takes back as a string a
    swept value its job read as a number or a bool."""

    def __init__(self):
        super().__init__(eval_task_cfg=_StrX)


@_SETTINGS
@given(
    xs=st.one_of(
        st.lists(st.integers(1, 9), min_size=2, max_size=4, unique=True),
        st.lists(st.sampled_from(_STRINGS[1:]), min_size=2, max_size=4, unique=True),
    ),
    pick=st.integers(0, 3),
    damage=st.sampled_from(["none", "lost", "late", "before records"]),
    shuffled=st.booleans(),
)
@example(xs=[1, 2, 3], pick=0, damage="lost", shuffled=True)  # the reported inputs
@example(xs=[1, 2, 3], pick=0, damage="before records", shuffled=True)
@example(xs=[1, 2, 3], pick=0, damage="late", shuffled=True)
# J11's: a str field swept with strings its jobs read back as numbers.
@example(xs=["1", "1.0", "a1"], pick=1, damage="lost", shuffled=False)
@example(xs=["1", "True", "a1"], pick=2, damage="before records", shuffled=False)
@example(xs=["1", "True"], pick=0, damage="late", shuffled=True)
@example(xs=["1", "1e3", "null"], pick=0, damage="none", shuffled=False)
def test_a_shuffled_sweep_reads_alike_in_every_reader(
    tmp_path, xs, pick, damage, shuffled
):
    """A sweep over `shuffle(...)`, which Hydra's basic sweeper runs in a
    random order, so its job numbers are no grid positions, or over run()'s
    own `multirun`; of ints, or of strings on a ``str`` field that its jobs
    read back as numbers or bools where Hydra's shuffle() writes them bare,
    which the field takes back as strings (run()'s `multirun` writes those
    as `choice()` does, and a comma sweep quotes those the field would
    not get as written). One cell fails; its
    dir then loses its record, or a late job of an earlier run writes its
    own there, or the whole sweep is laid out as a mushin from before
    records left it. Every reader reads each dir as the cell its job's own
    overrides name: the reload's values and failures (with the manifest's
    error) are the cells' own, as `show`, the export, `diff` and the MCP
    server's `get_failures` list them. A raw shuffle() of a string its job
    would not read back as written is left out: it is Hydra's own grammar,
    which `_RECEIVED`'s test reads.

    Regression: unreleased (round 11, H7): the reload keyed a dir with no
    record that stands by its job number as a grid position, so the failed
    cell was lost, and a sweep from before records read its values onto
    other cells. (Round 12, J11): it matched a job's override to its
    element by the type the job read it back as, so a string read back as
    a number named no cell: the failed cell was lost, and a sweep from
    before records lost every result."""
    from _sweep_files import as_before_records
    from mushin._sweep_io import METRICS_FILE

    strings = isinstance(xs[0], str)
    workflow = _ShuffledStr if strings else _Shuffled
    if strings and shuffled and set(xs) & set(_BARE_MISREAD):
        return
    failing = xs[pick % len(xs)]
    wd = _fresh(tmp_path) / "s"
    _SHUFFLED_FAILS.clear()
    _SHUFFLED_FAILS.add(failing)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if damage == "late":
                workflow().run(x=multirun(["0" if strings else 0]), working_dir=str(wd))
                held = {
                    n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)
                }
            if shuffled:
                # A key of the str field's config, else one added to none.
                key = "x" if strings else "+x"
                written = ",".join(map(_to_override_element, xs))
                overrides = [f"{key}=shuffle({written})"]
                workflow().run(overrides=overrides, working_dir=str(wd), on_error="nan")
            else:
                workflow().run(x=multirun(xs), working_dir=str(wd), on_error="nan")
    finally:
        _SHUFFLED_FAILS.clear()
    (cell,) = [
        d
        for d in wd.glob("[0-9]*")
        if json.loads((d / STATUS_FILE).read_text())["combo"]["x"] == failing
    ]
    if damage == "lost":
        (cell / STATUS_FILE).unlink()
    elif damage == "late":
        t = (cell / ".hydra" / "hydra.yaml").stat().st_mtime_ns + 10**9
        for name, content in held.items():
            (cell / name).unlink(missing_ok=True)
            (cell / name).write_bytes(content)
            os.utime(cell / name, ns=(t, t))
    elif damage == "before records":
        as_before_records(wd)

    said = _every_reader(wd, workflow, ["x"])
    error = f"RuntimeError('boom x={failing}')"
    done = {combo_key({"x": x}): _shuffled_value(x) for x in xs if x != failing}
    assert said["reload"] == done
    assert said["reload_failed"] == said["mcp"] == {combo_key({"x": failing}): error}
    assert said["show"] == {
        **{k: ("completed", v) for k, v in done.items()},
        combo_key({"x": failing}): ("failed", None),
    }
    earlier = combo_key({"x": "0" if strings else 0})
    assert said["show_others"] == (
        {earlier: ("completed", 0.0)} if damage == "late" else {}
    )
    assert said["export"] == {k: s for k, (s, _) in said["show"].items()}
    assert said["diff"] == sorted(said["show"])


#: Swept values (strings, and ints on a float field), by field type, and
#: what each reaches its task as: written bare, as Hydra's choice() and
#: shuffle() write each job's value (their quotes dropped, the job parses the
#: text again), and written as a comma list writes it (quoted); then the
#: field converts it.
_RECEIVED = {
    "str": (
        {"1e3": "1000.0", "1.50": "1.5", "1.5": "1.5", "0x10": "0x10"}
        | {" 1": " 1", "a": "a"},
        {x: x for x in ("1e3", "1.50", "1.5", "0x10", " 1", "a")},
    ),
    "float": (
        {"1": 1.0, "2": 2.0, "1e3": 1000.0, "1.0": 1.0, " 1": 1.0, 3: 3.0, 4: 4.0},
    )
    * 2,
    "int": ({" 1": 1, "1": 1, "2": 2},) * 2,
    # A bare 'null' reaches a field that takes None as None (round 13, K3).
    "optional str": (
        {"null": None, "a": "a", "1e3": "1000.0"},
        {"null": "null", "a": "a", "1e3": "1e3"},
    ),
    "any": (
        {"null": None, "a": "a", "1e3": 1000.0, "1": 1},
        {"null": "null", "a": "a", "1e3": "1e3", "1": "1"},
    ),
}
#: The value (its repr) `_Receiving` tasks fail at, set per example.
_RECEIVED_FAILS: set = set()


def _received_metric(x) -> float:
    """The metric a `_Receiving` task reports for the value it received."""
    return float(sum(map(ord, repr(x))))


def _receiving(field: str):
    """A workflow whose task takes ``x`` through a ``field``-typed config."""
    # Built, not annotated: this module's annotations are text.
    typ = {
        "str": str,
        "float": float,
        "int": int,
        "optional str": str | None,
        "any": Any,
    }[field]
    default = typ() if field in ("str", "float", "int") else None
    config = make_dataclass("Config", [("x", typ, default)])

    class Receiving(MultiRunMetricsWorkflow):
        def __init__(self):
            super().__init__(eval_task_cfg=config)

        @staticmethod
        def task(x):
            if repr(x) in _RECEIVED_FAILS:
                raise RuntimeError(f"boom x={x!r}")
            return dict(v=_received_metric(x))

    return Receiving


_RECEIVING = {field: _receiving(field) for field in _RECEIVED}
_RECEIVED_CASES = [
    (field, form, list(xs))
    for field, (bare, quoted) in _RECEIVED.items()
    for form in ("shuffle", "choice", "list")
    for size in (2, 3)
    for xs in itertools.combinations(
        sorted(quoted if form == "list" else bare, key=repr), size
    )
]


def _what_a_run_says(wf, params: list) -> dict:
    """An in-process (or reloaded) workflow's word on its cells, by combo
    key: its dataset's values, its failures and skipped cells, and whether
    it is complete."""
    return {
        "values": _dataset_values(wf.to_xarray(), params),
        "failed": sorted(f["combo"] for f in wf.failures),
        "skipped": sorted(s["combo"] for s in wf.skipped),
        "complete": wf.is_complete,
    }


@_SETTINGS
@given(
    case=st.sampled_from(_RECEIVED_CASES),
    order=st.randoms(use_true_random=False),
    fails=st.booleans(),
)
# The reported inputs: '1e3' and '1.50' on a str field, '1' and '2' on a
# float field, ' 1' on an int field, through shuffle() and a comma list.
@example(case=("str", "shuffle", ["1e3", "a"]), order=None, fails=False)
@example(case=("str", "list", ["1e3", "a"]), order=None, fails=True)
@example(case=("str", "choice", ["1.50", "a"]), order=None, fails=True)
@example(case=("float", "list", ["1", "2"]), order=None, fails=False)
@example(case=("float", "list", [3, 4]), order=None, fails=True)  # ints, as floats
@example(case=("float", "shuffle", ["1", "2"]), order=None, fails=True)
@example(case=("int", "list", [" 1", "2"]), order=None, fails=True)
@example(case=("int", "shuffle", [" 1", "2"]), order=None, fails=False)
# K3: a bare 'null' reaches an Optional[str] or untyped field as None.
@example(case=("optional str", "shuffle", ["null", "a"]), order=None, fails=False)
@example(case=("any", "choice", ["null", "a"]), order=None, fails=True)
# Two that reach the task as one value: refused.
@example(case=("str", "choice", ["1.5", "1.50"]), order=None, fails=False)
@example(case=("float", "list", ["1", "1.0"]), order=None, fails=False)
# An untyped field's int beside a float: the dataset's axis is float (#520),
# through choice() and shuffle(), a cell that fails among them.
@example(case=("any", "choice", ["1", "1e3"]), order=None, fails=False)
@example(case=("any", "shuffle", ["1", "1e3"]), order=None, fails=False)
@example(case=("any", "shuffle", ["1", "1e3"]), order=None, fails=True)
@example(case=("any", "choice", ["1e3", "1"]), order=None, fails=True)
def test_every_reader_names_a_cell_by_the_value_its_job_received(
    tmp_path, case, order, fails
):
    """An undamaged sweep over raw overrides whose element text is not the
    value its task receives (a bare '1e3' reaches a `str` field as
    '1000.0', a `float` field takes '1' as 1.0, an `int` field ' 1' as 1):
    every reader names each cell by the value its job received, with its
    value: `show`, the export, `diff`, the MCP server's `get_failures`, and
    the dataset, failures, skipped cells and completeness of the run in
    process and of its reload. The dataset names it by that value as its
    axis's coordinate holds it, typed with the axis's other values
    (`_as_coordinate`): an untyped field's `1` beside `1e3` is `1.0`. Two
    values that reach the task as one are refused by run(), before anything
    is written.

    Regression: unreleased (round 12): the dataset's grid held each element
    as written, so a cell keyed by its job's value was in no grid cell: its
    result was dropped (NaN, counted not run), in process and on reload,
    while `show` listed it completed. (Round 13, K3): so was one whose job
    received None, which no coordinate took. The property itself (#520):
    it named the dataset's cell by the job's own value, so the nightly
    profile's int `1` beside a float on an untyped field, which the float
    axis holds as `1.0`, failed it though every reader found the cell."""
    from mushin._sweep_io import METRICS_FILE

    field, form, xs = case
    xs = list(xs)
    if order is not None:
        order.shuffle(xs)
    bare, quoted = _RECEIVED[field]
    received = [(quoted if form == "list" else bare)[x] for x in xs]
    written = ",".join(map(_to_override_element, xs))
    override = {
        "shuffle": f"x=shuffle({written})",
        "choice": f"x=choice({written})",
        "list": f"x={written}",
    }[form]
    workflow = _RECEIVING[field]
    wd = _fresh(tmp_path) / "s"
    keys = [combo_key({"x": r}) for r in received]
    if len(set(keys)) < len(keys):
        with pytest.raises(ValueError, match="duplicate sweep values"):
            workflow().run(overrides=[override], working_dir=str(wd))
        assert not wd.exists()
        return
    failing = received[0] if fails else None
    _RECEIVED_FAILS.clear()
    _RECEIVED_FAILS.update([repr(failing)] if fails else [])
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = workflow()
            ran.run(overrides=[override], working_dir=str(wd), on_error="nan")
            in_process = _what_a_run_says(ran, ["x"])
            reloaded = _what_a_run_says(
                workflow().load_from_dir(wd, METRICS_FILE), ["x"]
            )
    finally:
        _RECEIVED_FAILS.clear()

    said = _every_reader(wd, workflow, ["x"])
    failed = [combo_key({"x": failing})] if fails else []
    done = {
        k: _received_metric(r)
        for k, r in zip(keys, received, strict=True)
        if k not in failed
    }
    # The dataset's cells, by the values as its coordinate holds them; `show`,
    # the export and `diff` name each by its record, the job's own value.
    in_dataset = {
        combo_key({"x": label}): _received_metric(r)
        for label, r, k in zip(_as_coordinate(received), received, keys, strict=True)
        if k not in failed
    }
    assert (
        in_process
        == reloaded
        == {
            "values": in_dataset,
            "failed": failed,
            "skipped": [],
            "complete": not fails,
        }
    )
    assert said["reload"] == in_dataset
    assert sorted(said["reload_failed"]) == sorted(said["mcp"]) == failed
    assert said["show"] == {
        **{k: ("completed", v) for k, v in done.items()},
        **{k: ("failed", None) for k in failed},
    }
    assert said["export"] == {k: s for k, (s, _) in said["show"].items()}
    assert said["diff"] == sorted(said["show"])


class _Color(enum.Enum):
    RED = 1
    BLUE = 2


class _Colored(MultiRunMetricsWorkflow):
    """A workflow whose config types ``x`` as `_Color`; its BLUE cell fails."""

    def __init__(self):
        config = make_dataclass(
            "Config", [("x", _Color, dataclasses.field(default=_Color.RED))]
        )
        super().__init__(eval_task_cfg=config)

    @staticmethod
    def task(x):
        if x is _Color.BLUE:
            raise RuntimeError("boom")
        return dict(v=float(x.value))


def test_an_enum_field_names_each_cell_as_its_record_does(tmp_path):
    """A sweep of an Enum field's members by name (``multirun(["RED",
    "BLUE"])``): each job receives the member, which its record names
    (``_Color.RED``), and every reader names the cell so, with its value:
    the dataset, failures, skipped cells and completeness in process and on
    reload, `show`, the export, `diff` and the MCP server.

    Regression: unreleased (round 13, K3): the grid held each name as
    written, so in process every cell was NaN, while the reload (whose
    config, read back from each snapshot, holds the name) had the values
    under the names, and `show` listed the members."""
    from mushin._sweep_io import METRICS_FILE

    wd = _fresh(tmp_path) / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ran = _Colored()
        ran.run(x=multirun(["RED", "BLUE"]), working_dir=str(wd), on_error="nan")
        in_process = _what_a_run_says(ran, ["x"])
        reloaded = _what_a_run_says(_Colored().load_from_dir(wd, METRICS_FILE), ["x"])
    said = _every_reader(wd, _Colored, ["x"])
    red, blue = (combo_key({"x": str(c)}) for c in (_Color.RED, _Color.BLUE))
    expected = {
        "values": {red: 1.0},
        "failed": [blue],
        "skipped": [],
        "complete": False,
    }
    assert in_process == reloaded == expected
    assert said["reload"] == {red: 1.0}
    assert sorted(said["mcp"]) == [blue]
    assert said["show"] == {red: ("completed", 1.0), blue: ("failed", None)}
    assert said["export"] == {red: "completed", blue: "failed"}
    assert said["diff"] == sorted(said["show"])


class _Plain(BaseWorkflow):
    """A `BaseWorkflow`, whose records name no swept value: each cell's combo
    is empty."""

    @staticmethod
    def task(x, tag):
        return dict(v=float(x))

    def jobs_post_process(self):
        pass


@pytest.mark.parametrize("tag", ["plain", "${oc.env:MUSHIN_TEST_TAG,plain}"])
def test_every_cell_of_a_base_workflow_sweep_is_its_own_row(tmp_path, tag):
    """A `BaseWorkflow` sweep, whose records name no swept value, has one row
    per cell in `show` and the export, its progress counts every cell, and
    `best` looks at them all, beside a fixed override, plain or holding an
    interpolation.

    Regression: unreleased (round 15, N2): `show` and the export kept one
    row per cell key, and every cell's key was the empty combo's, so they
    listed only the last cell; `best(mode="min")` took it, and the progress
    line counted 1 of 3 cells done."""
    wd = _fresh(tmp_path) / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Plain().run(x=multirun([1, 2, 3]), tag=tag, working_dir=str(wd))
        shown = mushin.show(wd)
        exported = export.table(wd).splitlines()
        best = mushin.best(wd, "v", mode="min")
    assert sorted(row["v"] for row in shown.rows) == [1.0, 2.0, 3.0]
    assert exported[1:] == ["completed,1.0", "completed,2.0", "completed,3.0"]
    assert (best.value, best.dir) == (1.0, wd / "0")
    assert (shown.progress.cells, shown.progress.completed) == (3, 3)


#: The job numbers `_JobFailing`'s task fails at, set per test.
_FAILING_JOBS: set = set()


class _JobFailing(_RECEIVING["float"]):
    """`_RECEIVING["float"]`, failing at the jobs `_FAILING_JOBS` names, so
    one of two jobs that received one value can fail."""

    @staticmethod
    def task(x):
        from hydra.core.hydra_config import HydraConfig

        if HydraConfig.get().job.num in _FAILING_JOBS:
            raise RuntimeError(f"boom x={x!r}")
        return dict(v=_received_metric(x))


@pytest.mark.parametrize(
    "fails, lost, fixed",
    [
        ((), False, []),
        ((0,), False, []),
        ((1,), False, []),
        ((2,), True, []),
        ((1,), False, ["+y=5", "+tag=${y}"]),
        ((0,), False, ["+tag=${oc.env:MUSHIN_TEST_UNSET,plain}"]),
    ],
)
def test_a_sweep_two_of_whose_values_reached_its_task_as_one_reads_alike(
    tmp_path, monkeypatch, fails, lost, fixed
):
    """A sweep an earlier mushin ran, two of whose values reached the task
    as one (1 and 1.0 on a `float` field, jobs 0 and 1, which run() now
    refuses): one cell, the last of its jobs (job 1), as its manifest lists
    it, in every reader, with one row: the dataset, failures, skipped cells
    and completeness in process and on reload, `show`, the export, `diff`
    and the MCP server; whichever of the two jobs failed. So too when the
    cell after them, x=2, failed and its dir lost its record: its job's own
    overrides name it, the grid's third element, though the grid has two
    cells.

    Regression: unreleased (round 12): the grid held 1 and 1.0 as two
    cells, and neither was the one the jobs were keyed by. (Round 13, K2):
    `show` and the export listed the cell twice, and with one of its jobs
    failed, the run, its reload, `show` and the MCP server disagreed on
    whether it failed. (Round 14, M8): beside a fixed override holding an
    interpolation (``tag=${y}``), which names no cell, `show` and the
    export still listed the cell twice."""
    import mushin.workflows as workflows
    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    # run()'s guards off, as before them, so the sweep runs: the guard on
    # values as their field reads them takes none, and an earlier mushin
    # let values equal in Python through.
    monkeypatch.setattr(
        workflows,
        "_as_jobs_take",
        lambda cfg, key, values: [workflows._NOT_TAKEN] * len(values),
    )
    monkeypatch.setattr(workflows, "_equal_in_python", lambda values: [])
    wd = _fresh(tmp_path) / "s"
    _FAILING_JOBS.clear()
    _FAILING_JOBS.update(fails)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _JobFailing()
            ran.run(
                overrides=["x=1,1.0,2", *fixed], working_dir=str(wd), on_error="nan"
            )
            in_process = _what_a_run_says(ran, ["x"])
    finally:
        _FAILING_JOBS.clear()
    if lost:
        (wd / "2" / STATUS_FILE).unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = _what_a_run_says(
            _JobFailing().load_from_dir(wd, METRICS_FILE), ["x"]
        )
        rows = [(row["x"], row["status"]) for row in mushin.show(wd).rows]
        exported = export.table(wd).splitlines()[1:]
    said = _every_reader(wd, _JobFailing, ["x"])
    # The cell x=1.0 is job 1's: failed when job 1 failed, whatever job 0 did.
    failed = sorted({1: "x=1.0", 2: "x=2.0"}[j] for j in fails if j != 0)
    done = {
        k: _received_metric(v)
        for k, v in (("x=1.0", 1.0), ("x=2.0", 2.0))
        if k not in failed
    }
    expected = {
        "values": done,
        "failed": failed,
        "skipped": [],
        "complete": not failed,
    }
    assert reloaded == expected
    if not lost:
        assert in_process == expected
    assert said["reload"] == done
    assert sorted(said["mcp"]) == failed
    assert sorted(rows) == sorted(
        (float(k[2:]), "failed" if k in failed else "completed")
        for k in ("x=1.0", "x=2.0")
    )
    assert len(exported) == 2
    assert said["show"] == {
        **{k: ("completed", v) for k, v in done.items()},
        **{k: ("failed", None) for k in failed},
    }
    assert said["export"] == {k: s for k, (s, _) in said["show"].items()}
    assert said["diff"] == sorted(said["show"])


#: The `momentum` of each dict a `_Momentum` task ran with, in order.
_MOMENTUM_RAN: list = []


class _Momentum(MultiRunMetricsWorkflow):
    """Takes a swept dict, failing at the jobs `_FAILING_JOBS` names; its
    metric is its job's number plus one, so a reader's value says whose."""

    @staticmethod
    def task(optim):
        from hydra.core.hydra_config import HydraConfig

        num = HydraConfig.get().job.num
        _MOMENTUM_RAN.append(optim["momentum"])
        if num in _FAILING_JOBS:
            raise RuntimeError(f"boom job {num}")
        return dict(v=float(num + 1))


@pytest.mark.parametrize("fails", [(), (0,), (1,)])
@pytest.mark.parametrize("lr", ["${base_lr}", 0.1], ids=["interpolated", "plain"])
def test_two_dicts_their_jobs_merge_into_one_value_run_as_one_cell(tmp_path, lr, fails):
    """Two dicts that each job merges into one value (`{'momentum': 0.5}`
    and `{'momentum': 0.5, 'lr': 0.1}`, onto a default whose `lr` is 0.1,
    written so or as `${base_lr}`) are compared as written, so the sweep
    runs, and reads as one cell, the value both jobs received, the last of
    its jobs (job 1), whichever job failed: the dataset in process and on
    reload, `show`, the export, `diff`, and the MCP server's failures.

    Regression: unreleased (round 16, P1): the guard read each dict as its
    job merges it, with the default's interpolation unresolved, so it let
    the pair through where it refused the same pair onto a plain default,
    and the docs promised the refusal of both. Lists and dicts are now
    compared as written only."""
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    config = OmegaConf.create({"base_lr": 0.1, "optim": {"lr": lr, "momentum": 0.9}})
    wd = _fresh(tmp_path) / "s"
    _FAILING_JOBS.clear()
    _FAILING_JOBS.update(fails)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _Momentum(config)
            ran.run(
                optim=multirun([{"momentum": 0.5}, {"momentum": 0.5, "lr": 0.1}]),
                working_dir=str(wd),
                on_error="nan",
            )
    finally:
        _FAILING_JOBS.clear()
    received = {"lr": 0.1, "momentum": 0.5}
    cell = combo_key({"optim": received})
    failed = 1 in fails  # the cell is job 1's, whatever job 0 did
    expected = {
        "values": {} if failed else {cell: 2.0},
        "failed": [cell] if failed else [],
        "skipped": [],
        "complete": not failed,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = _Momentum().load_from_dir(wd, METRICS_FILE)
        shown = mushin.show(wd)
        _, *exported = _csv_rows(export.table(wd))
        compared = mushin.diff(wd, wd).rows
        mcp = _get_failures(wd)["failures"]
    for w in (ran, reloaded):
        assert w.to_xarray()["optim"].values.tolist() == [received]
        assert _what_a_run_says(w, ["optim"]) == expected
    status = "failed" if failed else "completed"
    assert [(r["optim"], r["status"], r.get("v")) for r in shown.rows] == [
        (received, status, None if failed else 2.0)
    ]
    assert (shown.progress.cells, shown.progress.completed) == (1, int(not failed))
    # With no cell completed, the export has no metric column.
    # A dict param is written as its JSON text, as any non-scalar value.
    assert exported == [[json.dumps(received), status, *([] if failed else ["2.0"])]]
    assert [combo_key({"optim": r["optim"]}) for r in compared] == [cell]
    assert [f["combo"] for f in mcp] == expected["failed"]


@pytest.mark.config_group("optim")
@pytest.mark.parametrize(
    "group",
    [False, True],
    ids=["not a group", "a group the defaults list names with no option"],
)
@pytest.mark.parametrize("lr", ["${base_lr}", 0.1], ids=["interpolated", "plain"])
def test_a_failed_dict_cell_whose_record_is_lost_is_named_as_its_job_received_it(
    tmp_path, restore_config_group, lr, group
):
    """A dict that sets only some fields of its key's default
    (`{'momentum': 0.5}` onto `{lr: 0.1, momentum: 0.9}`, its `lr` written
    so or as `${base_lr}`), whose cell failed and then lost its status
    record, is named by the value its job received, the dict merged into
    the default, which its Hydra snapshot holds: by the reload's coordinate
    and failures, as in process, and by `show` (that dict, not its text),
    the export, `diff` and the MCP server's `get_failures`. The other cell,
    whose record holds its value, is named by it alike. A resume then
    reruns only the failed cell, in its own dir. So too where the key is a
    config group's that the defaults list names with no option
    (`optim: null`), which Hydra records as a choice of None: no option.

    Regression: unreleased (#447): with no record, the reload kept the
    element as written, `{'momentum': 0.5}`, and `show`, `diff` and the
    export gave the text of the manifest's key for the merged value. With
    `optim: null`, the reload and `show` took the choice of None for an
    option, and did the same (#470 review)."""
    from hydra.core.config_store import ConfigStore

    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    config = OmegaConf.create({"base_lr": 0.1, "optim": {"lr": lr, "momentum": 0.9}})
    if group:
        ConfigStore.instance().store(
            group="optim", name="sgd", node={"lr": 0.5, "momentum": 0.0}
        )
        config.defaults = ["_self_", {"optim": None}]
    wd = _fresh(tmp_path) / "s"
    sweep = dict(
        optim=multirun([{"momentum": 0.5}, {"momentum": 0.7}]),
        working_dir=str(wd),
        on_error="nan",
    )
    _FAILING_JOBS.clear()
    _FAILING_JOBS.add(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _Momentum(config)
            ran.run(**sweep)
    finally:
        _FAILING_JOBS.clear()
    received = [{"lr": 0.1, "momentum": m} for m in (0.5, 0.7)]
    failed, done = (combo_key({"optim": r}) for r in received)
    expected = {
        "values": {done: 2.0},
        "failed": [failed],
        "skipped": [],
        "complete": False,
    }
    assert ran.to_xarray()["optim"].values.tolist() == received
    assert _what_a_run_says(ran, ["optim"]) == expected
    (wd / "0" / STATUS_FILE).unlink()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = _Momentum().load_from_dir(wd, METRICS_FILE)
        shown = mushin.show(wd)
        _, *exported = _csv_rows(export.table(wd))
        compared = mushin.diff(wd, wd).rows
        mcp = _get_failures(wd)["failures"]
    assert reloaded.to_xarray()["optim"].values.tolist() == received
    assert _what_a_run_says(reloaded, ["optim"]) == expected
    assert [(r["optim"], r["status"]) for r in shown.rows] == [
        (received[0], "failed"),
        (received[1], "completed"),
    ]
    assert exported == [
        [json.dumps(received[0]), "failed", ""],
        [json.dumps(received[1]), "completed", "2.0"],
    ]
    assert [r["optim"] for r in compared] == received
    assert [f["combo"] for f in mcp] == [failed]
    # A resume after the reload matches each cell to its dir: it reruns
    # only the failed cell, in dir 0, and adds no dir.
    _MOMENTUM_RAN.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        resumed = _Momentum(config)
        resumed.run(**sweep, resume=True)
    assert _MOMENTUM_RAN == [0.5]
    assert sorted(p.name for p in wd.iterdir() if p.is_dir()) == ["0", "1"]
    assert resumed.to_xarray()["optim"].values.tolist() == received
    assert _what_a_run_says(resumed, ["optim"]) == {
        **expected,
        "values": {failed: 1.0, done: 2.0},
        "failed": [],
        "complete": True,
    }


@dataclass
class _Small:
    width: int = 4
    depth: int = 2


@dataclass
class _Big:
    width: int = 32
    depth: int = 6


@dataclass
class _SmallChosen:
    """A config whose defaults list chooses the option `small` of the
    config group `model`."""

    defaults: list = dataclasses.field(
        default_factory=lambda: ["_self_", {"model": "small"}]
    )
    model: Any = MISSING


#: The (option, width, depth) each `_Models` task ran with, in order, and
#: the options it fails at.
_MODELS_RAN: list = []
_FAILING_OPTIONS: set = set()


class _Models(MultiRunMetricsWorkflow):
    @staticmethod
    def task(model):
        from hydra.core.hydra_config import HydraConfig

        option = HydraConfig.get().runtime.choices["model"]
        _MODELS_RAN.append((option, model.width, model.depth))
        if option in _FAILING_OPTIONS:
            raise RuntimeError(f"boom {option}")
        return dict(v=float(model.depth))


@pytest.mark.config_group("model")
@pytest.mark.parametrize("dry_run", [False, True], ids=["run", "dry run"])
@pytest.mark.parametrize(
    "raw",
    [
        "model=small,{width:8}",
        "model={width:8},{width:16}",
        "model=choice(big,{width:8})",
        "model=shuffle({width:8},big)",
        "++model={width:8},{width:16}",
    ],
)
def test_a_dict_swept_onto_a_config_groups_key_in_raw_overrides_is_refused(
    tmp_path, restore_config_group, raw, dry_run
):
    """A dict a raw `overrides=[...]` sweep gives a config group's key
    (`model`, whose option `small` the defaults list chooses) is refused
    before launch, a dry run's included, naming the key and what to sweep
    instead: it merges into the option its job chose, whose name every
    reader gives the cell, so two such dicts, or one beside that option,
    would be one cell.

    Regression: unreleased (round 17, Q1, Q5): round 16 named such a cell
    by the value its job received, which a fixed `++model={...}` beside a
    sweep of options changed in the job's record but not in the dataset,
    and which made a resume, `sample=` and a reload raise when the option
    read `${hydra:...}`. Main ran the sweep, with each such cell's value
    NaN in the dataset and one row for them in `show`."""
    from hydra.core.config_store import ConfigStore

    cs = ConfigStore.instance()
    cs.store(group="model", name="small", node=_Small)
    cs.store(group="model", name="big", node=_Big)
    wd = _fresh(tmp_path) / "s"
    _MODELS_RAN.clear()
    with pytest.raises(ValueError, match="`model` is a config group") as refused:
        _Models(_SmallChosen).run(overrides=[raw], working_dir=str(wd), dry_run=dry_run)
    assert "`model.width=multirun([...])`" in str(refused.value)
    assert "store(group='model'" in str(refused.value)
    assert _MODELS_RAN == []
    assert not wd.exists()


@pytest.mark.config_group("model")
@pytest.mark.parametrize("lost", [False, True], ids=["recorded", "record lost"])
@pytest.mark.parametrize(
    "fixed",
    ["++model={width:8}", "++model={width:8,depth:3}"],
    ids=["a field", "every field the options differ in"],
)
def test_a_fixed_dict_beside_a_sweep_of_a_groups_options_names_each_cell_by_its_option(
    tmp_path, restore_config_group, fixed, lost
):
    """A fixed dict on a config group's key (`++model={width:8}`) beside a
    sweep of its options merges into each job's option, and is not refused:
    every cell is named by its option, `small` and `big`, in the dataset in
    process and on reload, the jobs' records, `show`, the export, `diff`
    and the MCP server's failures, and a resume runs only the cell that
    failed; so too where the failed cell's dir lost its record and is read
    from its snapshot, and where the fixed dict sets every field the
    options differ in, so both jobs received one value.

    Regression: unreleased (round 16, Q5): the job's record, a reload,
    `show`, the export and the MCP server named each cell by the dict its
    option merged into, and the dataset in process by the option, so
    `ds.sel(model="small")` failed after a reload; with every field set,
    the two cells read as one."""
    from hydra.core.config_store import ConfigStore

    from mushin._resume import read_cell_status
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    cs = ConfigStore.instance()
    cs.store(group="model", name="small", node=_Small)
    cs.store(group="model", name="big", node=_Big)
    wd = _fresh(tmp_path) / "s"
    sweep = dict(
        model=multirun(["small", "big"]),
        overrides=[fixed],
        working_dir=str(wd),
        on_error="nan",
    )
    _MODELS_RAN.clear()
    _FAILING_OPTIONS.clear()
    _FAILING_OPTIONS.add("big")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _Models(_SmallChosen)
            ran.run(**sweep)
    finally:
        _FAILING_OPTIONS.clear()
    depths = {"small": 3, "big": 3} if "depth" in fixed else {"small": 2, "big": 6}
    assert _MODELS_RAN == [(o, 8, depths[o]) for o in ("small", "big")]
    records = [read_cell_status(wd / str(job))["combo"] for job in range(2)]
    assert records == [{"model": "small"}, {"model": "big"}]
    in_process = [
        ran.to_xarray()["model"].values.tolist(),
        _what_a_run_says(ran, ["model"]),
    ]
    if lost:
        (wd / "1" / STATUS_FILE).unlink()
    small, big = combo_key({"model": "small"}), combo_key({"model": "big"})
    expected = {
        "values": {small: float(depths["small"])},
        "failed": [big],
        "skipped": [],
        "complete": False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = _Models().load_from_dir(wd, METRICS_FILE)
        shown = mushin.show(wd)
        _, *exported = _csv_rows(export.table(wd))
        compared = mushin.diff(wd, wd).rows
        mcp = _get_failures(wd)["failures"]
    assert in_process == [["small", "big"], expected]
    assert [
        reloaded.to_xarray()["model"].values.tolist(),
        _what_a_run_says(reloaded, ["model"]),
    ] == in_process
    assert sorted((r["model"], r["status"]) for r in shown.rows) == [
        ("big", "failed"),
        ("small", "completed"),
    ]
    assert sorted((r[0], r[1]) for r in exported) == [
        ("big", "failed"),
        ("small", "completed"),
    ]
    assert sorted(combo_key({"model": r["model"]}) for r in compared) == [big, small]
    assert [f["combo"] for f in mcp] == [big]
    # A resume runs only the cell that failed, which now completes.
    _MODELS_RAN.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Models(_SmallChosen).run(**sweep, resume=True)
    assert _MODELS_RAN == [("big", 8, depths["big"])]


#: The jobs `_Epochs`' task fails at.
_FAILING_EPOCHS: set = set()


class _Epochs(MultiRunMetricsWorkflow):
    @staticmethod
    def task(trainer):
        if trainer["max_epochs"] in _FAILING_EPOCHS:
            raise RuntimeError("boom")
        return dict(v=float(trainer["max_epochs"]))


#: A config whose trainer's `root_dir` reads Hydra's `hydra` resolver,
#: directly or through `oc.select`'s argument.
_READING_HYDRA = {
    "directly": {
        "trainer": {"max_epochs": 10, "root_dir": "${hydra:runtime.output_dir}"}
    },
    "through oc.select": {
        "paths": {"out": "${hydra:runtime.output_dir}"},
        "trainer": {"max_epochs": 10, "root_dir": "${oc.select:paths.out,/tmp}"},
    },
}


@contextlib.contextmanager
def _an_apps_hydra_config(output_dir: Path, cwd: Path | None = None):
    """The HydraConfig a `@hydra.main` app has installed while its body
    runs, its own output dir ``output_dir`` (and its ``runtime.cwd``, the
    dir it was started in, ``cwd``, when given), installed while this
    lasts; then the one the process held."""
    from hydra.conf import HydraConf
    from hydra.core.hydra_config import HydraConfig

    cfg = OmegaConf.create({"hydra": OmegaConf.structured(HydraConf)})
    cfg.hydra.runtime.output_dir = str(output_dir)
    if cwd is not None:
        cfg.hydra.runtime.cwd = str(cwd)
    cfg.hydra.job.name = "an_app"
    installed = HydraConfig.instance()
    saved = installed.cfg
    installed.set_config(cfg)
    try:
        yield
    finally:
        installed.cfg = saved


@pytest.mark.parametrize("in_app", [False, True])
@pytest.mark.parametrize("via", sorted(_READING_HYDRA))
@pytest.mark.parametrize("how", ["sample", "resume"])
def test_a_dict_merged_into_a_default_reading_hydra_names_its_cell_as_its_job_did(
    tmp_path, how, via, in_app
):
    """A dict swept onto a key whose default reads Hydra's `hydra` resolver
    (`root_dir: ${hydra:runtime.output_dir}`, Lightning's usual root dir,
    or `${oc.select:paths.out,/tmp}` where `paths.out` reads it) runs
    under `sample=`, and under `on_error="nan"` and then a resume, and
    reloads, without raising: each cell is named by the value its job
    received, its own output dir included, as its record holds it, in the
    dataset (its `working_subdir` its own dir), `failures`, `skipped` and
    the sweep manifest, in process and on reload alike, for a cell
    `sample=` left out and a cell a resume reused too, whose config the
    driver cannot resolve; with or without a HydraConfig installed in the
    process that runs and reloads the sweep (a `@hydra.main` app's own,
    while its body runs).

    Regression (round 17, Q1; round 18, R6): the driver resolved such a
    cell's config, whose `${hydra:...}` reads the HydraConfig of the
    process reading, and there is none, so `run()` and `to_xarray` raised
    "HydraConfig was not set" (on main too); round 17 predicted which nodes
    reach the resolver, and missed the route through `oc.select`.
    Regression: unreleased (#450): inside an app, the driver resolved it
    against the app's HydraConfig, so the cell `sample=` left out and the
    cell a resume reused were named, in the dataset, `skipped` and the
    manifest, by the app's output dir, and a reload there found no cell's
    `working_subdir` (`''`)."""
    from mushin._sweep_io import METRICS_FILE

    config = OmegaConf.create(_READING_HYDRA[via])
    wd = _fresh(tmp_path) / "s"
    sweep = dict(
        trainer=multirun([{"max_epochs": 5}, {"max_epochs": 7}]),
        working_dir=str(wd),
        on_error="nan",
    )
    received = [
        {"max_epochs": e, "root_dir": str(wd / str(job))}
        for job, e in enumerate((5, 7))
    ]
    keys = [combo_key({"trainer": r}) for r in received]

    def app():
        if not in_app:
            return contextlib.nullcontext()
        return _an_apps_hydra_config(wd.parent / "an_app")

    def run(**extra):
        with warnings.catch_warnings(), app():
            warnings.simplefilter("ignore")
            ran = _Epochs(config)
            ran.run(**sweep, **extra)
            reloaded = _Epochs().load_from_dir(wd, METRICS_FILE)
            said = [
                (
                    w.to_xarray()["trainer"].values.tolist(),
                    _what_a_run_says(w, ["trainer"]),
                )
                for w in (ran, reloaded)
            ]
            subdirs = (reloaded.to_xarray(include_working_subdirs_as_data_var=True))[
                "working_subdir"
            ].values.tolist()
        assert said[0] == said[1]
        assert said[0][0] == received
        assert subdirs == [str(wd / str(job)) for job in range(2)]
        manifest = json.loads((wd / MANIFEST_FILE).read_text(encoding="utf-8"))
        assert sorted(manifest["cells"]) == sorted(keys)
        return said[0][1]

    _FAILING_EPOCHS.clear()
    if how == "sample":
        said = run(sample=1, sample_seed=0)
        (left_out,) = said["skipped"]
        assert said["values"] == {
            k: float(e) for k, e in zip(keys, (5, 7)) if k != left_out
        }
        return
    _FAILING_EPOCHS.add(5)
    try:
        said = run()
    finally:
        _FAILING_EPOCHS.clear()
    assert said["values"] == {keys[1]: 7.0}
    assert said["failed"] == [keys[0]]
    said = run(resume=True)
    assert said["values"] == {keys[0]: 5.0, keys[1]: 7.0}
    assert said["complete"]


@pytest.mark.parametrize("in_app", [False, True])
@pytest.mark.parametrize("via", sorted(_READING_HYDRA))
def test_a_failed_dict_cell_reading_hydra_whose_record_is_lost_is_named_as_received(
    tmp_path, via, in_app
):
    """A dict swept onto a key whose default reads Hydra's `hydra` resolver
    (`root_dir: ${hydra:runtime.output_dir}`, directly or through
    `${oc.select:paths.out,/tmp}`), whose cell failed and then lost its
    status record, is named by the value its job received, its own output
    dir included, which its Hydra snapshot holds: the reload resolves the
    job's config against the job's own HydraConfig, as its `hydra.yaml`
    records it, not against none, nor the reading process's (a
    `@hydra.main` app's own, while its body runs). So the reload's
    coordinate and failures, `show` (that dict, not its text), the export,
    `diff` and the MCP server's `get_failures` all name it as the run did,
    and a resume reruns only that cell, in its own dir.

    Regression: unreleased (#465): with no record, the reload could not
    resolve the default's `${hydra:...}` and kept the element as written
    (`{'max_epochs': 5}`), and `show`, `diff` and the export gave the text
    of the manifest's key for the received value."""
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    config = OmegaConf.create(_READING_HYDRA[via])
    wd = _fresh(tmp_path) / "s"
    sweep = dict(
        trainer=multirun([{"max_epochs": 5}, {"max_epochs": 7}]),
        working_dir=str(wd),
        on_error="nan",
    )
    received = [
        {"max_epochs": e, "root_dir": str(wd / str(job))}
        for job, e in enumerate((5, 7))
    ]
    failed, done = (combo_key({"trainer": r}) for r in received)
    expected = {
        "values": {done: 7.0},
        "failed": [failed],
        "skipped": [],
        "complete": False,
    }

    def app():
        if not in_app:
            return contextlib.nullcontext()
        return _an_apps_hydra_config(wd.parent / "an_app")

    _FAILING_EPOCHS.clear()
    _FAILING_EPOCHS.add(5)
    try:
        with warnings.catch_warnings(), app():
            warnings.simplefilter("ignore")
            ran = _Epochs(config)
            ran.run(**sweep)
    finally:
        _FAILING_EPOCHS.clear()
    assert ran.to_xarray()["trainer"].values.tolist() == received
    assert _what_a_run_says(ran, ["trainer"]) == expected
    (wd / "0" / STATUS_FILE).unlink()
    with warnings.catch_warnings(), app():
        warnings.simplefilter("ignore")
        reloaded = _Epochs().load_from_dir(wd, METRICS_FILE)
        coords = reloaded.to_xarray()["trainer"].values.tolist()
        said = _what_a_run_says(reloaded, ["trainer"])
        subdirs = reloaded.to_xarray(include_working_subdirs_as_data_var=True)[
            "working_subdir"
        ].values.tolist()
        shown = mushin.show(wd)
        _, *exported = _csv_rows(export.table(wd))
        compared = mushin.diff(wd, wd).rows
        mcp = _get_failures(wd)["failures"]
    assert coords == received
    assert said == expected
    assert subdirs == [str(wd / str(job)) for job in range(2)]
    assert [(r["trainer"], r["status"]) for r in shown.rows] == [
        (received[0], "failed"),
        (received[1], "completed"),
    ]
    # Each dict as the export writes one (`_csv_cell`): the one received.
    assert exported == [
        [export._csv_cell(received[0]), "failed", ""],
        [export._csv_cell(received[1]), "completed", "7.0"],
    ]
    assert [r["trainer"] for r in compared] == received
    assert [f["combo"] for f in mcp] == [failed]
    # A resume after the reload matches each cell to its dir: it reruns
    # only the failed cell, in dir 0, and adds no dir.
    with warnings.catch_warnings(), app():
        warnings.simplefilter("ignore")
        resumed = _Epochs(config)
        resumed.run(**sweep, resume=True)
    assert sorted(p.name for p in wd.iterdir() if p.is_dir()) == ["0", "1"]
    assert resumed.to_xarray()["trainer"].values.tolist() == received
    assert _what_a_run_says(resumed, ["trainer"]) == {
        **expected,
        "values": {failed: 5.0, done: 7.0},
        "failed": [],
        "complete": True,
    }


#: The name of the thread `_hold_the_reader` holds, and the resolver it is.
_READER = "mushin-test-reader"
_HOLD = "mushin_test_hold"
#: Set by `_hold_the_reader` while it holds the reader; set by the job to
#: let it go.
_READER_HELD = threading.Event()
_LET_GO = threading.Event()


def _hold_the_reader() -> str:
    """A resolver: in the thread `_READER`, at its first call, it signals
    `_READER_HELD` and waits for `_LET_GO`, so the reader stops in the
    middle of resolving a job's config; in any other thread, or after,
    it returns at once."""
    if threading.current_thread().name == _READER and not _READER_HELD.is_set():
        _READER_HELD.set()
        _LET_GO.wait(timeout=60)
    return "held"


#: The sweep dir `_SeesItsContext`'s task reloads, what each of its jobs
#: read of its own context, and what each reload read; set per test.
_RELOADING: list[Path] = []
_SEEN: list = []
_RELOADED: list = []


class _SeesItsContext(MultiRunMetricsWorkflow):
    """A task that reloads another sweep (`_RELOADING`) in a thread of its
    own, and, while that reload is held in the middle of resolving a job's
    config (`_hold_the_reader`), reads its own job's context, as
    `job_context`, Hydra's ``HydraConfig`` and a ``${hydra:...}`` of a
    config of its own read it."""

    @staticmethod
    def task(x):
        from hydra.core.hydra_config import HydraConfig

        from mushin._hydra import job_context
        from mushin._sweep_io import METRICS_FILE

        def reload():
            try:
                w = _Epochs().load_from_dir(_RELOADING[0], METRICS_FILE)
                _RELOADED.append(w.to_xarray()["trainer"].values.tolist())
            except Exception as e:  # noqa: BLE001 - the test reports it
                _RELOADED.append(repr(e))

        def read(how):
            try:
                return how()
            except Exception as e:  # noqa: BLE001 - what the job read instead
                return type(e).__name__

        _READER_HELD.clear()
        _LET_GO.clear()
        reader = threading.Thread(target=reload, name=_READER)
        reader.start()
        try:
            held = _READER_HELD.wait(timeout=60)
            own = OmegaConf.create({"num": "${hydra:job.num}"})
            _SEEN.append(
                (
                    held,
                    read(lambda: job_context().num),
                    read(lambda: HydraConfig.get().job.num),
                    read(lambda: own.num),
                )
            )
        finally:
            _LET_GO.set()
            reader.join(timeout=60)
        return dict(v=float(x))


def test_a_reload_in_another_thread_leaves_a_running_job_its_own_context(tmp_path):
    """A reload of a sweep (`load_from_dir`, then `to_xarray`) in one
    thread, held in the middle of resolving a job's config whose swept
    dict merges into a default that reads Hydra's `hydra` resolver
    (`root_dir: ${hydra:runtime.output_dir}`), leaves a job of another
    sweep, running meanwhile in another thread, its own context: its
    number, as `job_context`, Hydra's `HydraConfig` and a
    `${hydra:job.num}` of its own read it; and the reload still names each
    cell by the value its job received.

    Regression: unreleased (settling H20): a reader of a job's config
    resolved it with the process's HydraConfig set aside (none, or the
    reloaded job's, as its snapshot records it), which every thread reads,
    so a job running in another thread meanwhile read no job context, and
    a `${hydra:...}` of its config failed ("HydraConfig was not set")."""
    OmegaConf.register_new_resolver(_HOLD, _hold_the_reader)
    _SEEN.clear()
    _RELOADED.clear()
    try:
        reloading = _fresh(tmp_path) / "reloading"
        config = OmegaConf.create(
            {
                "trainer": {
                    "tag": "${" + _HOLD + ":}",
                    "max_epochs": 10,
                    "root_dir": "${hydra:runtime.output_dir}",
                }
            }
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _Epochs(config).run(
                trainer=multirun([{"max_epochs": 5}, {"max_epochs": 7}]),
                working_dir=str(reloading),
            )
            _RELOADING[:] = [reloading]
            _SeesItsContext().run(
                x=multirun([1, 2]), working_dir=str(_fresh(tmp_path) / "s")
            )
        # Each job read its own number while the reload was held.
        assert _SEEN == [(True, 0, 0, 0), (True, 1, 1, 1)]
        received = [
            {"tag": "held", "max_epochs": e, "root_dir": str(reloading / str(job))}
            for job, e in enumerate((5, 7))
        ]
        assert _RELOADED == [received, received]
    finally:
        _LET_GO.set()
        OmegaConf.clear_resolver(_HOLD)
        _RELOADING.clear()
        _SEEN.clear()
        _RELOADED.clear()


class _InCwd(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=1.0 if x == "b" else 1.5)


@pytest.mark.parametrize("in_app", [False, True])
def test_a_dir_that_cannot_say_its_interpolated_cell_names_none_inside_an_app_too(
    tmp_path, in_app
):
    """An axis whose element each job resolves for itself
    (`${hydra:runtime.cwd}/a`, the dir run() ran in), whose dir then loses
    its record and holds a snapshot that cannot say which cell it ran (its
    overrides.yaml damaged, its hydra.yaml without `hydra.overrides.task`):
    a reload names that dir as no cell's, so the element's cell has no
    value and no `working_subdir`, and `show` lists no row for it, with or
    without a HydraConfig installed in the reading process (a `@hydra.main`
    app's own, started in the dir it called run() from, so that its
    `runtime.cwd` is the jobs' one). The run in process, which knows each
    job's own overrides, names the cell as its job did, either way.

    Regression: unreleased (#450, found in its review): the reload read such
    a dir's config as a last resort (`_unkeyed_value`), resolved against the
    HydraConfig of the process reading, so inside such an app it took the
    dir for the cell, and the reload's `working_subdir` named that dir for a
    cell it gave no value and `show` listed as not run."""
    from mushin._sweep_io import METRICS_FILE

    cwd = _fresh(tmp_path)
    wd = cwd / "s"
    with pytest.MonkeyPatch.context() as mp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mp.chdir(cwd)
        here = Path(os.getcwd())
        ran = _InCwd()
        ran.run(x=multirun(["${hydra:runtime.cwd}/a", "b"]), working_dir=str(wd))
        snapshot = wd / "0" / ".hydra"
        (wd / "0" / STATUS_FILE).unlink()
        (snapshot / "overrides.yaml").write_text("{not: [a, list", encoding="utf-8")
        hydra = snapshot / "hydra.yaml"
        text = hydra.read_text(encoding="utf-8")
        hydra.write_text(text.replace("    task:", "    tasks:", 1), encoding="utf-8")
        app = (
            _an_apps_hydra_config(cwd / "an_app", cwd=here)
            if in_app
            else contextlib.nullcontext()
        )
        with app:
            reloaded = _InCwd().load_from_dir(wd, METRICS_FILE)
            said = {
                name: w.to_xarray(include_working_subdirs_as_data_var=True)
                for name, w in (("in process", ran), ("reload", reloaded))
            }
            rows = [(r["x"], r["status"]) for r in mushin.show(wd).rows]
    # `${hydra:runtime.cwd}/a` joins the dir with a slash on every platform.
    for ds in said.values():
        assert ds["x"].values.tolist() == [f"{here}/a", "b"]
    assert said["in process"]["v"].values.tolist() == [1.5, 1.0]
    assert said["in process"]["working_subdir"].values.tolist() == [
        str(wd / "0"),
        str(wd / "1"),
    ]
    failed, value = said["reload"]["v"].values.tolist()
    assert math.isnan(failed) and value == 1.0
    assert said["reload"]["working_subdir"].values.tolist() == ["", str(wd / "1")]
    assert rows == [("b", "completed")]


class _Recorded(MultiRunMetricsWorkflow):
    """Takes a swept `p`, failing at the jobs `_FAILING_JOBS` names; its
    metric is its job's number plus one, so a reader's value says whose."""

    @staticmethod
    def task(p):
        from hydra.core.hydra_config import HydraConfig

        num = HydraConfig.get().job.num
        if num in _FAILING_JOBS:
            raise RuntimeError(f"boom job {num}")
        return dict(v=float(num + 1))


#: `(config, elements)` of axes whose cells a reader names in each way: a
#: scalar as swept; a dict merged into its key's default, plain, or with an
#: interpolation the reader resolves (`${base_lr}`) or only the job does
#: (`${hydra:...}`); an element each job resolves for itself (#353).
_RECORD_ONLY_AXES = {
    "scalar": ({"p": 0}, [1, 2]),
    "merged dict": (
        {"p": {"lr": 0.1, "momentum": 0.9}},
        [{"momentum": 0.5}, {"momentum": 0.7}],
    ),
    "interpolated default": (
        {"base_lr": 0.1, "p": {"lr": "${base_lr}", "momentum": 0.9}},
        [{"momentum": 0.5}, {"momentum": 0.7}],
    ),
    "default reading hydra": (
        {"p": {"momentum": 0.9, "root_dir": "${hydra:runtime.output_dir}"}},
        [{"momentum": 0.5}, {"momentum": 0.7}],
    ),
    "each job's own": ({"p": 0}, ["${hydra:job.num}", 5]),
}


def _run_recorded(wd: Path, axis: str, overrides=()) -> MultiRunMetricsWorkflow:
    """A two-cell sweep of ``axis`` into ``wd``, job 0 failing."""
    config, elements = _RECORD_ONLY_AXES[axis]
    _FAILING_JOBS.clear()
    _FAILING_JOBS.add(0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _Recorded(OmegaConf.create(config))
            ran.run(
                p=multirun(elements),
                working_dir=str(wd),
                on_error="nan",
                overrides=list(overrides),
            )
    finally:
        _FAILING_JOBS.clear()
    return ran


def _readers_of(wd: Path) -> dict:
    """What every reader says of ``wd``'s cells (`_every_reader`), with the
    reload's word on them and the dir it names for each cell."""
    from mushin._sweep_io import METRICS_FILE

    said = _every_reader(wd, _Recorded, ["p"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reloaded = _Recorded().load_from_dir(wd, METRICS_FILE)
        ds = reloaded.to_xarray(include_working_subdirs_as_data_var=True)
    said["reload_says"] = _what_a_run_says(reloaded, ["p"])
    said["reload_dirs"] = {
        combo_key({"p": p}): d
        for p, d in zip(
            [
                None if isinstance(c, float) and c != c else c
                for c in ds["p"].values.tolist()
            ],
            ds["working_subdir"].values.tolist(),
            strict=True,
        )
    }
    return said


def _assert_said_as_run(said: dict, ran) -> None:
    """Every reader in ``said`` (`_readers_of`) names the cells of the run
    ``ran`` as it did, with its values, failures and dirs."""
    in_process = _what_a_run_says(ran, ["p"])
    ds = ran.to_xarray(include_working_subdirs_as_data_var=True)
    dirs = {
        combo_key({"p": p}): d
        for p, d in zip(
            ds["p"].values.tolist(), ds["working_subdir"].values.tolist(), strict=True
        )
    }
    assert said["reload_says"] == in_process
    assert said["reload_dirs"] == dirs
    done, failed = in_process["values"], in_process["failed"]
    assert said["show"] == {
        **{k: ("completed", v) for k, v in done.items()},
        **{k: ("failed", None) for k in failed},
    }
    assert said["export"] == {k: s for k, (s, _) in said["show"].items()}
    assert said["diff"] == sorted(said["show"])
    assert said["reload"] == done
    assert sorted(said["mcp"]) == failed


@pytest.mark.parametrize("axis", sorted(_RECORD_ONLY_AXES))
@pytest.mark.parametrize("cell", [0, 1], ids=["failed cell", "completed cell"])
@pytest.mark.parametrize("lost", [".hydra", ".hydra/config.yaml"])
def test_a_cell_whose_snapshot_is_lost_is_read_by_its_record(
    tmp_path, axis, cell, lost
):
    """A cell, failed or completed, whose Hydra snapshot (its `.hydra/`
    dir, or its `config.yaml`) is lost while its status record stands, is
    read by that record: every reader, the reload, `show`, the export,
    `diff` and the MCP server's `get_failures`, names each cell as before
    the loss, as the run did, with its value, its failure and its dir, on
    an axis of any kind (`_RECORD_ONLY_AXES`).

    Regression: unreleased (#465): the reload found a cell's dir by its
    snapshot alone, so it lost a completed cell's result and called the
    cell not run, and a failed one not run, both keyed by the element as
    written, while the views read each by its record; with only its
    config.yaml lost, the reload raised."""
    wd = _fresh(tmp_path) / "s"
    ran = _run_recorded(wd, axis)
    before = _readers_of(wd)
    _assert_said_as_run(before, ran)
    target = wd / str(cell) / lost
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    after = _readers_of(wd)
    _assert_said_as_run(after, ran)
    assert after == before


@pytest.mark.parametrize("axis", sorted(_RECORD_ONLY_AXES))
def test_a_sweep_that_kept_no_snapshot_reloads_by_its_records(tmp_path, axis):
    """A sweep run with `hydra.output_subdir=null`, whose jobs keep their
    status records and metrics but no Hydra snapshot, reloads by its
    records: every reader names each cell as the run did, with its value
    and its failure.

    Regression: unreleased (#465): the reload refused such a sweep, saying
    its jobs kept no record to reload from, while `show` and the export
    listed its cells and values from their records."""
    wd = _fresh(tmp_path) / "s"
    ran = _run_recorded(wd, axis, overrides=["hydra.output_subdir=null"])
    assert not any(wd.glob("*/.hydra"))
    _assert_said_as_run(_readers_of(wd), ran)


def _strip_record(cell_dir: Path, *fields: str) -> None:
    """Drop ``fields`` from ``cell_dir``'s status record, as an earlier
    mushin wrote it without them."""
    path = cell_dir / STATUS_FILE
    record = json.loads(path.read_text(encoding="utf-8"))
    for field in fields:
        record.pop(field, None)
    path.write_text(json.dumps(record), encoding="utf-8")


@pytest.mark.parametrize("axis", ["scalar", "merged dict"])
def test_a_record_from_before_overrides_reloads_only_where_its_value_places_it(
    tmp_path, axis
):
    """A cell whose Hydra snapshot is lost and whose record, written before
    records held their job's own overrides, holds none: on a scalar axis,
    its value names its element, so every reader reads it as before the
    loss; on a dict merged into its key's default, its value names no
    element, so the reload refuses the sweep, naming the dir and what to
    do, rather than count a cell that ran as not run (#465)."""
    from mushin._sweep_io import METRICS_FILE

    wd = _fresh(tmp_path) / "s"
    ran = _run_recorded(wd, axis)
    before = _readers_of(wd)
    _strip_record(wd / "1", "overrides")
    shutil.rmtree(wd / "1" / ".hydra")
    if axis == "scalar":
        assert _readers_of(wd) == before
        _assert_said_as_run(before, ran)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="does not say which cell") as raised:
            _Recorded().load_from_dir(wd, METRICS_FILE).to_xarray()
        shown = mushin.show(wd)
    # The message quotes the dir as `repr` does (its backslashes doubled on
    # Windows), as the other path messages do.
    assert repr(str(wd / "1")) in str(raised.value)
    assert "resume=True" in str(raised.value)
    assert [r["status"] for r in shown.rows] == ["failed", "completed"]


def test_a_record_beside_another_runs_snapshot_names_its_own_dir(tmp_path):
    """A run with `hydra.output_subdir=null` over a reordered grid, in a
    working_dir an earlier run left its snapshots in, leaves each record
    beside the earlier run's snapshot of the other cell: every reader names
    each cell by its record, and the reload's `working_subdir` gives each
    cell the dir its record is in, not the one whose snapshot names it.

    Regression: unreleased (#465, found in its review): the reload keyed
    each dir's `working_subdir` by its snapshot's config, so it swapped the
    two cells' dirs."""
    from mushin._resume import read_cell_status

    wd = _fresh(tmp_path) / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Recorded(OmegaConf.create({"p": 0})).run(
            p=multirun([1, 2]), working_dir=str(wd)
        )
        ran = _Recorded(OmegaConf.create({"p": 0}))
        ran.run(
            p=multirun([2, 1]),
            working_dir=str(wd),
            overrides=["hydra.output_subdir=null"],
        )
    assert read_cell_status(wd / "0")["combo"] == {"p": 2}
    assert yaml.safe_load((wd / "0" / ".hydra" / "config.yaml").read_text()) == {"p": 1}
    said = _readers_of(wd)
    _assert_said_as_run(said, ran)
    assert said["reload_dirs"] == {"p=2": str(wd / "0"), "p=1": str(wd / "1")}


def test_two_dirs_of_one_cell_one_of_unknown_order_are_refused(tmp_path):
    """Two dirs that hold one cell (two dicts their jobs merged into one
    value), one of which keeps no Hydra snapshot and a record that names no
    job number: which of their jobs ran last, whose result the cell is, is
    not known, so the reload refuses the sweep, naming both dirs (#465)."""
    from mushin._sweep_io import METRICS_FILE

    wd = _fresh(tmp_path) / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Recorded(OmegaConf.create({"p": {"lr": 0.1, "momentum": 0.9}})).run(
            p=multirun([{"momentum": 0.5}, {"momentum": 0.5, "lr": 0.1}]),
            working_dir=str(wd),
        )
        assert _Recorded().load_from_dir(wd, METRICS_FILE).to_xarray()[
            "v"
        ].values.tolist() == [2.0]
    _strip_record(wd / "0", "job_num", "choices")
    shutil.rmtree(wd / "0" / ".hydra")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="ran last") as raised:
            _Recorded().load_from_dir(wd, METRICS_FILE).to_xarray()
    assert repr(str(wd / "0")) in str(raised.value)
    assert repr(str(wd / "1")) in str(raised.value)


#: The files of a cell's Hydra snapshot one may lose.
_SNAPSHOT_FILES = (
    ".hydra",
    ".hydra/config.yaml",
    ".hydra/hydra.yaml",
    ".hydra/overrides.yaml",
)


@_SETTINGS
@given(
    axis=st.sampled_from(sorted(_RECORD_ONLY_AXES)),
    lost=st.lists(
        st.tuples(st.sampled_from([0, 1]), st.sampled_from(_SNAPSHOT_FILES)),
        min_size=1,
        max_size=4,
    ),
)
def test_losing_any_snapshot_files_changes_no_readers_word(tmp_path, axis, lost):
    """Any of a sweep's cells losing any files of its Hydra snapshot while
    their status records stand changes nothing any reader says of the
    sweep: each names each cell as before, as the run did (#465)."""
    wd = _fresh(tmp_path) / "s"
    ran = _run_recorded(wd, axis)
    before = _readers_of(wd)
    for cell, name in lost:
        target = wd / str(cell) / name
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
    after = _readers_of(wd)
    _assert_said_as_run(after, ran)
    assert after == before


#: Trainer defaults keyed by numbers (`id2label`), a dict that does not
#: survive JSON as written, beside a node the driver resolves (a relative
#: `${.max_epochs}`) or one it cannot (`${hydra:...}`).
_KEYED_BY_NUMBERS = {
    "relative": {"min_epochs": "${.max_epochs}"},
    "reading hydra": {"root_dir": "${hydra:runtime.output_dir}"},
}


@pytest.mark.parametrize("lost", ["nothing", "its config", "its snapshot"])
@pytest.mark.parametrize("default", sorted(_KEYED_BY_NUMBERS))
def test_a_dict_merged_into_a_default_keyed_by_numbers_reloads_as_it_ran(
    tmp_path, default, lost
):
    """A dict swept onto a default keyed by numbers
    (`id2label: {0: 'cat', 1: 'dog'}`), one of its cells failing, reads on
    reload as in process: the failed cell NaN, the other its value, one
    failure. Beside a relative `${.max_epochs}`, which the driver resolves,
    each cell is named by its config, in process and on reload alike;
    beside `${hydra:...}`, which it cannot, by its job's record, which
    holds the numbers as JSON's strings. Beside the relative one, the
    numbers stay numbers, as the task received them.

    Regression (round 18, R2): round 17 predicted that a relative
    interpolation might reach the `hydra` resolver and read it as written,
    and a reload took the record of such a cell only if its value as
    written survived JSON, which a dict keyed by numbers does not, so on
    reload every cell was NaN and none failed.

    Each cell's value reads as its job received it, numbers as numbers,
    whether the reload reads it from the cell's config or from its record:
    beside `${hydra:...}`, or once the completed cell's config or whole
    snapshot is lost. Regression: the record's JSON keeps a dict's keys only
    as text, so such a cell read ``{'0': 'cat', '1': 'dog'}`` (beside
    `${hydra:...}`, on main too), and a cell whose snapshot was lost read so
    beside its neighbours' numbers; the record now keeps the exact value
    too (``combo_exact``)."""
    from mushin._sweep_io import METRICS_FILE

    labels = {0: "cat", 1: "dog"}
    config = OmegaConf.create(
        {
            "trainer": {
                "max_epochs": 10,
                **_KEYED_BY_NUMBERS[default],
                "id2label": labels,
            }
        }
    )
    wd = _fresh(tmp_path) / "s"
    _FAILING_EPOCHS.clear()
    _FAILING_EPOCHS.add(5)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ran = _Epochs(config)
            ran.run(
                trainer=multirun([{"max_epochs": 5}, {"max_epochs": 7}]),
                working_dir=str(wd),
                on_error="nan",
            )
            if lost == "its config":
                (wd / "1" / ".hydra" / "config.yaml").unlink()
            elif lost == "its snapshot":
                shutil.rmtree(wd / "1" / ".hydra")
            reloaded = _Epochs().load_from_dir(wd, METRICS_FILE)
            for w in (ran, reloaded):
                failed, value = w.to_xarray()["v"].values.tolist()
                assert math.isnan(failed) and value == 7.0
                assert len(w.failures) == 1
            coords = [w.to_xarray()["trainer"].values.tolist() for w in (ran, reloaded)]
            assert coords[0] == coords[1]
            assert all(c["id2label"] == labels for c in coords[1])
            if default == "relative":
                said = [_what_a_run_says(w, ["trainer"]) for w in (ran, reloaded)]
                assert said[0] == said[1]
                for w in (ran, reloaded):
                    assert w.to_xarray()["trainer"].values.tolist() == [
                        {"max_epochs": e, "min_epochs": e, "id2label": labels}
                        for e in (5, 7)
                    ]
    finally:
        _FAILING_EPOCHS.clear()


@pytest.mark.config_group("model")
@_SETTINGS
@given(
    grid=st.permutations(["small", "big"]),
    failing=st.sampled_from(["small", "big"]),
    late=st.booleans(),
)
@example(grid=["small", "big"], failing="small", late=True)  # F14
def test_a_group_sweeps_failed_cell_reads_alike_beside_a_late_record(
    tmp_path, restore_config_group, grid, failing, late
):
    """A config-group axis: an earlier run ran model=big in dir 0, and the
    latest run's ``failing`` option fails, in whichever dir its grid gives
    it; a late job of the earlier run may then write its record of
    model=big over dir 0. Every reader lists the latest run's failed cell
    failed, with its error, and its completed cell with its value: a
    record that does not stand keys nothing, so the reload keys its dir by
    its snapshot, as the views do.

    Regression: unreleased (round 9, F14): the reload keyed dir 0 by the
    late record's choices and counted the failed cell not run."""
    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    from mushin._sweep_io import METRICS_FILE

    cs = ConfigStore.instance()
    # Stored afresh in each example, which Hypothesis runs several of within
    # the one test: a name stored again warns on Hydra 1.4 (raises under
    # HYDRA_DEPRECATION_WARNINGS_AS_ERRORS, and on Hydra 1.5).
    cs.repo.pop("model", None)
    cs.store(group="model", name="small", node={"width": 4})
    cs.store(group="model", name="big", node={"width": 8})

    class Grouped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(model=None, k=0):
            if model["width"] == {"small": 4, "big": 8}[failing] and k == 0:
                raise RuntimeError(f"boom {failing}")
            return dict(v=float(model["width"]) + 100 * k)

    wd = _fresh(tmp_path) / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Grouped(make_config(model=None, k=0)).run(
            working_dir=str(wd), model=multirun(["big"]), k=1
        )
        held = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        Grouped(make_config(model=None, k=0)).run(
            working_dir=str(wd), model=multirun(list(grid)), on_error="nan"
        )
    if late:
        t = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns + 10**9
        for name in (STATUS_FILE, METRICS_FILE):
            (wd / "0" / name).unlink(missing_ok=True)
            (wd / "0" / name).write_bytes(held[name])
            os.utime(wd / "0" / name, ns=(t, t))

    said = _every_reader(wd, Grouped, ["model"])
    took = grid[0]  # the cell whose dir the late record took
    error = f"RuntimeError('boom {failing}')"
    own = {f"model={m}": ("failed", None) for m in grid if m == failing}
    for m in grid:
        if m != failing:
            own[f"model={m}"] = ("completed", {"small": 4.0, "big": 8.0}[m])
    if late and took != failing:
        own.pop(f"model={took}")  # its result is gone: not run
    assert said["reload_failed"] == said["mcp"] == {f"model={failing}": error}
    assert said["reload"] == {k: v for k, (s, v) in own.items() if s == "completed"}
    assert said["show"] == own
    assert said["show_others"] == ({"model=big": ("completed", 108.0)} if late else {})
    assert said["export"] == {k: s for k, (s, _) in own.items()}
    assert said["diff"] == sorted(own)


def _readers(root: Path) -> dict:
    """What every reader of ``root`` gives, as values (never a dir's name):
    the views, a reload (values, failures, cells not run) and the MCP
    server's tools."""
    import json

    from mushin.mcp.server import _describe_experiment, _get_failures, _get_metrics

    views, reloaded, failed, not_run = _snapshot(root)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        per_run = _get_metrics(root)["per_run"]
        described = _describe_experiment(root)
        failures = _get_failures(root)["failures"]
    _WARNED.extend(str(w.message) for w in warned)
    return {
        "views": views,
        "reloaded": _nan_as_none(reloaded),
        "failed": failed,
        "not_run": not_run,
        "mcp_metrics": sorted(json.dumps(m, sort_keys=True) for m in per_run),
        "mcp_runs": described["num_runs"],
        "mcp_failures": sorted((f["combo"], f.get("traceback")) for f in failures),
    }


@_SETTINGS
@given(
    steps=_STEPS,
    pick=st.integers(0, 9),
    name=st.sampled_from(["00", "7", "99", "copy"]),
    keep_times=st.booleans(),
)
# A copy named before the original (which a tie on the record's time then
# prefers), of a finished run's cell, and of a killed run's.
@example(steps=[_step([1, 2], 0)], pick=1, name="00", keep_times=True)
@example(
    steps=[_step([0, 1, 2], 0), _step([1, 3], 1, end="kill", at=1)],
    pick=0,
    name="99",
    keep_times=False,
)
def test_a_hand_copy_of_a_cell_dir_changes_no_readers_result(
    tmp_path, steps, pick, name, keep_times
):
    """Copy any cell dir of a sweep's latest run (keeping its files' times,
    or not) under another name: every reader still shows one cell per
    combo, with the values it showed before, by the one rule they share
    (`one_dir_per_cell`: the manifest's dir, else the newest record, ties by
    dir name), and the copy is warned about.

    Regression: unreleased: the views listed the cell twice and a reload
    took one of the two by the filesystem's listing order."""
    import shutil

    from mushin._resume import read_cell_status

    wd = _fresh(tmp_path) / "s"
    for i, step in enumerate(steps):
        grid, k = step["grid"], step["k"]
        hit = grid[step["at"] % len(grid)]
        _KILL.clear(), _FAIL.clear()
        {"kill": _KILL, "fail": _FAIL}.get(step["end"], set()).add((k, hit))
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _Steps().run(
                    x=multirun(grid),
                    k=k,
                    working_dir=str(wd),
                    resume=step["resume"] and i > 0,
                    on_error="nan",
                )
        except _Killed:
            pass
        finally:
            _KILL.clear(), _FAIL.clear()
    from mushin._hydra import load_yaml
    from mushin._hydra_yaml import hydra_run_stamp

    latest = hydra_run_stamp(load_yaml(wd / "multirun.yaml"))
    cells = [
        d
        for d in sorted(wd.iterdir(), key=lambda d: d.name)
        if (d / ".hydra").is_dir()
        and (read_cell_status(d) or {}).get("run_id") == latest
    ]
    assume(cells and not (wd / name).exists())
    before = _readers(wd)
    copy = shutil.copy2 if keep_times else shutil.copy
    shutil.copytree(cells[pick % len(cells)], wd / name, copy_function=copy)
    _WARNED.clear()
    after = _readers(wd)
    assert after == before
    assert any("held by more than one dir" in w for w in _WARNED)
