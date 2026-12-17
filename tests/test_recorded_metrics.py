# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A completed cell's result is the metrics file its record wrote, and only
that file: the record holds its digest (`write_metrics_sidecar`), and every
reader of a sweep dir takes a completed record beside another file (a write
cut short, another cell's result, a hand edit) as a cell with no result, by
one rule (`_sweep_io.metrics_not_recorded`). A record that names no digest
(from before the field) is read as before.

Its readers here: `load_from_dir`, `show`, `best`, `diff`, the export, the
MCP server, a resume, and what a resume set aside (`clear_displaced` keeps
an entry while no dir records its cell completed with its result, and
`show` counts those)."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import shutil
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import mushin
from mushin import export, multirun
from mushin._resume import STATUS_FILE, read_cell_status
from mushin._sweep_io import (
    DISPLACED_DIR,
    METRICS_FILE,
    clear_displaced,
    combo_key,
    displaced_records,
    set_aside,
)
from mushin.workflows import MultiRunMetricsWorkflow

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

#: What a reader names when it refuses a cell's metrics file.
_REFUSED = "is not the one the record wrote"

_CALLS: list[int] = []


def _value(x: int) -> float:
    return x + 0.5


class _W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        _CALLS.append(x)
        return dict(v=_value(x))


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _run(wd: Path, grid, **kwargs) -> _W:
    _CALLS.clear()
    wf = _W()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf.run(x=multirun(grid), working_dir=str(wd), **kwargs)
    return wf


def _replace(path: Path, content: bytes) -> None:
    """Replace ``path`` by renaming a new file over it, as mushin and most
    tools write a file: a hard link to the old one keeps the old bytes."""
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(content)
    os.replace(tmp, path)


def _damage(wd: Path, i: int, how: str, cut: int) -> None:
    """Put another metrics file beside dir ``i``'s completed record."""
    path = wd / str(i) / METRICS_FILE
    text = path.read_bytes()
    if how == "other-cell":
        # Another cell's result, as a reuse killed between its two writes
        # into a dir the grid moved left it (R02).
        other = json.dumps({"v": _value(100 + i)}, indent=2).encode()
        content = other
    elif how == "edited":
        content = json.dumps({"v": json.loads(text)["v"] + 1}, indent=2).encode()
    elif how == "cut-short":
        content = text[: cut % len(text)]
    else:  # bytes that are not UTF-8 text
        content = b"\xff\xfe" + text
    _replace(path, content)


@_SETTINGS
@given(
    n=st.integers(1, 3),
    victims=st.sets(st.integers(0, 2), min_size=1),
    how=st.sampled_from(["other-cell", "edited", "cut-short", "bytes"]),
    cut=st.integers(0, 40),
)
@example(n=2, victims={1}, how="other-cell", cut=0)  # the R02 case
@example(n=1, victims={0}, how="cut-short", cut=0)  # an empty file
@example(n=3, victims={0, 2}, how="bytes", cut=0)
def test_no_reader_takes_a_metrics_file_its_record_did_not_write(
    tmp_path, n, victims, how, cut
):
    """A completed sweep, then another metrics file beside the completed
    record of some cells (another cell's result, a value edited, a write
    cut short, bytes that are not text): no reader takes that file for the
    cell's result. A reload gives the cell NaN and lists it failed with the
    reason, in one warning; `show`, the export and `diff` list it failed with
    no metrics, and its progress line counts it failed; `best` never picks
    it; the MCP server serves the run without the file and says why; and a
    resume runs exactly those cells again, leaving nothing set aside.

    Regression: 0.21.0 (E5): every reader but a resume (which checks since
    R02, unreleased) read whatever metrics file was beside a completed
    record, so a `cache_dir` hit killed between its two writes into a dir
    that held another cell's record gave that cell this one's result."""
    grid = [1, 2, 3][:n]
    victims = {i for i in victims if i < n}
    if not victims:
        return
    wd = _fresh(tmp_path)
    _run(wd, grid)
    pristine = _fresh(tmp_path) / "copy"
    shutil.copytree(wd, pristine)
    for i in victims:
        _damage(wd, i, how, cut)
    bad = {grid[i] for i in victims}
    good = {x: _value(x) for x in grid if x not in bad}

    # A reload: NaN, failed with the reason, one warning.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        back = _W().load_from_dir(wd, METRICS_FILE)
        ds = back.to_xarray()
    refusals = [w for w in caught if _REFUSED in str(w.message)]
    assert len(refusals) == 1, [str(w.message) for w in caught]
    assert all(repr(combo_key({"x": x})) in str(refusals[0].message) for x in bad)
    values = {x: float(ds["v"].sel(x=x)) for x in grid} if "v" in ds else {}
    for x in grid:
        if x in bad:
            assert x not in values or math.isnan(values[x]), (x, values)
        else:
            assert values[x] == good[x], (x, values)
    failures = {f["combo"]: f["exception"] for f in back.failures}
    assert set(failures) == {combo_key({"x": x}) for x in bad}
    assert all(_REFUSED in why for why in failures.values())
    assert not back.is_complete
    # A load of the statuses alone takes them the same way, with one
    # warning, and so does a first `load_metrics`, which reads them first.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        statuses = _W().load_from_dir(wd, None)
    assert [f["combo"] for f in statuses.failures] == [
        f["combo"] for f in back.failures
    ]
    assert not statuses.is_complete
    assert len([w for w in caught if _REFUSED in str(w.message)]) == 1
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = _W()
        first.working_dir = wd
        first.load_metrics(METRICS_FILE)
    assert len([w for w in caught if _REFUSED in str(w.message)]) == 1
    assert [f["combo"] for f in first.failures] == [f["combo"] for f in back.failures]

    # The views: failed, no metrics.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
        table = export.table(wd)
        rows = mushin.diff(pristine, wd).rows
        if good:
            winner = mushin.best(wd, "v")
            assert winner.combo["x"] in good and winner.value == max(good.values())
        else:
            with pytest.raises(ValueError):
                mushin.best(wd, "v")
    for r in shown.rows:
        if r["x"] in bad:
            assert (r["status"], r.get("v")) == ("failed", None), r
        else:
            assert (r["status"], r["v"]) == ("completed", good[r["x"]]), r
    assert (shown.progress.completed, shown.progress.failed) == (len(good), len(bad))
    exported = {int(r["x"]): r for r in csv.DictReader(io.StringIO(table))}
    for x in grid:
        want = ("failed", "") if x in bad else ("completed", str(good[x]))
        assert (exported[x]["status"], exported[x].get("v", "")) == want, exported
    for r in rows:
        if r["x"] in bad:
            assert not r["deltas"], r
        else:
            assert r["deltas"] == {"v": (good[r["x"]], good[r["x"]], 0.0)}, r

    # The MCP server: the run without the file, and why.
    try:
        from mushin.mcp import server
    except ImportError:  # no `mcp` extra
        server = None
    if server is not None:
        runs = server._load_runs(wd)
        by_x = {int(r.cfg.x): r for r in runs}
        for x in grid:
            if x in bad:
                assert "mushin_metrics" not in by_x[x].metrics, by_x[x]
                assert _REFUSED in by_x[x].errors[METRICS_FILE], by_x[x]
            else:
                assert by_x[x].metrics["mushin_metrics"] == {"v": good[x]}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            listed = server._get_failures(wd)["failures"]
        # Each with the reason a reload gives, not a manifest's error.
        assert {f["combo"]: f["error"] for f in listed} == failures

    # A resume: exactly those cells run again, and nothing stays aside.
    _CALLS.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf = _W()
        wf.run(x=multirun(grid), working_dir=str(wd), resume=True)
    assert sorted(_CALLS) == sorted(bad)
    # Each runs again, saying why (the warning is the resume's own).
    said = [str(w.message) for w in caught if _REFUSED in str(w.message)]
    assert len(said) == len(bad), said
    for x in bad:
        head = f"resume: cell {combo_key({'x': x})!r}: the metrics file beside"
        tail = "; the cell runs instead of being reused."
        assert any(m.startswith(head) and m.endswith(tail) for m in said), said
    resumed = wf.to_xarray()
    assert [float(v) for v in resumed["v"].values] == [_value(x) for x in grid]
    assert not wd.joinpath(*DISPLACED_DIR).exists()


def test_a_record_without_a_digest_reads_its_metrics_file_as_before(tmp_path):
    """A completed record that names no digest of its metrics file (one an
    earlier mushin wrote, or one whose result had a value written as its
    text) says nothing of which file is its: every reader takes the file
    beside it, as before."""
    wd = _fresh(tmp_path)
    _run(wd, [1, 2])
    record = read_cell_status(wd / "1")
    del record["metrics"]
    (wd / "1" / STATUS_FILE).write_text(json.dumps(record), encoding="utf-8")
    _replace(wd / "1" / METRICS_FILE, json.dumps({"v": 7.25}).encode())

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is refused, so no warning
        back = _W().load_from_dir(wd, METRICS_FILE)
        assert back.to_xarray()["v"].values.tolist() == [1.5, 7.25]
        assert back.is_complete
        shown = mushin.show(wd)
    assert [(r["status"], r["v"]) for r in shown.rows] == [
        ("completed", 1.5),
        ("completed", 7.25),
    ]


def test_a_set_aside_result_stays_while_its_cells_dir_holds_no_result(tmp_path):
    """A resume killed after it set a cell aside, whose dir then got a
    metrics file other than the one its record wrote: the dir's record holds
    no result, so the entry is the only copy of it. It is kept when a run
    clears what it set aside, `show` counts it in a line after its progress
    line, and the next resume reuses it from there rather than run the cell.

    Regression: unreleased (E5): a completed record counted as the cell's
    result whatever file was beside it, so the entry went with the run's
    manifest save and the result was computed again."""
    wd = _fresh(tmp_path)
    _run(wd, [1, 2])
    where = set_aside(wd, combo_key({"x": 1}), "0")
    _damage(wd, 0, "other-cell", 0)
    clear_displaced(wd)
    assert displaced_records(wd) == {combo_key({"x": 1}): [where]}

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
    assert shown.progress is not None
    store = str(wd.joinpath(*DISPLACED_DIR))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        line = mushin._show._set_aside_line(wd)
    assert line is not None and line.startswith("1 completed result ")
    assert repr(store) in line and "of 1 cell " in line

    wf = _run(wd, [1, 2], resume=True)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [1.5, 2.5]
    assert not wd.joinpath(*DISPLACED_DIR).exists()


def test_show_counts_the_results_a_resume_kept_aside(tmp_path, capsys):
    """A resume over another grid leaves its earlier cells' results set
    aside (their dirs now hold the new cells): `show` says, after its
    progress line, how many results no dir records completed and where they
    are, and a resume over the first grid reuses them all."""
    wd = _fresh(tmp_path)
    _run(wd, [1, 2])
    _run(wd, [3, 4], resume=True)
    capsys.readouterr()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
    out = capsys.readouterr().out.splitlines()
    store = str(wd.joinpath(*DISPLACED_DIR))
    assert out[-2] == str(shown.progress)
    assert out[-1].startswith("2 completed results a resume set aside, of 2 cells ")
    assert repr(store) in out[-1]

    wf = _run(wd, [1, 2], resume=True)
    assert _CALLS == []
    assert wf.to_xarray()["v"].values.tolist() == [1.5, 2.5]
    # Both reused from there, and recorded in dirs again: theirs went, and
    # the cells this resume left out are the ones kept aside now.
    assert set(displaced_records(wd)) == {combo_key({"x": 3}), combo_key({"x": 4})}


def test_a_run_that_reads_its_metrics_back_fails_a_cell_whose_file_was_replaced(
    tmp_path,
):
    """A workflow that ran here and reads its metrics back after one cell's
    file was replaced: that cell is a failure with the reason, as a reload
    lists it, its value leaves the dataset, and the run is not complete.

    Regression: unreleased (H2): the workflow loaded NaN for the cell while
    its `failures` and `is_complete` still said every cell completed."""
    wd = _fresh(tmp_path)
    wf = _run(wd, [1, 2])
    _damage(wd, 1, "other-cell", 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf.load_metrics(METRICS_FILE)
    assert len([w for w in caught if _REFUSED in str(w.message)]) == 1
    (failure,) = wf.failures
    assert failure["combo"] == combo_key({"x": 2})
    assert _REFUSED in failure["exception"]
    assert not wf.is_complete
    values = wf.to_xarray()["v"].values.tolist()
    assert values[0] == 1.5 and math.isnan(values[1]), values


class _NoneThenOwnFile(MultiRunMetricsWorkflow):
    """A task that returns None and writes a metrics file of its own."""

    @staticmethod
    def task(x):
        _CALLS.append(x)
        Path("own.json").write_text(json.dumps({"w": x + 0.25}))


#: What a reader says of a metrics file it ignores.
_IGNORED = "the record says its task returned None and wrote none"


@pytest.mark.parametrize("content", [b'{"v": 9.5}', b"\xff\xfe not text"])
def test_a_metrics_file_beside_a_current_record_that_wrote_none_is_ignored(
    tmp_path, content
):
    """A completed cell whose record (of one writer per attempt, its
    ``format``) says its task returned None, with a `mushin_metrics.json`
    beside it anyway, which no task of that attempt wrote: the file is not
    its result, and every reader ignores it, once warned. `show` lists the
    cell completed with no metrics, a reload gives NaN and the cell
    completed, the MCP server serves the run without the file and says why,
    and a resume reuses the cell with no metrics and leaves no such file in
    its dir. A file the task wrote itself loads as before.

    Regression: 0.21.0 (N-B): every reader took the file for the cell's
    result, and a resume carried it into the cell's new dir."""
    wd = _fresh(tmp_path)
    _CALLS.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _NoneThenOwnFile().run(x=multirun([1, 2]), working_dir=str(wd))
    assert read_cell_status(wd / "1")["format"] == 1
    _replace(wd / "1" / METRICS_FILE, content)

    def once(caught) -> None:
        said = [str(w.message) for w in caught if _IGNORED in str(w.message)]
        assert len(said) == 1 and repr(combo_key({"x": 2})) in said[0], said

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = mushin.show(wd).rows
    once(caught)
    assert [(r["x"], r["status"], r.get("v")) for r in rows] == [
        (1, "completed", None),
        (2, "completed", None),
    ]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        back = _NoneThenOwnFile().load_from_dir(wd, ["own.json", METRICS_FILE])
        ds = back.to_xarray()
    once(caught)
    assert back.is_complete and back.failures == []
    assert "v" not in ds  # no cell has the metric: the file is not read
    assert ds["w"].values.tolist() == [1.25, 2.25]  # the task's own file is

    try:
        from mushin.mcp import server
    except ImportError:  # no `mcp` extra
        server = None
    if server is not None:
        by_x = {int(r.cfg.x): r for r in server._load_runs(wd)}
        assert "mushin_metrics" not in by_x[2].metrics
        assert _IGNORED in by_x[2].errors[METRICS_FILE], by_x[2].errors

    _CALLS.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _NoneThenOwnFile().run(x=multirun([1, 2]), working_dir=str(wd), resume=True)
    once(caught)
    assert _CALLS == []
    assert not (wd / "1" / METRICS_FILE).exists()
    assert read_cell_status(wd / "1")["no_metrics"] is True


@pytest.mark.parametrize("value", [None, "1", True, 1.0])
def test_a_record_with_no_format_of_its_own_reads_a_metrics_file_as_before(
    tmp_path, value
):
    """A record that says its task returned None, with no ``format`` or one
    of another type than mushin writes (which reads as absent), may be a
    sibling task's of a job of 0.20.0 or 0.21.0, written over the record of
    the task that wrote the metrics file beside it: that file loads, as
    before (#374)."""
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _NoneThenOwnFile().run(x=multirun([1, 2]), working_dir=str(wd))
    path = wd / "1" / STATUS_FILE
    record = json.loads(path.read_text())
    record.pop("format")
    if value is not None:
        record["format"] = value
    path.write_text(json.dumps(record))
    _replace(wd / "1" / METRICS_FILE, b'{"v": 9.5}')
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # nothing is ignored, so no warning
        rows = mushin.show(wd).rows
        back = _NoneThenOwnFile().load_from_dir(wd, METRICS_FILE)
    assert [r.get("v") for r in rows] == [None, 9.5]
    assert back.to_xarray()["v"].values.tolist()[1] == 9.5


def test_every_record_names_its_format(tmp_path):
    """Every record a run writes (completed, failed, skipped, a task that
    returned None, a reuse) holds ``format``: one writer per attempt."""
    from mushin._resume import RECORD_FORMAT

    class Fates(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            if x == 2:
                raise RuntimeError("boom")
            return None if x == 3 else dict(v=float(x))

    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Fates().run(
            x=multirun([1, 2, 3, 4]), working_dir=str(wd), on_error="nan", sample=3
        )
        Fates().run(
            x=multirun([1, 2, 3, 4]), working_dir=str(wd), on_error="nan", resume=True
        )
    records = [read_cell_status(d) for d in sorted(wd.glob("[0-9]*"))]
    assert {r["status"] for r in records} >= {"completed", "failed"}
    assert all(r["format"] == RECORD_FORMAT for r in records), records


class _OwnLoader(_W):
    """Reads its metrics files with a `metric_load_fn` of its own."""

    @staticmethod
    def metric_load_fn(file_path: Path):
        return json.loads(Path(file_path).read_text(encoding="utf-8"))


@pytest.mark.parametrize("workflow", [_W, _OwnLoader])
def test_a_reload_parses_the_metrics_file_it_judged(tmp_path, monkeypatch, workflow):
    """A cell's metrics file rewritten after a reload judged it its
    record's, before it parsed it (a resume's next attempt, here forced at
    the judgement): the default loader parses the text it judged, the
    record's result; a loader of the workflow's own, which reads the file
    itself, gives the cell no result, with the reason, as the file it read
    is not the one the record wrote.

    Regression (U-1): the reload read the file once to judge it and again
    to parse it, so it loaded the other file's metrics as the cell's."""
    import mushin._sweep_io as sweep_io

    wd = _fresh(tmp_path)
    _run(wd, [1, 2])
    path = wd / "0" / METRICS_FILE
    other = json.dumps({"v": 99.0}).encode()
    judge = sweep_io._digest

    def judged_then_rewritten(text: str) -> str:
        digest = judge(text)
        _replace(path, other)  # after the reload's judgement read the file
        return digest

    wf = workflow().load_from_dir(wd, None)  # the statuses alone
    monkeypatch.setattr(sweep_io, "_digest", judged_then_rewritten)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf.load_metrics(METRICS_FILE)
    monkeypatch.undo()
    assert path.read_bytes() == other  # rewritten, as a resume would
    if workflow is _W:
        assert wf.metrics["v"] == [_value(1), _value(2)]
        assert wf.failures == []
    else:
        assert math.isnan(wf.metrics["v"][0])
        assert wf.metrics["v"][1] == _value(2)
        (failure,) = wf.failures
        assert failure["combo"] == combo_key({"x": 1})
        assert "rewritten while it was read" in failure["exception"]
        assert any("rewritten while it was read" in str(w.message) for w in caught)
