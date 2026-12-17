# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A cell the run completed whose status record is gone since (removed by
hand, left out of a copy or a sync, or cut short or emptied by one): no
reader takes the metrics file no record vouches for, so the cell counts as
not run, and a resume runs it again. Every reader now says so, naming the
cell, rather than drop a cell its run's manifest calls completed in
silence; and a resume no longer reuses that file unchecked, as if the sweep
were from before records."""

from __future__ import annotations

import math
import shutil
import warnings
from pathlib import Path

import pytest

import mushin
from _sweep_files import as_before_records
from mushin import export, multirun
from mushin._resume import STATUS_FILE
from mushin._sweep_io import (
    METRICS_FILE,
    Manifest,
    lost_records,
    lost_records_text,
)
from mushin.workflows import MultiRunMetricsWorkflow

_CALLS: list = []
_LOST = "a=1,seed=0"


class _Grid(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, seed):
        _CALLS.append((a, seed))
        if a == 3 and seed == 1:
            raise RuntimeError("boom")
        return dict(score=10.0 * a + seed)


def _sweep(wd: Path, *, resume: bool = False) -> _Grid:
    wf = _Grid()
    wf.run(
        a=multirun([1, 2, 3]),
        seed=multirun([0, 1]),
        working_dir=str(wd),
        on_error="nan",
        resume=resume,
    )
    return wf


@pytest.fixture
def swept(tmp_path) -> Path:
    """A finished sweep: 5 cells completed, ``a=3,seed=1`` failed; cell
    ``a=1,seed=0`` in dir 0."""
    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _sweep(wd)
    return wd


#: How a cell's record is lost: removed, its whole dir removed, or left
#: there unreadable (an interrupted copy or sync, a full disk).
_WAYS = ["record", "dir", "cut short", "emptied"]


def _lose(wd: Path, what: str) -> None:
    record = wd / "0" / STATUS_FILE
    if what == "record":
        record.unlink()
    elif what == "cut short":
        record.write_text(record.read_text(encoding="utf-8")[:40], encoding="utf-8")
    elif what == "emptied":
        record.write_text("", encoding="utf-8")
    else:
        shutil.rmtree(wd / "0")


def _lost_warnings(record) -> list[str]:
    return [
        str(w.message)
        for w in record
        if "completed, by its manifest, have no status record" in str(w.message)
    ]


def _says_the_cell(message: str, wd: Path) -> None:
    assert message.startswith(f"1 cell(s) the run in {str(wd)!r} completed")
    assert f"cell {_LOST!r} in {str(wd / '0')!r}" in message
    assert f"({STATUS_FILE})" in message


@pytest.mark.parametrize("what", _WAYS)
def test_the_views_name_a_completed_cell_whose_record_is_lost(swept, what):
    """`show` lists no row of the cell, warns which it is, and counts it
    not started in its progress line, where it read "6 of 6 cells done".

    Regression: `show` listed 5 rows under "6 of 6 cells done (5
    completed, 1 failed); finished", and no view said why one was gone; a
    record cut short or emptied still read so after that was fixed for a
    record that is gone."""
    _lose(swept, what)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = mushin.show(swept)
    (message,) = _lost_warnings(record)
    _says_the_cell(message, swept)
    assert message.endswith(
        ", so none of them is listed, a reload counts each not run, and a "
        "resume runs it again."
    )
    assert (1, 0) not in {(r["a"], r["seed"]) for r in shown.rows}
    progress = shown.progress
    assert (progress.completed, progress.failed, progress.not_started) == (4, 1, 1)
    assert progress.cells == 6 and progress.finished
    assert "5 of 6 cells done (4 completed, 1 failed), 1 not started" in str(progress)

    for view in (
        lambda: export.table(swept),
        lambda: mushin.best(swept, "score"),
        lambda: mushin.diff(swept, swept),
    ):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            view()
        assert _lost_warnings(record), view


@pytest.mark.parametrize("metrics", [METRICS_FILE, None])
@pytest.mark.parametrize("what", _WAYS)
def test_a_reload_names_a_completed_cell_whose_record_is_lost(swept, what, metrics):
    """Once per load, with the metrics or the statuses alone.

    Regression: the reload listed the cell in `skipped`, and nothing said
    its run had completed it."""
    _lose(swept, what)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wf = _Grid().load_from_dir(swept, metrics)
    (message,) = _lost_warnings(record)
    _says_the_cell(message, swept)
    assert message.endswith(
        ", so each loads as not run (listed in `skipped`), and a resume runs it again."
    )
    assert [s["combo"] for s in wf.skipped] == [_LOST]
    assert [f["combo"] for f in wf.failures] == ["a=3,seed=1"]
    if metrics is not None:
        score = wf.to_xarray()["score"]
        assert math.isnan(float(score.sel(a=1, seed=0)))
        assert float(score.sel(a=1, seed=1)) == 11.0


@pytest.mark.parametrize("what", _WAYS)
def test_a_resume_runs_a_completed_cell_whose_record_is_lost_again(swept, what):
    """Regression: with the record lost, a resume reused the metrics file
    the reload would not read, warning that the result was "recorded before
    mushin fingerprinted its config" (it was not: its record was lost)."""
    _lose(swept, what)
    _CALLS.clear()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wf = _sweep(swept, resume=True)
    messages = [str(w.message) for w in record]
    lost = [m for m in messages if m.startswith("resume: 1 cell(s) the run in")]
    assert len(lost) == 1
    assert f"cell {_LOST!r} in {str(swept / '0')!r}" in lost[0]
    assert lost[0].endswith(", so none is reused: each runs again.")
    assert not [m for m in messages if "fingerprinted its" in m]
    # The lost cell and the failed one run; the others are reused.
    assert sorted(_CALLS) == [(1, 0), (3, 1)]
    assert float(wf.to_xarray()["score"].sel(a=1, seed=0)) == 10.0
    # The cell has its record again: no reader warns of it.
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = mushin.show(swept)
        _Grid().load_from_dir(swept, METRICS_FILE)
    assert _lost_warnings(record) == []
    assert shown.progress.completed == 5


class _One(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        _CALLS.append(x)
        return dict(score=float(x))


def test_a_resume_reuses_a_lost_cell_another_record_names_completed(tmp_path):
    """A reused working_dir keeps an earlier run's dir that records the
    cell completed: the resume reuses it from there, and says nothing of
    the record the latest run lost."""
    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _One().run(x=multirun([1, 2, 3]), working_dir=str(wd))  # x=3 in dir 2
        _One().run(x=multirun([3]), working_dir=str(wd))  # x=3 in dir 0
    (wd / "0" / STATUS_FILE).unlink()
    _CALLS.clear()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wf = _One()
        wf.run(x=multirun([3]), working_dir=str(wd), resume=True)
    assert _CALLS == []
    assert not [w for w in record if str(w.message).startswith("resume: 1 cell(s)")]
    assert wf.to_xarray()["score"].values.tolist() == [3.0]


def test_a_sweep_from_before_records_resumes_and_reads_as_before(swept):
    """Its cells have no record, and its manifest names no run: the
    manifest alone says where each completed. Nothing is called lost, and
    a resume still reuses its cells."""
    as_before_records(swept)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        mushin.show(swept)
        wf = _Grid().load_from_dir(swept, METRICS_FILE)
    assert _lost_warnings(record) == []
    assert wf.skipped == []
    _CALLS.clear()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        _sweep(swept, resume=True)
    assert _lost_warnings(record) == []
    assert not [w for w in record if str(w.message).startswith("resume: 1 cell(s)")]
    assert _CALLS == [(3, 1)]  # only the failed cell runs again


def test_a_failed_cell_whose_record_is_lost_is_failed_by_its_manifest(swept):
    """Not lost: its run's manifest calls it failed, and every reader takes
    it so (`run_failed_cell`)."""
    (swept / "5" / STATUS_FILE).unlink()
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = mushin.show(swept)
        wf = _Grid().load_from_dir(swept, METRICS_FILE)
    assert _lost_warnings(record) == []
    assert {(r["a"], r["seed"]): r["status"] for r in shown.rows}[(3, 1)] == "failed"
    assert [f["combo"] for f in wf.failures] == ["a=3,seed=1"]


def test_a_cell_whose_dir_moved_with_its_record_is_not_lost(swept):
    """The manifest names each cell's dir as the run left it; moved since
    (as a nested ``hydra.sweep.subdir`` lays it out), with its record, a
    cell is read from where it is, so no reader calls it lost.

    Regression (of this fix, before it shipped): `show` warned of every
    such cell and counted it not started, beside the row it listed."""
    path = swept / "multirun.yaml"
    text = path.read_text()
    assert "subdir: ${hydra.job.num}" in text
    path.write_text(
        text.replace("subdir: ${hydra.job.num}", "subdir: a/${hydra.job.num}")
    )
    (swept / "a").mkdir()
    for n in range(6):
        (swept / str(n)).rename(swept / "a" / str(n))
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = mushin.show(swept)
        wf = _Grid().load_from_dir(swept, METRICS_FILE)
    assert _lost_warnings(record) == []
    assert len(shown.rows) == 6
    assert (shown.progress.completed, shown.progress.failed) == (5, 1)
    assert wf.skipped == []
    assert float(wf.to_xarray()["score"].sel(a=1, seed=0)) == 10.0


class _Fixed(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        return dict(score=float(a))


def test_a_moved_cell_of_a_run_with_no_swept_axis_is_not_lost(tmp_path):
    """A run of fixed values alone has one cell, whose combo is empty and
    whose manifest key is ``""``. Moved with its record, it is read from
    where it is, as any cell is.

    Regression (Codex review of #522): `show` took the cells it listed by
    their non-empty combos alone, so it warned of this one as lost and
    counted it not started beside its completed row."""
    wd = tmp_path / "f"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Fixed().run(a=1, working_dir=str(wd))
    path = wd / "multirun.yaml"
    text = path.read_text()
    assert "subdir: ${hydra.job.num}" in text
    path.write_text(
        text.replace("subdir: ${hydra.job.num}", "subdir: a/${hydra.job.num}")
    )
    (wd / "a").mkdir()
    (wd / "0").rename(wd / "a" / "0")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        shown = mushin.show(wd)
        wf = _Fixed().load_from_dir(wd, METRICS_FILE)
    assert _lost_warnings(record) == []
    assert len(shown.rows) == 1
    assert (shown.progress.completed, shown.progress.cells) == (1, 1)
    assert wf.skipped == []


class _PerJob(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, seed):
        return dict(score=float(lr) + seed)


@pytest.mark.parametrize("metrics", [METRICS_FILE, None])
@pytest.mark.parametrize("what", ["record", "dir"])
def test_a_lost_cell_whose_value_each_job_resolves_is_named(tmp_path, what, metrics):
    """A swept value each job resolves its own way (``${hydra:job.num}``)
    keys the grid by its text and the manifest by the value its job
    received (``lr=0`` for job 0), so a reader matches the lost cell by the
    manifest's key.

    Regression (Codex review of #522): the reload looked for the manifest's
    key among the grid keys of its `skipped`, found none, and said nothing
    of the cell."""
    wd = tmp_path / "p"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _PerJob().run(
            lr=multirun(["${hydra:job.num}", 0.1]),
            seed=multirun([0, 1]),
            working_dir=str(wd),
        )
    if what == "record":
        (wd / "0" / STATUS_FILE).unlink()
    else:
        shutil.rmtree(wd / "0")
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        wf = _PerJob().load_from_dir(wd, metrics)
        shown = mushin.show(wd)
    named = _lost_warnings(record)
    assert len(named) == 2  # the reload's, then show's
    for message in named:
        assert f"cell 'lr=0,seed=0' in {str(wd / '0')!r}" in message
    assert [s["combo"] for s in wf.skipped] == ["lr=${hydra:job.num},seed=0"]
    assert (shown.progress.completed, shown.progress.cells) == (3, 4)


def _manifest(root: Path, cells: dict, run_id="r1") -> Manifest:
    return Manifest(root, ["x"], cells=cells, run_id=run_id)


def test_lost_records_names_only_a_completed_cell_of_the_run_with_no_record(
    tmp_path,
):
    root = tmp_path
    for d in ("kept", "lost", "failed", "dangling", "cut", "nocell", "outside"):
        (root / d).mkdir()
    (root / "kept" / STATUS_FILE).write_text('{"combo": {"x": "kept"}}')
    (root / "dangling" / STATUS_FILE).symlink_to(root / "nowhere.json")
    (root / "cut" / STATUS_FILE).write_text('{"combo": {"x": "cu')
    (root / "nocell" / STATUS_FILE).write_text("{}")
    cells = {
        "x=kept": {"dir": "kept", "status": "completed"},
        "x=lost": {"dir": "lost", "status": "completed"},
        "x=gone": {"dir": "gone", "status": "completed"},  # no dir at all
        "x=failed": {"dir": "failed", "status": "failed"},
        # A record that is there but reads as no cell's is lost as well:
        # every reader passes it over (it was not, and was dropped in
        # silence).
        "x=dangling": {"dir": "dangling", "status": "completed"},
        "x=cut": {"dir": "cut", "status": "completed"},
        "x=nocell": {"dir": "nocell", "status": "completed"},
        "x=aside": {"dir": ".mushin/displaced/abc-0000", "status": "completed"},
        "x=nodir": {"status": "completed"},
        "x=outside": {"dir": "outside", "status": "completed"},
    }
    manifest = _manifest(root, cells)
    outside = root / "outside"
    assert lost_records(
        manifest, "r1", within=lambda f: outside not in Path(f).parents
    ) == [
        ("x=lost", "lost"),
        ("x=gone", "gone"),
        ("x=dangling", "dangling"),
        ("x=cut", "cut"),
        ("x=nocell", "nocell"),
    ]
    assert ("x=outside", "outside") in lost_records(manifest, "r1")
    # A cell the caller has a verdict of is not looked for.
    assert lost_records(manifest, "r1", known={"x=lost", "x=cut"}) == [
        ("x=gone", "gone"),
        ("x=dangling", "dangling"),
        ("x=nocell", "nocell"),
        ("x=outside", "outside"),
    ]
    # Only the latest run's manifest is its word, and only one that names a
    # run was written by a mushin that records every cell.
    assert lost_records(manifest, "r2") == []
    assert lost_records(manifest, None) == []
    assert lost_records(_manifest(root, cells, run_id=None), None) == []


def test_lost_records_text_names_five_cells_and_counts_them_all(tmp_path):
    lost = [(f"x={i}", str(i)) for i in range(7)]
    text = lost_records_text(tmp_path, lost)
    assert text.startswith(f"7 cell(s) the run in {str(tmp_path)!r} completed")
    assert text.count("cell 'x=") == 5
    assert f"cell 'x=4' in {str(tmp_path / '4')!r} ..." in text
    assert "x=5" not in text
    assert text.endswith(". No record vouches for a metrics file there")


def test_the_mcp_server_says_why_it_serves_no_metrics_for_the_cell(swept):
    from mushin.mcp.server import _get_metrics

    _lose(swept, "record")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = _get_metrics(swept)
    assert out["per_run"][0] == {}
    assert "the record was lost" in out["unreadable"]["0"][METRICS_FILE]
