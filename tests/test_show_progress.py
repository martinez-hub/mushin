# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.show(root).progress`: how far the latest run on a sweep directory
has got, counting only that run's cells.

The mid-run views are taken from inside a cell: the default launcher runs the
cells in turn, in this process, so a task that calls `show` sees the sweep as
a reader would while that cell runs."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest
from hydra_zen import load_from_yaml

import mushin
from mushin import multirun
from mushin._sweep_io import MANIFEST_FILE, Manifest
from mushin.workflows import MultiRunMetricsWorkflow

SEEN: list = []  # the progress a cell saw, in the order the cells ran


@pytest.fixture(autouse=True)
def _clear_seen():
    SEEN.clear()
    yield
    SEEN.clear()


def _sweep(wd, xs, *, look_at=None, fail_at=None, look_at_rows=False, **run_kwargs):
    """Run ``task(x)`` over ``xs`` into ``wd``. The cell ``x == look_at``
    records what `show` says while it runs (its progress, and with
    ``look_at_rows`` its rows, sorted by ``x``, after it); ``x == fail_at``
    raises."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            if x == look_at:
                shown = mushin.show(wd)
                SEEN.append(shown.progress)
                if look_at_rows:
                    SEEN.append(sorted(shown.rows, key=lambda r: r["x"]))
            if x == fail_at:
                raise RuntimeError("boom")
            return dict(score=float(x))

    W().run(x=multirun(xs), working_dir=str(wd), **run_kwargs)


def _counts(p) -> dict:
    return {
        k: getattr(p, k)
        for k in (
            "cells",
            "completed",
            "failed",
            "skipped",
            "running",
            "queued",
            "not_started",
            "earlier",
            "finished",
        )
    }


def _run_id(wd) -> str:
    return load_from_yaml(wd / "multirun.yaml").hydra.job.mushin_run_id


def test_a_finished_run(tmp_path, capsys):
    wd = tmp_path / "s"
    before = datetime.now(UTC)
    _sweep(wd, [0, 1, 2, 3])
    capsys.readouterr()
    res = mushin.show(wd)
    p = res.progress
    assert _counts(p) == dict(
        cells=4,
        completed=4,
        failed=0,
        skipped=0,
        running=0,
        queued=0,
        not_started=0,
        earlier=0,
        finished=True,
    )
    assert p.done == 4
    assert p.run_id == _run_id(wd)
    # The run's manifest names it: that is what `finished` reads.
    saved = json.loads((wd / MANIFEST_FILE).read_text())
    assert saved["run_id"] == p.run_id
    assert p.started.tzinfo is UTC
    assert before - timedelta(minutes=1) <= p.started <= datetime.now(UTC)
    line = str(p)
    assert line == (
        f"run {p.run_id[:8]}, started {p.started:%Y-%m-%d %H:%M} UTC: "
        "4 of 4 cells done (4 completed); finished"
    )
    assert line.isascii()
    # Printed after the table, which `.table` and str() keep as they were.
    out = capsys.readouterr().out
    assert out.rstrip("\n").endswith(line)
    assert line not in res.table and line not in str(res)


def test_mid_run_view_of_a_fresh_sweep(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2, 3], look_at=2)
    (seen,) = SEEN
    assert _counts(seen) == dict(
        cells=4,
        completed=2,
        failed=0,
        skipped=0,
        running=1,
        queued=0,
        not_started=1,
        earlier=0,
        finished=False,
    )
    assert str(seen).endswith(
        "2 of 4 cells done (2 completed), 1 running, 1 not started; not finished"
    )


def test_a_rerun_does_not_count_an_earlier_runs_cells(tmp_path):
    # The same grid again, without resume: until the rerun reaches a cell,
    # its dir holds the first run's record, completed, which is not the
    # rerun's cell: it has no row and is not counted, and the first run's
    # manifest does not make the rerun finished.
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2, 3])
    first = _run_id(wd)
    _sweep(wd, [0, 1, 2, 3], look_at=2, look_at_rows=True)
    (seen, rows) = SEEN
    assert seen.run_id != first
    assert _counts(seen) == dict(
        cells=4,
        completed=2,
        failed=0,
        skipped=0,
        running=1,
        queued=0,
        not_started=1,
        earlier=0,
        finished=False,
    )
    assert [(r["x"], r["status"]) for r in rows] == [
        (0, "completed"),
        (1, "completed"),
        (2, "running"),
    ]
    assert "earlier" not in str(seen)
    after = mushin.show(wd).progress
    assert (after.completed, after.earlier, after.finished) == (4, 0, True)


def test_a_narrower_rerun_counts_its_own_grid(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2, 3])
    _sweep(wd, [0, 1], look_at=1)
    (seen,) = SEEN
    # Dirs 2 and 3 hold the wider run's cells: not this run's, no rows.
    assert _counts(seen) == dict(
        cells=2,
        completed=1,
        failed=0,
        skipped=0,
        running=1,
        queued=0,
        not_started=0,
        earlier=0,
        finished=False,
    )
    after = mushin.show(wd).progress
    assert (after.cells, after.completed, after.earlier, after.finished) == (
        2,
        2,
        0,
        True,
    )


def test_a_run_that_raised_is_not_finished(tmp_path):
    # on_error="raise" raises once the cells have run, before the manifest is
    # written: every cell is settled, the earlier run's manifest stays, and
    # the run is not finished.
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2])
    with pytest.raises(RuntimeError, match="boom"):
        _sweep(wd, [0, 1, 2], fail_at=1)
    p = mushin.show(wd).progress
    assert _counts(p) == dict(
        cells=3,
        completed=2,
        failed=1,
        skipped=0,
        running=0,
        queued=0,
        not_started=0,
        earlier=0,
        finished=False,
    )
    assert str(p).endswith("3 of 3 cells done (2 completed, 1 failed); not finished")


def test_failures_under_nan_finish(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2], fail_at=1, on_error="nan")
    p = mushin.show(wd).progress
    assert (p.completed, p.failed, p.finished) == (2, 1, True)


def test_cells_sample_left_out_count_as_skipped(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2, 3], sample=2)
    p = mushin.show(wd).progress
    assert (p.cells, p.completed, p.skipped, p.not_started, p.finished) == (
        4,
        2,
        2,
        0,
        True,
    )
    assert "4 of 4 cells done (2 completed, 2 skipped)" in str(p)


def test_a_resume_counts_the_cells_it_reuses(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2, 3], fail_at=1, on_error="nan")
    first = _run_id(wd)
    # The resume re-runs only the failed cell 1: a reused cell does not call
    # the task, so the view is taken from cell 1. By then the resume has
    # reached cell 0 and recorded it, reused, as its own; cells 2 and 3 still
    # hold the first run's records, which are not the resume's cells.
    _sweep(wd, [0, 1, 2, 3], look_at=1, resume=True, look_at_rows=True)
    (seen, rows) = SEEN
    assert seen.run_id != first
    assert _counts(seen) == dict(
        cells=4,
        completed=1,
        failed=0,
        skipped=0,
        running=1,
        queued=0,
        not_started=2,
        earlier=0,
        finished=False,
    )
    assert [(r["x"], r["status"]) for r in rows] == [(0, "completed"), (1, "running")]
    after = mushin.show(wd).progress
    assert (after.completed, after.failed, after.finished) == (4, 0, True)


def test_no_progress_without_a_named_run(tmp_path, capsys):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    (wd / "multirun.yaml").unlink()
    capsys.readouterr()
    res = mushin.show(wd)
    assert res.progress is None
    assert capsys.readouterr().out.rstrip("\n") == res.table


@pytest.mark.parametrize(
    "edit",
    [
        # The run's name and the override that sets it, renamed alike.
        lambda text: text.replace("mushin_run_id", "not_a_run_id"),
        lambda text: "{ not: [valid yaml",
    ],
    ids=["unnamed", "corrupt"],
)
def test_no_progress_from_a_multirun_yaml_that_names_no_run(tmp_path, edit):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    path = wd / "multirun.yaml"
    path.write_text(edit(path.read_text()))
    if "valid yaml" in path.read_text():
        # One that cannot be read is said to be, naming it, once (it is read
        # once), not taken quietly for a sweep from before runs were named.
        (wd / MANIFEST_FILE).unlink()  # so the scoping would read it again
        with pytest.warns(UserWarning, match="multirun.yaml' could not be read") as w:
            assert mushin.show(wd).progress is None
        assert sum("multirun.yaml" in str(x.message) for x in w) == 1
    else:
        assert mushin.show(wd).progress is None


def test_a_manifest_from_before_run_ids_finishes_nothing(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    path = wd / MANIFEST_FILE
    saved = json.loads(path.read_text())
    del saved["run_id"]
    path.write_text(json.dumps(saved))
    p = mushin.show(wd).progress
    assert (p.completed, p.finished) == (2, False)


def test_cells_in_nested_dirs_give_progress(tmp_path):
    """`show` reads the cells at any depth (`cell_dirs`), so a sweep whose
    `hydra.sweep.subdir` nests them counts them. Before, its progress was
    None: the views read the root's direct children only."""
    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    path = wd / "multirun.yaml"
    text = path.read_text()
    assert "subdir: ${hydra.job.num}" in text
    path.write_text(
        text.replace("subdir: ${hydra.job.num}", "subdir: a/${hydra.job.num}")
    )
    (wd / "a").mkdir()
    for n in ("0", "1"):
        (wd / n).rename(wd / "a" / n)
    p = mushin.show(wd).progress
    assert (p.completed, p.finished) == (2, True)


def test_another_sweeper_leaves_the_cell_count_unknown(tmp_path):
    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2])
    path = wd / "multirun.yaml"
    text = path.read_text()
    basic = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"
    assert basic in text
    path.write_text(text.replace(basic, "my_pkg.MySweeper"))
    # A finished run's manifest gives the count; an unfinished one has none.
    assert mushin.show(wd).progress.cells == 3
    (wd / MANIFEST_FILE).unlink()
    p = mushin.show(wd).progress
    assert (p.cells, p.not_started, p.completed) == (None, None, 3)
    assert "3 cells done (3 completed); not finished" in str(p)


def test_queued_rows_count_for_their_own_run_only(tmp_path):
    # Hand-written: a launch file of the latest run and a leftover one of an
    # earlier run. Only the latest run's queued cells count as queued.
    from mushin._resume import write_cell_status

    latest, older = "b" * 32, "a" * 32
    (tmp_path / "multirun.yaml").write_text(
        "hydra:\n"
        "  sweep:\n"
        "    dir: .\n"
        "    subdir: ${hydra.job.num}\n"
        "  sweeper:\n"
        f"    _target_: {'hydra._internal.core_plugins.basic_sweeper.BasicSweeper'}\n"
        "  overrides:\n"
        "    task:\n"
        "    - lr=0.1,0.2,0.3\n"
        "  job:\n"
        f"    mushin_run_id: '{latest}'\n"
    )
    d = tmp_path / "0"
    d.mkdir()
    write_cell_status(
        d, status="completed", combo={"lr": 0.1}, attempt=1, run_id=latest
    )
    for run, num, lr in ((latest, 1, 0.2), (older, 2, 0.3)):
        path = tmp_path / "mushin_jobs" / f"{run}.{num}.json"
        path.parent.mkdir(exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "schema": 1,
                    "run_id": run,
                    "executor": "slurm",
                    "folder": str(tmp_path / ".submitit"),
                    "clusters": None,
                    "host": "login1",
                    "depth": 1,
                    "cells": [{"num": num, "job_id": f"7_{num}", "combo": {"lr": lr}}],
                }
            )
        )
    res = mushin.show(tmp_path)
    assert sorted(r["status"] for r in res.rows) == ["completed", "queued", "queued"]
    p = res.progress
    assert (p.cells, p.completed, p.queued, p.earlier, p.not_started) == (
        3,
        1,
        1,
        1,
        1,
    )
    assert "1 of 3 cells done (1 completed), 1 queued, 1 not started" in str(p)


def test_a_manifest_round_trips_its_run_id(tmp_path):
    Manifest(tmp_path, ["x"], run_id="e" * 32).save()
    assert Manifest.load_or_new(tmp_path, []).run_id == "e" * 32
    Manifest(tmp_path, ["x"]).save()
    assert "run_id" not in json.loads((tmp_path / MANIFEST_FILE).read_text())
    assert Manifest.load_or_new(tmp_path, []).run_id is None


def test_a_finished_runs_counts_are_its_manifests(tmp_path):
    # A cell whose job died before its first record keeps another run's
    # record in its dir (as the submitit launchers leave it); the run's
    # manifest still names the cell's failure, and a finished run counts it.
    from mushin._resume import write_cell_status

    wd = tmp_path / "s"
    _sweep(wd, [0, 1, 2], fail_at=1, on_error="nan")
    d = next(
        p
        for p in wd.iterdir()
        if p.is_dir()
        and (p / "mushin_cell_status.json").is_file()
        and json.loads((p / "mushin_cell_status.json").read_text())["status"]
        == "failed"
    )
    combo = json.loads((d / "mushin_cell_status.json").read_text())["combo"]
    write_cell_status(d, status="completed", combo=combo, attempt=1, run_id="f" * 32)
    p = mushin.show(wd).progress
    assert (p.cells, p.completed, p.failed, p.earlier, p.finished) == (
        3,
        2,
        1,
        1,
        True,
    )


def test_a_record_with_an_odd_status_is_not_counted(tmp_path):
    from mushin._resume import write_cell_status

    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    (wd / MANIFEST_FILE).unlink()  # unfinished: the rows are counted
    d = wd / "0"
    combo = json.loads((d / "mushin_cell_status.json").read_text())["combo"]
    write_cell_status(d, status="completed", combo=combo, attempt=1, run_id=_run_id(wd))
    record = json.loads((d / "mushin_cell_status.json").read_text())
    record["status"] = ["not", "a", "status"]
    (d / "mushin_cell_status.json").write_text(json.dumps(record))
    p = mushin.show(wd).progress
    assert (p.completed, p.finished) == (1, False)


def test_override_dirname_over_a_path_gives_progress(tmp_path):
    """Hydra makes one dir per path component of such an override, which
    `show` reads at any depth (`cell_dirs`): its cells are counted. Before,
    its progress was None, as the views read the root's children only."""
    wd = tmp_path / "s"
    _sweep(wd, [0, 1])
    path = wd / "multirun.yaml"
    text = path.read_text()
    text = text.replace(
        "subdir: ${hydra.job.num}", "subdir: ${hydra.job.override_dirname}"
    )
    assert mushin.show(wd).progress is not None
    path.write_text(text)
    assert mushin.show(wd).progress is not None  # no override holds a path
    assert "- +x=choice(0,1)" in text
    path.write_text(
        text.replace("- +x=choice(0,1)", "- +x=choice(0,1)\n    - +data=/x/y")
    )
    for n in (0, 1):  # as Hydra lays out `+data=/x/y,+x=<n>`
        nested = wd / "+data=" / "x" / f"y,+x={n}"
        nested.parent.mkdir(parents=True, exist_ok=True)
        (wd / str(n)).rename(nested)
    p = mushin.show(wd).progress
    assert (p.completed, p.finished) == (2, True)
