# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.show(root)` reads a sweep directory's per-cell sidecars and returns a
status/metrics table — offline, dependency-free, and readable mid-sweep."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, example, given, settings

import mushin
from _sweep_files import as_before_records, as_mushin_0_20, rewrite_metrics
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _run_sweep(wd):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, seed):
            return dict(acc=float(lr) + float(seed), loss=float(seed))

    W().run(lr=multirun([0.1, 0.2]), seed=multirun([0, 1]), working_dir=str(wd))


def test_show_returns_one_row_per_cell(tmp_path):
    wd = tmp_path / "s"
    _run_sweep(wd)
    res = mushin.show(wd)
    assert len(res.rows) == 4  # 2 x 2 grid
    # every row carries its swept params, a status, and its metrics
    r = next(row for row in res.rows if row["lr"] == 0.2 and row["seed"] == 1)
    assert r["status"] == "completed"
    assert r["acc"] == pytest.approx(1.2)
    assert r["loss"] == pytest.approx(1.0)
    # the printed table lists every column and the values
    table = str(res)
    for col in ("lr", "seed", "status", "acc", "loss"):
        assert col in table
    assert "completed" in table


def test_show_reports_incomplete_cells_mid_sweep(tmp_path):
    # A cell whose status sidecar says "running" (no metrics yet) must appear
    # with that status and blank metrics — the point of watching a live sweep.
    from mushin._resume import write_cell_status

    wd = tmp_path / "s"
    _run_sweep(wd)
    # simulate a still-running cell by overwriting one cell's status
    running_dir = next(
        d
        for d in wd.iterdir()
        if d.is_dir() and (d / "mushin_cell_status.json").exists()
    )
    import json

    combo = json.loads((running_dir / "mushin_cell_status.json").read_text())["combo"]
    write_cell_status(running_dir, status="running", combo=combo, attempt=1)

    res = mushin.show(wd)
    running = [r for r in res.rows if r["status"] == "running"]
    assert len(running) == 1


def test_show_metrics_filter_limits_columns(tmp_path):
    """`metrics=` limits the columns. A typo'd entry must raise (like sort=
    does), not silently drop the column; the requested order must be honored;
    and a repeated entry must not emit a duplicated table/CSV column (a
    duplicate CSV header makes pandas mangle it to acc/acc.1)."""
    from mushin import export

    wd = tmp_path / "s"
    _run_sweep(wd)
    res = mushin.show(wd, metrics=["acc"])
    table = str(res)
    assert "acc" in table
    assert "loss" not in table
    # rows still carry the swept params and status
    assert all("lr" in r and "status" in r for r in res.rows)

    with pytest.raises(ValueError, match="wrong_metric"):
        mushin.show(wd, metrics=["wrong_metric"])
    with pytest.raises(ValueError, match="wrong_metric"):
        export.table(wd, metrics=["wrong_metric"])

    res = mushin.show(wd, metrics=["loss", "acc"])
    cols = res.table.splitlines()[0].split()
    assert cols.index("loss") < cols.index("acc")  # requested order wins

    cols = mushin.show(wd, metrics=["acc", "acc"]).table.splitlines()[0].split()
    assert cols.count("acc") == 1

    header = export.table(wd, metrics=["acc", "acc"]).strip().splitlines()[0]
    assert header.split(",").count("acc") == 1


def test_show_missing_dir_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        mushin.show(tmp_path / "nope")


def test_show_empty_dir_returns_no_rows(tmp_path):
    (tmp_path / "empty").mkdir()
    res = mushin.show(tmp_path / "empty")
    assert res.rows == []


def test_offline_tools_scope_to_latest_sweep_grid(tmp_path):
    """Re-running a narrowed grid in the same working_dir leaves stale cell
    dirs behind; show/best/export must scope to the LATEST sweep's manifest,
    not resurrect cells that are no longer part of the grid."""

    from mushin import export

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            return dict(acc=float(lr))

    wd = tmp_path / "s"
    W().run(lr=multirun([0.001, 0.01, 0.1]), working_dir=str(wd))
    W().run(lr=multirun([0.001, 0.01]), working_dir=str(wd))  # narrowed re-run

    res = mushin.show(wd)
    assert len(res.rows) == 2
    assert all(r["lr"] != 0.1 for r in res.rows)

    b = mushin.best(wd, "acc")
    assert b.combo == {"lr": 0.01}  # NOT the stale lr=0.1 cell

    csv_text = export.table(wd)
    assert len(csv_text.strip().splitlines()) == 1 + 2  # header + 2 cells


def test_offline_tools_list_the_latest_runs_dir_for_a_combo_two_dirs_hold(tmp_path):
    """When an earlier run left a cell of the latest grid in a dir of its
    own, the latest run's dir is listed and the earlier one is not,
    whatever the filesystem's order: the run multirun.yaml names decides,
    as for `load_from_dir`."""
    from mushin import export

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, k):
            return dict(acc=float(lr) + 100.0 * k)

    wd = tmp_path / "s"
    # lr=0.001 is in dir 1 from the first run, in dir 0 from the second.
    W().run(lr=multirun([0.01, 0.001]), k=9, working_dir=str(wd))
    W().run(lr=multirun([0.001]), k=0, working_dir=str(wd))
    assert (wd / "1" / "mushin_metrics.json").is_file()

    res = mushin.show(wd)
    assert [(r["lr"], r["acc"]) for r in res.rows] == [(0.001, 0.001)]
    assert mushin.best(wd, "acc", mode="min").dir == wd / "0"
    assert len(export.table(wd).strip().splitlines()) == 1 + 1
    ds = W().load_from_dir(wd, "mushin_metrics.json").to_xarray()
    assert ds["acc"].values.tolist() == [0.001]


@pytest.mark.parametrize("earlier", ["completed", "failed"])
def test_a_late_record_of_an_earlier_run_is_its_row_and_no_result(tmp_path, earlier):
    """An earlier run's job writes its record (completed, or failed) into a
    dir of the latest run after that run's job started there. `show` lists
    the record as the earlier run's row, in a `run` column naming each
    row's run; `best`, `diff`, the export, a reload and the MCP server give
    the dir no result, and `get_failures` no failure.

    Regression: unreleased (L4): `best`, `diff` and the export took the
    late record for one of the latest run's cells (`best` returned the
    earlier run's 140 from the dir of x=2), while a reload, `collect` and
    the MCP server gave the dir no result; and `show` listed two rows of
    x=4 that only the progress line's count told apart."""
    import json
    import math
    import warnings

    from mushin import export
    from mushin._resume import STATUS_FILE, read_cell_status
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures, _get_metrics

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, lr):
            if lr == 100 and earlier == "failed":
                raise RuntimeError("boom")
            return dict(v=x * 10 + lr)

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(x=multirun([4]), lr=100, working_dir=str(wd), on_error="nan")
    first = read_cell_status(wd / "0")["run_id"]
    late = {
        f.name: f.read_bytes()
        for f in (wd / "0" / STATUS_FILE, wd / "0" / METRICS_FILE)
        if f.exists()
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(x=multirun([2, 4]), lr=0, working_dir=str(wd))
    latest = read_cell_status(wd / "1")["run_id"]
    # The first run's job ends now, over the dir the latest run gave x=2.
    (wd / "0" / METRICS_FILE).unlink()
    for name, content in late.items():
        (wd / "0" / name).write_bytes(content)
    t = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns + 10**9
    for name in late:
        os.utime(wd / "0" / name, ns=(t, t))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
        best = mushin.best(wd, "v")
        compared = mushin.diff(wd, wd)
        table = export.table(wd)
        ds = W().load_from_dir(wd, METRICS_FILE).to_xarray()
        failures = _get_failures(wd)
        served = _get_metrics(wd)
    theirs = {"x": 4, "status": earlier, "run": first[:8]}
    theirs["v"] = 140 if earlier == "completed" else None
    assert sorted(shown.rows, key=lambda r: r["run"] != first[:8]) == [
        theirs,
        {"x": 4, "status": "completed", "run": latest[:8], "v": 40},
    ]
    header = shown.table.splitlines()[0].split()
    assert header == ["x", "status", "run", "v"]
    assert shown.progress.earlier == 1
    assert (best.value, best.dir) == (40, wd / "1")
    assert [r["x"] for r in compared.rows] == [4]
    assert compared.only_in_a == compared.only_in_b == []
    assert table.splitlines() == ["x,status,v", "4,completed,40"]
    values = dict(zip(ds["x"].values.tolist(), ds["v"].values.tolist(), strict=True))
    assert math.isnan(values[2]) and values[4] == 40.0
    assert failures["count"] == 0
    assert [run.get("mushin_metrics") for run in served["per_run"]] == [
        None,
        {"v": 40},
    ]
    if earlier == "completed":  # a failed job wrote no metrics file
        assert "another run's" in served["unreadable"]["0"][METRICS_FILE]
    # The record itself is untouched: still the first run's.
    assert json.loads((wd / "0" / STATUS_FILE).read_text())["run_id"] == first


#: The cells `_Failing`'s task raises for, and those it kills the run at,
#: as ``(x, k)``, set per run.
_RAISE: set = set()
_KILL: set = set()


class _Stop(BaseException):
    """A kill: nothing in mushin or Hydra catches it, so the run stops
    there and writes no manifest."""


class _Failing(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, k):
        if (x, k) in _RAISE:
            raise RuntimeError(f"boom x={x} k={k}")
        if (x, k) in _KILL:
            raise _Stop
        return dict(v=x + 100.0 * k)


def _sweep(wd, grid, k, fail=(), kill=()):
    import warnings

    _RAISE.clear(), _KILL.clear()
    _RAISE.update((x, k) for x in fail)
    _KILL.update((x, k) for x in kill)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _Failing().run(x=multirun(grid), k=k, working_dir=str(wd), on_error="nan")
    except _Stop:
        pass
    finally:
        _RAISE.clear(), _KILL.clear()


def _put_back(d, files: dict, ns: int) -> None:
    """Write ``files`` (name to bytes) in dir ``d`` in place of what is
    there, with mtime ``ns``: an earlier run's record and metrics."""
    from mushin._sweep_io import METRICS_FILE

    (d / METRICS_FILE).unlink(missing_ok=True)
    for name, content in files.items():
        (d / name).unlink(missing_ok=True)
        (d / name).write_bytes(content)
        os.utime(d / name, ns=(ns, ns))


def _what_readers_say(wd, workflow=_Failing, metrics=("v",)) -> dict:
    """Each reader's word on the latest run's failed cells, by combo key,
    and on every cell it lists: `show`'s rows of the latest run (combo,
    status), the reload's failures (with its error), the MCP server's
    `get_failures` (dir, error; and ``tracebacks``, each failure's last
    traceback line, or None where it gives none), the export's rows and
    `diff`'s cells. ``metrics`` are the task's metric names."""
    import warnings

    from mushin import export
    from mushin._sweep_io import METRICS_FILE, combo_key
    from mushin.mcp.server import _get_failures

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd)
        loaded = workflow().load_from_dir(wd, METRICS_FILE)
        failures = _get_failures(wd)["failures"]
        table = export.table(wd).splitlines()
        compared = mushin.diff(wd, wd)
    latest = None if shown.progress is None else shown.progress.run_id[:8]
    own = [r for r in shown.rows if r.get("run", latest) == latest]
    added = ("status", "run", *metrics)
    params = [k for k in shown.rows[0] if k not in added] if shown.rows else []

    def cell(row: dict) -> str:
        return combo_key({p: row[p] for p in params})

    return {
        "show": sorted((cell(r), r["status"]) for r in own),
        "show_failed": [r for r in own if r["status"] == "failed"],
        "show_others": sorted(
            (cell(r), r["status"]) for r in shown.rows if r not in own
        ),
        "reload": sorted((f["combo"], f["exception"]) for f in loaded.failures),
        "mcp": sorted((f["combo"], f["dir"], f["error"]) for f in failures),
        "tracebacks": {
            f["combo"]: (f["traceback"].strip().splitlines()[-1:] or [""])[0]
            if "traceback" in f
            else None
            for f in failures
        },
        "export": sorted(table[1:]),
        "diff": sorted(cell(r) for r in compared.rows),
    }


@pytest.mark.parametrize("how", ["late record", "died before its record"])
def test_a_cell_only_its_manifest_calls_failed_is_failed_in_every_reader(tmp_path, how):
    """The latest run's failed cell in dir 0 has no record that stands
    there: a late job of an earlier run wrote its record over the cell's
    (`late record`), or the cell's job died after Hydra's snapshot and
    before its first record, so the dir keeps an earlier run's older record
    (`died before its record`). The run's manifest says the cell failed,
    with its error. `show`, `diff` and the export list it failed, with its
    swept value as typed as any record's (from its snapshot); the reload and
    the MCP server's `get_failures` list it failed with the manifest's
    error; and a late record stays its own row of the earlier run.

    Regression: unreleased (round 8c): the views and `get_failures` left the
    cell out while the reload listed it failed, and with a late record over
    it the reload dropped the manifest's error, dating it by the late
    record."""
    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [4, 5], 1)
    earlier = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
    then = (wd / "0" / STATUS_FILE).stat().st_mtime_ns
    _sweep(wd, [2, 5], 0, fail=[2])
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    (wd / "0" / "mushin_error.txt").unlink(missing_ok=True)
    late = how == "late record"
    _put_back(wd / "0", earlier, snapshot + 10**9 if late else then)

    said = _what_readers_say(wd)
    error = "RuntimeError('boom x=2 k=0')"
    assert said["show"] == [("x=2", "failed"), ("x=5", "completed")]
    assert said["show_failed"][0]["x"] == 2  # typed, from the snapshot
    assert said["reload"] == [("x=2", error)]
    assert said["mcp"] == [("x=2", "0", error)]
    assert said["export"] == ["2,failed,", "5,completed,5.0"]
    assert said["diff"] == ["x=2", "x=5"]
    # The late record is its own row, of the earlier run.
    assert said["show_others"] == ([("x=4", "completed")] if late else [])


def test_a_cell_whose_swept_value_is_an_interpolation_is_failed_by_its_key(
    tmp_path,
):
    """As above (its job died before its first record), for a cell whose
    swept value its snapshot writes as an interpolation (`${base_lr}`),
    which does not give the cell the manifest names: its row's value is the
    manifest key's text, which keys and aligns as the cell does, so every
    reader still lists the same cell failed, with the manifest's error."""
    import warnings

    from hydra_zen import make_config

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    class Rate(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, base_lr):
            if lr == base_lr:
                raise RuntimeError("boom interpolated")
            return dict(v=float(lr))

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Rate(eval_task_cfg=make_config(base_lr=0.01)).run(
            lr=multirun([0.5]), working_dir=str(wd)
        )
        earlier = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        then = (wd / "0" / STATUS_FILE).stat().st_mtime_ns
        Rate(eval_task_cfg=make_config(base_lr=0.01)).run(
            lr=multirun(["${base_lr}", 0.1]), working_dir=str(wd), on_error="nan"
        )
    assert "${base_lr}" in (wd / "0" / ".hydra" / "config.yaml").read_text()
    (wd / "0" / "mushin_error.txt").unlink(missing_ok=True)
    _put_back(wd / "0", earlier, then)

    said = _what_readers_say(wd, Rate)
    error = "RuntimeError('boom interpolated')"
    assert said["show"] == [("lr=0.01", "failed"), ("lr=0.1", "completed")]
    assert said["show_failed"][0]["lr"] == "0.01"  # the key's text
    assert said["reload"] == [("lr=0.01", error)]
    assert said["mcp"] == [("lr=0.01", "0", error)]
    assert said["export"] == ["0.01,failed,", "0.1,completed,0.1"]
    assert said["diff"] == ["lr=0.01", "lr=0.1"]


@pytest.mark.parametrize("ended", ["failed", "killed"])
def test_a_fresh_dir_whose_job_died_before_its_record_is_read_alike(tmp_path, ended):
    """Dir 0 holds only Hydra's snapshot: x=2's job died after Hydra wrote
    it and before mushin's runner recorded the cell (a SLURM job killed
    then), in a fresh dir. When the run's manifest says x=2 failed, every
    reader lists it failed, with the manifest's error; when the run was
    killed too, so its manifest says nothing, every reader counts it not
    run. A reload raises neither way.

    Regression: unreleased (round 8c): the reload read the dir as a
    completed cell of a sweep from before records and raised
    `FileNotFoundError` for its metrics file, while the views left it out."""
    import warnings

    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    if ended == "failed":
        _sweep(wd, [2, 5], 0, fail=[2])
    else:
        _sweep(wd, [2, 5], 0, kill=[5])
    for name in os.listdir(wd / "0"):
        if name != ".hydra":
            (wd / "0" / name).unlink()

    said = _what_readers_say(wd)
    if ended == "failed":
        error = "RuntimeError('boom x=2 k=0')"
        assert said["show"] == [("x=2", "failed"), ("x=5", "completed")]
        assert said["show_failed"][0]["x"] == 2
        assert said["reload"] == [("x=2", error)]
        assert said["mcp"] == [("x=2", "0", error)]
        assert said["export"] == ["2,failed,", "5,completed,5.0"]
        assert said["diff"] == ["x=2", "x=5"]
    else:
        assert said["show"] == [("x=5", "running")]
        assert said["reload"] == said["mcp"] == []
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            loaded = _Failing().load_from_dir(wd, METRICS_FILE)
        assert sorted(s["combo"] for s in loaded.skipped) == ["x=2", "x=5"]


def test_a_dir_of_a_sweep_from_before_records_names_itself_when_its_file_is_lost(
    tmp_path,
):
    """A sweep from before records (no status record, no run named in its
    snapshots or its multirun.yaml) reads each dir as a completed cell, as
    it always has: one whose metrics file is lost raises
    `FileNotFoundError`, which names the dir and why it was read so."""
    import re

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [2, 5], 0)
    for path in [wd / "multirun.yaml", *wd.glob("*/.hydra/hydra.yaml")]:
        text = path.read_text()
        # The run's name and the override that sets it, which came with it.
        path.write_text(re.sub(r"(?m)^.*mushin_run_id.*\n", "", text))
    for record in wd.glob(f"*/{STATUS_FILE}"):
        record.unlink()
    (wd / "1" / METRICS_FILE).unlink()
    with pytest.raises(FileNotFoundError) as raised:
        _Failing().load_from_dir(wd, METRICS_FILE)
    message = str(raised.value)
    assert repr(str(wd / "1")) in message and "holds no status record" in message


def test_an_earlier_runs_manifest_calls_no_cell_of_the_latest_run_failed(
    tmp_path,
):
    """The first run's manifest says x=2 failed in dir 0. A second run of
    the same grid is killed, so it writes no manifest, and x=2's job there
    died after Hydra's snapshot and before its first record: the dir keeps
    the first run's older failed record. The manifest is older than the
    second run's snapshot, so it is not that run's word on the cell: no
    reader lists it failed, and the reload counts it not run.

    Regression: unreleased (round 8c): the rule every reader shares
    (`run_failed_cell`) dates the manifest by the dir's snapshot."""
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import MANIFEST_FILE, METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [2, 4], 1, fail=[2])
    earlier = {
        n: (wd / "0" / n).read_bytes()
        for n in (STATUS_FILE, METRICS_FILE)
        if (wd / "0" / n).exists()
    }
    then = (wd / "0" / STATUS_FILE).stat().st_mtime_ns
    _sweep(wd, [2, 4], 0, kill=[4])
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    manifest = wd / MANIFEST_FILE
    assert manifest.stat().st_mtime_ns < snapshot  # the first run's
    _put_back(wd / "0", earlier, then)

    said = _what_readers_say(wd)
    assert said["reload"] == said["mcp"] == []
    assert all(status != "failed" for _, status in said["show"])
    assert not any(line.endswith(",failed,") for line in said["export"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = _Failing().load_from_dir(wd, METRICS_FILE)
    assert "x=2" in [s["combo"] for s in loaded.skipped]


@pytest.mark.config_group("model")
def test_a_group_cell_only_its_manifest_calls_failed_is_failed_beside_a_late_record(
    tmp_path, restore_config_group
):
    """A config-group axis: the latest run's model=small failed in dir 0,
    and a late job of an earlier run then wrote its record of model=big
    there. That record does not stand, so it keys nothing: the reload keys
    the dir by its snapshot, as the views do, and every reader lists
    model=small failed with the manifest's error.

    Regression: unreleased (round 9, F14): the reload took the job number
    and choices from the late record, keyed the dir model=big, and counted
    model=small not run, while the views listed it failed."""
    import warnings

    from hydra.core.config_store import ConfigStore
    from hydra_zen import make_config

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    cs = ConfigStore.instance()
    cs.store(group="model", name="small", node={"width": 4})
    cs.store(group="model", name="big", node={"width": 8})

    class Grouped(MultiRunMetricsWorkflow):
        @staticmethod
        def task(model=None, k=0):
            if model["width"] == 4:
                raise RuntimeError("boom small")
            return dict(w=float(model["width"]) + 100 * k)

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Grouped(make_config(model=None, k=0)).run(
            working_dir=str(wd), model=multirun(["big"]), k=1
        )
        late = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        Grouped(make_config(model=None, k=0)).run(
            working_dir=str(wd), model=multirun(["small", "big"]), on_error="nan"
        )
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    _put_back(wd / "0", late, snapshot + 10**9)

    said = _what_readers_say(wd, Grouped, metrics=("w",))
    error = "RuntimeError('boom small')"
    assert said["show"] == [("model=big", "completed"), ("model=small", "failed")]
    assert said["reload"] == [("model=small", error)]
    assert said["mcp"] == [("model=small", "0", error)]
    assert said["export"] == ["big,completed,8.0", "small,failed,"]
    assert said["diff"] == ["model=big", "model=small"]
    assert said["show_others"] == [("model=big", "completed")]  # the late record


@pytest.mark.config_group("speed")
def test_a_root_group_cell_only_its_manifest_calls_failed_is_failed_beside_a_late_record(
    tmp_path, restore_config_group
):
    """As above, for a config group whose options are stored in the root
    (``package="_global_"``), so the snapshot holds nothing at the group's
    key: hydra.yaml's choice names the cell, speed=fast, in every reader.

    Regression: no such sweep ran (the job raised KeyError reading its
    swept value at the group's key)."""
    import warnings

    from hydra.core.config_store import ConfigStore

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    cs = ConfigStore.instance()
    cs.store(group="speed", name="fast", node={"width": 4}, package="_global_")
    cs.store(group="speed", name="slow", node={"width": 8}, package="_global_")

    class Rooted(MultiRunMetricsWorkflow):
        @staticmethod
        def task(width=0, k=0):
            if width == 4:
                raise RuntimeError("boom fast")
            return dict(w=float(width) + 100 * k)

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Rooted({"width": 0, "k": 0}).run(
            working_dir=str(wd), speed=multirun(["slow"]), k=1
        )
        late = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        Rooted({"width": 0, "k": 0}).run(
            working_dir=str(wd), speed=multirun(["fast", "slow"]), on_error="nan"
        )
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    _put_back(wd / "0", late, snapshot + 10**9)

    said = _what_readers_say(wd, Rooted, metrics=("w",))
    error = "RuntimeError('boom fast')"
    assert said["show"] == [("speed=fast", "failed"), ("speed=slow", "completed")]
    assert said["reload"] == [("speed=fast", error)]
    assert said["mcp"] == [("speed=fast", "0", error)]
    assert said["export"] == ["fast,failed,", "slow,completed,8.0"]
    assert said["diff"] == ["speed=fast", "speed=slow"]
    assert said["show_others"] == [("speed=slow", "completed")]  # the late record


def test_an_earlier_runs_manifest_dated_with_the_snapshot_is_not_its_word(tmp_path):
    """As above, an earlier run's manifest says x=2 failed in dir 0 and the
    latest run, killed, wrote none; but the manifest is dated as late as the
    latest run's snapshot there (a copy that did not keep the files' times,
    or a coarse clock). It names another run than the snapshot does, so no
    reader takes its failure, or its error, for the latest run's.

    Regression: unreleased (round 9, F15): the readers dated the manifest
    by its time alone, so every one listed the earlier run's failure, with
    its error, as the latest run's."""
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import MANIFEST_FILE, METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [2, 4], 1, fail=[2])
    earlier = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE,)}
    then = (wd / "0" / STATUS_FILE).stat().st_mtime_ns
    _sweep(wd, [2, 4], 0, kill=[4])
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    _put_back(wd / "0", earlier, then)
    os.utime(wd / MANIFEST_FILE, ns=(snapshot, snapshot))

    said = _what_readers_say(wd)
    assert said["reload"] == said["mcp"] == []
    assert said["show"] == [("x=4", "running")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = _Failing().load_from_dir(wd, METRICS_FILE)
    assert sorted(s["combo"] for s in loaded.skipped) == ["x=2", "x=4"]


def test_the_mcp_server_serves_no_metrics_where_a_cell_lost_its_record(tmp_path):
    """A finished sweep whose dir 0 has lost its record (deleted, or cut
    short): the reload counts x=2 not run and the views list no row for it,
    and the MCP server serves that run without its metrics file, saying
    why. A plain Hydra run's dir, whose snapshot names no run, keeps its
    file.

    Regression: unreleased (round 9, F16): the server served the file as
    the run's result, which no other reader gave."""
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_metrics

    wd = tmp_path / "s"
    _sweep(wd, [2, 5], 0)
    (wd / "0" / STATUS_FILE).write_text("{cut short")
    said = _what_readers_say(wd)
    assert said["show"] == [("x=5", "completed")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = _Failing().load_from_dir(wd, METRICS_FILE)
        served = _get_metrics(wd)
    assert [s["combo"] for s in loaded.skipped] == ["x=2"]
    assert served["per_run"] == [{}, {"mushin_metrics": {"v": 5.0}}]
    assert "no record" in served["unreadable"]["0"][METRICS_FILE]

    # A plain Hydra run: its snapshot names no run, and it keeps its file.
    plain = tmp_path / "plain" / "0"
    (plain / ".hydra").mkdir(parents=True)
    (plain / ".hydra" / "config.yaml").write_text("x: 1\n")
    (plain / ".hydra" / "hydra.yaml").write_text("hydra:\n  job:\n    num: 0\n")
    (plain / METRICS_FILE).write_text('{"v": 1.0}')
    served = _get_metrics(plain.parent)
    assert served["per_run"] == [{"mushin_metrics": {"v": 1.0}}]


@pytest.mark.parametrize(
    "case", ["late job's", "own, named", "own, unnamed", "unnamed, after"]
)
def test_get_failures_shows_a_traceback_only_of_its_failures_run(tmp_path, case):
    """x=2 failed in dir 0, which then holds no record of it, so only the
    run's manifest calls it failed. Its `mushin_error.txt` is shown only
    when it is that run's: it names that run on its first line (`own,
    named`), or, from before the line was written, it dates between the
    snapshot and the manifest (`own, unnamed`). A late job of an earlier
    run's file (`late job's`), or an unnamed one written after the
    manifest (`unnamed, after`), is not shown, and `traceback_error` says
    so; x=5's own traceback is shown.

    Regression: unreleased (round 9, F17): `get_failures` showed the late
    job's traceback beside the latest run's error."""
    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import ERROR_FILE, MANIFEST_FILE, METRICS_FILE
    from mushin.mcp.server import _get_failures

    wd = tmp_path / "s"
    _sweep(wd, [4], 1, fail=[4])
    theirs = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, ERROR_FILE)}
    _sweep(wd, [2, 5], 0, fail=[2, 5])
    error = wd / "0" / ERROR_FILE
    snapshot = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns
    manifest = (wd / MANIFEST_FILE).stat().st_mtime_ns
    if case == "late job's":
        _put_back(wd / "0", theirs, manifest + 10**9)
    else:
        (wd / "0" / STATUS_FILE).unlink()
        if case != "own, named":
            # As a mushin from before the run line wrote it.
            error.write_text(error.read_text().split("\n", 1)[1])
            t = manifest + 10**9 if case == "unnamed, after" else snapshot
            os.utime(error, ns=(t, t))
            os.utime(wd / MANIFEST_FILE, ns=(manifest, manifest))
    (wd / "0" / METRICS_FILE).unlink(missing_ok=True)

    said = _what_readers_say(wd)
    assert said["reload"] == [
        ("x=2", "RuntimeError('boom x=2 k=0')"),
        ("x=5", "RuntimeError('boom x=5 k=0')"),
    ]
    assert said["mcp"] == [(c, d, e) for (c, e), d in zip(said["reload"], "01")]
    shown = case in ("own, named", "own, unnamed")
    assert said["tracebacks"] == {
        "x=2": "RuntimeError: boom x=2 k=0" if shown else None,
        "x=5": "RuntimeError: boom x=5 k=0",
    }
    if not shown:
        (failure,) = [f for f in _get_failures(wd)["failures"] if f["dir"] == "0"]
        assert "another run's" in failure["traceback_error"]


@pytest.mark.parametrize("when", ["as written", "after the manifest"])
def test_get_failures_shows_the_traceback_of_a_sweep_mushin_0_20_wrote(tmp_path, when):
    """A sweep as mushin 0.20 left it: its records name their run, its
    manifest names none, and its error files have no run line. A failed
    cell's traceback is its own when it dates between the cell's snapshot
    and the manifest, as it does as written: `get_failures` shows it beside
    the manifest's error, as the reload gives that error. One dated after
    the manifest is not shown, and `traceback_error` says why.

    Regression: unreleased (round 10, G10): a failed record's traceback
    without a run line was shown only when the record's run was the
    manifest's, which a 0.20 manifest never names, so every 0.20 sweep's
    tracebacks were hidden as another run's."""
    from mushin._sweep_io import ERROR_FILE, MANIFEST_FILE
    from mushin.mcp.server import _get_failures

    wd = tmp_path / "s"
    _sweep(wd, [2, 5], 0, fail=[2])
    as_mushin_0_20(wd)
    if when == "after the manifest":
        t = (wd / MANIFEST_FILE).stat().st_mtime_ns + 10**9
        os.utime(wd / "0" / ERROR_FILE, ns=(t, t))

    said = _what_readers_say(wd)
    error = "RuntimeError('boom x=2 k=0')"
    assert said["reload"] == [("x=2", error)]
    assert said["mcp"] == [("x=2", "0", error)]
    shown = when == "as written"
    assert said["tracebacks"] == {
        "x=2": "RuntimeError: boom x=2 k=0" if shown else None
    }
    if not shown:
        (failure,) = _get_failures(wd)["failures"]
        assert "another run's" in failure["traceback_error"]


@settings(
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
    max_examples=min(settings.default.max_examples, 8),
)
@given(
    how=st.sampled_from(["late record", "lost record"]),
    failing=st.sampled_from([0, 1]),
)
@example(how="late record", failing=0)  # the reported inputs
@example(how="lost record", failing=0)
def test_an_interpolated_cell_without_a_standing_record_is_failed_alike(
    tmp_path, how, failing
):
    """An axis whose element resolves per job (`${hydra:runtime.output_dir}/a`,
    #353): the latest run's cell of that element with k=``failing`` fails,
    and its dir then holds no record of it that stands (a late job of an
    earlier run wrote its own, or the record was lost). The reload keys the
    dir by its snapshot's job number in the grid and takes the manifest
    entry naming the dir, as the views do, so it lists the cell failed, in
    that dir, with the manifest's error, as `show` and `get_failures` do.

    Regression: unreleased (round 10, G11): the reload looked the manifest
    up by a key recomputed for the job, which only the cell's own record
    gives on such an axis, and counted the cell not run."""
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    class PerJob(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, k):
            if str(x).endswith("/a") and k == failing:
                raise RuntimeError(f"boom k={k}")
            return dict(v=float(k) + (0.5 if str(x).endswith("/a") else 0.0))

    import tempfile

    wd = Path(tempfile.mkdtemp(dir=tmp_path)) / "s"  # one per example
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        PerJob().run(x=multirun(["b"]), k=7, working_dir=str(wd))
        late = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        PerJob().run(
            x=multirun(["${hydra:runtime.output_dir}/a", "b"]),
            k=multirun([0, 1]),
            working_dir=str(wd),
            on_error="nan",
        )
    cell = wd / str(failing)  # (x=a, k) is job k: x is the outer axis
    if how == "late record":
        snapshot = (cell / ".hydra" / "hydra.yaml").stat().st_mtime_ns
        _put_back(cell, late, snapshot + 10**9)
    else:
        (cell / STATUS_FILE).unlink()

    error = f"RuntimeError('boom k={failing}')"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = PerJob().load_from_dir(wd, METRICS_FILE)
        failures = _get_failures(wd)["failures"]
        rows = mushin.show(wd).rows
    assert [(f["working_dir"], f["exception"]) for f in loaded.failures] == [
        (str(cell.absolute()), error)
    ]
    assert [(f["dir"], f["error"]) for f in failures] == [(cell.name, error)]
    # Its row's values are the manifest key's text: its snapshot writes x
    # as the interpolation, which does not key as the cell does.
    (row,) = [r for r in rows if r["status"] == "failed"]
    assert row["x"] == f"{cell.absolute()}/a" and row["k"] == str(failing)


@pytest.mark.parametrize("damage", ["unreadable", "no grid cell", "two grid cells"])
@pytest.mark.parametrize("how", ["lost record", "late record"])
def test_a_dir_whose_snapshot_cannot_say_its_cell_names_none(tmp_path, how, damage):
    """x=2 failed in dir 0, which then holds no record of it that stands,
    and whose Hydra snapshot cannot say which cell it ran: its
    overrides.yaml is damaged and its hydra.yaml holds no
    ``hydra.overrides.task``, or its overrides name no element of the grid
    (``+x=99``), or two (``+x=2`` and ``+x=5``). It names no cell in any
    reader: the reload counts x=2 not run, `show`, the export, `diff` and
    `get_failures` list no row the manifest gives, and each warns, naming
    the dir as unreadable. Nothing is guessed from its position or its
    config.

    Regression: unreleased (round 11, H7): the reload keyed such a dir by
    its job number, the views by the manifest's entry for it. Overrides
    naming no element, or two: the reload named no cell and warned, while
    `show` listed a row by the manifest's entry for the dir, or warned of
    none, though the resilience guide said both warn."""
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [4], 1)
    late = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
    _sweep(wd, [2, 5], 0, fail=[2])
    snapshot = wd / "0" / ".hydra"
    if how == "lost record":
        (wd / "0" / STATUS_FILE).unlink()
    else:
        t = (snapshot / "hydra.yaml").stat().st_mtime_ns + 10**9
        _put_back(wd / "0", late, t)
    overrides = snapshot / "overrides.yaml"
    if damage == "unreadable":
        overrides.write_text("{not: [a, list", encoding="utf-8")
        hydra = snapshot / "hydra.yaml"
        text = hydra.read_text(encoding="utf-8")
        hydra.write_text(text.replace("    task:", "    tasks:", 1), encoding="utf-8")
    else:
        own = overrides.read_text(encoding="utf-8")
        assert own.count("- +x=2\n") == 1, own
        named = "- +x=99\n" if damage == "no grid cell" else "- +x=2\n- +x=5\n"
        overrides.write_text(own.replace("- +x=2\n", named), encoding="utf-8")

    said = _what_readers_say(wd)
    assert said["show"] == [("x=5", "completed")]
    assert said["reload"] == said["mcp"] == []
    assert said["export"] == ["5,completed,5.0"] and said["diff"] == ["x=5"]
    # The reload and `show` each name the dir as one that names no cell.
    readers = {
        "reload": lambda: _Failing().load_from_dir(wd, METRICS_FILE),
        "show": lambda: mushin.show(wd),
    }
    for name, read in readers.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            got = read()
        named = [str(w.message) for w in caught if "names no cell" in str(w.message)]
        assert len(named) == 1 and repr(str(wd / "0")) in named[0], (name, named)
        if name == "reload":
            assert [s["combo"] for s in got.skipped] == ["x=2"]


def test_a_completed_dir_from_before_records_whose_snapshot_cannot_say_has_no_result(
    tmp_path,
):
    """In a sweep from before records, the completed x=5's dir has a
    snapshot that cannot say which cell it ran: it names no cell, so its
    metrics file is no cell's result, never one guessed from its config. The
    reload gives x=5 no value and counts it not run, as the views list no
    row for it; x=2 is still failed and x=7 completed in every reader.

    Regression: unreleased (round 11, H7): such a dir's metrics were keyed
    by its job number, or its config."""
    import warnings

    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    _sweep(wd, [2, 5, 7], 0, fail=[2])
    as_before_records(wd)
    snapshot = wd / "1" / ".hydra"  # x=5's: the jobs run in grid order here
    (snapshot / "overrides.yaml").write_text("{not: [a, list", encoding="utf-8")
    hydra = snapshot / "hydra.yaml"
    text = hydra.read_text(encoding="utf-8")
    hydra.write_text(text.replace("    task:", "    tasks:", 1), encoding="utf-8")

    said = _what_readers_say(wd)
    error = "RuntimeError('boom x=2 k=0')"
    assert said["show"] == [("x=2", "failed"), ("x=7", "completed")]
    assert said["reload"] == [("x=2", error)] and said["mcp"] == [("x=2", "0", error)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        loaded = _Failing().load_from_dir(wd, METRICS_FILE)
        values = loaded.to_xarray()["v"].values.ravel().tolist()
    assert values[0] != values[0] and values[1] != values[1] and values[2] == 7.0
    assert [s["combo"] for s in loaded.skipped] == ["x=5"]


@pytest.mark.parametrize("layout", ["0.20", "0.21", "0.21, copied"])
def test_get_failures_dates_an_older_traceback_by_its_age_alone(tmp_path, layout):
    """A failed cell's traceback from before the run line, as 0.20 left it
    (its manifest names no run) or as 0.21 did (its record and manifest
    name one run), is the failure's by its age alone: shown as written, as
    it dates between the cell's snapshot and the manifest. A copy that did
    not keep the files' times leaves it undated: it is not shown, and
    `traceback_error` says why, though the manifest's error stays.

    Regression: unreleased (round 12, J13): round 11 took the record's and
    the manifest's run ids as the file's, which names none, so an earlier
    run's file beside a later failure was shown (see
    `test_get_failures_hides_an_earlier_runs_unnamed_traceback`)."""
    from _sweep_files import as_mushin_0_21, copied_without_times
    from mushin.mcp.server import _get_failures

    wd = tmp_path / "s"
    _sweep(wd, [2, 5], 0, fail=[2])
    if layout == "0.20":
        as_mushin_0_20(wd)
    else:
        as_mushin_0_21(wd)
    if layout.endswith("copied"):
        copied_without_times(wd)
    said = _what_readers_say(wd)
    assert said["mcp"] == [("x=2", "0", "RuntimeError('boom x=2 k=0')")]
    shown = not layout.endswith("copied")
    assert said["tracebacks"] == {
        "x=2": "RuntimeError: boom x=2 k=0" if shown else None
    }
    if not shown:
        (failure,) = _get_failures(wd)["failures"]
        assert "names no run" in failure["traceback_error"]


def test_get_failures_hides_an_earlier_runs_unnamed_traceback(tmp_path):
    """As mushin 0.21 left a sweep (records and manifest name their run, an
    error file names none): x=2 failed in dir 0 in a first run, and a
    resume completed it, which leaves the first run's error file there. The
    resumed cell's metrics file is then not the one its record wrote, so
    `get_failures` lists it failed (its record and the manifest name one
    run). The first run's traceback is not shown as that failure's: it
    names no run, and it dates before the cell's snapshot.

    Regression: unreleased (round 12, J13): round 11 showed it as the
    failure's, since the record and the manifest named one run."""
    import json
    import warnings

    from _sweep_files import as_mushin_0_21
    from mushin._sweep_io import METRICS_FILE
    from mushin.mcp.server import _get_failures

    wd = tmp_path / "s"
    _sweep(wd, [2, 5], 0, fail=[2])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Failing().run(x=multirun([2, 5]), k=0, working_dir=str(wd), resume=True)
    (wd / "0" / METRICS_FILE).write_text(json.dumps({"v": 99.0}), encoding="utf-8")
    as_mushin_0_21(wd)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (failure,) = _get_failures(wd)["failures"]
    assert failure["combo"] == "x=2" and "is not the one" in failure["error"]
    assert "traceback" not in failure
    assert "names no run" in failure["traceback_error"]


def test_a_sweep_from_before_records_is_read_alike_by_every_reader(tmp_path):
    """A sweep from before cell records: every reader takes each cell as
    its manifest gives it, as a reload has always read it: `show`, the
    export and `diff` list x=5 and x=7 completed, with their values, and
    x=2 failed, as the reload and `get_failures` (with its error and
    traceback) do.

    Regression: unreleased (round 9, F18): the views listed only the
    failed cell, which only the manifest's failure rule reached."""
    _sweep(tmp_path / "s", [2, 5, 7], 0, fail=[2])
    wd = tmp_path / "s"
    as_before_records(wd)

    said = _what_readers_say(wd)
    error = "RuntimeError('boom x=2 k=0')"
    assert said["show"] == [
        ("x=2", "failed"),
        ("x=5", "completed"),
        ("x=7", "completed"),
    ]
    assert said["export"] == ["2,failed,", "5,completed,5.0", "7,completed,7.0"]
    assert said["diff"] == ["x=2", "x=5", "x=7"]
    assert said["reload"] == [("x=2", error)]
    assert said["mcp"] == [("x=2", "0", error)]
    assert said["tracebacks"] == {"x=2": "RuntimeError: boom x=2 k=0"}


def test_a_row_only_the_manifest_gives_keeps_the_grids_column_order(tmp_path):
    """A failed cell of a z, a grid whose record is lost is a row only its
    manifest gives: its combo is in the grid's order (the manifest's
    params), so the export's header and `show`'s default sort are as before.

    Regression: unreleased (round 9, F19): the row's combo was in its key's
    (alphabetical) order, which the views took their columns' order from."""
    import warnings

    from mushin import export
    from mushin._resume import STATUS_FILE

    class Two(MultiRunMetricsWorkflow):
        @staticmethod
        def task(z, a):
            if (z, a) == (1, 1):
                raise RuntimeError("boom")
            return dict(v=float(z + a))

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Two().run(
            z=multirun([1, 2]), a=multirun([1, 2]), working_dir=str(wd), on_error="nan"
        )
        before = export.table(wd).splitlines()
        (wd / "0" / STATUS_FILE).unlink()
        after = export.table(wd).splitlines()
        rows = mushin.show(wd).rows
    assert after == before
    assert after[0] == "z,a,status,v"
    assert [list(r)[:2] for r in rows] == [["z", "a"]] * 4
    assert [(r["z"], r["a"]) for r in rows] == [(1, 1), (1, 2), (2, 1), (2, 2)]


def test_a_param_named_run_moves_aside_for_the_run_column_only(tmp_path):
    """A swept param named `run` keeps its name in a table of the latest
    run's rows alone, and is `run (param)` beside the `run` column a row of
    another run brings."""
    import shutil
    import warnings

    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(run, k):
            return dict(v=float(run) + 100.0 * k)

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(run=multirun([1]), k=0, working_dir=str(wd))
        saved = {n: (wd / "0" / n).read_bytes() for n in (STATUS_FILE, METRICS_FILE)}
        W().run(run=multirun([2]), k=1, working_dir=str(wd))
        assert [r["run"] for r in mushin.show(wd).rows] == [2]
    for name, content in saved.items():
        (wd / "0" / name).write_bytes(content)
    t = (wd / "0" / ".hydra" / "hydra.yaml").stat().st_mtime_ns + 10**9
    for name in saved:
        os.utime(wd / "0" / name, ns=(t, t))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shown = mushin.show(wd, sort="run (param)")
    assert [(r["run (param)"], r["v"]) for r in shown.rows] == [(1, 1.0)]
    assert set(shown.rows[0]) == {"run (param)", "status", "run", "v"}
    shutil.rmtree(wd)


def test_show_lists_the_cells_of_a_newer_inflight_sweep(tmp_path):
    """Mid-sweep view of a NEW grid in a reused dir: the cells the new run
    has recorded, the one in flight included, are its rows; the earlier
    sweep's are not, though its manifest is still the last one written."""
    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            if lr == 0.5:
                seen.append(mushin.show(wd).rows)
            return dict(acc=float(lr))

    wd = tmp_path / "s"
    W().run(lr=multirun([0.001, 0.01, 0.1]), working_dir=str(wd))
    W().run(lr=multirun([0.2, 0.5, 0.7]), working_dir=str(wd))
    (rows,) = seen
    assert [(r["lr"], r["status"]) for r in rows] == [
        (0.2, "completed"),
        (0.5, "running"),
    ]


def test_offline_tools_survive_wrong_shape_manifest(tmp_path):
    """A valid-JSON manifest of the wrong shape (list payload, or non-dict
    cells) must degrade to the unscoped scan, not crash show/best/export."""
    wd = tmp_path / "s"
    _run_sweep(wd)

    for payload in ("[]", '{"cells": []}', '{"cells": {"k": 5}}'):
        (wd / "mushin_sweep_manifest.json").write_text(payload)
        assert len(mushin.show(wd).rows) == 4
        assert mushin.best(wd, "acc").combo == {"lr": 0.2, "seed": 1}


def test_param_and_metric_sharing_a_name_do_not_collide(tmp_path):
    """A task reporting a metric named like a swept param (e.g. the effective
    `lr`) must not overwrite the param column — both values must survive."""
    from mushin import export

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr):
            return dict(lr=float(lr) * 2, loss=1.0)  # effective lr, a common pattern

    wd = tmp_path / "s"
    W().run(lr=multirun([0.001, 0.01]), working_dir=str(wd))

    rows = mushin.show(wd).rows
    r = next(row for row in rows if row["lr"] == 0.001)  # swept value intact
    assert r["lr (metric)"] == pytest.approx(0.002)

    csv_lines = export.table(wd).strip().splitlines()
    header = csv_lines[0].split(",")
    assert header.count("lr") == 1
    assert "lr (metric)" in header


def test_a_param_named_status_keeps_its_values(tmp_path):
    """A swept param named ``status`` must not be overwritten by the cell
    status (#306). It is the column ``status (param)``, a metric named
    ``status`` is ``status (metric)``, and ``status`` stays the cell status."""
    import json

    from mushin import export
    from mushin._resume import write_cell_status

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(status):
            return dict(status=-float(len(status)))

    wd = tmp_path / "s"
    W().run(status=multirun(["bb", "a"]), working_dir=str(wd))

    # The default sort is by the swept value, so "a" comes before "bb".
    rows = mushin.show(wd).rows
    assert [r["status (param)"] for r in rows] == ["a", "bb"]
    assert [r["status"] for r in rows] == ["completed", "completed"]
    assert [r["status (metric)"] for r in rows] == [-1.0, -2.0]
    by_metric = mushin.show(wd, sort="status (metric)").rows
    assert [r["status (param)"] for r in by_metric] == ["bb", "a"]

    lines = export.table(wd).strip().splitlines()
    assert lines[0].split(",") == ["status (param)", "status", "status (metric)"]
    assert [line.split(",") for line in lines[1:]] == [
        ["a", "completed", "-1.0"],
        ["bb", "completed", "-2.0"],
    ]

    # sort="status" sorts by the cell status, not by the param.
    for d in wd.iterdir():
        sidecar = d / "mushin_cell_status.json"
        if sidecar.exists():
            combo = json.loads(sidecar.read_text())["combo"]
            if combo["status"] == "a":
                write_cell_status(d, status="running", combo=combo, attempt=1)
    by_status = mushin.show(wd, sort="status").rows
    assert [(r["status"], r["status (param)"]) for r in by_status] == [
        ("completed", "bb"),
        ("running", "a"),
    ]


def test_cell_rows_never_repeat_a_column():
    """No two columns share a name, whatever the metrics are called: a renamed
    metric is kept clear of the param columns as shown and of every other
    metric, even one found after it (``lr`` comes before ``lr (metric)``)."""
    from mushin._show import _cell_rows

    cell = {
        "combo": {"status": "a", "lr": 0.1},
        "status": "completed",
        "metrics": {
            "status": 1.0,
            "status (param)": 2.0,
            "lr": 4.0,
            "lr (metric)": 3.0,
        },
    }
    _, columns, rows = _cell_rows([cell], None)
    assert rows == [
        {
            "status (param)": "a",
            "lr": 0.1,
            "status": "completed",
            "status (metric)": 1.0,
            "status (param) (metric)": 2.0,
            "lr (metric) (metric)": 4.0,
            "lr (metric)": 3.0,
        }
    ]
    assert columns == list(rows[0])


def test_show_sorts_an_int_metric_beyond_float_range(tmp_path):
    """JSON carries ints of any size; float() of one raises OverflowError, so
    sorting by that metric must place it at the far end instead of crashing."""
    import json

    wd = tmp_path / "s"
    _run_sweep(wd)
    d = next(p for p in wd.iterdir() if (p / "mushin_metrics.json").exists())
    payload = json.loads((d / "mushin_metrics.json").read_text())
    payload["acc"] = 10**400
    rewrite_metrics(d, json.dumps(payload))
    other = next(
        p for p in wd.iterdir() if p != d and (p / "mushin_metrics.json").exists()
    )
    payload = json.loads((other / "mushin_metrics.json").read_text())
    payload["acc"] = -(10**400)
    rewrite_metrics(other, json.dumps(payload))
    rows = mushin.show(wd, sort="acc").rows
    assert rows[0]["acc"] == -(10**400)
    assert rows[-1]["acc"] == 10**400


@pytest.mark.parametrize("x", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_show_lists_a_swept_non_finite_cell(tmp_path, x):
    """A swept NaN or inf is stored tagged in the cell's record; show keys it
    as the manifest does, so the finished cell is listed (#355)."""
    import mushin
    from mushin import multirun
    from mushin._show import _read_cells

    @mushin.sweep
    def t(x):
        return dict(v=1.0)

    t.run(x=multirun([1.0, x]), working_dir=str(tmp_path))
    cells = [c["combo"]["x"] for c in _read_cells(tmp_path)]
    assert len(cells) == 2 and cells[0] == 1.0
    assert repr(cells[1]) == repr(x)


# Queued cells (#345). mushin's submitit launchers write a launch file per
# submission under `mushin_jobs/`, which `show` reads to list the cells whose
# jobs have not started. These sweeps are built by hand: records and launch
# files with set times, so each rule is tested on its own.

R0, R1, R2 = "a" * 32, "b" * 32, "c" * 32  # run ids
S = 10**9  # a second, in ns: whole seconds, which every filesystem keeps
T = 1_700_000_000 * S  # a launch file's time, in ns


def _put_record(
    wd,
    name,
    *,
    run,
    combo,
    at,
    status="completed",
    num=None,
    job_id=None,
    entry=None,
    metrics=None,
):
    """A cell's record in ``wd/name``, written at ``at`` (ns)."""
    import os

    from mushin._resume import STATUS_FILE, write_cell_status
    from mushin._sweep_io import write_metrics_sidecar

    d = wd / name
    d.mkdir(parents=True, exist_ok=True)
    write_cell_status(
        d,
        status=status,
        combo=combo,
        attempt=1,
        job_num=num,
        choices=None if num is None else {},
        run_id=run,
        job_id=job_id,
        submitit=entry,
    )
    if metrics is not None:
        write_metrics_sidecar(d, metrics)
    os.utime(d / STATUS_FILE, ns=(at, at))


def _put_launch(wd, *, run, cells, at=T, name=None, **fields):
    """A launch file as the launcher writes it, naming ``cells`` (``(num,
    job_id, combo)``), written at ``at`` (ns). A SLURM launch by default:
    a local one is read only while its jobs' processes live."""
    import json
    import os

    payload = {
        "schema": 1,
        "run_id": run,
        "executor": "slurm",
        "folder": str(wd / ".submitit"),
        "clusters": None,
        "host": "login1",
        "depth": 1,
        "cells": [{"num": n, "job_id": j, "combo": c} for n, j, c in cells],
    }
    payload.update(fields)
    path = wd / "mushin_jobs" / (name or f"{run}.{cells[0][0]}.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload))
    os.utime(path, ns=(at, at))
    return path


def _statuses(wd, **kwargs) -> list[tuple]:
    return [(r["lr"], r["status"]) for r in mushin.show(wd, **kwargs).rows]


def test_show_lists_submitted_cells_as_queued(tmp_path):
    _put_record(tmp_path, "0", run=R1, combo={"lr": 0.1}, num=0, at=T + 5 * S)
    _put_launch(
        tmp_path, run=R1, cells=[(1, "100_0", {"lr": 0.2}), (2, "100_1", {"lr": 0.3})]
    )
    assert _statuses(tmp_path) == [(0.1, "completed"), (0.2, "queued"), (0.3, "queued")]


def test_queued_cell_replaces_an_earlier_runs_record_in_its_dir(tmp_path):
    # The launch holds `lr=1` as typed; the record, a float field's 1.0.
    _put_record(
        tmp_path, "1", run=R0, combo={"lr": 1.0}, num=1, status="failed", at=T - 9 * S
    )
    _put_launch(tmp_path, run=R1, cells=[(1, "100", {"lr": 1})])
    rows = mushin.show(tmp_path).rows
    assert [(r["lr"], r["status"]) for r in rows] == [(1, "queued")]


def test_queued_cell_found_by_combo_under_a_custom_subdir(tmp_path):
    _put_record(
        tmp_path,
        "lr_1",
        run=R0,
        combo={"lr": 1.0},
        num=7,
        status="failed",
        at=T - 9 * S,
    )
    _put_launch(tmp_path, run=R1, cells=[(1, "100", {"lr": 1})])
    assert _statuses(tmp_path) == [(1, "queued")]


def test_a_cell_of_the_launchs_own_run_that_keys_alike_is_not_its_record(tmp_path):
    """`1` and `'1'` key alike, so the combo match of a custom subdir would
    take cell 2's record, of the launch's own run, for cell 1's."""
    _put_launch(
        tmp_path, run=R1, cells=[(1, "100_0", {"lr": 1}), (2, "100_1", {"lr": "1"})]
    )
    _put_record(
        tmp_path,
        "2",
        run=R1,
        combo={"lr": "1"},
        num=2,
        job_id="100_1",
        status="running",
        at=T + 5 * S,
    )
    assert _statuses(tmp_path) == [(1, "queued"), ("1", "running")]


def test_started_cell_shows_its_record(tmp_path):
    _put_record(
        tmp_path,
        "1",
        run=R1,
        combo={"lr": 0.2},
        num=1,
        job_id="100_1",
        status="running",
        at=T + 5 * S,
    )
    _put_launch(tmp_path, run=R1, cells=[(1, "100_1", {"lr": 0.2})])
    assert _statuses(tmp_path) == [(0.2, "running")]


def test_newer_record_of_another_run_retires_a_launch_per_cell(tmp_path):
    """A killed driver's launch stays; a later run's newer record retires
    it for that cell alone."""
    _put_launch(
        tmp_path, run=R1, cells=[(1, "100_0", {"lr": 0.2}), (2, "100_1", {"lr": 0.3})]
    )
    _put_record(tmp_path, "1", run=R2, combo={"lr": 0.2}, num=1, at=T + 10 * S)
    _put_record(
        tmp_path, "2", run=R0, combo={"lr": 0.3}, num=2, status="failed", at=T - 10 * S
    )
    assert _statuses(tmp_path) == [(0.2, "completed"), (0.3, "queued")]


def test_leftover_launch_after_a_later_run_lists_nothing_queued(tmp_path):
    lrs = [0.1, 0.2, 0.3]
    _put_launch(
        tmp_path,
        run=R1,
        cells=[(n, f"100_{n}", {"lr": lr}) for n, lr in enumerate(lrs)],
    )
    # Computed, reused (naming the job that computed it) and cached.
    entry = {"job_id": "100_1", "logs": "/s/.submitit/100_1"}
    _put_record(
        tmp_path, "0", run=R2, combo={"lr": 0.1}, num=0, job_id="200_0", at=T + 10 * S
    )
    _put_record(
        tmp_path, "1", run=R2, combo={"lr": 0.2}, num=1, entry=entry, at=T + 10 * S
    )
    _put_record(tmp_path, "2", run=R2, combo={"lr": 0.3}, num=2, at=T + 10 * S)
    assert _statuses(tmp_path) == [(lr, "completed") for lr in lrs]


def test_record_and_launch_with_one_mtime_show_queued(tmp_path):
    """A resume within a coarse mtime tick of the earlier run: the launch,
    which came after, is what stands."""
    _put_record(tmp_path, "1", run=R0, combo={"lr": 0.2}, num=1, at=T)
    _put_launch(tmp_path, run=R1, cells=[(1, "100", {"lr": 0.2})], at=T)
    assert _statuses(tmp_path) == [(0.2, "queued")]


def test_two_launches_name_one_job_number(tmp_path):
    _put_launch(tmp_path, run=R1, cells=[(1, "100_1", {"lr": 0.2})], at=T)
    _put_launch(
        tmp_path,
        run=R2,
        cells=[(1, "200_0", {"lr": 0.2}), (2, "200_1", {"lr": 0.3})],
        at=T + 10 * S,
    )
    rows = mushin.show(tmp_path, jobs=True).rows
    assert [(r["lr"], r["status"], r["job"]) for r in rows] == [
        (0.2, "queued", "200_0"),
        (0.3, "queued", "200_1"),
    ]


def test_two_launches_of_one_time_are_ordered_by_name(tmp_path):
    _put_launch(tmp_path, run=R2, cells=[(1, "200_0", {"lr": 0.2})], at=T)
    _put_launch(tmp_path, run=R1, cells=[(1, "100_1", {"lr": 0.2})], at=T)
    (row,) = mushin.show(tmp_path, jobs=True).rows
    assert row["job"] == "200_0"  # R2's name sorts after R1's


def test_unreadable_launch_files_are_ignored(tmp_path):
    _put_launch(tmp_path, run=R1, cells=[(0, "100_0", {"lr": 0.1})])
    bad = tmp_path / "mushin_jobs" / f"{R0}.1.json"
    bad.write_text("{not json")
    _put_launch(tmp_path, run=R0, cells=[(2, "100", {"lr": 0.3})], schema=2)
    _put_launch(tmp_path, run=R0, cells=[(3, "1; x", {"lr": 0.4})])
    _put_launch(tmp_path, run=R2, cells=[(4, "100", {"lr": 0.5})], name=f"{R0}.4.json")
    for kind, fields in {
        5: {"executor": "pbs"},
        6: {"folder": "relative/.submitit"},
        7: {"clusters": ""},
        8: {"depth": 0},
        9: {"host": ""},
    }.items():
        _put_launch(
            tmp_path, run=R0, cells=[(kind, "100", {"lr": float(kind)})], **fields
        )
    _put_launch(
        tmp_path, run=R2, cells=[(10, "100", {"lr": 1.0}), (10, "101", {"lr": 1.1})]
    )
    _put_launch(
        tmp_path, run=R2, cells=[(11, "100", {"lr": 1.2}), (True, "101", {"lr": 1.3})]
    )
    # A writer's temporary file, and a name off the pattern, are not launches.
    _put_launch(
        tmp_path,
        run=R2,
        cells=[(12, "100", {"lr": 1.4})],
        name=f"{R2}.12.json.9.ab12.tmp",
    )
    _put_launch(tmp_path, run=R2, cells=[(13, "100", {"lr": 1.5})], name="notes.json")
    assert _statuses(tmp_path) == [(0.1, "queued")]


def test_show_jobs_columns(tmp_path):
    entry = {"job_id": "100_0", "logs": "/s/.submitit/100_0", "host": "node7"}
    _put_record(
        tmp_path,
        "0",
        run=R1,
        combo={"lr": 0.1},
        num=0,
        job_id="100_0",
        entry=entry,
        at=T + 5 * S,
    )
    _put_record(tmp_path, "1", run=R0, combo={"lr": 0.2}, num=1, at=T - 5 * S)
    _put_launch(
        tmp_path, run=R1, cells=[(0, "100_0", {"lr": 0.1}), (2, "100_1", {"lr": 0.3})]
    )
    res = mushin.show(tmp_path, jobs=True)
    assert [
        {k: r[k] for k in ("lr", "status", "job", "host", "logs")} for r in res.rows
    ] == [
        {
            "lr": 0.1,
            "status": "completed",
            "job": "100_0",
            "host": "node7",
            "logs": "/s/.submitit/100_0",
        },
        {"lr": 0.2, "status": "completed", "job": None, "host": None, "logs": None},
        {"lr": 0.3, "status": "queued", "job": "100_1", "host": None, "logs": None},
    ]
    assert res.table.splitlines()[0].split() == ["lr", "status", "job", "host", "logs"]
    plain = mushin.show(tmp_path)
    assert plain.table.splitlines()[0].split() == ["lr", "status"]
    assert all(set(r) == {"lr", "status"} for r in plain.rows)


def test_jobs_column_names_reserved_only_with_jobs(tmp_path):
    for n, host in enumerate(["b", "a"]):
        _put_record(
            tmp_path,
            str(n),
            run=R1,
            combo={"host": host},
            num=n,
            entry={"job_id": f"10{n}", "logs": "/s", "host": f"node{n}"},
            metrics={"job": float(n), "logs": 1.0},
            at=T,
        )
    rows = mushin.show(tmp_path, jobs=True, sort="host").rows
    assert [
        (r["host (param)"], r["host"], r["job (metric)"], r["job"]) for r in rows
    ] == [
        ("b", "node0", 0.0, "100"),
        ("a", "node1", 1.0, "101"),
    ]
    assert [r["logs (metric)"] for r in rows] == [1.0, 1.0]
    # Without `jobs`, the names are the sweep's own.
    plain = mushin.show(tmp_path, sort="host").rows
    assert [(r["host"], r["job"], r["logs"]) for r in plain] == [
        ("a", 1.0, 1.0),
        ("b", 0.0, 1.0),
    ]


def test_best_over_seed_counts_queued_as_in_flight(tmp_path):
    for n, (lr, seed) in enumerate([(0.1, 0), (0.1, 1), (0.2, 0)]):
        combo = {"lr": lr, "seed": seed}
        _put_record(
            tmp_path,
            str(n),
            run=R1,
            combo=combo,
            num=n,
            metrics={"acc": lr},
            at=T + 5 * S,
        )
    _put_launch(tmp_path, run=R1, cells=[(3, "100_3", {"lr": 0.2, "seed": 1})])
    with pytest.warns(UserWarning, match=r"1 cell\(s\) queued") as rec:
        r = mushin.best(tmp_path, "acc", over="seed")
    assert r.combo == {"lr": 0.1}
    assert "has not finished" in str(rec[0].message)


def test_export_and_diff_ignore_launches(tmp_path):
    from mushin import export

    a, b = tmp_path / "a", tmp_path / "b"
    for wd in (a, b):
        _put_record(
            wd,
            "0",
            run=R1,
            combo={"lr": 0.1},
            num=0,
            metrics={"acc": 1.0},
            at=T - 5 * S,
        )
        _put_record(
            wd,
            "1",
            run=R1,
            combo={"lr": 0.2},
            num=1,
            metrics={"acc": 2.0},
            at=T - 5 * S,
        )
    before = (export.table(a), mushin.diff(a, b).table)
    _put_launch(a, run=R2, cells=[(1, "200", {"lr": 0.2}), (2, "201", {"lr": 0.3})])
    assert (export.table(a), mushin.diff(a, b).table) == before
    assert _statuses(a) == [(0.1, "completed"), (0.2, "queued"), (0.3, "queued")]


def test_started_matched_by_job_id(tmp_path):
    """A record of the launch's run that names its job, but no job number
    (no Hydra job fields), is that job's."""
    _put_record(
        tmp_path,
        "1",
        run=R1,
        combo={"lr": 0.2},
        job_id="100_1",
        status="running",
        at=T + 5 * S,
    )
    _put_launch(tmp_path, run=R1, cells=[(1, "100_1", {"lr": 0.2})])
    assert _statuses(tmp_path) == [(0.2, "running")]


def test_the_cells_a_job_has_not_reached_are_queued(tmp_path):
    """Cells that share one job id (a job that runs several cells in turn):
    the record of the cell the job is running names that id, but it says
    only that cell's job ran, so the cells after it are still queued."""
    _put_record(
        tmp_path,
        "1",
        run=R1,
        combo={"lr": 0.2},
        num=1,
        job_id="100_0",
        status="running",
        at=T + 5 * S,
    )
    _put_launch(
        tmp_path,
        run=R1,
        cells=[(n, "100_0", {"lr": lr}) for n, lr in ((1, 0.2), (2, 0.3), (3, 0.4))],
    )
    assert _statuses(tmp_path) == [(0.2, "running"), (0.3, "queued"), (0.4, "queued")]


def test_records_scoped_out_still_count(tmp_path):
    """A later run of a narrower grid makes `show` drop the leftover
    launch's cell 2 as stale; its record still says the job ran."""
    import os

    from mushin._sweep_io import MANIFEST_FILE, Manifest

    lrs = [0.1, 0.2, 0.3]
    _put_launch(
        tmp_path,
        run=R1,
        cells=[(n, f"100_{n}", {"lr": lr}) for n, lr in enumerate(lrs)],
    )
    _put_record(
        tmp_path, "2", run=R1, combo={"lr": 0.3}, num=2, job_id="100_2", at=T + 5 * S
    )
    manifest = Manifest(tmp_path, ["lr"])
    for n, lr in enumerate(lrs[:2]):
        _put_record(tmp_path, str(n), run=R2, combo={"lr": lr}, num=n, at=T + 10 * S)
        manifest.mark({"lr": lr}, dir=str(n), status="completed")
    manifest.save()
    os.utime(tmp_path / MANIFEST_FILE, ns=(T + 20 * S, T + 20 * S))
    assert _statuses(tmp_path) == [(0.1, "completed"), (0.2, "completed")]


def test_a_launch_of_nested_cell_dirs_lists_its_cells(tmp_path):
    """`show` reads the cells at any depth (`cell_dirs`), so a launch whose
    `hydra.sweep.subdir` nests deeper is read too: its cell that has not
    started is queued, and the one whose record (two levels down) names its
    job is not. Before, a launch of depth 2 listed nothing queued."""
    _put_record(
        tmp_path,
        "lr_0.1/x",
        run=R1,
        combo={"lr": 0.1},
        num=0,
        job_id="100_0",
        status="running",
        at=T + 5 * S,
    )
    _put_launch(
        tmp_path,
        run=R1,
        cells=[(0, "100_0", {"lr": 0.1}), (1, "100_1", {"lr": 0.2})],
        depth=2,
    )
    assert _statuses(tmp_path) == [(0.1, "running"), (0.2, "queued")]


def test_a_nested_dir_whose_last_part_is_a_job_number_is_not_its_dir(tmp_path):
    """Rule 2 reads another run's record "in dir ``n``": the dir whose path
    under the root is ``n``, not one of a nested subdir whose last part is
    (``a/1``). Its record, of another cell and newer than the launch, would
    otherwise retire the launch's queued cell 1."""
    _put_record(tmp_path, "a/1", run=R0, combo={"lr": 0.9}, num=1, at=T + 5 * S)
    _put_launch(tmp_path, run=R1, cells=[(1, "100", {"lr": 0.2})], depth=2)
    statuses = _statuses(tmp_path)
    assert (0.2, "queued") in statuses


@pytest.mark.skipif(sys.platform == "win32", reason="a pid is probed on POSIX only")
def test_a_local_launch_is_read_while_its_jobs_live(tmp_path):
    """A local launch's job ids are process ids on its host. Once none of
    them lives there, the launch is not read (a driver killed before
    removing it), elsewhere it is."""
    import socket
    import subprocess

    done = subprocess.Popen([sys.executable, "-c", "pass"])
    done.wait()  # reaped: the pid names no process
    here = socket.gethostname()

    def queued(pid, host):
        for path in (tmp_path / "mushin_jobs").glob("*.json"):
            path.unlink()
        _put_launch(
            tmp_path,
            run=R1,
            cells=[(1, str(pid), {"lr": 0.2})],
            executor="local",
            host=host,
        )
        return _statuses(tmp_path) == [(0.2, "queued")]

    assert not queued(done.pid, here)
    assert queued(os.getpid(), here)
    assert queued(done.pid, here + "-elsewhere")


@pytest.mark.parametrize("launcher", ["basic", "joblib"])
def test_other_launchers_record_no_launch(tmp_path, launcher):
    @mushin.sweep
    def t(lr):
        return dict(v=float(lr))

    how = {} if launcher == "basic" else {"launcher": launcher}
    t.run(lr=multirun([0.1, 0.2]), working_dir=str(tmp_path / "s"), **how)
    assert not (tmp_path / "s" / "mushin_jobs").exists()


def test_a_launch_file_reads_back_as_written(tmp_path):
    """What the launcher writes, `show` reads: a swept NaN tagged as in a
    record, and a folder of either path flavor (a cluster's sweep read from a
    desktop over a share)."""
    import math

    from mushin._jobs import LaunchCell, read_launches, record_launch

    for n, folder in enumerate(["/scratch/s/.submitit", r"C:\s\.submitit"]):
        path = record_launch(
            tmp_path / str(n),
            run_id=R1,
            executor="slurm",
            folder=folder,
            clusters=None,
            host="login1",
            depth=1,
            cells=[LaunchCell(3, "7_0", {"lr": float("nan"), "m": None})],
        )
        assert path.name == f"{R1}.3.json"
        (launch,), bad = read_launches(tmp_path / str(n))
        assert bad == [] and launch.folder == folder and launch.run_id == R1
        ((num, job_id, combo),) = [(c.num, c.job_id, c.combo) for c in launch.cells]
        assert (num, job_id, combo["m"]) == (3, "7_0", None)
        assert math.isnan(combo["lr"])


def test_an_earlier_runs_late_record_leaves_a_resumes_cell_queued(tmp_path):
    """A resume R2 launched while R1's jobs still ran. R1's job then wrote
    its record, after R2's launch: R1 launched first, so its record is not a
    later rerun, and R2's resubmitted cell stays queued (#403)."""
    _put_launch(tmp_path, run=R1, cells=[(1, "100_0", {"lr": 0.2})], at=T)
    _put_launch(tmp_path, run=R2, cells=[(1, "200_0", {"lr": 0.2})], at=T + 5 * S)
    _put_record(
        tmp_path, "1", run=R1, combo={"lr": 0.2}, num=1, job_id="100_0", at=T + 10 * S
    )
    assert _statuses(tmp_path) == [(0.2, "queued")]
