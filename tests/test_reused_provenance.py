# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The provenance record of a cell whose result is reused, not computed.

A cell that computes writes its own ``mushin_provenance.json``. A cell
reused from a ``cache_dir`` entry or by a resume wrote none: a cache hit in a
fresh ``working_dir`` had no record (``wf.provenance`` was ``None``), and a
resume that moved a completed cell into another cell's dir (a value
prepended to an axis) left it beside that cell's record, so the record
described a computation other than its result's. A reused cell now holds a
copy of the record of the run that computed its result, or none.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import pytest

from mushin import _provenance, _sweep_io, multirun
from mushin import workflows as workflows_module
from mushin._resume import read_cell_status
from mushin._sweep_io import PROVENANCE_FILE, carry_provenance
from mushin.workflows import MultiRunMetricsWorkflow


class _Double(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x) * 2)


class _Triple(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x) * 3)


def _records(wd: Path) -> dict[int, bytes | None]:
    """``{x: the bytes of the provenance record beside x's result}``, over
    the cell dirs of ``wd`` whose status record says completed."""
    out: dict[int, bytes | None] = {}
    for d in wd.iterdir():
        record = read_cell_status(d) if d.name.isdigit() else None
        if record is None or record.get("status") != "completed":
            continue
        path = d / PROVENANCE_FILE
        out[record["combo"]["x"]] = path.read_bytes() if path.exists() else None
    return out


def _reused(wd: Path) -> dict[int, str | None]:
    return {
        record["combo"]["x"]: record.get("reused")
        for d in wd.iterdir()
        if d.name.isdigit() and (record := read_cell_status(d)) is not None
    }


def test_a_cache_hit_holds_the_record_of_the_cell_that_computed_it(tmp_path):
    """Regression: a hit wrote the cached metrics and no record, so a sweep
    served from the cache had no provenance at all. The grid is reordered,
    so each record is matched to its cell, not to its dir's number."""
    cache = str(tmp_path / "cache")
    _Double().run(
        x=multirun([1, 2, 3]), cache_dir=cache, working_dir=str(tmp_path / "a")
    )
    computed = _records(tmp_path / "a")
    assert all(computed.values())

    wf = _Double()
    wf.run(x=multirun([3, 1, 2]), cache_dir=cache, working_dir=str(tmp_path / "b"))
    assert _reused(tmp_path / "b") == {1: "cache", 2: "cache", 3: "cache"}
    assert _records(tmp_path / "b") == computed
    for x, record in computed.items():
        assert json.loads(record)["config"]["x"] == x
    assert wf.provenance is not None
    assert "provenance" in wf.to_xarray().attrs


def test_a_hit_on_an_entry_without_a_record_leaves_its_cell_none(tmp_path):
    """An entry made before entries kept a record has none to carry: a hit
    on it leaves the cell no record, not the one an earlier computation left
    in a reused ``working_dir``."""
    cache = tmp_path / "cache"
    wd = tmp_path / "s"
    _Triple().run(x=multirun([1, 2]), working_dir=str(wd))
    assert all(_records(wd).values())
    _Double().run(
        x=multirun([1, 2]), cache_dir=str(cache), working_dir=str(tmp_path / "c")
    )
    for entry in cache.iterdir():
        (entry / PROVENANCE_FILE).unlink()  # as an entry from before

    wf = _Double()
    wf.run(x=multirun([1, 2]), cache_dir=str(cache), working_dir=str(wd))
    assert _reused(wd) == {1: "cache", 2: "cache"}
    assert _records(wd) == {1: None, 2: None}
    assert wf.provenance is None


def test_a_resume_gives_each_cell_it_reuses_the_record_of_its_result(tmp_path):
    """Regression: a value prepended to the axis moves each completed cell
    into the next cell's dir; the resume reused x=1 in the dir that held
    x=2's record, and x=2 in a new dir with none."""
    wd = tmp_path / "s"
    _Double().run(x=multirun([1, 2]), working_dir=str(wd))
    computed = _records(wd)

    wf = _Double()
    wf.run(x=multirun([10, 1, 2]), working_dir=str(wd), resume=True)
    assert _reused(wd) == {10: None, 1: "resume", 2: "resume"}
    after = _records(wd)
    assert {1: after[1], 2: after[2]} == computed
    assert json.loads(after[10])["config"]["x"] == 10
    assert not (wd / ".mushin").exists()  # the entries went once it was saved


def test_a_cell_reused_in_its_own_dir_keeps_its_record(tmp_path):
    wd = tmp_path / "s"
    _Double().run(x=multirun([1, 2]), working_dir=str(wd))
    computed = _records(wd)
    _Double().run(x=multirun([1, 2]), working_dir=str(wd), resume=True)
    assert _reused(wd) == {1: "resume", 2: "resume"}
    assert _records(wd) == computed


def test_a_cell_whose_record_cannot_be_written_keeps_no_earlier_one(
    tmp_path, monkeypatch
):
    """Regression: a cell whose own record could not be written kept the one
    an earlier run left in its dir, which ``wf.provenance`` then read as
    this run's; and its ``cache_dir`` entry now takes none either."""
    wd = tmp_path / "s"
    cache = tmp_path / "cache"
    _Double().run(x=multirun([1, 2]), working_dir=str(wd))
    assert all(_records(wd).values())

    def refuse(*args, **kwargs):
        raise RuntimeError("no record today")

    monkeypatch.setattr(_provenance, "capture", refuse)
    monkeypatch.setattr(workflows_module, "_PROVENANCE_WARNED", set())
    wf = _Double()
    with pytest.warns(UserWarning, match="no record today"):
        wf.run(x=multirun([1, 2]), cache_dir=str(cache), working_dir=str(wd))
    assert _records(wd) == {1: None, 2: None}
    assert wf.provenance is None
    assert len(list(cache.iterdir())) == 2
    assert not list(cache.glob(f"*/{PROVENANCE_FILE}"))


# --------------------------------------------------------------------------
# `carry_provenance` itself.


def _record(d: Path, text: str) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / PROVENANCE_FILE).write_text(text, encoding="utf-8")
    return d


def test_carry_copies_the_record_over_another(tmp_path):
    src = _record(tmp_path / "src", '{"from": "src"}')
    dst = _record(tmp_path / "dst", '{"from": "dst"}')
    carry_provenance(src, dst)
    assert (dst / PROVENANCE_FILE).read_text() == '{"from": "src"}'
    assert (src / PROVENANCE_FILE).read_text() == '{"from": "src"}'


@pytest.mark.parametrize("source", ["none", "unreadable", "gone"])
def test_carry_from_no_record_leaves_none(tmp_path, source):
    src = tmp_path / "src"
    if source == "none":
        src.mkdir()
    elif source == "unreadable":
        src.mkdir()
        (src / PROVENANCE_FILE).write_bytes(b"\xff\xfe not text")
    dst = _record(tmp_path / "dst", '{"from": "dst"}')
    carry_provenance(src, dst)
    assert not (dst / PROVENANCE_FILE).exists()


def test_carry_within_one_dir_keeps_its_record(tmp_path):
    d = _record(tmp_path / "d", '{"from": "d"}')
    carry_provenance(d, tmp_path / "d" / ".." / "d")
    assert (d / PROVENANCE_FILE).read_text() == '{"from": "d"}'


def test_a_copy_that_cannot_be_written_leaves_no_record(tmp_path, monkeypatch):
    src = _record(tmp_path / "src", '{"from": "src"}')
    dst = _record(tmp_path / "dst", '{"from": "dst"}')

    def refuse(path, text, mkdir=True):
        raise OSError("disk full")

    monkeypatch.setattr(_sweep_io, "_atomic_write_text", refuse)
    carry_provenance(src, dst)
    assert not (dst / PROVENANCE_FILE).exists()


def test_a_record_that_can_be_neither_replaced_nor_removed_is_named(
    tmp_path, monkeypatch
):
    """Never raises: a record of where a result came from is not worth the
    result. The warning names the file left describing another computation."""
    src = _record(tmp_path / "src", '{"from": "src"}')
    dst = _record(tmp_path / "dst", '{"from": "dst"}')

    def refuse(path, text, mkdir=True):
        raise OSError("read-only")

    monkeypatch.setattr(_sweep_io, "_atomic_write_text", refuse)
    monkeypatch.setattr(_sweep_io, "remove_sidecar", lambda path: False)
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        carry_provenance(src, dst)
    (warning,) = [w for w in record if str(w.message).startswith("provenance:")]
    assert str(dst / PROVENANCE_FILE) in str(warning.message)


def test_a_task_other_than_the_first_writes_no_record(tmp_path, monkeypatch):
    """Regression: every task of a job of several (a multi-node cell's
    ranks) wrote its record to the cell's one file, so the record there,
    and the one the cell's cache entry copies, was whichever task wrote
    last. It is the first task's, as the cell's status record is: another
    task neither writes one nor removes the first's."""
    wd = tmp_path / "s"
    _Double().run(x=multirun([1, 2]), working_dir=str(wd))
    cells = [d for d in wd.iterdir() if d.name.isdigit()]
    for cell in cells:
        (cell / PROVENANCE_FILE).write_text('{"from": "task 0"}', encoding="utf-8")

    for var in ("WORLD_SIZE", "RANK", "SLURM_NTASKS", "SLURM_PROCID"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("SUBMITIT_LOCAL_NTASKS", "2")
    monkeypatch.setenv("SUBMITIT_LOCAL_GLOBALID", "1")
    _Double().run(x=multirun([1, 2]), working_dir=str(wd))
    for cell in cells:
        assert (cell / PROVENANCE_FILE).read_text() == '{"from": "task 0"}'


class _Labelled(MultiRunMetricsWorkflow):
    """Records ``label`` in its config, so a record names its sweep."""

    SLOW: set = set()

    @staticmethod
    def task(x, label):
        if x in _Labelled.SLOW:
            import time

            time.sleep(0.3)
        return dict(v=float(x))


def _labels(wd: Path) -> dict[str, str | None]:
    """``{cell dir: the label its provenance record names, or None}``."""
    out = {}
    for d in sorted(wd.iterdir()):
        if d.name.isdigit():
            path = d / PROVENANCE_FILE
            out[d.name] = (
                json.loads(path.read_text())["config"]["label"]
                if path.exists()
                else None
            )
    return out


@pytest.mark.parametrize("how", ["sample", "budget"])
def test_a_cell_this_run_skips_keeps_no_earlier_sweeps_record(tmp_path, how):
    """A cell left out by ``sample=`` or skipped once the budget ran out
    computes nothing, so it holds no record; one an earlier sweep left in
    the reused dir stood, and stood for the sweep (``wf.provenance``, the
    dataset's attrs), naming that sweep's config, git state and packages
    as this run's. Regression: found in an audit of provenance."""
    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Labelled().run(x=multirun([1, 2, 3]), label="first", working_dir=str(wd))
        assert set(_labels(wd).values()) == {"first"}
        wf = _Labelled()
        if how == "sample":
            # Which cells the sample takes is the same on every run of the
            # grid; whichever they are, the others are skipped.
            wf.run(
                x=multirun([1, 2, 3]),
                label="second",
                working_dir=str(wd),
                sample=1,
                sample_seed=0,
            )
        else:
            _Labelled.SLOW.add(1)  # the first cell outlasts the budget
            try:
                wf.run(
                    x=multirun([1, 2, 3]),
                    label="second",
                    working_dir=str(wd),
                    max_total_seconds=0.1,
                )
            finally:
                _Labelled.SLOW.clear()
        ds = wf.to_xarray()
    status = {
        d.name: read_cell_status(d)["status"] for d in wd.iterdir() if d.name.isdigit()
    }
    assert sorted(status.values()) == ["completed", "skipped", "skipped"]
    assert _labels(wd) == {
        name: ("second" if s == "completed" else None) for name, s in status.items()
    }
    assert wf.provenance["config"]["label"] == "second"
    assert json.loads(ds.attrs["provenance"])["config"]["label"] == "second"


def test_a_cell_whose_pre_task_raises_records_its_own_provenance(tmp_path):
    """The record is written before ``pre_task``, so a cell whose hook
    raises leaves its lineage as one whose task raises does, and not the
    record an earlier sweep left in the reused dir. Regression: found in
    an audit of provenance (no record was written; the earlier one stood)."""

    class Hooked(_Labelled):
        @staticmethod
        def pre_task(x, label):
            if x == 2:
                raise RuntimeError("hook failed")

    wd = tmp_path / "s"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Labelled().run(x=multirun([1, 2]), label="first", working_dir=str(wd))
        Hooked().run(
            x=multirun([1, 2]), label="second", working_dir=str(wd), on_error="nan"
        )
    assert read_cell_status(wd / "1")["status"] == "failed"
    assert _labels(wd) == {"0": "second", "1": "second"}


def test_a_dead_job_that_never_started_keeps_no_earlier_record(tmp_path):
    """A job that died before its runner recorded anything leaves the dir
    an earlier sweep's record; the run records the cell failed, and drops
    that record, which is not this run's. A record beside this run's
    'running' is the job's own, and stays."""
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    from mushin._resume import write_cell_status
    from mushin.workflows import _DeadJob, _record_dead_cell

    cell = tmp_path / "0"
    ret = JobReturn()
    ret.working_dir = "0"
    ret.hydra_cfg = OmegaConf.create(
        {
            "hydra": {
                "runtime": {"cwd": str(tmp_path)},
                "output_subdir": None,
                "job": {"num": 0},
            }
        }
    )
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('x')")
    for prior_run, stays in (("earlier", False), ("this", True)):
        write_cell_status(
            cell, status="running", combo={"x": 1}, attempt=1, run_id=prior_run
        )
        (cell / PROVENANCE_FILE).write_text('{"config": {"x": 1}}')
        _record_dead_cell(
            ret,
            dead,
            combo={"x": 1},
            status="failed",
            on_error="raise",
            prior=read_cell_status(cell),
            run_id="this",
            launched={"attempt": 1, "config_hash": None, "code_hash": None},
        )
        assert read_cell_status(cell)["status"] == "failed"
        assert (cell / PROVENANCE_FILE).exists() is stays
