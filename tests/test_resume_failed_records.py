# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""What mushin's submitit driver records in the dir of a cell whose job
failed or died, when part of it cannot be written (E-core-01/02/03).

The run fails such a cell whatever happens on disk, but a reload, a resume
and a later run with the same ``cache_dir`` read the disk: a 'completed'
record, its metrics file or its cache entry left there is the failed value
taken for a result. So the record is rewritten first (a later failure, or a
kill, then leaves it failed), and whatever could not be done is warned
about, naming the files to delete; nothing here raises, since the launcher
calls it while it gathers its jobs' results.

The fakes are those of `test_regressions_launchers_dead_jobs.py`: the
runner as the driver holds it, and the JobReturn the launcher composes."""

from __future__ import annotations

import logging
import tempfile
import warnings
from pathlib import Path

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

from mushin import _resume, _sweep_io
from mushin import workflows as wfmod
from mushin._resume import STATUS_FILE, read_cell_status, write_cell_status
from mushin._sweep_io import METRICS_FILE, write_metrics_sidecar

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)

THIS = {"lr": 0.2}
RUN, JOB = "this", "7"


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _ret(root, output_subdir=".hydra"):
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    ret = JobReturn()
    ret.working_dir = "0"
    ret.cfg = OmegaConf.create(THIS)
    ret.overrides = ["+lr=0.2"]
    ret.hydra_cfg = OmegaConf.create(
        {
            "hydra": {
                "runtime": {"cwd": str(root)},
                "output_subdir": output_subdir,
                "job": {"num": 0, "id": JOB, "mushin_run_id": RUN},
            }
        }
    )
    return ret


def _runner(root):
    runner = object.__new__(wfmod._TaskRunner)
    runner.swept_names, runner.sampled_indices = ("lr",), None
    runner.on_error, runner.run_id = "nan", RUN
    runner.cache_dir, runner.cache_ok = str(root / "cache"), True
    runner.code_hash, runner.code_roots = "k", ()
    return runner


def _dead():
    return wfmod._DeadJob(
        RuntimeError("job 7 has not produced any output"),
        "UncompletedJobError('submitit job 7 gave no result')",
        keepable=False,  # a job of several tasks: its record cannot stand
    )


def _completed(root, runner) -> tuple[Path, Path]:
    """The cell's completed record of this run's job, its metrics file and
    the cache entry its attempt wrote; returns the cell and the entry."""
    cell = root / "0"
    entry = root / "cache" / runner._cache_key("c", None)
    write_metrics_sidecar(entry, {"v": 1.0})
    write_cell_status(
        cell,
        status="completed",
        combo=THIS,
        attempt=1,
        config_hash="c",
        code_hash="k",
        run_id=RUN,
        job_id=JOB,
        metrics=write_metrics_sidecar(cell, {"v": 1.0}),
    )
    return cell, entry / METRICS_FILE


def _said(fn, *args):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = fn(*args)
    return result, [str(w.message) for w in caught]


# Each step that can fail, by what makes it fail: the record's write, the
# removal of the metrics file and of the cache entry, the snapshot, the
# error file.
_STEPS = ("record", "metrics", "cache", "snapshot", "error_file")


def _break(monkeypatch, broken: set, cell: Path, entry: Path) -> None:
    real_write, real_remove = _resume.write_cell_status, _sweep_io.remove_sidecar
    real_snapshot = wfmod._write_run_snapshot

    def write(cell_dir, **kwargs):
        if "record" in broken:
            raise OSError("disk full")
        return real_write(cell_dir, **kwargs)

    def remove(path):
        path = Path(path)
        if ("metrics" in broken and path == cell / METRICS_FILE) or (
            "cache" in broken and path == entry
        ):
            return False
        return real_remove(path)

    def snapshot(*args, **kwargs):
        if "snapshot" in broken:
            raise OSError("read-only .hydra")
        return real_snapshot(*args, **kwargs)

    real_text = Path.write_text

    def write_text(self, *args, **kwargs):
        if "error_file" in broken and self.name == "mushin_error.txt":
            raise OSError("quota")
        return real_text(self, *args, **kwargs)

    monkeypatch.setattr(_resume, "write_cell_status", write)
    monkeypatch.setattr(_sweep_io, "remove_sidecar", remove)
    monkeypatch.setattr(wfmod, "_write_run_snapshot", snapshot)
    monkeypatch.setattr(Path, "write_text", write_text)


@_SETTINGS
@given(broken=st.sets(st.sampled_from(_STEPS)), dead=st.booleans())
@example(broken={"cache"}, dead=True)  # E-core-03
@example(broken={"metrics"}, dead=False)  # E-core-01
@example(broken={"snapshot"}, dead=True)  # E-core-02: the record still says failed
def test_a_failed_cell_that_cannot_be_recorded_whole_says_what_stays(
    tmp_path, monkeypatch, broken, dead
):
    """Whatever steps of recording a failed or dead cell fail, the call
    returns; the record says failed unless its own write failed; and every
    file that still reads as the cell's result (its completed record, its
    metrics file, its cache entry) is named in one warning, which also says
    what else was not written. With nothing broken, nothing is warned.

    Regression: unreleased (E-core-01/02/03): every failure here was
    swallowed. A metrics file or cache entry that could not be removed
    (`remove_sidecar` returns False, it never raises), and the record left
    'completed' when the snapshot written before it failed, went unreported:
    a later run with the cache_dir, a resume or a reload took the value the
    run had failed."""
    root = _fresh(tmp_path)
    runner = _runner(root)
    cell, entry = _completed(root, runner)
    with monkeypatch.context() as patch:
        _break(patch, broken, cell, entry)
        if dead:
            _, said = _said(runner.record_dead_cell, _ret(root), _dead())
        else:
            _, said = _said(runner.record_a_failed_task, _ret(root), JOB)

    record = read_cell_status(cell)
    stays = {
        cell / STATUS_FILE: record["status"] == "completed",
        cell / METRICS_FILE: (cell / METRICS_FILE).exists(),
        entry: entry.exists(),
    }
    assert record["status"] == ("completed" if "record" in broken else "failed")
    for path, there in stays.items():
        assert (repr(str(path)) in " ".join(said)) == there, (path, said)
    relevant = broken - ({"snapshot", "error_file"} if not dead else set())
    assert (len(said) >= 1) == bool(relevant), said
    if "snapshot" in broken and dead:
        assert ".hydra snapshot" in " ".join(said)
    if "error_file" in broken and dead:
        assert "mushin_error.txt" in " ".join(said)


def test_the_record_is_rewritten_before_the_snapshot(tmp_path, monkeypatch):
    """A kill after the record's rewrite leaves the cell failed: the
    record comes first, the snapshot after it.

    Regression: unreleased (E-core-02): the snapshot was written first, and
    one that failed left the job's 'completed' record in place."""
    root = _fresh(tmp_path)
    runner = _runner(root)
    cell, _ = _completed(root, runner)
    order = []
    real_write = _resume.write_cell_status

    def write(cell_dir, **kwargs):
        order.append(("record", kwargs["status"]))
        return real_write(cell_dir, **kwargs)

    def snapshot(*args, **kwargs):
        order.append(("snapshot", read_cell_status(cell)["status"]))
        raise KeyboardInterrupt  # the driver is killed here

    monkeypatch.setattr(_resume, "write_cell_status", write)
    monkeypatch.setattr(wfmod, "_write_run_snapshot", snapshot)
    with pytest.raises(KeyboardInterrupt):
        runner.record_dead_cell(_ret(root), _dead())
    assert order == [("record", "failed"), ("snapshot", "failed")]


def test_the_warning_is_logged_under_an_error_filter(tmp_path, monkeypatch, caplog):
    """`-W error` must not fail the launch gathering its results: logged."""
    root = _fresh(tmp_path)
    runner = _runner(root)
    cell, entry = _completed(root, runner)
    _break(monkeypatch, {"cache"}, cell, entry)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with caplog.at_level(logging.WARNING, logger="mushin"):
            runner.record_a_failed_task(_ret(root), JOB)
    # The warning quotes each path as repr() does (backslashes doubled on Windows).
    assert repr(str(entry)) in caplog.text
