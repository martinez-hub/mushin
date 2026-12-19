# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The SLURM launcher's path, without a cluster (#344).

`launcher="submitit_local"` runs hydra-submitit-launcher's own `launch()`, the
one `launcher="submitit_slurm"` uses: it pickles each cell, starts it as a job in
a fresh process, and waits on every job's result. It does not exercise SLURM
arrays, signals, preemption or requeue; those stay in the cluster runbook
(docs/superpowers/cluster-validation-runbook.md).
"""

from __future__ import annotations

import functools
import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import xarray as xr

from _global_state import logging_kept

# The platform limit first: the dev group installs the plugin and submitit
# everywhere, so past it they must import.
if sys.platform == "win32":
    pytest.skip(
        "submitit's local executor sends POSIX signals (SIGKILL) Windows lacks",
        allow_module_level=True,
    )

import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
import submitit

import _submitit_tasks as tasks
import mushin
from _drivers import second_driver
from mushin import multirun
from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    execution_whitelist,
    version_base_kwargs,
)
from mushin._resume import snapshot_run_stamp
from mushin._sweep_io import split_error_file
from mushin.workflows import MultiRunMetricsWorkflow

TESTS = Path(__file__).resolve().parent
# A short time limit, so a job orphaned by an aborted test ends soon.
LOCAL = dict(launcher="submitit_local", launcher_config={"timeout_min": 1})


@pytest.fixture(autouse=True)
def _jobs_can_import_the_tasks(monkeypatch):
    """A job imports `_submitit_tasks` by name. It inherits os.environ but not
    pytest's `pythonpath`, so put tests/ on its PYTHONPATH."""
    path = [str(TESTS), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in path if p))


# The tests that time submitit's own wait for a dead job's result file.
_SUBMITITS_OWN_WAIT = {"test_dead_jobs_cost_collect_one_shared_wait"}


@pytest.fixture(autouse=True)
def _short_wait_for_a_dead_jobs_file(request, monkeypatch):
    """submitit waits 15 s for a dead job's result file, for a network
    filesystem slow to show one. A local job writes its file before its
    process exits, so a dead job's never comes, and every test here with one
    sat out the whole wait, a third of the suite's time. 2 s here: no test
    but those that time the wait depends on its length."""
    if request.node.originalname not in _SUBMITITS_OWN_WAIT:
        from submitit.core import core

        monkeypatch.setattr(core.Job, "_results_timeout_s", 2)


def _job_dirs(working_dir: Path) -> list[Path]:
    """The folders submitit made under the sweep, one per submitted job. A local
    job's id is a number; the default `submitit_folder` (`.submitit/%j`) also
    leaves a literal `%j` folder behind, which is not a job."""
    root = working_dir / ".submitit"
    if not root.exists():  # nothing was submitted
        return []
    return [p for p in root.iterdir() if p.is_dir() and p.name.isdigit()]


def test_each_cell_runs_as_its_own_job(tmp_path):
    wd = tmp_path / "s"
    ds = tasks.record_pid.run(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    pids = ds["pid"].values.tolist()
    assert os.getpid() not in pids  # out of process
    assert len(set(pids)) == 3  # a process per cell
    assert len(_job_dirs(wd)) == 3  # a job per cell, under the sweep
    assert (wd / "mushin_sweep_manifest.json").is_file()


@pytest.mark.parametrize("cells_per_job", [1, 2])
def test_a_swept_string_choice_misread_reaches_its_job_as_written(
    tmp_path, cells_per_job
):
    """run() writes an axis of two or more holding a string `choice()`
    would misread as a comma sweep, which keeps that string's quotes in its
    job's override, and mushin's launcher composes each job from that text:
    'true', '1', 'null', "it's", a non-ASCII string, '' and None reach their
    jobs as written (#319), each cell composed in its own job, or in turn in
    a job of several (`cells_per_job`)."""
    values = ["1", "true", "null", "it's", "\u00e9", "", None]
    config = dict(LOCAL["launcher_config"])
    if cells_per_job > 1:
        config["cells_per_job"] = cells_per_job
    ds = tasks.seen_repr.run(
        a=multirun(values),
        working_dir=str(tmp_path / "s"),
        launcher="submitit_local",
        launcher_config=config,
    )
    assert [str(r) for r in ds["a_repr"].values] == [repr(v) for v in values]


@dataclass
class _TakesStr:
    a: str = "z"


class _StrTask(MultiRunMetricsWorkflow):
    """Never launched: the test below is a dry run."""

    @staticmethod
    def task(a):
        return dict(v=0.0)


@pytest.mark.parametrize("launcher", ["submitit_local", "submitit_slurm"])
@pytest.mark.parametrize(
    "a",
    [multirun(["1", "2"]), multirun(["true", "x"]), "${oc.env:MUSHIN_TEST_UNSET,x}"],
    ids=["turned-back", "misread", "resolver"],
)
def test_the_checks_before_launch_compose_mushins_launcher(tmp_path, launcher, a):
    """run()'s checks of a sweep's values compose its config as `launch`
    does, routed to mushin's launcher, whose config takes `cells_per_job`,
    which the submitit plugin's does not: that of a swept string Hydra's
    `choice()` reads as another value, whether its `str` field turns it back
    (`'1'`) or not (`'true'`, now a comma sweep), and, on Hydra 1.4, that of
    a value holding a resolver.

    Regression: released in 0.20.0 for the strings (#341 with #412),
    unreleased for the resolver (#437). The checks composed the plugin's
    launcher, so these sweeps failed before launch with Hydra's "Could not
    override 'hydra.launcher.cells_per_job'"."""
    summary = _StrTask(_TakesStr).run(
        a=a,
        working_dir=str(tmp_path / "s"),
        launcher=launcher,
        launcher_config={"timeout_min": 1, "cells_per_job": 2},
        dry_run=True,
    )
    if isinstance(a, multirun):
        assert summary["axes"] == {"a": list(a)}
    else:
        assert summary["fixed"] == {"a": a}


def test_a_cell_that_raises_raises_its_own_error_by_default(tmp_path):
    # SLURM users see this by default: the task's own exception, not
    # submitit's wrapper around it.
    with pytest.raises(RuntimeError, match="boom"):
        tasks.fail_on_one.run(
            seed=multirun([0, 1, 2]), working_dir=str(tmp_path / "s"), **LOCAL
        )


def test_a_cell_that_raises_is_nan_under_on_error_nan(tmp_path):
    with pytest.warns(UserWarning, match="failed"):
        ds = tasks.fail_on_one.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(tmp_path / "s"),
            on_error="nan",
            **LOCAL,
        )
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1]) and v[2] == 2.0


def test_resume_reuses_the_completed_cells(tmp_path):
    wd = str(tmp_path / "s")
    first = tasks.record_pid.run(seed=multirun([0, 1, 2]), working_dir=wd, **LOCAL)
    again = tasks.record_pid.run(
        seed=multirun([0, 1, 2]), working_dir=wd, resume=True, **LOCAL
    )
    # The pids are the first run's: no cell was computed again.
    assert again["pid"].values.tolist() == first["pid"].values.tolist()


def test_sample_computes_only_the_sampled_cells(tmp_path):
    with pytest.warns(UserWarning, match="skip"):
        ds = tasks.record_pid.run(
            seed=multirun([0, 1, 2, 3]),
            working_dir=str(tmp_path / "s"),
            sample=1,
            **LOCAL,
        )
    assert int((~np.isnan(ds["v"].values)).sum()) == 1


# A job that ends without a result (#345): killed at its time limit, out of
# memory, on a failed node, or exited outside Python. `os._exit` stands in.


def _status(cell: Path) -> str:
    return json.loads((cell / "mushin_cell_status.json").read_text())["status"]


def test_a_job_that_dies_outside_python_is_nan_under_on_error_nan(tmp_path):
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match=r"failed: \['seed=2'\]"):
        ds = tasks.die_on_two.run(
            seed=multirun([0, 1, 2]), working_dir=str(wd), on_error="nan", **LOCAL
        )
    v = ds["v"].values
    assert v[0] == 0.0 and v[1] == 1.0 and np.isnan(v[2])
    # The cell says so on disk, with the job's log, not `running` forever.
    assert _status(wd / "2") == "failed"
    error = (wd / "2" / "mushin_error.txt").read_text()
    assert "UncompletedJobError" in error and ".submitit" in error
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    (failed,) = [c for c in manifest["cells"].values() if c["status"] == "failed"]
    # One line, shaped like a task's repr; the log tail stays in the cell.
    assert failed["error"].startswith("UncompletedJobError('submitit job ")
    assert "gave no result" in failed["error"] and "\n" not in failed["error"]
    assert {r["status"] for r in mushin.show(wd).rows} == {"completed", "failed"}


def test_a_dead_jobs_long_error_stream_keeps_its_start_and_end(tmp_path):
    """submitit puts a dead job's whole error stream in its error; the cell
    keeps its start and its end, where the cause is."""
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        tasks.die_loudly.run(
            seed=multirun([0, 1]), working_dir=str(wd), on_error="nan", **LOCAL
        )
    # After the line naming its run (`split_error_file`).
    error = split_error_file((wd / "1" / "mushin_error.txt").read_text())[1]
    assert len(error) < 25_000 and "characters cut by mushin" in error
    assert error.startswith("UncompletedJobError(")
    assert error.rstrip().endswith("the cause, last")


def test_every_job_is_waited_on_when_the_first_dies(tmp_path):
    """The plugin waited in submission order and stopped at the first dead
    job; the cell between the two dead ones still finishes."""
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match="2 run"):
        ds = tasks.die_on_zero_and_two.run(
            seed=multirun([0, 1, 2]), working_dir=str(wd), on_error="nan", **LOCAL
        )
    v = ds["v"].values
    assert np.isnan(v[0]) and v[1] == 1.0 and np.isnan(v[2])
    assert [_status(wd / n) for n in "012"] == ["failed", "completed", "failed"]


def test_a_dead_job_raises_after_the_others_end_by_default(tmp_path):
    wd = tmp_path / "s"
    with pytest.raises(submitit.core.utils.UncompletedJobError):
        tasks.die_on_zero_and_two.run(
            seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL
        )
    # Each dead cell is recorded before the error propagates; as for a task
    # that raised, mushin_error.txt is left to on_error="nan".
    assert [_status(wd / n) for n in "012"] == ["failed", "completed", "failed"]
    assert not list(wd.glob("*/mushin_error.txt"))


@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_dead_job_stops_a_batched_sweep_as_a_raising_task_does(tmp_path, on_error):
    """With one job per batch, "raise" stops after the dead job's batch, as
    it does after a task that raises; "nan" goes on to every batch."""
    wd = tmp_path / "s"
    run = functools.partial(
        tasks.die_on_zero_and_two.run,
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        on_error=on_error,
        overrides=["hydra.sweeper.max_batch_size=1"],
        **LOCAL,
    )
    if on_error == "raise":
        with pytest.raises(submitit.core.utils.UncompletedJobError):
            run()
        assert len(_job_dirs(wd)) == 1 and not (wd / "1").exists()
    else:
        with pytest.warns(UserWarning, match="2 run"):
            ds = run()
        assert len(_job_dirs(wd)) == 3 and ds["v"].values[1] == 1.0


def test_a_job_that_fails_before_its_cell_starts_is_a_failed_cell(
    tmp_path, monkeypatch
):
    """No job can import the task's module, so none reaches mushin's runner
    and no cell dir exists: each cell is still recorded as failed, and the
    sweep reloads with both cells failed."""
    monkeypatch.setenv("PYTHONPATH", "")
    monkeypatch.chdir(tmp_path)  # `python -m` puts the cwd on a job's path
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match="2 run"):
        tasks.record_pid.run(
            seed=multirun([0, 1]), working_dir=str(wd), on_error="nan", **LOCAL
        )
    for cell in ("0", "1"):
        assert _status(wd / cell) == "failed"
        error = (wd / cell / "mushin_error.txt").read_text()
        assert "FailedJobError" in error and "_submitit_tasks" in error
        assert "ModuleNotFoundError" in error  # the job's own error, kept
    # The one line says the job raised, not that it gave no result.
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    for c in manifest["cells"].values():
        assert c["error"].startswith("FailedJobError('submitit job ")
        assert "raised an error instead of returning" in c["error"]
        assert "\n" not in c["error"]
    assert {r["status"] for r in mushin.show(wd).rows} == {"failed"}
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert sorted(f["combo"] for f in reloaded.failures) == ["seed=0", "seed=1"]


def test_one_cell_dead_before_it_starts_reloads_failed_and_resumes(
    tmp_path, monkeypatch
):
    """Job 1 dies while Hydra computes its dir, in a sweep that otherwise
    runs. The driver writes the dir Hydra never made, so a reload sees a
    failed cell (not one never run), and a resume computes only that cell."""
    wd = str(tmp_path / "s")
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=wd, **LOCAL)
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        first = tasks.die_when_told.run(
            on_error="nan", overrides=[tasks.DIE_BEFORE_START], **sweep
        )
    assert (tmp_path / "s/1/.hydra/hydra.yaml").is_file()
    dead = json.loads((tmp_path / "s/1/mushin_cell_status.json").read_text())
    assert dead["status"] == "failed" and dead["combo"] == {"seed": 1}
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert [f["combo"] for f in reloaded.failures] == ["seed=1"]
    assert reloaded.skipped == []

    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START")
    again = tasks.die_when_told.run(
        resume=True, overrides=[tasks.DIE_BEFORE_START], **sweep
    )
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    before, after = first["pid"].values, again["pid"].values
    assert after[0] == before[0] and after[2] == before[2]  # reused


def test_a_dead_job_for_a_cell_sample_left_out_is_skipped(tmp_path, monkeypatch):
    """`sample=` still submits every cell; one it left out is skipped, as the
    runner skips it, even when its job dies before the runner starts."""
    wd = tmp_path / "s"
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "0,1,2")
    with pytest.warns(UserWarning, match="2 run"):
        tasks.die_when_told.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(wd),
            sample=2,
            on_error="nan",
            overrides=[tasks.DIE_BEFORE_START],
            **LOCAL,
        )
    statuses = sorted(_status(wd / n) for n in "012")
    assert statuses == ["failed", "failed", "skipped"]
    assert len(list(wd.glob("*/mushin_error.txt"))) == 2


def test_a_cell_dead_while_running_resumes(tmp_path, monkeypatch):
    wd = str(tmp_path / "s")
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=wd, **LOCAL)
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        first = tasks.die_when_told.run(on_error="nan", **sweep)
    dead = json.loads((tmp_path / "s/1/mushin_cell_status.json").read_text())
    assert dead["status"] == "failed" and dead["combo"] == {"seed": 1}
    monkeypatch.delenv("MUSHIN_TEST_DIE")
    again = tasks.die_when_told.run(resume=True, **sweep)
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    before, after = first["pid"].values, again["pid"].values
    assert after[0] == before[0] and after[2] == before[2]  # reused


def test_a_plain_hydra_task_on_mushins_launcher_sees_the_plugins_error(
    tmp_path, monkeypatch, mushin_local
):
    """Only mushin's runner takes a dead job as a failed cell."""
    from hydra_zen import launch, make_config, zen

    warned = []
    monkeypatch.setattr(mushin_local.log, "warning", warned.append)
    # Hydra's own launch configures its logging and puts nothing back.
    with pytest.raises(submitit.core.utils.UncompletedJobError), logging_kept():
        launch(
            make_config(seed=0),
            zen(tasks.die_plainly),
            overrides=[
                "seed=0,1",
                "hydra/launcher=mushin_submitit_local",
                "hydra.launcher.timeout_min=1",
                f"hydra.sweep.dir={tmp_path / 's'}",
            ],
            multirun=True,
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        )
    # Only mushin's runner names its jobs for `show` (#345), and another
    # task is not even tried.
    assert not (tmp_path / "s" / "mushin_jobs").exists() and warned == []


@pytest.mark.parametrize("raw", [False, True], ids=["launcher=", "override"])
def test_both_spellings_run_on_mushins_launcher(tmp_path, raw):
    wd = tmp_path / "s"
    how = (
        dict(overrides=["hydra/launcher=submitit_local"])
        if raw
        else dict(launcher="submitit_local")
    )
    tasks.record_pid.run(seed=multirun([0]), working_dir=str(wd), **how)
    hydra_yaml = (wd / "0" / ".hydra" / "hydra.yaml").read_text()
    assert "hydra_plugins.mushin_submitit.launcher.MushinLocalLauncher" in hydra_yaml


def test_a_resume_reuses_a_sweep_the_plugins_launcher_ran(tmp_path, monkeypatch):
    """A 0.19 sweep ran on the plugin's launcher; resuming it here reuses it."""
    from submitit.local import local

    import mushin.workflows as workflows
    from hydra_plugins.mushin_submitit import launcher

    wd = str(tmp_path / "s")
    with monkeypatch.context() as m:
        m.setattr(workflows, "_route_to_mushin_launchers", lambda o: o)
        # The plugin's launcher starts each job's controller as submitit
        # does, before the folder its log goes in is made, and on a loaded
        # machine the controller dies of it (#471; macOS 3.13 in CI). Its
        # jobs here start theirs as mushin's launcher does, which makes that
        # folder first: the sweep is still the plugin's launcher's, written
        # as it writes one.
        mine = launcher._local_executor()
        if mine is not None:
            m.setattr(local.LocalExecutor, "_submit_command", mine._submit_command)
        first = tasks.record_pid.run(seed=multirun([0, 1]), working_dir=wd, **LOCAL)
    assert "hydra_submitit_launcher" in (tmp_path / "s/0/.hydra/hydra.yaml").read_text()
    again = tasks.record_pid.run(
        seed=multirun([0, 1]), working_dir=wd, resume=True, **LOCAL
    )
    assert again["pid"].values.tolist() == first["pid"].values.tolist()


def test_resume_submits_only_the_cells_it_must_compute(tmp_path):
    wd = tmp_path / "s"
    tasks.record_pid.run(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    before = len(_job_dirs(wd))
    tasks.record_pid.run(
        seed=multirun([0, 1, 2]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert len(_job_dirs(wd)) == before


def _provenance_by_seed(wd: Path) -> dict[int, bytes | None]:
    """The provenance record beside each completed cell's result, by seed."""
    from mushin._resume import read_cell_status
    from mushin._sweep_io import PROVENANCE_FILE

    out = {}
    for d in wd.iterdir():
        record = read_cell_status(d) if d.name.isdigit() else None
        if record is not None and record.get("status") == "completed":
            path = d / PROVENANCE_FILE
            out[record["combo"]["seed"]] = path.read_bytes() if path.exists() else None
    return out


def test_a_cell_the_driver_settles_holds_the_record_of_its_result(tmp_path):
    """The driver settles a cell a resume reuses or a `cache_dir` entry
    serves, with no job; its provenance record is the one written by the
    run that computed its result, as a cell settled in its job's process.
    A seed prepended moves each completed cell into the next cell's dir."""
    wd = tmp_path / "s"
    cache = str(tmp_path / "cache")
    tasks.record_pid.run(
        seed=multirun([0, 1]), working_dir=str(wd), cache_dir=cache, **LOCAL
    )
    computed = _provenance_by_seed(wd)
    assert all(computed.values())
    before = len(_job_dirs(wd))
    tasks.record_pid.run(
        seed=multirun([5, 0, 1]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert len(_job_dirs(wd)) == before + 1  # only seed 5 had a job
    after = _provenance_by_seed(wd)
    assert {0: after[0], 1: after[1]} == computed
    assert json.loads(after[5])["config"]["seed"] == 5

    hit = tmp_path / "hit"
    tasks.record_pid.run(
        seed=multirun([1, 0]), working_dir=str(hit), cache_dir=cache, **LOCAL
    )
    assert _job_dirs(hit) == []  # both served from the cache
    assert _provenance_by_seed(hit) == computed


def _result_too_late_for(monkeypatch, seed):
    """submitit's `results()` raises for `seed`'s job as it does when a job's
    result appears only after submitit stopped waiting for it (a slow shared
    filesystem): the job finished, and its cell recorded the result. Patched
    in this process, the driver; returns the ids it raised for."""
    from submitit.core import core
    from submitit.core.utils import UncompletedJobError

    real = core.Job.results
    raised = []

    def results(self):
        out = real(self)
        if out[0].cfg.seed == seed:
            raised.append(self.job_id)
            raise UncompletedJobError(
                f"Job {self.job_id} (task: 0) has not produced any output "
                "(state: FINISHED)"
            )
        return out

    monkeypatch.setattr(core.Job, "results", results)
    return raised


@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_job_whose_cell_completed_keeps_its_result(tmp_path, monkeypatch, on_error):
    wd = tmp_path / "s"
    raised = _result_too_late_for(monkeypatch, seed=1)
    ds = tasks.record_pid.run(
        seed=multirun([0, 1, 2]), working_dir=str(wd), on_error=on_error, **LOCAL
    )
    assert len(raised) == 1  # the dead-job path ran
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    assert {c["status"] for c in manifest["cells"].values()} == {"completed"}
    assert not (wd / "1" / "mushin_error.txt").exists()
    record = json.loads((wd / "1" / "mushin_cell_status.json").read_text())
    assert record["status"] == "completed" and isinstance(record["metrics"], str)
    assert record["job_id"] == raised[0]  # the job's own id, as submitit names it


@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_job_whose_cell_returned_none_keeps_that_result(
    tmp_path, monkeypatch, on_error
):
    """A cell whose task returned None records that it wrote no metrics
    (#364): when its job's result is lost, the record stands for it, and the
    run and a reload agree that it completed."""
    wd = tmp_path / "s"
    raised = _result_too_late_for(monkeypatch, seed=1)
    ds = tasks.none_on_one.run(
        seed=multirun([0, 1, 2]), working_dir=str(wd), on_error=on_error, **LOCAL
    )
    assert len(raised) == 1  # the dead-job path ran
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1]) and v[2] == 2.0
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    assert {c["status"] for c in manifest["cells"].values()} == {"completed"}
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert reloaded.failures == [] and reloaded.is_complete


def _results_that_raised(monkeypatch):
    """The ids of the jobs whose `results()` raised in this process, the
    driver: a job submitit reports as failed. A job of several tasks reads
    each task's `results()`, under the job's id."""
    from submitit.core import core

    real = core.Job.results
    raised = []

    def results(self):
        try:
            return real(self)
        except Exception:
            raised.append(self.job_id)
            raise

    monkeypatch.setattr(core.Job, "results", results)
    return raised


def test_a_job_of_several_tasks_fails_its_cell_when_one_dies(tmp_path, monkeypatch):
    """Every task of the job runs mushin's runner in the cell's dir, so the
    cell's completed record is not known to be the first task's (the job's
    result): the cell fails, as when the record could not be read, the
    record says so too, and a resume runs the cell again (#406)."""
    raised = _results_that_raised(monkeypatch)
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        ds = tasks.second_task_dies.run(
            seed=multirun([0, 1]),
            working_dir=str(wd),
            on_error="nan",
            launcher="submitit_local",
            launcher_config={"timeout_min": 1, "tasks_per_node": 2},
        )
    # Seed 1's job (its tasks' `results()` count too): the dead-job path ran.
    assert len(set(raised)) == 1
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1])
    # Failed, as the run reports it (#406): before, the first task's completed
    # record and its metrics file stayed, and a reload took them.
    record = json.loads((wd / "1" / "mushin_cell_status.json").read_text())
    assert record["status"] == "failed"
    assert not (wd / "1" / "mushin_metrics.json").exists()
    assert "UncompletedJobError" in (wd / "1" / "mushin_error.txt").read_text()


@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_result_submitit_could_not_save_fails_its_cell(tmp_path, on_error):
    """The job's runner recorded the cell completed, then submitit could not
    write the result (nor the error, so it left no result file). The
    metrics file holds a value only as its text, so the record does not
    say it holds the result, and the cell fails rather than take it; its
    record and metrics file say so too (#406)."""
    from submitit.core.utils import UncompletedJobError

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), on_error=on_error)
    if on_error == "raise":
        # No result file: submitit cannot tell this from a job that died.
        with pytest.raises(UncompletedJobError):
            tasks.unsaved_result.run(**sweep, **LOCAL)
        assert not (wd / "0" / "mushin_error.txt").exists()
    else:
        with pytest.warns(UserWarning, match=r"failed: \['seed=0'\]"):
            ds = tasks.unsaved_result.run(**sweep, **LOCAL)
        v = ds["v"].values
        assert np.isnan(v[0]) and v[1] == 1.0
        error = split_error_file((wd / "0" / "mushin_error.txt").read_text())[1]
        assert error.startswith("UncompletedJobError('submitit job ")
        assert "gave no result" in error
    # Failed, as the run reports it (#406): before, the job's completed record
    # and the metrics file holding the value as text stayed, and a reload
    # took them.
    record = json.loads((wd / "0" / "mushin_cell_status.json").read_text())
    assert record["status"] == "failed" and "metrics" not in record
    assert not (wd / "0" / "mushin_metrics.json").exists()


@pytest.mark.parametrize("cells_per_job", [1, 2])
def test_a_metric_pickle_cannot_hold_is_its_text_as_in_a_reload(
    tmp_path, cells_per_job
):
    """A job returns its cell's metrics as the cell's metrics file holds
    them, so a value pickle cannot hold (a lock) is its text there, as the
    basic launcher and a reload of the sweep give it, and the cell
    completes.

    Regression: the job returned the task's own value, which submitit could
    not pickle (a job of one cell: no result, so the cell failed), nor the
    job's cell loop (a job of several: the cell failed), where the basic
    launcher took the value as it was returned, and a reload its text."""
    wd = tmp_path / "s"
    ds = tasks.unpicklable_result.run(
        seed=multirun([0, 1]), working_dir=str(wd), **_grouped(cells_per_job)
    )
    assert not tasks.unpicklable_result.workflow.failures
    text, missing = ds["lock"].values.tolist()
    assert text.startswith("<unlocked _thread.lock object")
    assert missing != missing  # NaN: seed 1 logged no lock
    assert ds["v"].values.tolist() == [0.0, 1.0]
    xr.testing.assert_identical(ds, _reloaded(wd).to_xarray())


def test_a_dead_job_replaces_another_cells_record_in_a_reused_dir(
    tmp_path, monkeypatch
):
    """A second sweep over other values reuses the first one's numbered dirs.
    Its job 1 dies before its cell starts. This run's failure of seed 6
    replaces the first sweep's record of seed 1 there, and its metrics go;
    the checkpoint seed 1 left is marked another cell's, so no attempt of
    seed 6 is handed it. A resume then starts seed 6 afresh, its second
    attempt.

    Regression: before, the first sweep's record stayed beside this run's
    snapshot, which only a reload that set it aside read as this run's."""
    from mushin._resume import discover_last_ckpt, read_cell_status

    wd = tmp_path / "s"
    tasks.die_when_told.run(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    (wd / "1" / "last.ckpt").write_text("seed 1's weights")
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    second = dict(seed=multirun([5, 6, 7]), working_dir=str(wd), **LOCAL)
    with pytest.warns(UserWarning, match=r"failed: \['seed=6'\]"):
        tasks.die_when_told.run(
            on_error="nan", overrides=[tasks.DIE_BEFORE_START], **second
        )
    record = read_cell_status(wd / "1")
    this_run = read_cell_status(wd / "0")
    assert (record["status"], record["combo"], record["attempt"]) == (
        "failed",
        {"seed": 6},
        1,
    )
    assert record["run_id"] == this_run["run_id"]
    assert not (wd / "1" / "mushin_metrics.json").exists()
    assert discover_last_ckpt(wd / "1") is None  # seed 1's, marked
    assert (
        snapshot_run_stamp(wd / "1" / ".hydra" / "hydra.yaml") == (this_run["run_id"])
    )
    assert "seed: 6" in (wd / "1" / ".hydra" / "config.yaml").read_text()
    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START")
    again = tasks.die_when_told.run(resume=True, **second)
    assert again["v"].values.tolist() == [5.0, 6.0, 7.0]
    record = read_cell_status(wd / "1")
    assert record["combo"] == {"seed": 6} and record["attempt"] == 2


def test_a_dead_job_replaces_this_cells_earlier_result(tmp_path, monkeypatch):
    """A run that is not a resume submits every cell, so an earlier run's
    result in a cell's dir is not this run's: when the cell's job dies
    before its cell starts, this run's failure replaces that result, and a
    resume runs the cell again rather than reuse what this run failed.

    Regression: before, the earlier run's completed record stayed beside
    this run's snapshot, and a resume reused it."""
    from mushin._resume import read_cell_status

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    first = tasks.die_when_told.run(**sweep)
    first_run = read_cell_status(wd / "1")
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        tasks.die_when_told.run(
            on_error="nan", overrides=[tasks.DIE_BEFORE_START], **sweep
        )
    record = read_cell_status(wd / "1")
    second_run = read_cell_status(wd / "0")
    assert record["status"] == "failed" and record["attempt"] == 2
    assert record["run_id"] == second_run["run_id"] != first_run["run_id"]
    assert not (wd / "1" / "mushin_metrics.json").exists()
    assert (
        snapshot_run_stamp(wd / "1" / ".hydra" / "hydra.yaml") == (second_run["run_id"])
    )
    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START")
    again = tasks.die_when_told.run(resume=True, **sweep)
    # Seed 1 ran again; the second run's other cells were reused.
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    assert again["pid"].values[1] != first["pid"].values[1]
    assert read_cell_status(wd / "1")["status"] == "completed"


def _combos(cells: list[dict]) -> list[str]:
    return sorted(cell["combo"] for cell in cells)


def _dead_job_case(case: str, wd: Path, monkeypatch):
    """Run ``case``'s sweep into ``wd`` under ``on_error="nan"``: the last
    run's dataset and workflow, and the cells it must report failed."""
    if case == "several-tasks":
        # A job of two tasks, one of which dies after the other completed.
        ds = tasks.second_task_dies.run(
            seed=multirun([0, 1]),
            working_dir=str(wd),
            on_error="nan",
            launcher="submitit_local",
            launcher_config={"timeout_min": 1, "tasks_per_node": 2},
        )
        return ds, tasks.second_task_dies.workflow, ["seed=1"]
    if case == "unsaved-result":
        ds = tasks.unsaved_result.run(
            seed=multirun([0, 1]), working_dir=str(wd), on_error="nan", **LOCAL
        )
        return ds, tasks.unsaved_result.workflow, ["seed=0"]
    if case == "guard-kept-result":
        raised = _result_too_late_for(monkeypatch, seed=1)
        ds = tasks.record_pid.run(
            seed=multirun([0, 1, 2]), working_dir=str(wd), on_error="nan", **LOCAL
        )
        assert len(raised) == 1  # the dead-job path ran
        return ds, tasks.record_pid.workflow, []
    if case == "earlier-interpolated":
        # `x` resolves in each job (#386). The first run's seed-1 job dies
        # while running, so the dir holds that run's failed record of the
        # cell when the second run's job 1 dies before its cell starts.
        sweep = dict(
            x=multirun(["${hydra:job.num}"]),
            seed=multirun([0, 1]),
            working_dir=str(wd),
            on_error="nan",
            overrides=[tasks.DIE_BEFORE_START],
            **LOCAL,
        )
        with monkeypatch.context() as m:
            m.setenv("MUSHIN_TEST_DIE", "1")
            tasks.die_when_told_over_x.run(**sweep)
        assert _status(wd / "1") == "failed"
        monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
        ds = tasks.die_when_told_over_x.run(**sweep)
        return ds, tasks.die_when_told_over_x.workflow, ["seed=1,x=0"]
    # A fresh run (not a resume) into a dir an earlier run left, whose job 1
    # dies before its cell starts, so the dir keeps the earlier run's end.
    first, second, failed = {
        "earlier-run": ([0, 1, 2], [0, 1, 2], ["seed=1"]),
        "earlier-sweep": ([0, 1, 2], [5, 6, 7], ["seed=6"]),
        "earlier-skipped": ([0, 1, 2], [0, 1, 2], ["seed=1"]),
    }[case]
    sweep = dict(working_dir=str(wd), overrides=[tasks.DIE_BEFORE_START], **LOCAL)
    if case == "earlier-skipped":
        # Leaves job 1 out: Random("3:2:1").sample(range(3), 2) == [0, 2].
        tasks.die_when_told.run(seed=multirun(first), sample=2, sample_seed=1, **sweep)
        assert _status(wd / "1") == "skipped"
    else:
        tasks.die_when_told.run(seed=multirun(first), **sweep)
        assert _status(wd / "1") == "completed"
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    ds = tasks.die_when_told.run(seed=multirun(second), on_error="nan", **sweep)
    return ds, tasks.die_when_told.workflow, failed


@pytest.mark.parametrize(
    "case",
    [
        "several-tasks",
        "unsaved-result",
        "earlier-run",
        "earlier-sweep",
        "earlier-skipped",
        "earlier-interpolated",
        # A guard (it passes before #406 too): a result the record holds whole
        # is kept, by the run and the reload alike.
        "guard-kept-result",
    ],
)
def test_a_reload_says_what_the_run_said_of_a_dead_jobs_cell(
    tmp_path, monkeypatch, case
):
    """A cell whose job ended without a result reloads (`load_from_dir`) as
    the run that wrote it reported it (#406): failed when the run failed it,
    whether its dir holds the job's own completed record (a job of several
    tasks, a result submitit could not save) or an earlier run's end."""
    wd = tmp_path / "s"
    ds, run, failed = _dead_job_case(case, wd, monkeypatch)
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    again = reloaded.to_xarray()
    # The run's verdict first, so a case whose job did not die where it
    # means to cannot pass.
    assert _combos(run.failures) == failed
    # Failed and skipped cells, not only values: an earlier sweep's record
    # of another cell reloads with the same values, as a cell not run.
    assert _combos(reloaded.failures) == failed
    assert _combos(reloaded.skipped) == _combos(run.skipped)
    assert set(again.coords) == set(ds.coords)
    assert set(again.data_vars) == set(ds.data_vars)
    for name in [*ds.coords, *ds.data_vars]:
        np.testing.assert_array_equal(again[name].values, ds[name].values)
    assert again.attrs.get("mushin_failures") == ds.attrs.get("mushin_failures")


def test_a_resume_runs_again_a_cell_whose_dead_job_the_run_could_not_keep(tmp_path):
    """The run failed the cell of a job of several tasks one of which died,
    so neither a resume nor a later run with the same `cache_dir` takes the
    value its first task recorded: a resume submits the cell again (#406)."""
    wd, cache = tmp_path / "s", tmp_path / "cache"
    sweep = dict(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        on_error="nan",
        cache_dir=str(cache),
        launcher="submitit_local",
        launcher_config={"timeout_min": 1, "tasks_per_node": 2},
    )
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        tasks.second_task_dies.run(**sweep)
    # Seed 0's entry alone: seed 1's went with its completed record.
    assert len(list(cache.glob("*/mushin_metrics.json"))) == 1
    submitted = len(_job_dirs(wd))
    # Rank 0 waits for this file, which rank 1 makes before it dies. Left from
    # the first run, rank 0 would not wait: it could complete the cell before
    # rank 1 starts, and rank 1 would then keep that record, not die. On a
    # slow runner rank 0 may have stopped waiting and rank 1 kept its record
    # without making the file: then there is none to remove.
    (wd / "1" / "rank1_started_1").unlink(missing_ok=True)
    # Seed 1's rank 1 dies again, which shows the cell ran again.
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        tasks.second_task_dies.run(resume=True, **sweep)
    assert len(_job_dirs(wd)) == submitted + 1


@pytest.mark.parametrize("delay", [None, "3"], ids=["together", "rank-1-later"])
def test_every_task_of_a_job_reuses_the_cell_the_job_settles(
    tmp_path, monkeypatch, delay
):
    """A completed cell whose config reads the environment, resumed on jobs
    of two tasks: the driver leaves the reuse to the job, and each task
    reuses the cell from what the resume set aside, whichever starts first
    and however much later the other (as on another node), so the cell
    stays completed with its result, and nothing set aside stays once the
    run has saved its manifest.

    Regression: unreleased (R01): the first task removed the set-aside entry
    once it had recorded the reuse, so a task that reached the cell after it
    found none, went on to compute, and failed taking the first task's reuse
    record for its attempt's; the run then failed the cell and deleted its
    result."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([1]), p="${oc.env:HOME}", working_dir=str(wd))
    first = tasks.record_pid_with.run(**sweep)
    if delay is not None:
        monkeypatch.setenv("MUSHIN_TEST_RANK1_DELAY", delay)
    again = tasks.record_pid_with.run(
        resume=True,
        on_error="nan",
        launcher="submitit_local",
        launcher_config={"timeout_min": 1, "tasks_per_node": 2},
        **sweep,
    )
    assert tasks.record_pid_with.workflow.failures == []
    assert again["pid"].values.tolist() == first["pid"].values.tolist()
    assert _status(wd / "0") == "completed"
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert reloaded.to_xarray()["pid"].values.tolist() == first["pid"].values.tolist()
    assert not (wd / ".mushin").exists()


@pytest.mark.parametrize("taken", ["cache", "resume"])
def test_a_job_that_fails_a_cell_it_took_leaves_where_it_took_it_from(
    tmp_path, monkeypatch, taken
):
    """A job of two tasks takes its cell's result rather than computing it
    (a `cache_dir` entry another run wrote, or a resume's earlier record),
    and its second task dies on the way: the run fails the cell, so its dir
    says failed and holds no metrics (#406), but the cache entry, which
    this job did not write, stays, and so does a resume's earlier result,
    set aside: a later run takes either again, computing nothing.

    Regression: unreleased (a sibling of R01): the failed job's first task's
    record was taken for a result it computed, so the cache entry its key
    names, another run's, was deleted with it."""
    cache = tmp_path / "cache"
    wd = tmp_path / ("b" if taken == "cache" else "a")
    sweep = dict(seed=multirun([1]), p="${oc.env:HOME}", cache_dir=str(cache))
    tasks.record_pid_with.run(working_dir=str(tmp_path / "a"), **sweep)
    monkeypatch.setenv("MUSHIN_TEST_RANK1_DIES", "1")
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        tasks.record_pid_with.run(
            working_dir=str(wd),
            resume=taken == "resume",
            on_error="nan",
            launcher="submitit_local",
            launcher_config={"timeout_min": 1, "tasks_per_node": 2},
            **sweep,
        )
    assert _status(wd / "0") == "failed"
    assert not (wd / "0" / "mushin_metrics.json").exists()
    assert len(list(cache.glob("*/mushin_metrics.json"))) == 1
    monkeypatch.delenv("MUSHIN_TEST_RANK1_DIES")
    tasks.record_pid_with.run(working_dir=str(wd), resume=True, **sweep)
    record = json.loads((wd / "0" / "mushin_cell_status.json").read_text())
    assert record["status"] == "completed" and record["reused"] == taken


def test_a_resume_whose_jobs_die_before_they_start_keeps_what_it_could_reuse(
    tmp_path, monkeypatch
):
    """A resume under ``on_error="nan"`` whose jobs end before their runners
    start (a pending job cancelled, a node lost) for completed cells whose
    config reads the environment, which the driver leaves to the jobs: the
    run fails the cells, and their dirs, `show` and a reload say so, but
    the results the resume could have reused stay set aside, through a
    resume that leaves one of the cells out of its grid too, so a resume of
    them all reuses them, computing nothing.

    Regression: unreleased (R03): the dead job's record replaced the cell's
    earlier result in its dir, and the manifest save then removed what the
    resume had set aside, the only copy left: every completed result of the
    sweep was gone, and the next resume computed them all again."""
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1]),
        p="${oc.env:HOME}",
        working_dir=str(wd),
        overrides=[tasks.DIE_BEFORE_START],
        **LOCAL,
    )
    first = tasks.record_pid_with.run(**sweep)
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "0,1")
    with pytest.warns(UserWarning, match="2 run"):
        tasks.record_pid_with.run(resume=True, on_error="nan", **sweep)
    assert [_status(wd / n) for n in "01"] == ["failed", "failed"]
    assert {r["status"] for r in mushin.show(wd).rows} == {"failed"}
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert sorted(f["combo"] for f in reloaded.failures) == ["seed=0", "seed=1"]

    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START")
    narrower = tasks.record_pid_with.run(
        resume=True, **{**sweep, "seed": multirun([0])}
    )
    assert narrower["pid"].values.tolist() == first["pid"].values.tolist()[:1]
    again = tasks.record_pid_with.run(resume=True, **sweep)
    assert again["pid"].values.tolist() == first["pid"].values.tolist()  # reused
    assert again["v"].values.tolist() == [0.0, 1.0]
    assert not (wd / ".mushin").exists()


def test_each_jobs_snapshot_names_the_run_its_record_does(tmp_path):
    """#355: a reload tells a record an earlier run left from this run's by
    the run its job's hydra.yaml names."""
    from mushin._hydra_yaml import hydra_run_stamp, load_hydra_record

    wd = tmp_path / "s"
    tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    for cell in ("0", "1"):
        record = json.loads((wd / cell / "mushin_cell_status.json").read_text())
        snapshot = load_hydra_record(wd / cell / ".hydra" / "hydra.yaml")
        assert hydra_run_stamp(snapshot) == record["run_id"]


def test_a_task_that_returns_none_keeps_the_first_tasks_metrics(tmp_path):
    """A job of several tasks runs the cell in each; one that returns None
    after the first task wrote the metrics leaves them (#355)."""
    wd = tmp_path / "s"
    ds = tasks.first_task_reports.run(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        launcher="submitit_local",
        launcher_config={"timeout_min": 2, "tasks_per_node": 2},
    )
    assert ds["v"].values.tolist() == [0.0, 1.0]
    for cell in ("0", "1"):
        assert (wd / cell / "mushin_metrics.json").is_file()


def test_a_job_of_several_tasks_runs_its_cell_without_the_budget(tmp_path):
    """submitit's local tasks set only their own variables; each still finds
    it is one of several and disables a budget, as a SLURM task does, so a
    late task cannot record the cell skipped (#365)."""
    wd = tmp_path / "s"
    ds = tasks.first_task_reports.run(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        launcher="submitit_local",
        launcher_config={"timeout_min": 2, "tasks_per_node": 2},
        max_total_seconds=600,
    )
    assert ds["v"].values.tolist() == [0.0, 1.0]
    logs = sorted((wd / ".submitit").glob("*/*_log.err"))
    assert len(logs) == 4  # two tasks for each cell
    for log in logs:
        assert "`max_total_seconds` is disabled" in log.read_text()


def test_a_resume_submits_no_job_for_a_cell_that_returned_none(tmp_path):
    """The driver settles a completed cell whose task returned None as it
    settles one with metrics, so a resume submits nothing (#373)."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    tasks.none_on_one.run(**sweep)
    submitted = len(_job_dirs(wd))
    again = tasks.none_on_one.run(resume=True, **sweep)
    assert len(_job_dirs(wd)) == submitted
    v = again["v"].values
    assert v[0] == 0.0 and np.isnan(v[1]) and v[2] == 2.0


@pytest.mark.parametrize("on_error", ["raise", "nan"])
@pytest.mark.parametrize(
    "task",
    ["second_task_raises_late", "first_task_raises_early", "second_task_raises_early"],
)
def test_a_job_whose_task_raises_fails_its_cell_and_its_record(
    tmp_path, on_error, task
):
    """A job of several tasks fails its cell when any task raises, whichever
    task records last, and the cell's record says so, so a reload agrees
    with the run (#365). On main the run took the first task's return."""
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0]),
        working_dir=str(wd),
        on_error=on_error,
        launcher="submitit_local",
        launcher_config={"timeout_min": 2, "tasks_per_node": 2},
    )
    if on_error == "raise":
        with pytest.raises(RuntimeError, match="task . of seed 0"):
            getattr(tasks, task).run(**sweep)
    else:
        with pytest.warns(UserWarning, match=r"failed: \['seed=0'\]"):
            ds = getattr(tasks, task).run(**sweep)
        assert "v" not in ds or np.isnan(ds["v"].values).all()
        # The task's own error, not a wait that timed out: the order ran.
        error = (wd / "0" / "mushin_error.txt").read_text()
        assert re.search(r"RuntimeError: task . of seed 0", error)
    record = json.loads((wd / "0" / "mushin_cell_status.json").read_text())
    assert record["status"] == "failed"
    # The failed record still names the job (#345).
    assert record["submitit"]["job_id"] == record["job_id"]
    assert not (wd / "0" / "mushin_metrics.json").exists()
    loaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert [f["combo"] for f in loaded.failures] == ["seed=0"]


# Cells that need no job are settled in the driver (#345): only the rest are
# submitted, under their own job numbers.


def _records(wd: Path) -> dict[str, dict]:
    """Each cell's record, without what names the run or the job; a metrics
    digest only as present (each run's metrics hold its own pids)."""
    out = {}
    for path in sorted(wd.glob("[0-9]*/mushin_cell_status.json")):
        record = json.loads(path.read_text())
        for key in ("run_id", "job_id", "submitit"):
            record.pop(key, None)
        if "metrics" in record:
            record["metrics"] = "a digest"
        out[path.parent.name] = record
    return out


def _cells(wd: Path) -> dict[str, str]:
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    return {key: cell["status"] for key, cell in manifest["cells"].items()}


def _without_the_driver_pass(monkeypatch):
    from mushin.workflows import _TaskRunner

    monkeypatch.setattr(_TaskRunner, "settles_in_driver", lambda self: False)


@pytest.mark.parametrize("driver", [True, False], ids=["driver", "jobs"])
def test_sample_submits_only_the_sampled_cells(tmp_path, monkeypatch, driver):
    if not driver:
        _without_the_driver_pass(monkeypatch)
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match="skip"):
        ds = tasks.record_pid.run(
            seed=multirun([0, 1, 2, 3]), working_dir=str(wd), sample=1, **LOCAL
        )
    assert int((~np.isnan(ds["v"].values)).sum()) == 1
    assert len(_job_dirs(wd)) == (1 if driver else 4)
    records = _records(wd)
    assert sorted(r["status"] for r in records.values()) == ["completed"] + 3 * [
        "skipped"
    ]
    for cell in records:
        assert (wd / cell / ".hydra" / "hydra.yaml").is_file()
    if driver:  # a settled cell's snapshot names no job, but no missing value
        snapshots = [(wd / c / ".hydra" / "hydra.yaml").read_text() for c in records]
        assert sum("id: driver_" in text for text in snapshots) == 3
    reloaded = MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")
    assert len(reloaded.skipped) == 3


def _sweep_then_resume(tmp_path, monkeypatch, driver):
    """A sweep whose cell 1 dies, then a resume; returns the runs' datasets,
    the dir, and the jobs each run submitted."""
    if not driver:
        _without_the_driver_pass(monkeypatch)
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match="failed"):
        first = tasks.die_when_told.run(on_error="nan", **sweep)
    submitted = len(_job_dirs(wd))
    monkeypatch.delenv("MUSHIN_TEST_DIE")
    again = tasks.die_when_told.run(resume=True, **sweep)
    return first, again, wd, (submitted, len(_job_dirs(wd)) - submitted)


def test_a_resume_submits_only_the_cell_it_must_compute(tmp_path, monkeypatch):
    first, again, wd, (_, resubmitted) = _sweep_then_resume(
        tmp_path, monkeypatch, driver=True
    )
    assert resubmitted == 1
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    before, after = first["pid"].values, again["pid"].values
    assert after[0] == before[0] and after[2] == before[2]  # reused


def test_settling_in_the_driver_leaves_what_the_jobs_would(tmp_path, monkeypatch):
    """The same sweep and resume with the driver's pass and without it: the
    same dataset, manifest and cell records (but for the ids of the run and
    the job); only the jobs submitted differ."""
    outcomes = []
    for driver in (True, False):
        with monkeypatch.context() as m:
            _, again, wd, counts = _sweep_then_resume(tmp_path / str(driver), m, driver)
        outcomes.append((again["v"].values.tolist(), _cells(wd), _records(wd), counts))
    (v1, cells1, records1, counts1), (v2, cells2, records2, counts2) = outcomes
    assert (v1, cells1, records1) == (v2, cells2, records2)
    assert counts1 == (3, 1) and counts2 == (3, 3)


def test_a_cache_hit_submits_no_job(tmp_path):
    cache = tmp_path / "cache"
    sweep = dict(seed=multirun([0, 1]), cache_dir=str(cache), **LOCAL)
    first = tasks.record_pid.run(working_dir=str(tmp_path / "a"), **sweep)
    again = tasks.record_pid.run(working_dir=str(tmp_path / "b"), **sweep)
    assert again["pid"].values.tolist() == first["pid"].values.tolist()
    # Nothing left to submit: no executor, so not even its folder.
    assert not (tmp_path / "b" / ".submitit").exists()


def test_a_changed_config_on_resume_submits_every_cell(tmp_path):
    wd = tmp_path / "s"
    tasks.scaled.run(seed=multirun([0, 1]), scale=1.0, working_dir=str(wd), **LOCAL)
    # The driver leaves a changed cell to its job, which says so in its log.
    again = tasks.scaled.run(
        seed=multirun([0, 1]), scale=2.0, working_dir=str(wd), resume=True, **LOCAL
    )
    assert again["v"].values.tolist() == [0.0, 2.0]
    assert len(_job_dirs(wd)) == 4


def test_a_cell_the_driver_cannot_settle_is_left_to_its_job(tmp_path, monkeypatch):
    from mushin.workflows import _TaskRunner

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    first = tasks.record_pid.run(**sweep)

    def broken(self, ret):
        raise RuntimeError("cannot settle here")

    monkeypatch.setattr(_TaskRunner, "settle_in_driver", broken)
    with pytest.warns(UserWarning, match=r"2 of 2 cells could not be settled.*here"):
        again = tasks.record_pid.run(resume=True, **sweep)
    # Submitted, and reused by the jobs themselves, as before.
    assert len(_job_dirs(wd)) == 4
    assert again["pid"].values.tolist() == first["pid"].values.tolist()


def _cache_twice(tmp_path, monkeypatch, driver):
    """A sweep into a cache_dir, then the same sweep into a new working_dir;
    returns the second run's dataset and dir, and the jobs it submitted."""
    if not driver:
        _without_the_driver_pass(monkeypatch)
    sweep = dict(seed=multirun([0, 1]), cache_dir=str(tmp_path / "cache"), **LOCAL)
    tasks.record_pid.run(working_dir=str(tmp_path / "a"), **sweep)
    again = tasks.record_pid.run(working_dir=str(tmp_path / "b"), **sweep)
    wd = tmp_path / "b"
    return again, wd, len(_job_dirs(wd))


def test_a_cache_hit_settled_in_the_driver_leaves_what_its_job_would(
    tmp_path, monkeypatch
):
    outcomes = []
    for driver in (True, False):
        with monkeypatch.context() as m:
            again, wd, submitted = _cache_twice(tmp_path / str(driver), m, driver)
        outcomes.append(
            (again["v"].values.tolist(), _cells(wd), _records(wd), submitted)
        )
    (v1, cells1, records1, n1), (v2, cells2, records2, n2) = outcomes
    assert (v1, cells1, records1) == (v2, cells2, records2)
    assert (n1, n2) == (0, 2)


def test_a_resume_over_a_renumbered_grid_reuses_every_earlier_cell(tmp_path):
    """A value put first on the axis shifts every job number by one, so each
    cell's earlier result is in the dir the next cell now takes: deciding
    every cell before writing any keeps them all."""
    wd = tmp_path / "s"
    first = tasks.record_pid.run(seed=multirun([1, 2, 3]), working_dir=str(wd), **LOCAL)
    submitted = len(_job_dirs(wd))
    again = tasks.record_pid.run(
        seed=multirun([0, 1, 2, 3]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert len(_job_dirs(wd)) - submitted == 1  # only seed 0
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0, 3.0]
    assert again["pid"].values.tolist()[1:] == first["pid"].values.tolist()


def test_a_config_that_reads_the_environment_is_left_to_its_jobs(tmp_path, monkeypatch):
    """`hydra.job.env_set` sets a variable in each job but not in the driver,
    where `${oc.env:...}` gives its default on both runs: the first run's
    value, so the driver would reuse its cells where the jobs see a new one."""
    monkeypatch.delenv("MUSHIN_TEST_N", raising=False)
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1]), n="${oc.env:MUSHIN_TEST_N,1}", working_dir=str(wd)
    )

    def env(value):
        return [f"++hydra.job.env_set.MUSHIN_TEST_N={value}"]

    first = tasks.env_scaled.run(**sweep, overrides=env(1), **LOCAL)
    assert first["v"].values.tolist() == [1.0, 1.0]
    again = tasks.env_scaled.run(**sweep, overrides=env(8), resume=True, **LOCAL)
    assert again["v"].values.tolist() == [8.0, 8.0]


def test_a_sweep_with_hydra_callbacks_settles_nothing_in_the_driver(tmp_path):
    # A settled cell would skip the callbacks Hydra's run_job calls per job.
    wd = tmp_path / "s"
    callback = "+hydra.callbacks.note._target_=_submitit_tasks.NoteJobEnd"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), overrides=[callback])
    # Hydra 1.4 warns of a callback instantiated outside an execution
    # whitelist (an error in 1.5, and under the pre-release job's setting).
    with execution_whitelist("_submitit_tasks.*"):
        tasks.record_pid.run(**sweep, **LOCAL)
        tasks.record_pid.run(**sweep, resume=True, **LOCAL)
    assert len(_job_dirs(wd)) == 4


def test_a_cell_whose_prior_dir_another_cell_takes_still_settles(tmp_path, monkeypatch):
    """A resume over a renumbered grid, where one cell (seed 1) is left to
    its job, whose prior result was in dir 0, which seed 3 now takes. The
    resume set every completed cell aside before the launch, so seed 1's job
    reads its own result from there, and seeds 3 and 2 settle in the driver
    whatever dirs they take: one job, and every cell its earlier result.
    Before the cells were set aside (#359), seeds 3 and 2 were submitted
    too, so as not to rewrite a dir a job still had to read."""
    from mushin.workflows import _TaskRunner

    wd = tmp_path / "s"
    first = tasks.record_pid.run(seed=multirun([1, 2, 3]), working_dir=str(wd), **LOCAL)
    pids = dict(zip([1, 2, 3], first["pid"].values.tolist(), strict=True))
    submitted = len(_job_dirs(wd))
    original = _TaskRunner.settle_in_driver

    def picky(self, ret):
        return None if ret.cfg.seed == 1 else original(self, ret)

    monkeypatch.setattr(_TaskRunner, "settle_in_driver", picky)
    again = tasks.record_pid.run(
        seed=multirun([3, 1, 2]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert again["v"].values.tolist() == [3.0, 1.0, 2.0]
    assert len(_job_dirs(wd)) - submitted == 1
    assert again["pid"].values.tolist() == [pids[3], pids[1], pids[2]]


def test_setting_variables_alone_still_settles_in_the_driver(tmp_path):
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        overrides=["++hydra.job.env_set.OMP_NUM_THREADS=1"],
    )
    tasks.record_pid.run(**sweep, **LOCAL)
    submitted = len(_job_dirs(wd))
    tasks.record_pid.run(**sweep, resume=True, **LOCAL)
    assert len(_job_dirs(wd)) == submitted


def _env_sets(wd: Path, cells) -> list:
    from omegaconf import OmegaConf

    return [
        OmegaConf.to_container(
            OmegaConf.load(wd / cell / ".hydra" / "hydra.yaml").hydra.job.env_set,
            resolve=False,
        )
        for cell in cells
    ]


def test_a_settled_cell_holds_env_set_as_its_job_would(tmp_path):
    """The `.hydra/` snapshot the driver writes for a cell it settles holds
    `hydra.job.env_set` as the job's own does: resolved under Hydra 1.4,
    whose run_job resolves it before saving, as written under 1.3."""
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        overrides=["++hydra.job.env_set.MUSHIN_TEST_N=n${hydra:job.num}"],
    )
    tasks.record_pid.run(**sweep, **LOCAL)
    by_jobs = _env_sets(wd, ("0", "1"))
    submitted = len(_job_dirs(wd))
    tasks.record_pid.run(**sweep, resume=True, **LOCAL)
    assert len(_job_dirs(wd)) == submitted  # both settled in the driver
    assert _env_sets(wd, ("0", "1")) == by_jobs


def test_variables_read_from_the_drivers_environment_leave_cells_to_jobs(
    tmp_path, monkeypatch
):
    """`hydra.job.env_set` reading a variable the driver holds too is not
    resolved in the driver (a job resolves it in its own environment), so
    the runner still sees that it reads the environment and leaves each
    cell to its job."""
    monkeypatch.setenv("MUSHIN_TEST_N", "1")
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1]),
        working_dir=str(wd),
        overrides=["++hydra.job.env_set.MUSHIN_JOB=${oc.env:MUSHIN_TEST_N}"],
    )
    tasks.record_pid.run(**sweep, **LOCAL)
    submitted = len(_job_dirs(wd))
    again = tasks.record_pid.run(**sweep, resume=True, **LOCAL)
    assert len(_job_dirs(wd)) == submitted + 2
    assert again["v"].values.tolist() == [0.0, 1.0]


def test_settling_is_best_effort_under_warnings_as_errors(tmp_path, monkeypatch, capfd):
    """A filter that turns the driver's notice into an error must not fail
    the launch (the cells are submitted, and their jobs decide); the notice
    reaches the `mushin` log instead, which Hydra's logging config sends to
    the console for the run (it replaces the root handlers, caplog's too)."""
    import warnings

    from mushin.workflows import _TaskRunner

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    first = tasks.record_pid.run(**sweep)

    def broken(self, ret):
        raise RuntimeError("cannot settle here")

    monkeypatch.setattr(_TaskRunner, "settle_in_driver", broken)
    capfd.readouterr()  # only what the resume shows
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        again = tasks.record_pid.run(resume=True, **sweep)
    assert again["pid"].values.tolist() == first["pid"].values.tolist()
    shown = capfd.readouterr()
    assert re.search(r"2 of 2 cells could not be settled.*here", shown.out + shown.err)


def test_the_driver_shows_what_judging_a_cell_it_settles_said(tmp_path, monkeypatch):
    """What the driver sees while judging a cell (a module it finds edited,
    say) is shown, once, for a cell it settles, which no job will judge
    again; for a cell it submits, it is the job's to warn about, in the
    job's process, and the driver does not show it.

    Regression: unreleased (S07): the driver held back every warning of its
    judging as its job's, so a cell settled in the driver, which has no
    job, never showed one."""
    import warnings

    from mushin.workflows import _TaskRunner

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    tasks.record_pid.run(**sweep)
    submitted = len(_job_dirs(wd))
    original = _TaskRunner.settle_in_driver

    def noisy(self, ret):
        seed = ret.cfg.seed
        warnings.warn("seen while judging every cell", UserWarning)
        warnings.warn(f"seen while judging seed {seed}", UserWarning)
        return None if seed == 2 else original(self, ret)

    monkeypatch.setattr(_TaskRunner, "settle_in_driver", noisy)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        tasks.record_pid.run(resume=True, **sweep)
    shown = sorted(str(w.message) for w in seen if "while judging" in str(w.message))
    assert shown == [
        "seen while judging every cell",
        "seen while judging seed 0",
        "seen while judging seed 1",
    ]
    assert len(_job_dirs(wd)) - submitted == 1  # seed 2 only


def test_a_sweep_with_nothing_to_submit_keeps_the_sweep_dirs_mode(tmp_path):
    sweep = dict(
        seed=multirun([0, 1]),
        cache_dir=str(tmp_path / "cache"),
        overrides=["+hydra.sweep.mode=700"],
        **LOCAL,
    )
    tasks.record_pid.run(working_dir=str(tmp_path / "a"), **sweep)
    tasks.record_pid.run(working_dir=str(tmp_path / "b"), **sweep)
    assert not (tmp_path / "b" / ".submitit").exists()
    assert ((tmp_path / "b").stat().st_mode & 0o777) == 0o700


def test_the_driver_judges_a_cell_under_the_jobs_env_set(tmp_path, monkeypatch):
    """A custom resolver reads what `hydra.job.env_set` sets in each job; the
    driver judges under the same variables, so a resume that changes one
    recomputes, as the jobs would."""
    monkeypatch.delenv("MUSHIN_TEST_N", raising=False)
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), n="${mushin_test_n:}", working_dir=str(wd))

    def env(value):
        return [f"++hydra.job.env_set.MUSHIN_TEST_N={value}"]

    first = tasks.env_scaled.run(**sweep, overrides=env(1), **LOCAL)
    assert first["v"].values.tolist() == [1.0, 1.0]
    again = tasks.env_scaled.run(**sweep, overrides=env(8), resume=True, **LOCAL)
    assert again["v"].values.tolist() == [8.0, 8.0]


def test_a_variable_only_the_jobs_have_still_lets_sample_settle(tmp_path, monkeypatch):
    """`hydra.job.env_set` may read what only a job's environment holds; a
    cell `sample=` leaves out resolves none of it in the driver."""
    import warnings

    monkeypatch.delenv("SUBMITIT_LOCAL_JOB_ID", raising=False)
    wd = tmp_path / "s"
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        ds = tasks.record_pid.run(
            seed=multirun([0, 1, 2, 3]),
            sample=1,
            working_dir=str(wd),
            overrides=[
                "++hydra.job.env_set.MUSHIN_JOB=${oc.env:SUBMITIT_LOCAL_JOB_ID}"
            ],
            **LOCAL,
        )
    assert int((~np.isnan(ds["v"].values)).sum()) == 1
    assert len(_job_dirs(wd)) == 1
    assert not [w for w in seen if "could not be settled" in str(w.message)]


def test_variables_the_driver_cannot_resolve_leave_the_cell_to_its_job(
    tmp_path, monkeypatch
):
    """A resume whose `hydra.job.env_set` holds a value only the jobs can
    resolve (a resolver reading their environment) leaves each cell to its
    job, quietly, and the jobs reuse the cells."""
    import warnings

    monkeypatch.delenv("SUBMITIT_LOCAL_JOB_ID", raising=False)
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        overrides=["++hydra.job.env_set.MUSHIN_JOB=${mushin_test_job_only:}"],
    )
    first = tasks.record_pid.run(**sweep, **LOCAL)
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        again = tasks.record_pid.run(**sweep, resume=True, **LOCAL)
    assert not [w for w in seen if "could not be settled" in str(w.message)]
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    assert again["pid"].values.tolist() == first["pid"].values.tolist()


# Each record names the submitit job that wrote it: its id, log folder and
# host, so a cell can be traced to its job and its logs (#345).


def _entry(wd: Path, cell: str) -> tuple[dict, dict]:
    record = json.loads((wd / cell / "mushin_cell_status.json").read_text())
    return record, record.get("submitit")


def _logs_of(entry: dict) -> Path:
    return Path(entry["logs"]) / f"{entry['job_id']}_0_log.out"


def test_each_record_names_its_jobs_host_and_logs(tmp_path):
    import socket

    wd = tmp_path / "s"
    tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    for cell in ("0", "1"):
        record, entry = _entry(wd, cell)
        assert entry["job_id"] == record["job_id"]
        assert entry["host"] == socket.gethostname()
        assert Path(entry["logs"]).resolve().parent == (wd / ".submitit").resolve()
        assert _logs_of(entry).is_file()
        assert "partition" not in entry  # not on SLURM


def test_a_cell_dead_while_running_keeps_its_host_and_names_its_logs(
    tmp_path, monkeypatch
):
    """The driver records the dead cell from the job it waited on: the job's
    log folder, and the host its own 'running' record named."""
    import socket

    wd = tmp_path / "s"
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match="failed"):
        tasks.die_when_told.run(
            seed=multirun([0, 1, 2]), working_dir=str(wd), on_error="nan", **LOCAL
        )
    record, entry = _entry(wd, "1")
    assert record["status"] == "failed"
    assert entry["job_id"] == record["job_id"]
    assert entry["host"] == socket.gethostname()
    assert _logs_of(entry).is_file()


def test_a_cell_dead_before_its_runner_names_its_logs_not_a_host(tmp_path, monkeypatch):
    wd = tmp_path / "s"
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    with pytest.warns(UserWarning, match="failed"):
        tasks.die_when_told.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(wd),
            on_error="nan",
            overrides=[tasks.DIE_BEFORE_START],
            **LOCAL,
        )
    record, entry = _entry(wd, "1")
    assert record["status"] == "failed"
    assert entry["job_id"] == record["job_id"] and "host" not in entry
    assert _logs_of(entry).is_file()


@pytest.mark.parametrize("driver", [True, False], ids=["driver", "jobs"])
def test_a_resume_keeps_the_entry_of_the_job_that_computed_the_cell(
    tmp_path, monkeypatch, driver
):
    """A reused cell's record names the job that computed its result, whose
    log holds that computation; the recomputed cell names its new job."""
    if not driver:
        _without_the_driver_pass(monkeypatch)
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match="failed"):
        tasks.die_when_told.run(on_error="nan", **sweep)
    before = {cell: _entry(wd, cell)[1] for cell in ("0", "1", "2")}
    monkeypatch.delenv("MUSHIN_TEST_DIE")
    tasks.die_when_told.run(resume=True, **sweep)
    after = {cell: _entry(wd, cell)[1] for cell in ("0", "1", "2")}
    assert after["0"] == before["0"] and after["2"] == before["2"]
    assert after["1"]["job_id"] != before["1"]["job_id"]
    assert _logs_of(after["1"]).is_file()


# A launch names its jobs in `mushin_jobs/` until it has waited on them, so
# `mushin.show` lists the cells whose jobs have not started as queued (#345).


@pytest.fixture
def mushin_local():
    """The launcher module, once Hydra's plugin scan has run: the scan
    executes the module again, rebinding its classes, so a patch made
    before the first Hydra app of the process would be lost."""
    from hydra.core.plugins import Plugins

    Plugins.instance()
    return sys.modules["hydra_plugins.mushin_submitit.launcher"]


def _gate(monkeypatch, tmp_path, nums) -> Path:
    """Hold the jobs of cells ``nums`` before their runner starts (with
    `tasks.GATE`) until the returned file exists."""
    gate = tmp_path / "gate"
    monkeypatch.setenv("MUSHIN_TEST_GATE", str(gate))
    monkeypatch.setenv("MUSHIN_TEST_GATE_NUMS", ",".join(map(str, nums)))
    return gate


def _gated(k: int = 1) -> dict:
    """The launcher arguments of a sweep whose jobs wait at the gate (with
    ``k`` cells per job, #348): 3 minutes per job, not `LOCAL`'s 1.
    submitit's local controller signals a job 30 s (its `signal_delay_s`)
    before its time limit: 30 s into a 1-minute job, which a job's start-up
    and the gate's wait (up to 30 s) can pass on a loaded runner. The job
    is then requeued and starts again, though it was only waiting, and may
    end with no result."""
    config = {"timeout_min": 3}
    if k > 1:
        config["cells_per_job"] = k
    return dict(launcher="submitit_local", launcher_config=config)


def _launches(wd: Path) -> list[str]:
    return sorted(p.name for p in (wd / "mushin_jobs").glob("*.json"))


def _completed(cell: Path) -> bool:
    try:
        return _status(cell) == "completed"
    except (OSError, ValueError):  # not written yet, or mid-replace
        return False


def _until(condition, seconds=30) -> bool:
    import time

    deadline = time.monotonic() + seconds
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _show(wd: Path) -> dict:
    """`show`'s status per seed, or the error it raised."""
    try:
        return {r["seed"]: r["status"] for r in mushin.show(wd).rows}
    except Exception as exc:  # noqa: BLE001 - the test asserts on it
        return {"error": exc}


def _watch(monkeypatch, module, wd, gate=None, ungated=()):
    """Wrap the launcher's `_wait`: once the ``ungated`` cells completed, note
    the launch files, `show`'s rows (with the jobs' columns) and the jobs'
    ids, open the gate, wait as the launcher does, then note `show`'s
    statuses again. It asserts nothing: an AssertionError raised there would
    take the launcher's error path."""
    seen = {}
    original = module.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        try:
            _until(lambda: all(_completed(wd / str(n)) for n in ungated))
            seen["ids"] = [str(job.job_id) for job in jobs]
            seen["launches"] = _launches(wd)
            seen["before"] = _show(wd)
            try:
                seen["rows"] = mushin.show(wd, jobs=True).rows
            except Exception as exc:  # noqa: BLE001 - the test asserts on it
                seen["rows"] = exc
        finally:
            if gate is not None:
                gate.touch()
        waited = original(self, jobs, job_params)
        seen["after"] = _show(wd)
        seen["launches after"] = _launches(wd)
        return waited

    monkeypatch.setattr(module.MushinLocalLauncher, "_wait", wait)
    return seen


def test_show_lists_queued_cells_of_a_live_sweep(tmp_path, monkeypatch, mushin_local):
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [1, 2])
    seen = _watch(monkeypatch, mushin_local, wd, gate, ungated=[0])
    tasks.record_pid.run(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        overrides=[tasks.GATE],
        **_gated(),
    )
    run_id = json.loads((wd / "0" / "mushin_cell_status.json").read_text())["run_id"]
    assert seen["launches"] == [f"{run_id}.0.json"]
    ids = seen["ids"]
    rows = [(r["seed"], r["status"], r["job"]) for r in seen["rows"]]
    assert rows == [
        (0, "completed", ids[0]),
        (1, "queued", ids[1]),
        (2, "queued", ids[2]),
    ]
    assert _show(wd) == {0: "completed", 1: "completed", 2: "completed"}
    assert (wd / "mushin_jobs").is_dir() and _launches(wd) == []


def test_resume_shows_a_resubmitted_cell_queued(tmp_path, monkeypatch, mushin_local):
    wd = tmp_path / "s"
    sweep = dict(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        overrides=[tasks.GATE],
        **_gated(),
    )
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match="failed"):
        tasks.die_when_told.run(on_error="nan", **sweep)
    monkeypatch.delenv("MUSHIN_TEST_DIE")
    gate = _gate(monkeypatch, tmp_path, [1])
    seen = _watch(monkeypatch, mushin_local, wd, gate)
    tasks.die_when_told.run(resume=True, **sweep)
    # Cells 0 and 2 were reused in the driver; cell 1's earlier record is
    # the first run's failure, which its queued job replaces.
    assert seen["before"] == {0: "completed", 1: "queued", 2: "completed"}
    assert _show(wd) == {0: "completed", 1: "completed", 2: "completed"}


@pytest.mark.parametrize("snapshot", ["written", "not written"])
@pytest.mark.parametrize("earlier", ["failed", "completed", "another combo"])
def test_dead_before_start_over_an_earlier_record_fails_in_this_run(
    tmp_path, monkeypatch, mushin_local, earlier, snapshot
):
    """A resumed job dies before its runner starts, in a dir an earlier run
    left an end in: its own failure, a result the resume cannot reuse (the
    config changed), or another cell's result. The cell is queued until the
    job has ended; then this run's failure replaces the earlier end, so the
    manifest, `show`, a reload and a later resume all take the cell as
    failed in this run, and the later resume runs it; also when the driver
    cannot replace the earlier run's `.hydra/` snapshot, which may be
    another cell's: the reload keys the cell by its record.

    Regression: none released; found in review: the driver left an earlier
    record that already said 'failed' in place, so a reload reported the
    cell as not run while the manifest said failed, and an earlier result
    beside this run's snapshot."""
    import warnings

    from mushin._sweep_io import combo_key

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **LOCAL)
    if earlier == "failed":
        monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
        with pytest.warns(UserWarning, match="failed"):
            tasks.die_when_told.run(on_error="nan", **sweep)
        monkeypatch.delenv("MUSHIN_TEST_DIE")
        overrides = [tasks.DIE_BEFORE_START]
    elif earlier == "completed":
        tasks.die_when_told.run(on_error="nan", **sweep)
        # Another config: the resume cannot reuse the earlier results.
        overrides = [tasks.DIE_BEFORE_START, "+note=changed"]
    else:
        # Another grid in the same dir: dir 1 holds seed 6's result.
        tasks.die_when_told.run(
            on_error="nan", **{**sweep, "seed": multirun([5, 6, 7])}
        )
        overrides = [tasks.DIE_BEFORE_START]
    before = json.loads((wd / "1" / "mushin_cell_status.json").read_text())
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    seen = _watch(monkeypatch, mushin_local, wd)
    with monkeypatch.context() as m, warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a changed config warns; the cell fails
        if snapshot == "not written":
            from mushin import workflows

            def unwritable(*args, **kwargs):
                raise OSError(28, "No space left on device")

            m.setattr(workflows, "_write_run_snapshot", unwritable)
        ds = tasks.die_when_told.run(
            on_error="nan", resume=True, overrides=overrides, **sweep
        )
    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START")
    assert seen["before"][1] == "queued"
    assert seen["after"][1] == "failed"
    assert np.isnan(ds["v"].values[1])

    record = json.loads((wd / "1" / "mushin_cell_status.json").read_text())
    assert record["status"] == "failed" and record["combo"] == {"seed": 1}
    assert record["run_id"] != before.get("run_id")
    # The attempt counted over the earlier record of this cell, as the
    # job's runner counts it; 1 over another cell's.
    expected = before["attempt"] + 1 if before["combo"] == {"seed": 1} else 1
    assert record["attempt"] == expected
    assert not (wd / "1" / "mushin_metrics.json").exists()
    error = (wd / "1" / "mushin_error.txt").read_text()
    assert "ended before its runner started (state: " in error
    assert _cells(wd)[combo_key({"seed": 1})] == "failed"
    assert _show(wd)[1] == "failed" and _launches(wd) == []
    reloaded = _reloaded(wd)
    assert [f["combo"] for f in reloaded.failures] == ["seed=1"]
    assert np.isnan(reloaded.to_xarray()["v"].values[1])

    # A later resume takes the cell as failed, and runs it.
    again = tasks.die_when_told.run(
        on_error="nan", resume=True, overrides=overrides[1:], **sweep
    )
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]
    assert _status(wd / "1") == "completed"


def test_dead_before_start_in_a_fresh_dir_is_queued_then_failed(
    tmp_path, monkeypatch, mushin_local
):
    wd = tmp_path / "s"
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    seen = _watch(monkeypatch, mushin_local, wd)
    with pytest.warns(UserWarning, match="failed"):
        tasks.die_when_told.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(wd),
            on_error="nan",
            overrides=[tasks.DIE_BEFORE_START],
            **LOCAL,
        )
    assert seen["before"].get(1) == "queued"
    assert seen["after"][1] == "failed"  # this run's record of the dead job


@pytest.mark.parametrize("earlier", [None, "another combo"])
def test_a_cell_whose_job_died_before_starting_is_queued_while_the_driver_waits(
    tmp_path, monkeypatch, mushin_local, earlier
):
    """Every job of the launch has exited, but the driver, still in its wait,
    has yet to record the end of the one that died before its cell began:
    `show` lists that cell queued, not the dir's earlier record, nor no row.
    The driver holds the launch's marker locked for as long as it waits,
    and removes it with the launch file.

    Regression: none released; seen as an intermittent CI failure of
    `test_dead_before_start_over_an_earlier_record_fails_in_this_run`:
    `show` took a local launch none of whose processes lived for a killed
    driver's, though its driver still waited, so the cell dropped out of
    the view, or showed another run's record."""
    from mushin import _jobs

    wd = tmp_path / "s"
    sweep = dict(working_dir=str(wd), on_error="nan", **LOCAL)
    if earlier == "another combo":
        # Dir 1 holds seed 6's result.
        tasks.die_when_told.run(seed=multirun([5, 6, 7]), **sweep)
    seen = {}
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        (launch,) = (
            read
            for read in _jobs.read_launches(wd)[0]
            if read.run_id == self.task_function.run_id
        )
        pids = [int(cell.job_id) for cell in launch.cells]
        # Each job's process has exited: a zombie until `_wait` reaps it.
        seen["exited"] = _until(lambda: not _jobs._any_alive(pids, None))
        seen["marker"] = _jobs.waiting_path(launch.path).exists()
        seen["ended"] = _jobs.ended_locally(launch)
        seen["before"] = _show(wd)
        return original(self, jobs, job_params)

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    with pytest.warns(UserWarning, match="failed"):
        ds = tasks.die_when_told.run(
            seed=multirun([0, 1, 2]), overrides=[tasks.DIE_BEFORE_START], **sweep
        )
    assert seen["exited"] and seen["marker"]
    assert seen["before"] == {0: "completed", 1: "queued", 2: "completed"}
    assert not seen["ended"]
    assert np.isnan(ds["v"].values[1])
    assert _show(wd) == {0: "completed", 1: "failed", 2: "completed"}
    assert sorted(p.name for p in (wd / "mushin_jobs").iterdir()) == []


def test_a_driver_waiting_on_jobs_that_have_exited_refuses_a_second(
    tmp_path, monkeypatch, mushin_local
):
    """Every job of the launch has exited, one before its cell began, and
    the driver, still in its wait, has yet to record that cell's end. The
    launch file says no more than that the jobs ended, but a second driver
    is refused: the first holds the dir's driver lock until it returns.

    Regression: none released; found by a model of the launch protocol
    (checked with TLC). The second run went ahead on the launch files
    alone, and the first driver then recorded the dead job's cell failed
    over the second run's record."""
    from mushin import _jobs

    wd = tmp_path / "s"
    seen = {}
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        ((launch,), _) = _jobs.read_launches(wd)
        pids = [int(cell.job_id) for cell in launch.cells]
        seen["exited"] = _until(lambda: not _jobs._any_alive(pids, None))
        # What the launch files alone say: over.
        seen["over"] = _jobs.refuse_live_launches(wd) == [launch.path]
        seen["second"] = second_driver(wd, tmp_path)
        return original(self, jobs, job_params)

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    with pytest.warns(UserWarning, match="failed"):
        ds = tasks.die_when_told.run(
            seed=multirun([0, 1, 2]),
            overrides=[tasks.DIE_BEFORE_START],
            working_dir=str(wd),
            on_error="nan",
            **LOCAL,
        )
    assert seen["exited"] and seen["over"]
    assert seen["second"].startswith("refused: mushin: another driver is running")
    assert f"(run(), process {os.getpid()} on host " in seen["second"]
    assert np.isnan(ds["v"].values[1])
    assert _show(wd) == {0: "completed", 1: "failed", 2: "completed"}


def test_a_driver_between_two_launches_refuses_a_second(
    tmp_path, monkeypatch, mushin_local
):
    """A sweep launched in batches (``max_batch_size``): between two, the
    run has no launch file in the dir, its first batch's removed and its
    next not yet written, but a second driver is refused, by the driver
    lock the first holds.

    Regression: none released; found by a model of the launch protocol
    (checked with TLC)."""
    wd = tmp_path / "s"
    seen = []
    original = mushin_local.MushinLocalLauncher.launch

    def launch(self, job_overrides, initial_job_idx):
        if initial_job_idx > 0:
            seen.append((_launches(wd), second_driver(wd, tmp_path)))
        return original(self, job_overrides, initial_job_idx)

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "launch", launch)
    ds = tasks.record_pid.run(
        seed=multirun([0, 1]),
        overrides=["hydra.sweeper.max_batch_size=1"],
        working_dir=str(wd),
        **LOCAL,
    )
    ((files, said),) = seen
    assert files == []
    assert said.startswith("refused: mushin: another driver is running")
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert _show(wd) == {0: "completed", 1: "completed"}


def _sendings(wd: Path) -> list[str]:
    return sorted(p.name for p in (wd / "mushin_jobs").glob("*.sending"))


def _markers(wd: Path) -> list[str]:
    return sorted(p.name for p in (wd / "mushin_jobs").glob("*.waiting"))


def test_a_launch_is_recorded_as_sending_until_its_file_names_the_jobs(
    tmp_path, monkeypatch, mushin_local
):
    """While its jobs are sent, a launch has no launch file yet: a record
    beside where the file goes says they are being sent, and the marker
    that says the driver waits is locked already; once the file names the
    jobs, the record goes, and after the wait, the marker.

    Regression: none released; found by a model of the launch protocol
    (checked with TLC)."""
    import socket

    wd = tmp_path / "s"
    seen = {}
    submit = mushin_local.MushinLocalLauncher._submit
    wait = mushin_local.MushinLocalLauncher._wait

    def submitting(self, *args, **kwargs):
        seen["sending"] = _sendings(wd)
        seen["markers"] = _markers(wd)
        seen["launches"] = _launches(wd)
        (record,) = (wd / "mushin_jobs").glob("*.sending")
        seen["record"] = json.loads(record.read_text(encoding="utf-8"))
        return submit(self, *args, **kwargs)

    def waiting(self, jobs, job_params):
        seen["waiting"] = (_sendings(wd), _launches(wd), _markers(wd))
        return wait(self, jobs, job_params)

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_submit", submitting)
    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", waiting)
    ds = tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    run_id = seen["record"]["run_id"]
    assert seen["sending"] == [f"{run_id}.0.sending"]
    assert seen["markers"] == [f"{run_id}.0.waiting"]
    assert seen["launches"] == []
    assert seen["record"]["executor"] == "local"
    assert seen["record"]["nums"] == [0, 1]
    assert seen["record"]["host"] == socket.gethostname()
    assert Path(seen["record"]["folder"]).is_relative_to(wd)
    assert seen["waiting"] == (
        [],
        [f"{run_id}.0.json"],
        [f"{run_id}.0.waiting"],
    )
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert (_sendings(wd), _launches(wd), _markers(wd)) == ([], [], [])


def test_jobs_started_before_a_submission_raised_are_recorded(
    tmp_path, monkeypatch, mushin_local
):
    """Starting the second cell's job raised, the first's running: the
    launch file names the job started, which a later run judges as any
    other, and no sending record stays.

    Regression: none released; found by a model of the launch protocol
    (checked with TLC)."""
    wd = tmp_path / "s"
    start = mushin_local._start_controller
    started = []

    def start_one(*args, **kwargs):
        if started:
            raise OSError("cannot start another process")
        started.append(start(*args, **kwargs))
        return started[-1]

    monkeypatch.setattr(mushin_local, "_start_controller", start_one)
    with pytest.raises(OSError, match="cannot start another process"):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    ((launch,),) = [_launches(wd)]
    named = json.loads((wd / "mushin_jobs" / launch).read_text(encoding="utf-8"))
    assert [(cell["num"], cell["job_id"]) for cell in named["cells"]] == [
        (0, str(started[0].pid))
    ]
    assert _sendings(wd) == []
    assert started[0].wait(timeout=60) == 0
    monkeypatch.setattr(mushin_local, "_start_controller", start)
    ds = tasks.record_pid.run(
        seed=multirun([0, 1]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert (_sendings(wd), _launches(wd)) == ([], [])


def test_a_submission_that_raised_having_sent_unknown_jobs_stops_later_runs(
    tmp_path, monkeypatch, mushin_local
):
    """With submitit's own local executor, which keeps no account of what
    it started, a submission that raised may have sent jobs that nothing
    names: the sending record stays, `show` and `cancel` warn of it, and a
    later run is refused until it is deleted.

    Regression: none released; found by a model of the launch protocol
    (checked with TLC)."""
    from submitit.local import local

    wd = tmp_path / "s"
    start = local.start_controller
    started = []

    def start_one(*args, **kwargs):
        if started:
            raise OSError("cannot start another process")
        started.append(start(*args, **kwargs))
        return started[-1]

    local_executor = mushin_local._local_executor
    monkeypatch.setattr(mushin_local, "_local_executor", lambda: None)
    monkeypatch.setattr(local, "start_controller", start_one)
    with pytest.raises(OSError, match="cannot start another process"):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    started[0].wait(timeout=60)
    ((name,),) = [_sendings(wd)]
    assert _launches(wd) == []
    with pytest.warns(UserWarning, match=re.escape(name)) as shown:
        mushin.show(wd)
    assert "ps -ef | grep" in str(shown[0].message)
    with pytest.warns(UserWarning, match="cannot cancel the jobs of a run"):
        assert mushin.cancel(wd) == []
    monkeypatch.setattr(mushin_local, "_local_executor", local_executor)
    monkeypatch.setattr(local, "start_controller", start)
    with pytest.raises(RuntimeError, match=re.escape(name)) as refused:
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    assert "stopped while it sent jobs" in str(refused.value)
    (wd / "mushin_jobs" / name).unlink()
    ds = tasks.record_pid.run(
        seed=multirun([0, 1]), working_dir=str(wd), resume=True, **LOCAL
    )
    assert ds["v"].values.tolist() == [0.0, 1.0]


@pytest.mark.parametrize("fails", ["sweep-mode", "executor"])
def test_a_launch_that_raised_before_sending_leaves_no_record(
    tmp_path, monkeypatch, mushin_local, fails
):
    """What raises before the jobs are sent (the sweep dir's mode, the
    executor) has sent nothing: no sending record stays, and the run
    corrected goes ahead in the same dir.

    Regression: none released; found in review of the sending record."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    if fails == "sweep-mode":
        with pytest.raises(ValueError, match="invalid literal for int"):
            tasks.record_pid.run(overrides=["+hydra.sweep.mode=rwx"], **sweep)
    else:
        auto = submitit.AutoExecutor

        def refused(*args, **kwargs):
            raise RuntimeError("cannot make the executor")

        monkeypatch.setattr(submitit, "AutoExecutor", refused)
        with pytest.raises(RuntimeError, match="cannot make the executor"):
            tasks.record_pid.run(**sweep)
        monkeypatch.setattr(submitit, "AutoExecutor", auto)
    assert (_sendings(wd), _launches(wd), _markers(wd)) == ([], [], [])
    ds = tasks.record_pid.run(**sweep)
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert (_sendings(wd), _launches(wd), _markers(wd)) == ([], [], [])


def test_a_submission_interrupted_keeps_its_sending_record(
    tmp_path, monkeypatch, mushin_local
):
    """Ctrl-C while the jobs are sent: what was sent is not known, so the
    record stays, and the next run is refused."""
    wd = tmp_path / "s"
    submit = mushin_local.MushinLocalLauncher._submit

    def interrupted(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_submit", interrupted)
    with pytest.raises(KeyboardInterrupt):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    assert len(_sendings(wd)) == 1
    assert (_launches(wd), _markers(wd)) == ([], [])
    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_submit", submit)
    with pytest.raises(RuntimeError, match="stopped while it sent jobs"):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)


def test_wait_raising_after_waiting_removes_the_launch(
    tmp_path, monkeypatch, mushin_local
):
    wd = tmp_path / "s"
    seen = {}
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        seen["launches"] = _launches(wd)
        original(self, jobs, job_params)
        raise RuntimeError("after waiting")

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    with pytest.raises(RuntimeError, match="after waiting"):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    assert len(seen["launches"]) == 1
    assert _launches(wd) == []


def test_launch_kept_when_a_jobs_end_is_unknown(tmp_path, monkeypatch, mushin_local):
    """`_wait` raised, and submitit cannot tell that a job ended: it may
    still be queued, so its launch stays."""
    wd = tmp_path / "s"
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        original(self, jobs, job_params)
        raise RuntimeError("after waiting")

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    monkeypatch.setattr(mushin_local, "_ended", lambda job: False)
    with pytest.raises(RuntimeError, match="after waiting"):
        tasks.record_pid.run(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    assert len(_launches(wd)) == 1


def test_ctrl_c_leaves_the_launch(tmp_path, monkeypatch, mushin_local):
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1])
    held = []  # the jobs, for the teardown to cancel
    asked = []  # the jobs the launcher asked the scheduler about

    def wait(self, jobs, job_params):
        held.extend(jobs)
        raise KeyboardInterrupt

    def ended(job):
        asked.append(job)
        return True

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    monkeypatch.setattr(mushin_local, "_ended", ended)
    try:
        with pytest.raises(KeyboardInterrupt):
            tasks.record_pid.run(
                seed=multirun([0, 1]),
                working_dir=str(wd),
                overrides=[tasks.GATE],
                **_gated(),
            )
        # Interrupted, the driver asks the scheduler nothing more.
        assert len(_launches(wd)) == 1 and asked == []
        assert _show(wd) == {0: "queued", 1: "queued"}
        gate.touch()
        assert _until(lambda: _completed(wd / "0") and _completed(wd / "1"))
        # Each job's record is its launch's: the launch no longer counts.
        assert _show(wd) == {0: "completed", 1: "completed"}
    finally:
        gate.touch()
        for job in held:
            job.cancel(check=False)
        # Reaped (`done()` polls each process) before the jobs are dropped: a
        # job writes its record before its process exits, and a `Popen`
        # collected while its process runs warns (ResourceWarning).
        assert _until(lambda: all(job.done() for job in held))


def test_cancel_leaves_a_local_launch_to_its_host(tmp_path, monkeypatch, mushin_local):
    """`mushin.cancel` on the launch a driver killed mid-sweep leaves behind:
    a local job's id is a process id on the driver's host, never SLURM's, so
    it warns and asks no scheduler while the jobs live, and drops the launch
    once their processes have all exited."""
    import warnings

    from mushin import _jobs

    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1])
    held = []  # the jobs, for the teardown to cancel

    def wait(self, jobs, job_params):
        held.extend(jobs)
        raise KeyboardInterrupt

    def scheduler(*args, **kwargs):
        raise AssertionError(f"the scheduler was asked: {args!r}")

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    monkeypatch.setattr(_jobs, "_run", scheduler)
    monkeypatch.setattr(_jobs, "_which", scheduler)
    try:
        with pytest.raises(KeyboardInterrupt):
            tasks.record_pid.run(
                seed=multirun([0, 1]),
                working_dir=str(wd),
                overrides=[tasks.GATE],
                **_gated(),
            )
        (launch,) = _launches(wd)
        # Each job's controller's start, read at submission: theirs, as the
        # running processes still have it.
        (read,), _ = _jobs.read_launches(wd)
        starts = {int(cell.job_id): cell.start for cell in read.cells}
        assert None not in starts.values()
        assert starts == _jobs.starts_of(starts)
        with pytest.warns(UserWarning, match="process ids"):
            assert mushin.cancel(wd) == []
        assert _launches(wd) == [launch]
        assert _show(wd) == {0: "queued", 1: "queued"}
        gate.touch()
        # `done()` polls each job's process, which reaps it: an exited but
        # unreaped child still holds its pid.
        assert _until(lambda: all(job.done() for job in held))
        (read,), _ = _jobs.read_launches(wd)
        assert _jobs.ended_locally(read)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert mushin.cancel(wd) == []
        assert _launches(wd) == []
    finally:
        gate.touch()
        for job in held:
            job.cancel(check=False)


def _end_launched(wd: Path, held: list) -> None:
    """End a test's jobs: those it holds, and every process a launch file
    names that is still a child of this process (a pid that is not, the
    system may have given another process, and is left alone)."""
    import signal

    for job in held:
        job.cancel(check=False)
    for path in (wd / "mushin_jobs").glob("*.json"):
        for cell in json.loads(path.read_text())["cells"]:
            pid = int(cell["job_id"])
            try:
                if os.waitpid(pid, os.WNOHANG) == (0, 0):
                    os.kill(pid, signal.SIGKILL)
                    os.waitpid(pid, 0)
            except ChildProcessError:
                continue


def test_a_resume_is_refused_while_a_killed_drivers_jobs_run(
    tmp_path, monkeypatch, mushin_local
):
    """A driver killed mid-sweep leaves its jobs running. A resume is refused
    while they run; once they have ended, it reuses the cells they
    completed and runs again the one whose job died. That job's controller
    is a child of this process, never reaped (a zombie), and its cell's
    record still says `running`: only its process says it has ended."""
    from mushin import _jobs

    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1])
    monkeypatch.setenv("MUSHIN_TEST_DIE", "2")
    held = []  # the killed driver's jobs
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        if not held:  # the first driver is killed while it waits
            held.extend(jobs)
            raise KeyboardInterrupt
        return original(self, jobs, job_params)

    def refused() -> bool:
        try:
            _jobs.refuse_live_launches(wd)
        except ValueError:
            return True
        return False

    def pid(cell: str) -> float:
        return json.loads((wd / cell / "mushin_metrics.json").read_text())["pid"]

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    sweep = dict(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        overrides=[tasks.GATE],
        **_gated(),
    )
    try:
        with pytest.raises(KeyboardInterrupt):
            tasks.die_when_told.run(**sweep)
        (launch,) = _launches(wd)
        with pytest.raises(ValueError, match=re.escape(launch)):
            tasks.die_when_told.run(resume=True, **sweep)
        gate.touch()
        assert _until(lambda: not refused())
        assert _completed(wd / "0") and _completed(wd / "1")
        assert _status(wd / "2") == "running"
        pids = [pid("0"), pid("1")]
        monkeypatch.delenv("MUSHIN_TEST_DIE")
        ds = tasks.die_when_told.run(resume=True, **sweep)
        assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
        assert ds["pid"].values.tolist()[:2] == pids  # reused, not run again
        assert _launches(wd) == []  # the killed driver's file is retired
    finally:
        gate.touch()
        _end_launched(wd, held)


@pytest.mark.config_group("m345")
def test_launch_combos_match_records(
    tmp_path, monkeypatch, mushin_local, restore_config_group
):
    """A launch's combos are its cells' overrides as parsed, which match the
    records' but where a typed field converts the value."""
    from hydra.core.config_store import ConfigStore

    from mushin._sweep_io import combo_key

    ConfigStore.instance().store(group="m345", name="small", node={"width": 4})
    wd = tmp_path / "s"
    seen = []
    original = mushin_local.MushinLocalLauncher._wait

    def wait(self, jobs, job_params):
        seen.extend(
            json.loads(p.read_text()) for p in (wd / "mushin_jobs").glob("*.json")
        )
        return original(self, jobs, job_params)

    monkeypatch.setattr(mushin_local.MushinLocalLauncher, "_wait", wait)
    tasks.Combos(tasks.CombosConfig).run(
        seed=multirun([0, 1]),
        lr=multirun([1]),  # a float field given an int
        n=multirun([3]),
        x=multirun([0.5]),
        name=multirun(["a b"]),
        flag=multirun([True]),
        xs=multirun([[1, 2]]),
        **{"opt.beta": multirun([0.9])},
        m345=multirun(["small"]),
        working_dir=str(wd),
        **LOCAL,
    )
    (launch,) = seen
    assert [cell["num"] for cell in launch["cells"]] == [0, 1]
    for cell in launch["cells"]:
        record = json.loads(
            (wd / str(cell["num"]) / "mushin_cell_status.json").read_text()
        )
        submitted, recorded = cell["combo"], record["combo"]
        assert submitted.pop("lr") == 1 and recorded.pop("lr") == 1.0
        assert submitted == recorded
        assert recorded["xs"] == "[1, 2]" and recorded["m345"] == "small"
        # The typed float keys apart: `show` matches such a cell by its job.
        assert combo_key({**submitted, "lr": 1}) != combo_key({**recorded, "lr": 1.0})


# Submit and return (`wait=False`), then collect once the jobs have ended
# (#345). The jobs of a detached run are left running by design; the `left`
# fixture ends any a test leaves.


@pytest.fixture
def left():
    """``(working_dir, job id)`` of the jobs a test's detached runs left:
    those still running at teardown are ended. A child of this process (the
    test drove the run) is killed and reaped; another (a driver subprocess
    submitted it) only while its command line is submitit's controller on
    the sweep's folder, as the system may have given its pid to another
    process."""
    import contextlib
    import signal

    from mushin import _jobs

    jobs: list[tuple[Path, str]] = []
    yield jobs
    for wd, job_id in jobs:
        pid = int(job_id)
        try:
            if os.waitpid(pid, os.WNOHANG) == (0, 0):
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
            continue
        except ChildProcessError:
            pass
        state, command, _ = (_jobs._processes([pid]) or {}).get(pid, ("Z", "", None))
        # A command that cannot be read yet (None) is no proof of ours.
        if not state.startswith("Z") and _jobs._runs_controller(
            command or "", str(wd / ".submitit")
        ):
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
    # The launcher holds the `Popen` of each job a detached launch started
    # here, and polls them only at the next such launch. Until then each
    # one's return code is unset, whether its process was reaped above or
    # waits as a zombie (a collect does not reap it), and dropped at the
    # worker's exit it would warn that its process "is still running" (a
    # ResourceWarning). Polled as the launcher polls them, each is reaped.
    launcher = sys.modules.get("hydra_plugins.mushin_submitit.launcher")
    held = getattr(launcher, "_HELD", None)
    if held is not None:
        held[:] = [p for p in held if p.poll() is None]


def _detach(sweep, wd: Path, left: list, **run):
    """``sweep.run(wait=False, ...)`` into ``wd``: its summary, its jobs
    noted for the teardown."""
    summary = sweep.run(working_dir=str(wd), wait=False, **run)
    assert isinstance(summary, dict)  # not a dataset: nothing was waited on
    left.extend((wd, job_id) for job_id in summary["job_ids"])
    return summary


def _collect(collect, seconds=60):
    """``collect()`` once the jobs have ended: until then it raises, having
    written nothing."""
    import time

    deadline = time.monotonic() + seconds
    while True:
        try:
            return collect()
        except RuntimeError as exc:
            if "not ended" not in str(exc) or time.monotonic() > deadline:
                raise
        time.sleep(0.1)


def test_wait_false_returns_while_the_jobs_wait(tmp_path, monkeypatch, left):
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1, 2])
    summary = _detach(
        tasks.record_pid,
        wd,
        left,
        seed=multirun([0, 1, 2]),
        overrides=[tasks.GATE],
        **_gated(),
    )
    (launch,) = _launches(wd)
    # Removed once the launch file named the jobs.
    assert _sendings(wd) == []
    cells = json.loads((wd / "mushin_jobs" / launch).read_text())["cells"]
    assert summary == {
        "working_dir": str(wd.resolve()),
        "run_id": launch.split(".")[0],
        "submitted": 3,
        "job_ids": [cell["job_id"] for cell in cells],
    }
    assert _show(wd) == {0: "queued", 1: "queued", 2: "queued"}
    progress = mushin.show(wd).progress
    assert (progress.run_id, progress.cells, progress.queued) == (
        summary["run_id"],
        3,
        3,
    )
    assert (progress.done, progress.finished) == (0, False)
    # The launcher holds the jobs' processes; a collect, whose Hydra state
    # swap runs the plugin scan again (re-executing the module), keeps them.
    launcher = sys.modules["hydra_plugins.mushin_submitit.launcher"]
    held = list(launcher._HELD)
    assert len(held) >= 3
    wf = tasks.record_pid.workflow
    assert not wf.is_complete
    with pytest.raises(RuntimeError, match=r"mushin\.collect"):
        wf.to_xarray()
    with pytest.raises(RuntimeError, match="3 of 3 jobs"):
        mushin.collect(wd)
    assert _launches(wd) == [launch]
    assert not (wd / "mushin_sweep_manifest.json").exists()
    gate.touch()
    ds = _collect(wf.collect).to_xarray()
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    assert os.getpid() not in ds["pid"].values.tolist()  # each ran as a job
    assert all(any(p is q for q in launcher._HELD) for p in held)
    assert wf.is_complete and _launches(wd) == []
    assert (wd / "mushin_sweep_manifest.json").is_file()
    # The collect wrote the run's manifest: its progress has finished.
    progress = mushin.show(wd).progress
    assert (progress.completed, progress.queued, progress.finished) == (3, 0, True)
    # Collected: a second collect reloads, to the same dataset.
    again = mushin.collect(wd)
    for name in ("v", "pid"):
        np.testing.assert_array_equal(again[name].values, ds[name].values)


def _masked(value, wd: Path) -> str:
    """``value``'s text without what differs between two runs of one sweep:
    the sweep dir, a job's state, and a job's id where the messages put one,
    whatever its length (a local job's is its PID, which can have 3 digits):
    after "submitit job ", and as submitit's `%j` in the job's log folder and
    file names (`.submitit/<id>/<id>_<task>_log.err`). Other numbers stay."""
    value = str(value).replace(str(wd.resolve()), "<wd>").replace(str(wd), "<wd>")
    value = re.sub(r"\(state: [^)]*\)", "(state: ...)", value)
    value = re.sub(r"(submitit job )[^\s;,)']+", r"\1<id>", value)
    value = re.sub(r"(\.submitit[\\/]+)[^\\/\s']+", r"\1<id>", value)
    return re.sub(r"([\\/])[^\\/\s']+(_\d+_log\.(?:err|out))", r"\1<id>\2", value)


@pytest.mark.parametrize("job_id", ["987", "12345", "4194304"])
def test_a_jobs_id_is_masked_whatever_its_length(tmp_path, job_id):
    """Two runs compare equal whatever ids their jobs got: a local job's id
    is its PID, which can have 3 digits (masking 4 or more digits left it in,
    so the comparison failed on such a PID). Numbers that are not ids stay."""
    wd = tmp_path / "s"
    log = wd / ".submitit" / job_id / f"{job_id}_0_log.err"
    message = (
        f"UncompletedJobError('submitit job {job_id} gave no result "
        f"(state: FINISHED); its log: {log}') for cell #3 after 1200 s"
    )
    assert _masked(message, wd) == (
        "UncompletedJobError('submitit job <id> gave no result (state: ...); "
        "its log: <wd>/.submitit/<id>/<id>_0_log.err') for cell #3 after 1200 s"
    )


def _comparable(wd: Path, wf, ds) -> dict:
    """What a run leaves on disk and reports, without what differs between
    two runs of one sweep: run and job ids, paths, times (the provenance
    attr is each run's own), and a dead local job's state, which is
    `FINISHED` to the driver that held its process and `NO PROCESS AND NO
    RESULT` to a collect. Values by their repr, as a NaN equals no NaN."""

    def text(value):
        return _masked(value, wd)

    records, errors = {}, []
    for cell in sorted(p for p in wd.iterdir() if p.is_dir()):
        status = cell / "mushin_cell_status.json"
        if status.is_file():
            record = json.loads(status.read_text())
            for key in ("run_id", "job_id", "submitit", "budget_id"):
                record.pop(key, None)
            records[cell.name] = record
        if (cell / "mushin_error.txt").is_file():
            errors.append(cell.name)
    manifest = json.loads((wd / "mushin_sweep_manifest.json").read_text())
    return {
        "records": records,
        "error files": errors,
        "manifest": {
            key: {k: text(v) if k == "error" else v for k, v in cell.items()}
            for key, cell in manifest["cells"].items()
        },
        "failures": sorted(
            (f["combo"], text(f["exception"]), Path(f["working_dir"]).name)
            for f in wf.failures
        ),
        "skipped": sorted(
            (s["combo"], Path(s["working_dir"]).name) for s in wf.skipped
        ),
        "complete": wf.is_complete,
        "lineage": (manifest.get("notes"), manifest.get("tags"), wf.notes, wf.tags),
        "coords": {name: repr(ds[name].values.tolist()) for name in ds.coords},
        "values": {name: repr(ds[name].values.tolist()) for name in ds.data_vars},
        "attrs": {k: text(v) for k, v in ds.attrs.items() if k != "provenance"},
    }


# Two cells per job (#348), for `_steps`' "groups" cases.
_PAIRS = {"timeout_min": 1, "cells_per_job": 2}


def _steps(case: str) -> list:
    """``case``'s runs, ``(sweep, run() keywords, environment)``; each but
    the last is waited on."""
    if case == "fates":
        return [
            # An earlier sweep over another grid, whose cells the next
            # sweep's dirs hold: one of them a dir its job dies before
            # starting in.
            (tasks.fates, dict(seed=multirun([5, 6, 7, 8, 9])), {}),
            (
                tasks.fates,
                dict(seed=multirun([0, 1, 2, 3]), overrides=[tasks.DIE_BEFORE_START]),
                {"MUSHIN_TEST_DIE": "2", "MUSHIN_TEST_DIE_BEFORE_START": "3"},
            ),
        ]
    if case == "sample":
        return [(tasks.fates, dict(seed=multirun([0, 2, 4, 6]), sample=2), {})]
    if case == "resume":
        return [
            # The resume, passing none, keeps the first run's notes and tags.
            (
                tasks.fates,
                dict(seed=multirun([0, 1, 2, 3]), notes="first", tags=["a"]),
                {"MUSHIN_TEST_DIE": "2"},
            ),
            (tasks.fates, dict(seed=multirun([0, 1, 2, 3]), resume=True), {}),
        ]
    if case == "interpolated":
        # `x` resolves in each job to its job number (#386); seed 1 dies.
        return [
            (
                tasks.die_when_told_over_x,
                dict(x=multirun(["${hydra:job.num}"]), seed=multirun([0, 1])),
                {"MUSHIN_TEST_DIE": "1"},
            )
        ]
    if case == "several-tasks":
        config = {"timeout_min": 1, "tasks_per_node": 2}
        return [
            (
                tasks.second_task_dies,
                dict(seed=multirun([0, 1]), launcher_config=config),
                {},
            )
        ]
    if case == "groups":
        # Two cells per job (#348): seed 1 raises in the first job, the
        # second dies at seed 3 once seed 2 has finished, and seed 4 has a
        # job of its own.
        return [
            (
                tasks.fates,
                dict(seed=multirun([0, 1, 2, 3, 4]), launcher_config=_PAIRS),
                {"MUSHIN_TEST_DIE": "3"},
            )
        ]
    if case == "groups-resume":
        # The resume reuses cells 0, 2 and 4 in the driver and sends 1 and
        # 3 to one job: settled cells and a job of two in one launch.
        sweep = dict(seed=multirun([0, 1, 2, 3, 4]), launcher_config=_PAIRS)
        return [
            (tasks.fates, sweep, {"MUSHIN_TEST_DIE": "3"}),
            (tasks.fates, {**sweep, "resume": True}, {}),
        ]
    assert case == "unsaved-result"
    return [(tasks.unsaved_result, dict(seed=multirun([0, 1])), {})]


def test_collect_takes_no_metrics_file_a_settled_cells_record_did_not_write(
    tmp_path, left
):
    """A detached resume whose driver settled the cells it reused (writing
    each one's metrics file and record), one of whose metrics files is
    replaced before the collect: that file is not the cell's result
    (`metrics_not_recorded`), so the collect fails the cell, saying why,
    as a reload of the sweep takes it, and gives the other cells theirs.

    Regression: unreleased (E5): collect read whatever metrics file was in
    a settled cell's dir as its result."""
    import warnings

    from mushin._sweep_io import METRICS_FILE

    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 2, 3]), on_error="nan", **LOCAL)
    tasks.fates.run(working_dir=str(wd), **{**sweep, "seed": multirun([0, 2])})
    summary = _detach(tasks.fates, wd, left, resume=True, **sweep)
    assert summary["submitted"] == 1  # seeds 0 and 2 settled in the driver
    other = wd / "0" / "other.json"
    other.write_text(json.dumps({"v": 7.0}, indent=2), encoding="utf-8")
    os.replace(other, wd / "0" / METRICS_FILE)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the failed cell warns
        wf = _collect(lambda: MultiRunMetricsWorkflow().collect(wd))
    values = wf.to_xarray()["v"].values.tolist()
    assert np.isnan(values[0]) and values[1:] == [2.0, 3.0], values
    (failure,) = wf.failures
    assert failure["combo"] == "seed=0"
    assert "is not the one the record wrote" in failure["exception"], failure


@pytest.mark.parametrize(
    "case",
    [
        "fates",
        "sample",
        "resume",
        "interpolated",
        "several-tasks",
        "unsaved-result",
        "groups",
        "groups-resume",
    ],
)
def test_wait_false_then_collect_matches_a_waited_run(
    tmp_path, monkeypatch, left, case
):
    """Collect replays the waited run's own wait, so a sweep submitted with
    `wait=False` and collected leaves the records, files, manifest and
    dataset a waited run of it leaves: cells completed, raised, dead while
    running, dead before starting in an earlier sweep's dir, left out by
    `sample=`, reused by a resume, a job of two tasks one of which dies,
    and jobs of two cells (`cells_per_job`, #348), one of which dies after
    its first cell, alone and beside cells a resume reuses. Each run is
    driven from this process, as in a notebook, so a dead job's process is
    this process's unreaped child."""
    import warnings

    from submitit.core import core

    # Both wait for a dead job's result file; shortened, for both alike.
    monkeypatch.setattr(core.Job, "_results_timeout_s", 2)
    seen = {}
    for name in ("waited", "detached"):
        wd = tmp_path / name
        steps = _steps(case)
        for i, (sweep, kwargs, env) in enumerate(steps):
            run = {**LOCAL, "on_error": "nan", **kwargs}
            with monkeypatch.context() as m, warnings.catch_warnings():
                warnings.simplefilter("ignore")  # failed and skipped cells warn
                for key, value in env.items():
                    m.setenv(key, value)
                if name == "detached" and i == len(steps) - 1:
                    summary = _detach(sweep, wd, left, **run)
                    if case.startswith("groups"):
                        # Fewer jobs than cells: the cells were grouped.
                        assert len(summary["job_ids"]) < summary["submitted"]
                    if case == "groups-resume":
                        # Cells 0, 2 and 4 settled in the driver.
                        assert summary["submitted"] == 2
                    wf = _collect(lambda wd=wd: MultiRunMetricsWorkflow().collect(wd))
                    if case == "groups":
                        # The verdicts first, so two runs gone wrong alike
                        # cannot pass: seed 1 raised, the second job died
                        # at seed 3 and kept seed 2.
                        assert [_status(wd / n) for n in "01234"] == [
                            "completed",
                            "failed",
                            "completed",
                            "failed",
                            "completed",
                        ]
                else:
                    sweep.run(working_dir=str(wd), **run)
                    wf = sweep.workflow
                ds = wf.to_xarray()
        seen[name] = _comparable(wd, wf, ds)
    for key, waited in seen["waited"].items():
        assert seen["detached"][key] == waited, key
    assert _launches(tmp_path / "detached") == []


_DRIVER = """\
import json, sys
import _submitit_tasks as tasks
from mushin import multirun
summary = tasks.die_on_two.run(
    seed=multirun([0, 1, 2]), working_dir=sys.argv[1], on_error="nan", wait=False,
    launcher="submitit_local", launcher_config={"timeout_min": 1},
)
print(json.dumps(summary))
"""


def test_a_driver_that_exits_leaves_its_jobs_to_collect(tmp_path, left):
    """The case `wait=False` is for: the driver submits, returns and exits,
    its jobs run on, and a later process collects them."""
    import subprocess

    wd = tmp_path / "s"
    out = subprocess.run(
        [sys.executable, "-c", _DRIVER, str(wd)],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=120,
    )
    summary = json.loads(out.stdout.strip().splitlines()[-1])
    left.extend((wd, job_id) for job_id in summary["job_ids"])
    assert summary["submitted"] == 3
    with pytest.warns(UserWarning, match=r"failed: \['seed=2'\]"):
        ds = _collect(lambda: mushin.collect(wd))
    v = ds["v"].values
    assert v[0] == 0.0 and v[1] == 1.0 and np.isnan(v[2])
    assert _status(wd / "2") == "failed" and _launches(wd) == []


def test_collect_under_raise_raises_the_cells_own_error(tmp_path, left):
    """As a waited run raises it: once every cell is recorded, with no
    manifest. The launch is done with, so a second collect reloads. The
    workflow collected on keeps nothing of the run it held before."""
    first, wd = tmp_path / "first", tmp_path / "s"
    wf = tasks.fail_on_one.workflow_cls()
    wf.run(seed=multirun([0, 2]), working_dir=str(first), **LOCAL)
    _detach(tasks.fail_on_one, wd, left, seed=multirun([0, 1, 2]), **LOCAL)
    with pytest.raises(RuntimeError, match="boom"):
        _collect(lambda: wf.collect(wd))
    assert [_status(wd / n) for n in "012"] == ["completed", "failed", "completed"]
    assert not (wd / "mushin_sweep_manifest.json").exists()
    assert _launches(wd) == []
    assert wf.jobs == [] and wf.multirun_working_dirs is None
    ds = mushin.collect(wd)
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1]) and v[2] == 2.0


@pytest.mark.parametrize("batches", [1, 2])
def test_collect_under_raise_finishes_a_run_with_a_dead_job(tmp_path, left, batches):
    """A job that ended without a result, under the default
    `on_error="raise"`: collect records every cell (each batch's, when
    `max_batch_size` split the launch), forgets the launches and raises the
    dead cell's error once, as for a task that raised; the next collect
    reloads. Reading the dead return's value raised Hydra's copy of that
    error before any of it, so every collect waited and raised again."""
    wd = tmp_path / "s"
    # The dead seed is in the first batch, so a later one is still to record.
    _detach(
        tasks.die_on_two,
        wd,
        left,
        seed=multirun([2, 0, 1, 3]),
        overrides=[f"hydra.sweeper.max_batch_size={4 // batches}"],
        **LOCAL,
    )
    assert len(_launches(wd)) == batches
    with pytest.raises(submitit.core.utils.UncompletedJobError):
        _collect(lambda: mushin.collect(wd))
    statuses = ["failed", "completed", "completed", "completed"]
    assert [_status(wd / n) for n in "0123"] == statuses
    assert _launches(wd) == []
    ds = mushin.collect(wd)
    v = ds["v"].sel(seed=[0, 1, 3]).values.tolist()
    assert v == [0.0, 1.0, 3.0] and np.isnan(ds["v"].sel(seed=2).item())


def test_a_detached_run_drops_what_the_workflow_held_before(tmp_path, left):
    """A workflow that ran a sweep and then submits another with
    `wait=False` keeps nothing of the first: not its jobs, failures or
    manifest (whose notes it read)."""
    first, wd = tmp_path / "first", tmp_path / "s"
    wf = tasks.fail_on_one.workflow_cls()
    with pytest.warns(UserWarning, match="failed"):
        wf.run(
            seed=multirun([0, 1]),
            working_dir=str(first),
            on_error="nan",
            notes="first",
            **LOCAL,
        )
    summary = wf.run(seed=multirun([0, 2]), working_dir=str(wd), wait=False, **LOCAL)
    left.extend((wd, job_id) for job_id in summary["job_ids"])
    assert wf.jobs == [] and wf.failures == [] and wf.notes is None
    assert not wf.is_complete
    ds = _collect(wf.collect).to_xarray()
    assert ds["v"].values.tolist() == [0.0, 2.0] and wf.is_complete


def test_collect_on_a_reused_workflow_reads_only_its_run(tmp_path, left):
    first, wd = tmp_path / "first", tmp_path / "s"
    wf = tasks.record_pid.workflow_cls()
    wf.run(seed=multirun([0, 1, 2]), working_dir=str(first), **LOCAL)
    _detach(tasks.record_pid, wd, left, seed=multirun([5, 6]), **LOCAL)
    ds = _collect(lambda: wf.collect(wd)).to_xarray()
    assert ds["seed"].values.tolist() == [5, 6]
    assert ds["v"].values.tolist() == [5.0, 6.0]
    assert wf.working_dir == wd.resolve()


def test_wait_false_keeps_the_budget_start_until_collect(tmp_path, left):
    """The jobs read the run's budget start from its file: it stays until
    collect, as it stays while a driver waits."""
    wd = tmp_path / "s"
    _detach(
        tasks.record_pid,
        wd,
        left,
        seed=multirun([0, 1]),
        max_total_seconds=600,
        **LOCAL,
    )
    assert _until(lambda: _completed(wd / "0") and _completed(wd / "1"))
    (start,) = wd.glob(".mushin_budget_start.*")
    _collect(lambda: mushin.collect(wd))
    assert not start.exists()


def test_wait_false_with_nothing_to_submit_finishes_at_once(tmp_path):
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), working_dir=str(wd), **LOCAL)
    first = tasks.record_pid.run(**sweep)
    (wd / "mushin_sweep_manifest.json").unlink()
    summary = tasks.record_pid.run(resume=True, wait=False, **sweep)
    assert summary["submitted"] == 0 and summary["job_ids"] == []
    wf = tasks.record_pid.workflow
    assert wf.is_complete and (wd / "mushin_sweep_manifest.json").is_file()
    assert wf.to_xarray()["pid"].values.tolist() == first["pid"].values.tolist()
    assert _launches(wd) == []


def test_a_batch_that_needed_no_job_is_collected(tmp_path, left):
    """With `max_batch_size`, every batch is submitted at once. A batch whose
    cells all need no job (here, left out by `sample=`) is recorded for
    collect too, since a later batch's jobs are left running."""
    import random

    wd = tmp_path / "s"
    # The cell `sample=1` keeps of four: its batch of two is submitted, the
    # other batch needs no job.
    (kept,) = random.Random("4:1:0").sample(range(4), 1)
    _detach(
        tasks.record_pid,
        wd,
        left,
        seed=multirun([0, 1, 2, 3]),
        sample=1,
        overrides=["hydra.sweeper.max_batch_size=2"],
        **LOCAL,
    )
    assert len(_launches(wd)) == 2
    with pytest.warns(UserWarning, match="not run"):
        wf = _collect(lambda: MultiRunMetricsWorkflow().collect(wd))
    v = wf.to_xarray()["v"].values
    assert [i for i in range(4) if not np.isnan(v[i])] == [kept]
    assert len(wf.skipped) == 3 and _launches(wd) == []


def test_a_slurm_launch_is_collected_through_sacct(tmp_path, monkeypatch, left):
    """A SLURM job's end is read from sacct, through submitit's own reader:
    local jobs stand in, their launch file relabeled, and sacct is faked to
    say the dead one ran out of memory."""
    from submitit.slurm import slurm

    from mushin import _jobs

    monkeypatch.setattr(slurm.SlurmJob, "watcher", slurm.SlurmInfoWatcher(delay_s=600))
    wd = tmp_path / "s"
    summary = _detach(
        tasks.die_on_two, wd, left, seed=multirun([0, 1, 2]), on_error="nan", **LOCAL
    )
    (launch,), _ = _jobs.read_launches(wd)
    assert _until(lambda: _jobs.ended_locally(launch))
    data = json.loads(launch.path.read_text())
    data["executor"] = "slurm"
    launch.path.write_text(json.dumps(data))
    ids = summary["job_ids"]
    states = dict(zip(ids, ["COMPLETED", "COMPLETED", "OUT_OF_MEMORY"], strict=True))
    out = "JobID|State|NodeList\n" + "".join(f"{j}|{s}|n1\n" for j, s in states.items())
    monkeypatch.setattr(
        slurm.SlurmInfoWatcher,
        "_make_command",
        lambda self: [sys.executable, "-c", f"import sys; sys.stdout.write({out!r})"],
    )
    with pytest.warns(UserWarning, match=r"failed: \['seed=2'\]"):
        wf = MultiRunMetricsWorkflow().collect(wd)
    (failure,) = wf.failures
    assert "(state: OUT_OF_MEMORY)" in failure["exception"]
    assert wf.to_xarray()["v"].values.tolist()[:2] == [0.0, 1.0]


def test_dead_jobs_cost_collect_one_shared_wait(tmp_path, left):
    """submitit waits for each dead job's result file in turn (15 s each);
    collect waits once for them all, then reads each at once."""
    import inspect
    import time

    from submitit.core import core

    from mushin import _jobs

    # The seam collect sets on each job it rebuilds.
    assert core.Job._results_timeout_s == 15
    assert "_results_timeout_s" in inspect.getsource(core.Job._get_outcome_and_result)
    wd = tmp_path / "s"
    _detach(
        tasks.always_dies, wd, left, seed=multirun([0, 1, 2]), on_error="nan", **LOCAL
    )
    (launch,), _ = _jobs.read_launches(wd)
    assert _until(lambda: _jobs.ended_locally(launch))
    start = time.monotonic()
    with pytest.warns(UserWarning, match="3 run"):
        mushin.collect(wd)
    assert time.monotonic() - start < 30  # one wait of 15 s, not three


def test_dead_jobs_cost_a_waited_run_one_shared_wait(tmp_path, monkeypatch):
    """A waited run read each job's result in turn, and submitit waits for a
    dead job's result file before it gives up, so a sweep whose jobs were
    all killed sat one such wait per job once they had ended. The run waits
    for their files together, and submitit itself waits for none."""
    import time

    from submitit.core import core

    monkeypatch.setattr(core.Job, "_results_timeout_s", 20)
    read_with = []
    read = core.Job._get_outcome_and_result

    def spy(self):
        read_with.append(self._results_timeout_s)
        return read(self)

    monkeypatch.setattr(core.Job, "_get_outcome_and_result", spy)
    start = time.monotonic()
    with pytest.warns(UserWarning, match="3 run"):
        tasks.always_dies.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(tmp_path / "s"),
            on_error="nan",
            **LOCAL,
        )
    took = time.monotonic() - start
    assert read_with == [0, 0, 0]
    # Waited in turn, the three files took at least 60 s; the bound leaves
    # the jobs' start and the run's own work 30 s on a loaded runner.
    assert took < 50, took


class _DeadJob:
    """Stands in for an ended submitit job whose result file never came."""

    def __init__(self, folder: Path, timeout: float) -> None:
        self.paths = type(
            "Paths", (), {"folder": folder, "result_pickle": folder / "none.pkl"}
        )()
        self._sub_jobs = []
        self._results_timeout_s = timeout

    def wait(self) -> None:
        pass

    def done(self) -> bool:
        return True


def test_dead_jobs_files_are_waited_for_together(tmp_path):
    """Each dead job's wait counts from when the driver first saw it ended,
    noted while it waited for another's file, so three such waits of 1 s
    end together, not 3 s later; each job then reads its result at once."""
    import time

    from hydra_plugins.mushin_submitit import launcher

    jobs = [_DeadJob(tmp_path, 1) for _ in range(3)]
    seen: dict = {}
    start = time.monotonic()
    for job in jobs:
        launcher._await_files(job, jobs, seen)
    assert time.monotonic() - start < 2.5
    assert [job._results_timeout_s for job in jobs] == [0, 0, 0]


def test_a_folder_that_cannot_be_refreshed_doubles_the_wait(tmp_path):
    """submitit doubles its wait for a result file when it cannot refresh
    the folder's view (chmod refused: another user owns it); so does the
    shared wait."""
    from hydra_plugins.mushin_submitit import launcher

    class Refuses(type(tmp_path)):
        def chmod(self, mode, **kwargs):
            raise PermissionError(mode)

    assert launcher._file_wait([_DeadJob(tmp_path, 15)]) == 15
    assert launcher._file_wait([_DeadJob(Refuses(tmp_path), 15)]) == 30


def test_a_detached_runs_jobs_refuse_the_next_run(tmp_path, monkeypatch, left):
    """A run into the dir while the detached run's jobs wait is refused
    (two drivers would write the same cells), and says to collect."""
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1])
    sweep = dict(seed=multirun([0, 1]), overrides=[tasks.GATE], **_gated())
    _detach(tasks.record_pid, wd, left, **sweep)
    with pytest.raises(ValueError, match=r"mushin\.collect"):
        tasks.record_pid.run(working_dir=str(wd), resume=True, **sweep)
    gate.touch()
    ds = _collect(lambda: mushin.collect(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0]


def test_a_detached_cell_whose_job_died_before_starting_is_queued_until_collected(
    tmp_path, monkeypatch, left
):
    """A run submitted with ``wait=False`` leaves its launch for collect,
    which records the end of a job that died before its cell began: until
    then `show` lists that cell queued, as for a SLURM job, though every
    job's process has exited.

    Regression: none released; found in review: `show` took the launch for
    a killed driver's once its processes had exited, so the cell dropped
    out of the view until collected."""
    import warnings

    wd = tmp_path / "s"
    monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
    _detach(
        tasks.die_when_told,
        wd,
        left,
        seed=multirun([0, 1, 2]),
        on_error="nan",
        overrides=[tasks.DIE_BEFORE_START],
        **LOCAL,
    )
    _ended(wd)
    assert _until(lambda: _completed(wd / "0") and _completed(wd / "2"))
    assert _show(wd) == {0: "completed", 1: "queued", 2: "completed"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the dead cell's failure
        ds = _collect(lambda: mushin.collect(wd))
    assert np.isnan(ds["v"].values[1])
    assert _show(wd) == {0: "completed", 1: "failed", 2: "completed"}
    assert _launches(wd) == []


def _tree(root: Path) -> dict:
    """Every file under ``root``, by its content."""
    return {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


def _attempt(collect):
    """The error ``collect()`` raised, or None; its warnings dropped."""
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            collect()
    except Exception as exc:  # noqa: BLE001 - the test asserts on it
        return exc
    return None


def _ended(wd: Path):
    """The one launch of ``wd``, once its jobs have ended."""
    from mushin import _jobs

    (launch,), _ = _jobs.read_launches(wd)
    assert _until(lambda: _jobs.ended_locally(launch), 60)
    return launch


@pytest.fixture
def jobs_only(tmp_path, monkeypatch):
    """A folder holding `_mushin_jobs_only` (`tasks.raises_a_jobs_only_type`),
    on the jobs' PYTHONPATH and not on this process's sys.path."""
    folder = tmp_path / "jobs_only"
    folder.mkdir()
    (folder / "_mushin_jobs_only.py").write_text(
        "class Diverged(Exception):\n    pass\n", encoding="utf-8"
    )
    path = [str(folder), os.environ.get("PYTHONPATH", "")]
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in path if p))
    yield folder
    # A test that imported it must not leave it to the next test this
    # worker runs, which would then load the results it means not to.
    sys.modules.pop("_mushin_jobs_only", None)


# Jobs of two tasks: their cells' completed records cannot stand for a
# result `_wait` could not read, so a misread result would fail them.
_TWO_TASKS = dict(
    launcher="submitit_local", launcher_config={"timeout_min": 1, "tasks_per_node": 2}
)


def test_collect_where_a_result_cannot_be_loaded_writes_nothing(
    tmp_path, jobs_only, left
):
    """A result this process cannot unpickle (the error it holds has a type
    from a module only the jobs import) stops collect before it records a
    cell. Read as a job that gave no result, it rewrote the completed cells
    of a job of several tasks as failed, deleted their metrics files and
    cache entries, and removed the launch files, so the run could not be
    collected again (review of #414)."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1]), on_error="nan", cache_dir=str(tmp_path / "c"))
    _detach(tasks.raises_a_jobs_only_type, wd, left, **sweep, **_TWO_TASKS)
    launch = _ended(wd)
    assert [_status(wd / n) for n in "01"] == ["completed", "completed"]
    before = _tree(tmp_path)
    error = _attempt(lambda: mushin.collect(wd))
    # Records, metrics files, cache entries and launch files as they were.
    assert _tree(tmp_path) == before
    assert _launches(wd) == [launch.path.name]
    assert isinstance(error, RuntimeError), error
    message = str(error)
    # The second task's: the first's loads.
    assert f"{launch.cells[0].job_id}_1_result.pkl" in message
    assert "ModuleNotFoundError" in message and "_mushin_jobs_only" in message


def test_a_result_collect_could_not_load_is_collected_where_it_loads(
    tmp_path, monkeypatch, jobs_only, left
):
    """Once collect runs where the jobs' result types import, it gets what
    a waited run gets: the failed collect before it changed nothing."""
    wd, waited = tmp_path / "s", tmp_path / "waited"
    sweep = dict(seed=multirun([0, 1]), on_error="nan", **_TWO_TASKS)
    _detach(tasks.raises_a_jobs_only_type, wd, left, **sweep)
    _ended(wd)
    first = _attempt(lambda: mushin.collect(wd))
    monkeypatch.syspath_prepend(str(jobs_only))
    with pytest.warns(UserWarning, match=r"failed: \['seed=0'\]"):
        wf = MultiRunMetricsWorkflow().collect(wd)
    collected = _comparable(wd, wf, wf.to_xarray())
    with pytest.warns(UserWarning, match=r"failed: \['seed=0'\]"):
        ds = tasks.raises_a_jobs_only_type.run(working_dir=str(waited), **sweep)
    wf = tasks.raises_a_jobs_only_type.workflow
    assert collected == _comparable(waited, wf, ds)
    # Seed 0 failed with the second task's own error, not as a job that
    # gave no result; seed 1 kept its value.
    v = ds["v"].values
    assert np.isnan(v[0]) and v[1] == 1.0
    (failure,) = wf.failures
    assert "Diverged" in failure["exception"], failure
    assert isinstance(first, RuntimeError), first


@pytest.mark.parametrize(
    "shape",
    [
        "copied",
        "copied, its launch file naming the copy's jobs' files",
        "moved",
        "relative working_dir, its launch file from before sweep_dir, collected "
        "from another dir",
    ],
)
def test_collect_writes_only_into_the_dir_the_run_was_submitted_in(
    tmp_path, monkeypatch, left, shape
):
    """A run's launch file names its jobs' folder and the dir their cells
    are in, so a copy or a move of a sweep dir would read the jobs of one
    dir and record cells in another. So would a relative `working_dir`
    collected from another dir, from a launch file written before it named
    that dir: its jobs' submission names the dir as `run()` was given it.
    Collect refuses such a run before it writes anything (review of #414).
    The copy's name begins with the original's, so a check by text prefix
    would let it through."""
    orig, given = tmp_path / "sweep-orig", tmp_path / "sweep"
    sweep = dict(seed=multirun([0, 1, 2]), on_error="nan", **LOCAL)
    if shape.startswith("relative"):
        (tmp_path / "a").mkdir()
        (tmp_path / "b").mkdir()
        monkeypatch.chdir(tmp_path / "a")
        orig = given = tmp_path / "a" / "sweep"
        summary = tasks.die_on_two.run(working_dir="sweep", wait=False, **sweep)
        left.extend((orig, job_id) for job_id in summary["job_ids"])
    else:
        _detach(tasks.die_on_two, orig, left, **sweep)
    launch = _ended(orig)
    if shape == "moved":
        orig.rename(given)
    elif shape.startswith("copied"):
        import shutil

        shutil.copytree(orig, given, symlinks=True)
    if shape.startswith("copied, "):
        # The copy's jobs' files are the copy's own: only the dir its cells
        # are in is the original's.
        path = given / "mushin_jobs" / launch.path.name
        data = json.loads(path.read_text(encoding="utf-8"))
        for key in ("folder", "submitit_folder"):
            data[key] = data[key].replace(str(orig), str(given))
        path.write_text(json.dumps(data), encoding="utf-8")
    if shape.startswith("relative"):
        # As a launch file from before the field leaves it: one that names
        # the dir is collected from anywhere
        # (`test_a_sweep_dir_that_resolves_elsewhere_is_collected_where_it_ran`).
        path = launch.path
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data.pop("sweep_dir") == str(orig)
        path.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.chdir(tmp_path / "b")
    before = _tree(tmp_path)
    error = _attempt(lambda: mushin.collect(given))
    assert _tree(tmp_path) == before
    assert isinstance(error, RuntimeError), error
    assert "was submitted in" in str(error), error
    assert "nothing was written" in str(error)


_LIVE_DRIVER = """\
import json, sys, time
import _submitit_tasks as tasks
from mushin import multirun
summary = tasks.record_pid.run(
    seed=multirun([0, 1]), working_dir=sys.argv[1], wait=False,
    launcher="submitit_local", launcher_config={"timeout_min": 1},
)
print(json.dumps(summary), flush=True)
time.sleep(120)  # alive, not reaping its jobs' processes
"""


def test_another_process_collects_while_the_submitting_one_lives(tmp_path, left):
    """A local job's process is a child of the driver that submitted it,
    which does not reap it while it sleeps: once it exits it is a zombie,
    which counts as ended, so another process on the host collects the run
    while the driver lives (review of #414)."""
    import subprocess

    from mushin import _jobs

    wd = tmp_path / "s"
    with open(tmp_path / "driver.err", "w", encoding="utf-8") as err:
        driver = subprocess.Popen(
            [sys.executable, "-c", _LIVE_DRIVER, str(wd)],
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            encoding="utf-8",
        )
    try:
        line = driver.stdout.readline()
        while line and not line.startswith("{"):
            line = driver.stdout.readline()
        assert line, (tmp_path / "driver.err").read_text(encoding="utf-8")
        summary = json.loads(line)
        left.extend((wd, job_id) for job_id in summary["job_ids"])
        pids = [int(job_id) for job_id in summary["job_ids"]]

        def zombies() -> bool:
            found = _jobs._processes(pids) or {}
            return len(found) == len(pids) and all(
                state.startswith("Z") for state, *_ in found.values()
            )

        assert _until(zombies, 60)
        ds = mushin.collect(wd)
        assert driver.poll() is None  # collected while the driver lives
    finally:
        driver.kill()
        driver.wait()
        # Its pipe too: one left to the collector warns (ResourceWarning).
        driver.stdout.close()
    assert ds["v"].values.tolist() == [0.0, 1.0]
    assert _launches(wd) == []


def test_a_run_whose_jobs_keep_their_files_elsewhere_collects(tmp_path, left):
    """A `submitit_folder` outside the `working_dir` (logs on scratch, say)
    is the run's own: collect reads its jobs there and records their cells
    in the dir the run was submitted in (#414)."""
    wd, logs = tmp_path / "s", tmp_path / "logs"
    _detach(
        tasks.record_pid,
        wd,
        left,
        seed=multirun([0, 1]),
        launcher="submitit_local",
        launcher_config={"timeout_min": 1, "submitit_folder": f"{logs}/%j"},
    )
    ds = _collect(lambda: mushin.collect(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0]


@pytest.mark.parametrize(
    "where",
    [
        "its variable names another dir",
        "its variable is unset",
        "relative, collected from another dir",
    ],
)
def test_a_sweep_dir_that_resolves_elsewhere_is_collected_where_it_ran(
    tmp_path, monkeypatch, left, where
):
    """`working_dir="${oc.env:...}"` (or a relative one) names the dir the
    driver resolved it to. Collect records the cells there, as the launch
    file names it, in a process where the variable names another dir or
    none, or whose working directory is another: resolving the submitted
    `hydra.sweep.dir` again there recorded a dead job's cell in the other
    dir, or raised (review of #414). What it leaves is what a waited run
    leaves."""
    from submitit.core import core

    # Both wait for the dead job's result file; shortened, for both alike.
    monkeypatch.setattr(core.Job, "_results_timeout_s", 2)
    a, other = tmp_path / "a", tmp_path / "other"
    a.mkdir()
    other.mkdir()
    monkeypatch.chdir(a)
    sweep = dict(seed=multirun([0, 1, 2]), on_error="nan", **LOCAL)

    def run(wd: Path, **kwargs):
        if where.startswith("relative"):
            return tasks.die_on_two.run(working_dir=wd.name, **sweep, **kwargs)
        monkeypatch.setenv("MUSHIN_TEST_SWEEP", str(wd))
        working_dir = "${oc.env:MUSHIN_TEST_SWEEP}"
        return tasks.die_on_two.run(working_dir=working_dir, **sweep, **kwargs)

    waited, wd = a / "waited", a / "s"
    with pytest.warns(UserWarning, match=r"failed: \['seed=2'\]"):
        ds = run(waited)
    expected = _comparable(waited, tasks.die_on_two.workflow, ds)
    summary = run(wd, wait=False)
    left.extend((wd, job_id) for job_id in summary["job_ids"])
    assert summary["working_dir"] == str(wd.resolve())
    _ended(wd)
    if where.startswith("relative"):
        monkeypatch.chdir(other)
    elif where.endswith("unset"):
        monkeypatch.delenv("MUSHIN_TEST_SWEEP")
    else:
        monkeypatch.setenv("MUSHIN_TEST_SWEEP", str(other))
    with pytest.warns(UserWarning, match=r"failed: \['seed=2'\]"):
        wf = MultiRunMetricsWorkflow().collect(wd)
    assert _comparable(wd, wf, wf.to_xarray()) == expected
    assert _status(wd / "2") == "failed" and _launches(wd) == []
    assert list(other.iterdir()) == []


# Several cells per job (`cells_per_job`, #348): each job runs its cells one
# after another, each through the plugin's own per-cell `__call__`. A job of
# k cells must report, cell by cell, what k one-cell jobs would have, except
# where a job that dies takes its later cells with it. These tests cannot
# fail before #348 on their assertions (the key is unknown there): each names
# the mutant of the launcher it catches.

GROUPS = dict(
    launcher="submitit_local",
    launcher_config={"timeout_min": 1, "cells_per_job": 3},
)


def _grouped(k: int) -> dict:
    """The launcher arguments of a sweep of ``k`` cells per job."""
    config = {"timeout_min": 1}
    if k > 1:
        config["cells_per_job"] = k
    return dict(launcher="submitit_local", launcher_config=config)


def _record(cell: Path) -> dict:
    return json.loads((cell / "mushin_cell_status.json").read_text())


def _reloaded(wd: Path):
    return MultiRunMetricsWorkflow().load_from_dir(wd, "mushin_metrics.json")


def test_a_jobs_cells_keep_their_own_dirs_and_records(tmp_path):
    """Mutant caught: groups of one cell (`_submit_groups` with size 1)."""
    wd = tmp_path / "s"
    ds = tasks.record_pid.run(
        seed=multirun(list(range(5))), working_dir=str(wd), **_grouped(2)
    )
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0, 3.0, 4.0]
    pids = ds["pid"].values.tolist()
    assert len(_job_dirs(wd)) == 3  # jobs of cells 0-1, 2-3 and 4
    assert pids[0] == pids[1] and pids[2] == pids[3] and len(set(pids)) == 3
    records = [_record(wd / str(n)) for n in range(5)]
    for n, record in enumerate(records):
        assert record["status"] == "completed" and record["job_num"] == n
        assert (wd / str(n) / ".hydra" / "hydra.yaml").is_file()
    ids = [record["job_id"] for record in records]
    assert ids[0] == ids[1] and ids[2] == ids[3] and len(set(ids)) == 3
    again = _reloaded(wd).to_xarray()
    for name in ("v", "pid"):
        np.testing.assert_array_equal(again[name].values, ds[name].values)


# What a sweep leaves, compared between one cell per job and three. A dead
# job's one-line summary names its id and log, and its kind can differ: a
# cell whose return would not load is, in a job of several, one that "raised
# an error instead of returning" (`_CellGroup`'s check), where its own job
# reports what submitit managed ("gave no result", under the error the
# driver's read raised). The verdict is failed either way.
_SUMMARY = re.compile(
    r"\w+\('submitit job \S+ (gave no result|raised an error instead of "
    r"returning) \(state: \w+\); its log: [^']*'\)"
)
# The last line of a traceback's error, which the error file of either
# shape holds (a job's error file ends with its log paths, a cell's in a job
# of several with the traceback).
_CAUSE = re.compile(r"^[\w.]+(Error|Exception)\b.*$", re.MULTILINE)


def _summary_free(text):
    return text if text is None else _SUMMARY.sub("<a dead job's summary>", text)


def _left(wd: Path, run, ds) -> dict:
    """What a sweep into ``wd`` left, without ids, paths or times: each
    record's fields, each error file's first line and cause, the manifest's
    cells, the run's failed and skipped cells, and the dataset."""
    records, errors = {}, {}
    for path in sorted(wd.glob("*/mushin_cell_status.json")):
        record = json.loads(path.read_text())
        records[path.parent.name] = (
            record["status"],
            record["combo"],
            record["attempt"],
            record.get("job_num"),
            "metrics" in record,
            record.get("no_metrics", False),
        )
    for path in sorted(wd.glob("*/mushin_error.txt")):
        # After the line naming its run, which each run's file names apart.
        text = split_error_file(path.read_text())[1]
        causes = [m.group(0) for m in _CAUSE.finditer(text)]
        errors[path.parent.name] = (
            _summary_free(text.splitlines()[0]),
            causes[-1] if causes else None,
        )
    manifest = wd / "mushin_sweep_manifest.json"
    cells = None
    if manifest.exists():
        cells = {
            key: (cell["status"], cell.get("dir"), _summary_free(cell.get("error")))
            for key, cell in json.loads(manifest.read_text())["cells"].items()
        }
    left = dict(records=records, errors=errors, manifest=cells)
    if run is not None:
        left["failures"] = sorted(
            (f["combo"], _summary_free(f["exception"])) for f in run.failures
        )
        left["skipped"] = sorted(s["combo"] for s in run.skipped)
    if ds is not None:
        # NaN as None, which compares equal to itself.
        left["values"] = {
            n: [None if x != x else x for x in ds[n].values.tolist()]
            for n in [*ds.coords, *ds.data_vars]
        }
    return left


def _scenario(name, wd, launch, monkeypatch, cache):
    """Run scenario ``name`` into ``wd``: its dataset and workflow (None
    when it raised), the error it raised, and the cells it fails."""
    import warnings

    nan = dict(on_error="nan", working_dir=str(wd), **launch)
    seeds = multirun([0, 1, 2])
    with monkeypatch.context() as m, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if name == "raised-under-raise":
            with pytest.raises(RuntimeError, match="boom") as raised:
                tasks.fail_on_one.run(seed=seeds, working_dir=str(wd), **launch)
            return None, None, raised.value, ["seed=1"]
        if name == "completed":
            task, sweep, failed = tasks.fail_on_one, dict(seed=multirun([0, 2, 3])), []
        elif name == "raised":
            task, sweep, failed = tasks.fail_on_one, dict(seed=seeds), ["seed=1"]
        elif name == "none":
            task, sweep, failed = tasks.none_on_one, dict(seed=seeds), []
        elif name == "unsaved-result":
            task, sweep, failed = tasks.unsaved_result, dict(seed=seeds), ["seed=0"]
        elif name == "unloadable":
            task, sweep, failed = (
                tasks.two_arg_error_on_one,
                dict(seed=seeds),
                ["seed=1"],
            )
        elif name == "outside-the-task":
            m.setenv("MUSHIN_TEST_RAISE_BEFORE_START", "1")
            task, failed = tasks.fail_on_one, ["seed=2"]
            sweep = dict(seed=multirun([0, 2, 3]), overrides=[tasks.RAISE_BEFORE_START])
        elif name == "sample":
            task, failed = tasks.fail_on_one, []
            sweep = dict(seed=multirun([0, 2, 3, 4, 5]), sample=3, sample_seed=1)
        elif name == "resume":
            m.setenv("MUSHIN_TEST_RAISE", "1")
            tasks.raise_when_told.run(seed=multirun([0, 1, 2, 3]), **nan)
            m.delenv("MUSHIN_TEST_RAISE")
            task, failed = tasks.raise_when_told, []
            sweep = dict(seed=multirun([0, 1, 2, 3]), resume=True)
        elif name == "cache":
            # Two of four cells cached by a run into another dir.
            first = {**nan, "working_dir": f"{wd}-first"}
            tasks.fail_on_one.run(seed=multirun([0, 2]), cache_dir=str(cache), **first)
            task, failed = tasks.fail_on_one, []
            sweep = dict(seed=multirun([0, 2, 3, 4]), cache_dir=str(cache))
        else:
            raise AssertionError(f"no scenario {name!r}")
        ds = task.run(**sweep, **nan)
        return ds, task.workflow, None, failed


@pytest.mark.parametrize(
    "name",
    [
        "completed",
        "raised",
        "raised-under-raise",
        "none",
        "unsaved-result",
        "unloadable",
        "outside-the-task",
        "sample",
        "resume",
        "cache",
    ],
)
def test_a_job_of_several_cells_records_what_one_cell_jobs_would(
    tmp_path, monkeypatch, name
):
    """Each scenario runs with one cell per job and with three, and leaves
    the same records, error files, manifest, failed and skipped cells and
    dataset (the budget, which a job's late cells meet sooner, is
    `test_the_budget_skips_the_cells_a_job_reaches_late`).

    Mutants caught: the job stops after a failed cell (raised, unloadable,
    outside-the-task); no per-cell `try` (outside-the-task); `_wait` takes
    the group's result as one cell's return (every scenario); the cell's
    return only dumped, not loaded back (unloadable)."""
    left, raised, jobs = {}, {}, {}
    for k in (1, 3):
        wd = tmp_path / f"k{k}"
        ds, run, error, failed = _scenario(
            name, wd, _grouped(k), monkeypatch, tmp_path / f"cache{k}"
        )
        left[k] = _left(wd, run, ds)
        raised[k] = None if error is None else (type(error), str(error))
        jobs[k] = len(_job_dirs(wd))
        # The run's verdict first, so a scenario that did not go where it
        # means to cannot pass on two runs that went wrong alike.
        if run is not None:
            assert [f[0] for f in left[k]["failures"]] == failed, k
    assert jobs[3] < jobs[1]  # cells were grouped
    assert raised[3] == raised[1]
    assert left[3].keys() == left[1].keys()
    for part in left[1]:
        assert left[3][part] == left[1][part], part


def _base_outcome(wf, wd: Path) -> list:
    """Each cell's status, and what its job returned where it completed."""
    return [
        (status, job.return_value) if status == "completed" else status
        for status, job in (
            (_record(wd / str(n))["status"], job) for n, job in enumerate(wf.jobs)
        )
    ]


def test_a_cell_whose_return_cannot_be_saved_fails_alone_in_a_job_of_two(tmp_path):
    """Two cells in one job (``cells_per_job=2``) of a workflow whose jobs
    return what its task returns (`tasks.UnpicklableValue`): seed 0 returns a
    value pickle cannot hold (a lock), seed 1 a plain dict. Seed 1 comes back
    with its result, and seed 0 fails, its error naming the pickling
    problem, as each does in a job of its own. (A metrics workflow's job
    returns a cell's metrics as plain JSON types, so its lock is its text.)"""
    outcome = {}
    for k in (1, 2):
        wd = tmp_path / f"k{k}"
        wf = tasks.UnpicklableValue()
        wf.run(
            seed=multirun([0, 1]), working_dir=str(wd), on_error="nan", **_grouped(k)
        )
        assert len(_job_dirs(wd)) == 3 - k
        error = (wd / "0" / "mushin_error.txt").read_text()
        assert "cannot pickle '_thread.lock' object" in error, k
        outcome[k] = _base_outcome(wf, wd)
    assert outcome[2] == ["failed", ("completed", {"v": 1.0})]
    assert outcome[1] == outcome[2]


def test_a_cell_the_driver_cannot_load_costs_its_job_no_other_cell(tmp_path, jobs_only):
    """A workflow whose jobs return what its task returns
    (`tasks.JobsOnlyValue`): seed 0's return loads in its job but not in the
    driver. In jobs of their own, seed 0 fails and seed 1 comes back with
    its return; in one job of both (``cells_per_job=2``), the same.

    Regression: found in an audit of the launchers (C1): the job's returns
    were one pickle, which the driver could not load whole, so seed 1 failed
    with seed 0."""
    (jobs_only / "_mushin_jobs_only_value.py").write_text(
        "class Value:\n    def __init__(self, n):\n        self.n = n\n",
        encoding="utf-8",
    )
    outcome = {}
    for k in (1, 2):
        wd = tmp_path / f"k{k}"
        wf = tasks.JobsOnlyValue()
        wf.run(
            seed=multirun([0, 1]), working_dir=str(wd), on_error="nan", **_grouped(k)
        )
        assert len(_job_dirs(wd)) == 3 - k
        outcome[k] = _base_outcome(wf, wd)
    assert outcome[1] == ["failed", ("completed", 10.0)]
    assert outcome[2] == outcome[1]


@pytest.mark.parametrize("on_error", ["nan", "raise"])
@pytest.mark.parametrize("where", ["while-running", "before-its-dir"])
def test_a_job_that_dies_part_way_keeps_its_finished_cells(
    tmp_path, monkeypatch, on_error, where
):
    """A job of cells 0 to 2 dies at cell 1: cell 0 keeps its result (its
    record holds it), cells 1 and 2 fail, as the reload says too (#406). A
    resume reuses cell 0 and runs 1 and 2, in one job. With one cell per job
    cell 2 would have run: the difference a job of several cells gives up.

    Mutant caught: a dead job's first cell's return used for its other
    cells."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **GROUPS)
    if where == "while-running":
        monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    else:
        monkeypatch.setenv("MUSHIN_TEST_DIE_BEFORE_START", "1")
        sweep["overrides"] = [tasks.DIE_BEFORE_START]
    if on_error == "raise":
        with pytest.raises(submitit.core.utils.UncompletedJobError):
            tasks.die_when_told.run(**sweep)
    else:
        with pytest.warns(UserWarning, match="2 run"):
            ds = tasks.die_when_told.run(on_error="nan", **sweep)
        assert ds["v"].values[0] == 0.0 and np.isnan(ds["v"].values[1:]).all()
    assert [_status(wd / n) for n in "012"] == ["completed", "failed", "failed"]
    errors = sorted(p.parent.name for p in wd.glob("*/mushin_error.txt"))
    assert errors == (["1", "2"] if on_error == "nan" else [])
    reloaded = _reloaded(wd)
    again = reloaded.to_xarray()["v"].values
    assert again[0] == 0.0 and np.isnan(again[1:]).all()
    if on_error == "nan":  # under "raise" no manifest says failed
        assert _combos(reloaded.failures) == ["seed=1", "seed=2"]
    before = _record(wd / "0")

    monkeypatch.delenv("MUSHIN_TEST_DIE", raising=False)
    monkeypatch.delenv("MUSHIN_TEST_DIE_BEFORE_START", raising=False)
    ds = tasks.die_when_told.run(resume=True, on_error=on_error, **sweep)
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    # Reused: its record names the job that computed it.
    after = _record(wd / "0")
    assert after["attempt"] == before["attempt"]
    assert after["submitit"]["job_id"] == before["submitit"]["job_id"]
    pids = ds["pid"].values
    assert pids[1] == pids[2] != pids[0]  # one job, for the two cells it ran


def test_a_dead_jobs_unreached_cell_replaces_an_earlier_runs_record(
    tmp_path, monkeypatch
):
    """A fresh run (not a resume) into a dir an earlier run filled, whose job
    dies at cell 1: cell 2, never reached, gets this run's failure over the
    earlier run's record, with this run's snapshot, so the reload reports it
    failed as the run did (#406, through a job of several cells). A guard of
    the dead path per cell; the mutant of the test above fails it too."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **GROUPS)
    tasks.die_when_told.run(**sweep)
    earlier = _record(wd / "2")
    monkeypatch.setenv("MUSHIN_TEST_DIE", "1")
    with pytest.warns(UserWarning, match="2 run"):
        tasks.die_when_told.run(on_error="nan", **sweep)
    this_run = _record(wd / "0")["run_id"]
    assert this_run != earlier["run_id"]
    record = _record(wd / "2")
    assert (record["status"], record["run_id"]) == ("failed", this_run)
    assert record["attempt"] == earlier["attempt"] + 1
    assert snapshot_run_stamp(wd / "2" / ".hydra" / "hydra.yaml") == this_run
    reloaded = _reloaded(wd)
    assert _combos(reloaded.failures) == ["seed=1", "seed=2"]
    assert reloaded.to_xarray()["v"].values[0] == 0.0


def test_cells_sharing_a_dir_in_one_job_never_take_each_others_result(
    tmp_path, monkeypatch
):
    """Two cells of one job in one dir (a `hydra.sweep.subdir` naming the
    job's id, which run()'s check before the launch sees as a dir per cell);
    the second dies before its runner starts. Its job id is the first's, so
    only the job number tells the first's completed record from its own.

    Mutant caught: `record_dead_cell` matching by job id alone (the commit
    before this one), which reports 0.1 for both."""
    monkeypatch.setenv("MUSHIN_TEST_SHARED_DIE", "1")
    with pytest.warns(UserWarning, match="1 run"):
        ds = tasks.lr_value.run(
            lr=multirun([0.1, 0.2]),
            seed=0,
            working_dir=str(tmp_path / "s"),
            on_error="nan",
            overrides=[tasks.SHARED_DIE],
            **GROUPS,
        )
    v = ds["v"].values
    assert v[0] == 0.1 and np.isnan(v[1])


#: The fields of a job's hydra.yaml that say where, and in which run and
#: place of its sweep, the job ran, not which cell it ran: they differ
#: between a sweep and one that ran the cell alone.
_WHERE_FIELDS = (
    ("sweep", "dir"),
    ("sweep", "subdir"),
    ("runtime", "output_dir"),
    ("job", "id"),
    ("job", "num"),
    ("job", "mushin_run_id"),
    ("overrides", "hydra"),
    ("launcher", "cells_per_job"),
)


def _hydra_yaml(cell: Path) -> dict:
    import yaml

    text = (cell / ".hydra" / "hydra.yaml").read_text(encoding="utf-8")
    return yaml.safe_load(text)["hydra"]


def _snapshot(cell: Path) -> tuple[bytes, bytes, dict]:
    """The snapshot in ``cell``: its config.yaml and overrides.yaml as
    written, and its hydra.yaml as read, without `_WHERE_FIELDS`."""
    hydra = _hydra_yaml(cell)
    for *parents, key in _WHERE_FIELDS:
        node = hydra
        for parent in parents:
            node = node[parent]
        node.pop(key, None)
    folder = cell / ".hydra"
    return (
        (folder / "config.yaml").read_bytes(),
        (folder / "overrides.yaml").read_bytes(),
        hydra,
    )


def test_the_cells_of_one_job_in_its_job_id_s_dir_are_not_run_over(tmp_path):
    """A subdir naming the job's id (`${hydra.job.id}`) gives one dir to
    the cells of each job under `cells_per_job`, which share the
    scheduler's job id, and run() cannot tell before the launch (the id is
    the job's process's). The first cell of each job runs there; the
    second fails, naming both cells, and records nothing there, so the
    first's record and result stay its own, and a reload reads its value.
    The dir's snapshot is the first cell's too, as a sweep of that cell
    alone writes it, though Hydra wrote the second's over it.

    Regression: the second ran in the first's dir and wrote over its
    records and results, so a reload read the second cell of each job
    alone; then, with the second refused, the dir kept the second's
    snapshot, naming a cell whose records were not there."""
    from mushin._resume import read_cell_status

    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match="2 run"):
        ds = tasks.lr_value.run(
            lr=multirun([0.1, 0.2, 0.3, 0.4]),
            seed=0,
            working_dir=str(wd),
            on_error="nan",
            overrides=["hydra.sweep.subdir=job_${hydra.job.id}"],
            launcher="submitit_local",
            launcher_config={"timeout_min": 1, "cells_per_job": 2},
        )
    v = ds["v"].values.ravel()
    assert v[0] == 0.1 and v[2] == 0.3
    assert np.isnan(v[1]) and np.isnan(v[3])
    dirs = sorted(wd.glob("job_*"))
    assert len(dirs) == 2
    combos = sorted(read_cell_status(d)["combo"]["lr"] for d in dirs)
    assert combos == [0.1, 0.3]
    failures = tasks.lr_value.workflow.failures
    assert _combos(failures) == ["lr=0.2", "lr=0.4"]
    (error,) = [f["exception"] for f in failures if f["combo"] == "lr=0.2"]
    assert "job 1 (+lr=0.2 +seed=0)" in error and "job 0 (+lr=0.1 +seed=0)" in error
    # Each cell a reload finds holds its own value, never another's.
    reloaded = _reloaded(wd).to_xarray()["v"]
    found = {float(lr): float(reloaded.sel(lr=lr).item()) for lr in reloaded["lr"]}
    assert {lr: v for lr, v in found.items() if v == v} == {0.1: 0.1, 0.3: 0.3}
    for cell in dirs:
        lr = read_cell_status(cell)["combo"]["lr"]
        alone = tmp_path / f"alone_{lr}"
        tasks.lr_value.run(
            lr=multirun([lr]),
            seed=0,
            working_dir=str(alone),
            launcher="submitit_local",
            launcher_config={"timeout_min": 1},
        )
        assert _snapshot(cell) == _snapshot(alone / "0")
        assert _hydra_yaml(cell)["job"]["num"] == {0.1: 0, 0.3: 2}[lr]
        assert _hydra_yaml(cell)["job"]["id"] == cell.name.removeprefix("job_")


@pytest.mark.parametrize(
    "subdir",
    [
        pytest.param(tasks.PER_PROCESS, id="resolver"),
        pytest.param(
            "hydra.sweep.subdir=cell_${oc.env:SUBMITIT_LOCAL_JOB_ID,0}",
            id="environment",
        ),
    ],
)
def test_a_subdir_reading_the_job_s_process_is_left_to_the_job(
    tmp_path, monkeypatch, subdir
):
    """A submitit job resolves its dir in a process of its own. A subdir
    reading that process (a resolver of the user's; an environment variable
    the scheduler sets per job, as ``${oc.env:SLURM_ARRAY_TASK_ID,0}`` does
    in a SLURM array) may answer otherwise in the driver, where it gives
    every cell here one dir. run() leaves such a layout to the jobs, whose
    claims stand behind it, and the sweep runs, a dir per cell.

    Regression: run() resolved each job's dir in the driver, as if the job
    ran there, and refused the sweep: its cells shared 'driver' (or
    'cell_0')."""
    from mushin._resume import read_cell_status

    monkeypatch.delenv("SUBMITIT_LOCAL_JOB_ID", raising=False)
    wd = tmp_path / "s"
    ds = tasks.lr_value.run(
        lr=multirun([0.1, 0.2, 0.3]),
        seed=0,
        working_dir=str(wd),
        overrides=[subdir],
        launcher="submitit_local",
        launcher_config={"timeout_min": 1},
    )
    assert ds["v"].values.ravel().tolist() == [0.1, 0.2, 0.3]
    dirs = [d for d in wd.glob("cell_*") if d.is_dir()]
    assert sorted(read_cell_status(d)["combo"]["lr"] for d in dirs) == [0.1, 0.2, 0.3]
    assert not (wd / "driver").exists()


def test_a_subdir_only_the_job_s_process_resolves_is_the_job_s(tmp_path, monkeypatch):
    """``${oc.env:SLURM_JOB_ID}`` with no default does not resolve on a
    login node, where the scheduler sets no such variable: the subdir is
    each job's to resolve, in its own process, as before run() read where
    the jobs run. Here `SUBMITIT_LOCAL_JOB_ID`, which submitit sets in each
    local job alone."""
    from mushin._resume import read_cell_status

    monkeypatch.delenv("SUBMITIT_LOCAL_JOB_ID", raising=False)
    wd = tmp_path / "s"
    ds = tasks.lr_value.run(
        lr=multirun([0.1, 0.2]),
        seed=0,
        working_dir=str(wd),
        overrides=[
            "hydra.sweep.subdir=job_${hydra.job.num}_${oc.env:SUBMITIT_LOCAL_JOB_ID}"
        ],
        launcher="submitit_local",
        launcher_config={"timeout_min": 1},
    )
    assert ds["v"].values.ravel().tolist() == [0.1, 0.2]
    dirs = sorted(d for d in wd.glob("job_*") if d.is_dir())
    assert [d.name.split("_")[1] for d in dirs] == ["0", "1"]
    assert [read_cell_status(d)["combo"]["lr"] for d in dirs] == [0.1, 0.2]


def _runs(path: Path) -> list[int]:
    """The seeds `signal_self_once` logged, a line per run of its cell."""
    return [int(line.split()[0]) for line in path.read_text().splitlines()]


def test_a_requeued_job_skips_the_cells_it_finished(tmp_path, monkeypatch):
    """Cell 1 sends its job the signal of a preemption: submitit checkpoints
    the job and requeues it. The requeued job skips cell 0, which it
    finished, and runs cell 1 again (its attempt 2), then cell 2. A large
    time limit, so submitit takes the signal for a preemption (with one
    minute, any signal is a time limit's).

    Mutant caught: `checkpoint()` not carrying the finished cells, which
    runs cell 0 again."""
    runs = tmp_path / "runs.txt"
    monkeypatch.setenv("MUSHIN_TEST_RUNS", str(runs))
    wd = tmp_path / "s"
    ds = tasks.signal_self_once.run(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        launcher="submitit_local",
        launcher_config={"timeout_min": 20, "cells_per_job": 3},
    )
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]
    assert _runs(runs) == [0, 1, 1, 2]
    records = [_record(wd / n) for n in "012"]
    assert [r["attempt"] for r in records] == [1, 2, 1]
    assert {r["status"] for r in records} == {"completed"}


def test_out_of_time_fails_the_running_cell_and_the_job_runs_on(tmp_path, monkeypatch):
    """With no requeue left at the time limit, submitit raises "Job not
    requeued" in the running cell, which fails with that error; the job then
    runs its next cell, as one-cell jobs would have. A guard of the design's
    one rule (every cell of a job runs), which the job-stops-after-a-failed-
    cell mutant fails."""
    runs = tmp_path / "runs.txt"
    monkeypatch.setenv("MUSHIN_TEST_RUNS", str(runs))
    wd = tmp_path / "s"
    with pytest.warns(UserWarning, match=r"failed: \['seed=1'\]"):
        ds = tasks.signal_self_once.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(wd),
            on_error="nan",
            overrides=["++hydra.launcher.max_num_timeout=0"],
            **GROUPS,
        )
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1]) and v[2] == 2.0
    assert "not requeued" in (wd / "1" / "mushin_error.txt").read_text()
    assert _status(wd / "2") == "completed"
    assert _runs(runs) == [0, 1, 2]


def test_show_lists_the_cells_a_job_has_not_reached_as_queued(
    tmp_path, monkeypatch, mushin_local
):
    """Mid-run, the job has finished cell 0 and waits before cell 1: cells 1
    and 2 are queued, with the job's id. The launch file names 3 cells and
    one job id, and is gone once the job has been waited on.

    Mutant caught: `show`'s rule 1 matching by a job id its launch shares
    (the commit before this one), which lists no row for cells 1 and 2."""
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [1, 2])
    seen = {}
    watched = _watch(monkeypatch, mushin_local, wd, gate, ungated=[0])
    wait = mushin_local.MushinLocalLauncher._wait

    def wait_noting_the_launch(self, jobs, job_params):
        seen["launch"] = [
            json.loads(p.read_text()) for p in (wd / "mushin_jobs").glob("*.json")
        ]
        return wait(self, jobs, job_params)

    monkeypatch.setattr(
        mushin_local.MushinLocalLauncher, "_wait", wait_noting_the_launch
    )
    tasks.record_pid.run(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        overrides=[tasks.GATE],
        **_gated(3),
    )
    (launch,) = seen["launch"]
    assert [c["num"] for c in launch["cells"]] == [0, 1, 2]
    (job,) = {c["job_id"] for c in launch["cells"]}
    assert watched["ids"] == [job] * 3
    rows = [(r["seed"], r["status"], r["job"]) for r in watched["rows"]]
    assert rows == [(0, "completed", job), (1, "queued", job), (2, "queued", job)]
    assert _show(wd) == {0: "completed", 1: "completed", 2: "completed"}
    assert _launches(wd) == []


@pytest.mark.parametrize(
    "config",
    [
        {"timeout_min": 1, "cells_per_job": 2, "tasks_per_node": 2},
        {"timeout_min": 1, "cells_per_job": 0},
    ],
    ids=["several-tasks", "zero"],
)
def test_cells_per_job_is_refused_before_anything_is_written(tmp_path, config):
    """Refused in the launcher's `setup`, which Hydra runs before it writes
    the sweep's `multirun.yaml`. (OmegaConf takes `"2"` as 2 and refuses
    `True` and 1.5 itself, before `setup`.) Mutant caught: no check."""
    wd = tmp_path / "s"
    with pytest.raises(ValueError, match="cells_per_job"):
        tasks.record_pid.run(
            seed=multirun([0, 1]),
            working_dir=str(wd),
            launcher="submitit_local",
            launcher_config=config,
        )
    assert not (wd / "multirun.yaml").exists()
    assert _job_dirs(wd) == []


def test_the_budget_skips_the_cells_a_job_reaches_late(tmp_path, monkeypatch):
    """Every cell checks the budget when it starts, so a job's cells after
    the deadline are skipped, and a resume with time to spare runs them. A
    guard that a job of several cells keeps the runner's check per cell;
    mutant caught: `_TaskRunner._budget_expired` always False."""
    wd = tmp_path / "s"
    sweep = dict(seed=multirun([0, 1, 2]), working_dir=str(wd), **GROUPS)
    with pytest.warns(UserWarning, match="skip"):
        ds = tasks.slow.run(max_total_seconds=1, **sweep)
    v = ds["v"].values
    assert v[0] == 0.0 and np.isnan(v[1:]).all()
    assert [_status(wd / n) for n in "012"] == ["completed", "skipped", "skipped"]
    assert _combos(tasks.slow.workflow.skipped) == ["seed=1", "seed=2"]
    monkeypatch.setenv("MUSHIN_TEST_SLEEP", "0")
    again = tasks.slow.run(resume=True, **sweep)
    assert again["v"].values.tolist() == [0.0, 1.0, 2.0]


def test_a_cell_keeps_its_own_return_when_the_next_reuses_the_object(tmp_path):
    """A task that fills and returns one dict for every cell: each cell of a
    job keeps the return it gave, not what a later cell of the job left in
    the dict (#412)."""
    ds = tasks.shared_metrics.run(
        seed=multirun([0, 1, 2]), working_dir=str(tmp_path / "s"), **GROUPS
    )
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0]


# `wait=False` with `cells_per_job` (#345 with #348): collect rebuilds a job
# of several cells once, from the `_CellGroup` it was submitted as, and
# waits on it with the launcher's own `_wait`, which splits its result per
# cell. The equivalence with a waited run is `_steps`' "groups" cases.


def test_collect_waits_on_a_job_of_several_cells_once(tmp_path, monkeypatch, left):
    """The launch file of a detached run of two cells per job names each
    cell with its job's id and what collect needs; collect counts each job
    once while they wait, then builds the dataset a waited run gives."""
    wd = tmp_path / "s"
    gate = _gate(monkeypatch, tmp_path, [0, 1, 2, 3])
    summary = _detach(
        tasks.record_pid,
        wd,
        left,
        seed=multirun([0, 1, 2, 3]),
        overrides=[tasks.GATE],
        **_gated(2),
    )
    (name,) = _launches(wd)
    launch = json.loads((wd / "mushin_jobs" / name).read_text())
    cells = launch["cells"]
    ids = [cell["job_id"] for cell in cells]
    assert ids[0] == ids[1] != ids[2] == ids[3]
    assert summary["submitted"] == 4 and summary["job_ids"] == [ids[0], ids[2]]
    assert launch["detached"] is True
    assert launch["sweep_dir"] == str(wd.resolve())
    assert [cell["num"] for cell in cells] == [0, 1, 2, 3]
    assert all(f"+seed={cell['num']}" in cell["overrides"] for cell in cells)
    with pytest.raises(RuntimeError, match=r"2 of 2 jobs \(RUNNING: 2\)"):
        mushin.collect(wd)
    assert _launches(wd) == [name]
    gate.touch()
    ds = _collect(lambda: mushin.collect(wd))
    assert ds["v"].values.tolist() == [0.0, 1.0, 2.0, 3.0]
    pids = ds["pid"].values.tolist()
    assert pids[0] == pids[1] != pids[2] == pids[3]
    assert _launches(wd) == []


@pytest.mark.parametrize("mine", [False, True], ids=["submitit's", "mushin's"])
def test_a_controller_started_before_its_log_folder_is_made(tmp_path, mine):
    """submitit's executor starts a local job's controller and only then
    makes the folder the job's logs go in, as it moves the job's pickle
    there; the controller opens its logs there at once. Here it is started
    with that folder not yet made, as on a loaded machine it can be:
    submitit's own controller dies before its task starts, and the cell is
    lost; mushin's makes the folder and runs the job. When submitit's no
    longer dies here, submitit makes the folder first: drop mushin's
    (`launcher._local_executor`)."""
    import operator
    import time

    from submitit.core.utils import DelayedSubmission, JobPaths

    from hydra_plugins.mushin_submitit import launcher

    executor = submitit.AutoExecutor(
        folder=tmp_path / ".submitit" / "%j", cluster="local"
    )
    executor.update_parameters(timeout_min=1)
    if mine:
        launcher._make_log_folders_first(executor)
        assert type(executor._executor) is launcher._local_executor()
    inner = executor._executor
    # What submitit's executor does before it starts the controller: the
    # job's pickle, written where no job's id is needed yet.
    delayed = DelayedSubmission(operator.add, 2, 3)
    delayed.set_timeout(1, inner.max_num_timeout)
    pickle = JobPaths.get_first_id_independent_folder(inner.folder) / "job.pkl"
    pickle.parent.mkdir(parents=True, exist_ok=True)
    delayed.dump(pickle)
    job = inner._submit_command(inner._submitit_command_str)
    process = job._process
    try:
        deadline = time.monotonic() + 60
        while process.poll() is None and not job.paths.stdout.exists():
            assert time.monotonic() < deadline, "the controller neither ran nor ended"
            time.sleep(0.02)
        if not mine:
            assert process.wait(timeout=60) != 0
            assert not job.paths.stdout.exists()
            return
        # Only now does submitit's executor make the folder, and move the
        # pickle in, which the job waits for.
        job.paths.move_temporary_file(pickle, "submitted_pickle")
        assert job.result() == 5
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
