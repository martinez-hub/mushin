# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
import enum
import json
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from mushin._resume import (
    STATUS_FILE,
    ResumeContext,
    build_resume_context,
    discover_last_ckpt,
    read_cell_status,
    sidecar_state,
    write_cell_status,
)

#: What a task notes across a run and its resume: module state, not a value
#: the task closes over, which its code fingerprint covers (a list it
#: appends to would be another value, and the task another's code, at the
#: resume).
_SEEN: list = []


def _job_fields(cell_dir, hydra_yaml=None):
    """The job number and choices the cell's sidecar gives (`sidecar_state`)."""
    return sidecar_state(cell_dir, hydra_yaml)[0]


def test_write_then_read_cell_status(tmp_path):
    write_cell_status(tmp_path, status="running", combo={"seed": 0}, attempt=1)
    got = read_cell_status(tmp_path)
    assert got["status"] == "running"
    assert got["attempt"] == 1
    assert got["combo"] == {"seed": 0}
    assert (tmp_path / STATUS_FILE).exists()


def test_write_cell_status_records_job_fields_only_when_known(tmp_path):
    """Outside a Hydra job there is no job number, and the sidecar says
    nothing rather than something made up."""
    write_cell_status(tmp_path, status="running", combo={}, attempt=1)
    got = read_cell_status(tmp_path)
    assert "job_num" not in got and "choices" not in got
    assert _job_fields(tmp_path) is None
    # Never one field without the other: a reload needs both to skip hydra.yaml.
    write_cell_status(tmp_path, status="running", combo={}, attempt=1, job_num=2)
    got = read_cell_status(tmp_path)
    assert "job_num" not in got and "choices" not in got

    choices = {"model": "small", "hydra/env": None}
    write_cell_status(
        tmp_path, status="running", combo={}, attempt=1, job_num=2, choices=choices
    )
    got = read_cell_status(tmp_path)
    assert got["job_num"] == 2 and got["choices"] == choices
    assert _job_fields(tmp_path) == (2, choices)

    # The writer applies the reader's rule, and never coerces: a bool is not
    # job number 1, and a value that is not an option name is not recorded.
    for bad in [dict(job_num=True, choices={}), dict(job_num=2, choices={"m": 3})]:
        write_cell_status(tmp_path, status="running", combo={}, attempt=1, **bad)
        got = read_cell_status(tmp_path)
        assert "job_num" not in got and "choices" not in got, bad


def test_sidecar_job_fields_defers_to_a_hydra_yaml_it_cannot_examine(
    tmp_path, monkeypatch
):
    """Only a missing hydra.yaml means there is nothing to defer to. One that
    is there but cannot be examined sends the reload to the hydra.yaml path,
    which reports the problem as it always did.

    The failure is injected. An on-disk fixture (a regular file where the
    `.hydra` directory should be) is NotADirectoryError on POSIX but
    FileNotFoundError on Windows, where it reads as a missing hydra.yaml."""
    write_cell_status(
        tmp_path, status="completed", combo={}, attempt=1, job_num=5, choices={}
    )
    hydra_yaml = tmp_path / "hydra.yaml"
    hydra_yaml.write_text("hydra:\n  job:\n    num: 0\n")
    real_stat = Path.stat

    def stat(self, *args, **kwargs):
        if self.name == hydra_yaml.name:
            raise PermissionError(13, "Permission denied", str(self))
        return real_stat(self, *args, **kwargs)

    monkeypatch.setattr(Path, "stat", stat)
    assert _job_fields(tmp_path, hydra_yaml) is None


def test_sidecar_job_fields_without_the_file_it_read(tmp_path, monkeypatch):
    """A sidecar removed between its read and the age check (a concurrent
    resume or gc) has no claim over the hydra.yaml that is there."""
    from mushin import _resume

    monkeypatch.setattr(
        _resume, "read_cell_status", lambda d: {"job_num": 1, "choices": {}}
    )
    hydra_yaml = tmp_path / "hydra.yaml"
    hydra_yaml.write_text("hydra:\n  job:\n    num: 0\n")
    assert _job_fields(tmp_path, hydra_yaml) is None
    assert _job_fields(tmp_path) == (1, {})  # no hydra.yaml to defer to


@pytest.mark.parametrize(
    "job_num, choices",
    [
        ("3", {}),  # a string job number
        (True, {}),  # JSON true reads as a Python bool, an int subclass
        (True, {"model": "small"}),
        (3.0, {}),
        (None, {}),
        (3, ["adam"]),  # choices must map group names to option names
        (3, {"optimizer": 1}),
        (3, {"optimizer": "adam", "model": 2.5}),
        (3, None),  # mushin never writes a number without the choices
        (3, {"model": "???"}),  # not option names, as the hydra.yaml read has it
        (3, {"model": "${oc.env:MODEL}"}),
    ],
)
def test_sidecar_job_fields_rejects_what_hydra_does_not_write(
    tmp_path, job_num, choices
):
    payload = {"status": "completed", "combo": {}, "attempt": 1}
    payload["job_num"], payload["choices"] = job_num, choices
    (tmp_path / STATUS_FILE).write_text(json.dumps(payload))
    assert _job_fields(tmp_path) is None


@pytest.mark.parametrize(
    "job_num, choices",
    [(0, {}), (3, {"optimizer": None, "model": "small"})],
)
def test_sidecar_job_fields_accepts_what_hydra_writes(tmp_path, job_num, choices):
    payload = {"status": "completed", "combo": {}, "attempt": 1}
    payload["job_num"], payload["choices"] = job_num, choices
    (tmp_path / STATUS_FILE).write_text(json.dumps(payload))
    assert _job_fields(tmp_path) == (job_num, choices)


def test_no_sidecar_reads_as_none(tmp_path):
    assert read_cell_status(tmp_path) is None
    assert _job_fields(tmp_path) is None


def test_sidecar_job_fields_defers_to_a_newer_hydra_yaml(tmp_path):
    """Hydra writes hydra.yaml before the task writes the sidecar, so a
    sidecar older than hydra.yaml is a previous sweep's, and is not used. A
    missing hydra.yaml, or one of the same age, leaves the sidecar in use."""
    write_cell_status(
        tmp_path, status="completed", combo={}, attempt=1, job_num=5, choices={}
    )
    hydra_yaml = tmp_path / "hydra.yaml"
    assert _job_fields(tmp_path, hydra_yaml) == (5, {})  # no such file

    hydra_yaml.write_text("hydra:\n  job:\n    num: 0\n")
    t = (tmp_path / STATUS_FILE).stat().st_mtime_ns
    os.utime(hydra_yaml, ns=(t + 10**9, t + 10**9))
    assert _job_fields(tmp_path, hydra_yaml) is None
    os.utime(hydra_yaml, ns=(t, t))
    assert _job_fields(tmp_path, hydra_yaml) == (5, {})
    os.utime(hydra_yaml, ns=(t - 10**9, t - 10**9))
    assert _job_fields(tmp_path, hydra_yaml) == (5, {})


@pytest.mark.parametrize(
    "content",
    [
        b"{not json",
        b"\xff\xfe{}",  # not UTF-8
        b'{"job_num": ' + b"9" * 5000 + b"}",  # past Python's int digit limit
        b"[" * 100_000,  # nested past the recursion limit
    ],
    # pytest would otherwise name the cases after the bytes themselves (5,000
    # and 100,000 characters), which the Windows CI jobs could not handle.
    ids=["not-json", "not-utf8", "huge-int", "deep-nesting"],
)
def test_read_cell_status_treats_any_unreadable_file_as_corrupt(tmp_path, content):
    """A sweep dir may come from elsewhere; one planted or damaged sidecar
    must not make the whole directory unreadable."""
    (tmp_path / STATUS_FILE).write_bytes(content)
    assert read_cell_status(tmp_path) is None
    assert _job_fields(tmp_path) is None


def test_discover_last_ckpt_prefers_last_then_newest(tmp_path):
    assert discover_last_ckpt(tmp_path) is None
    (tmp_path / "epoch=0.ckpt").write_text("a")
    (tmp_path / "epoch=1.ckpt").write_text("b")
    newest = discover_last_ckpt(tmp_path)
    assert newest is not None and newest.suffix == ".ckpt"
    (tmp_path / "last.ckpt").write_text("c")
    assert discover_last_ckpt(tmp_path).name == "last.ckpt"


def test_resume_context_is_frozen():
    import dataclasses

    rc = ResumeContext(dir=None, is_resume=False, last_ckpt=None, attempt=1)
    with pytest.raises(dataclasses.FrozenInstanceError, match="is_resume"):
        rc.is_resume = True  # type: ignore[misc]
    assert rc.is_resume is False


def test_build_resume_context_combo_match_guard(tmp_path):
    from mushin._resume import build_resume_context, write_cell_status

    # first attempt of combo {"seed": 0}: fresh
    rc = build_resume_context(tmp_path, {"seed": 0})
    assert rc.is_resume is False and rc.attempt == 1 and rc.last_ckpt is None

    # a prior attempt of the SAME combo left a checkpoint -> resume it
    write_cell_status(tmp_path, status="failed", combo={"seed": 0}, attempt=1)
    (tmp_path / "last.ckpt").write_text("state")
    rc = build_resume_context(tmp_path, {"seed": 0})
    assert rc.is_resume is True and rc.attempt == 2
    assert rc.last_ckpt is not None and rc.last_ckpt.name == "last.ckpt"

    # SAME dir now queried for a DIFFERENT combo (numeric dir reused after a grid
    # change) -> must NOT resume or surface the other cell's checkpoint
    rc = build_resume_context(tmp_path, {"seed": 9})
    assert rc.is_resume is False and rc.attempt == 1 and rc.last_ckpt is None


def test_resume_context_is_public():
    import mushin

    assert mushin.ResumeContext is not None


def test_build_resume_context_tolerates_sidecar_missing_attempt(tmp_path):
    # A malformed / older-schema sidecar (has combo, lacks attempt) must not crash
    # the task wrapper — attempt degrades to 1.
    import json

    from mushin._resume import STATUS_FILE, build_resume_context

    (tmp_path / STATUS_FILE).write_text(
        json.dumps({"status": "failed", "combo": {"seed": 0}})
    )
    rc = build_resume_context(tmp_path, {"seed": 0})
    assert rc.is_resume is True
    assert rc.attempt == 1  # missing attempt -> 0 + 1


# A swept NaN or inf is stored tagged in a cell's record; every reader reads
# it as the value it was swept (#355).


def test_a_combo_reads_back_as_swept(tmp_path):
    import math

    combo = {
        "a": float("inf"),
        "b": -float("inf"),
        "c": float("nan"),
        "d": None,
        "e": [1, float("nan")],
    }
    write_cell_status(tmp_path, status="completed", combo=combo, attempt=1)
    back = read_cell_status(tmp_path)["combo"]
    assert back["a"] == float("inf") and back["b"] == -float("inf")
    assert math.isnan(back["c"]) and back["d"] is None
    assert back["e"][0] == 1 and math.isnan(back["e"][1])
    assert math.isnan(combo["c"])  # the caller's combo is not changed
    # A swept param named like the tag stays a param.
    write_cell_status(
        tmp_path, status="completed", combo={"__mushin_nonfinite__": "inf"}, attempt=1
    )
    assert read_cell_status(tmp_path)["combo"] == {"__mushin_nonfinite__": "inf"}


@pytest.mark.parametrize("value", [[], {}, ["inf"]])
def test_a_tag_shaped_value_that_is_not_a_tag_reads_as_stored(tmp_path, value):
    stored = {"x": {"__mushin_nonfinite__": value}}
    (tmp_path / STATUS_FILE).write_text(
        json.dumps({"status": "completed", "combo": stored})
    )
    assert read_cell_status(tmp_path)["combo"] == stored


def test_a_record_too_deep_to_restore_keeps_its_stored_combo(tmp_path, monkeypatch):
    """A combo nested deeper than the restore can recurse reads in its stored
    form, as it did before combos were restored. (How deep that is depends on
    the Python version, so the restore is made to raise.)"""
    from mushin import _sweep_io

    def too_deep(value):
        raise RecursionError

    monkeypatch.setattr(_sweep_io, "restore_combo_value", too_deep)
    stored = {"x": {"__mushin_nonfinite__": "nan"}}
    (tmp_path / STATUS_FILE).write_text(
        json.dumps({"status": "completed", "combo": stored})
    )
    record = read_cell_status(tmp_path)
    assert record is not None and record["combo"] == stored


class _NoText:
    def __str__(self):
        raise RuntimeError("no text")


@pytest.mark.parametrize(
    "stored, live, same",
    [
        ({"x": float("nan")}, {"x": float("nan")}, True),
        ({"x": None}, {"x": float("nan")}, False),
        ({"x": float("nan")}, {"x": None}, False),
        ({"x": float("inf")}, {"x": float("inf")}, True),
        ({"x": 1}, {"x": True}, False),
        ({"x": 1}, {"x": 1.0}, False),
        ({"x": [1, 2]}, {"x": (1, 2)}, True),
        ({"x": 1}, {"x": _NoText()}, False),
        (None, {}, False),
    ],
)
def test_same_cell_compares_combos_as_stored(stored, live, same):
    from mushin._resume import same_cell

    assert same_cell(stored, live) is same


def test_a_nan_cell_does_not_resume_a_none_cells_checkpoint(tmp_path):
    """A record from a swept None in a reused dir is another cell's: both
    were stored null before NaN was tagged."""
    write_cell_status(tmp_path, status="failed", combo={"x": None}, attempt=1)
    (tmp_path / "last.ckpt").write_text("weights of x=None")
    rc = build_resume_context(tmp_path, {"x": float("nan")})
    assert rc.is_resume is False and rc.last_ckpt is None


@pytest.mark.parametrize("x", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_swept_non_finite_cell_resumes_its_own_checkpoint(tmp_path, x):
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    _SEEN.clear()

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, mushin_resume=None):
            last = mushin_resume.last_ckpt
            _SEEN.append(None if last is None else last.read_text())
            if mushin_resume.attempt == 1:
                (Path.cwd() / "last.ckpt").write_text(f"x={x}")
                raise RuntimeError("first attempt fails")
            return dict(v=1.0)

    sweep = dict(x=multirun([x]), working_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(on_error="nan", **sweep)
    W().run(resume=True, **sweep)
    assert _SEEN == [None, f"x={x}"]


@pytest.mark.parametrize("x", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_resume_without_its_manifest_reuses_a_non_finite_cell(tmp_path, x):
    """The manifest is rebuilt from the cells' records when it is gone (a
    driver killed before its last save): a NaN cell keys as the live one."""
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    calls = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            calls.append(x)
            return dict(v=1.0)

    W().run(x=multirun([1.0, x]), working_dir=str(tmp_path))
    (tmp_path / "mushin_sweep_manifest.json").unlink()
    calls.clear()
    W().run(x=multirun([1.0, x]), working_dir=str(tmp_path), resume=True)
    assert calls == []


# A cell that takes a dir over records the checkpoints another cell left
# there, and is never handed them (#355 item 2).


def _old_ckpt(path, text):
    path.write_text(text)
    old = 10**9 * 1_600_000_000  # long before this test
    os.utime(path, ns=(old, old))


def test_a_cell_taking_a_dir_over_is_not_handed_its_checkpoints(tmp_path):
    write_cell_status(tmp_path, status="completed", combo={"x": 1}, attempt=1)
    _old_ckpt(tmp_path / "last.ckpt", "x=1")
    write_cell_status(tmp_path, status="running", combo={"x": 2}, attempt=1)
    assert read_cell_status(tmp_path)["foreign_ckpts"]["names"] == ["last.ckpt"]
    write_cell_status(tmp_path, status="failed", combo={"x": 2}, attempt=1)
    rc = build_resume_context(tmp_path, {"x": 2})
    assert rc.is_resume is True and rc.last_ckpt is None
    # Its own checkpoint, written since, is handed over.
    (tmp_path / "last.ckpt").write_text("x=2")
    rc = build_resume_context(tmp_path, {"x": 2})
    assert rc.last_ckpt is not None and rc.last_ckpt.read_text() == "x=2"


def test_a_cells_own_checkpoint_is_preferred_to_a_foreign_last(tmp_path):
    # Each run's records name it, as the runner's do: a record that names
    # no run and no fingerprint cannot show that the checkpoints beside it
    # are its own (`_same_fingerprint`).
    write_cell_status(
        tmp_path, status="completed", combo={"x": 1}, attempt=1, run_id="one"
    )
    _old_ckpt(tmp_path / "last.ckpt", "x=1")
    write_cell_status(
        tmp_path, status="running", combo={"x": 2}, attempt=1, run_id="two"
    )
    (tmp_path / "epoch=1.ckpt").write_text("x=2")
    write_cell_status(
        tmp_path, status="completed", combo={"x": 2}, attempt=1, run_id="two"
    )
    rc = build_resume_context(tmp_path, {"x": 2})
    assert rc.last_ckpt.name == "epoch=1.ckpt"


def test_a_cells_own_checkpoints_are_never_foreign(tmp_path):
    write_cell_status(
        tmp_path, status="running", combo={"x": 1}, attempt=1, run_id="one"
    )
    _old_ckpt(tmp_path / "last.ckpt", "x=1")
    write_cell_status(
        tmp_path, status="failed", combo={"x": 1}, attempt=1, run_id="one"
    )
    assert "foreign_ckpts" not in read_cell_status(tmp_path)
    assert build_resume_context(tmp_path, {"x": 1}).last_ckpt.read_text() == "x=1"


def test_a_second_grid_does_not_resume_from_the_firsts_weights(tmp_path):
    """The issue's case: a second sweep over another grid into the same
    working_dir reuses dir 0, and its failed cell's resume must not start
    from the first sweep's checkpoint (main handed it over)."""
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, mushin_resume=None):
            last = mushin_resume.last_ckpt
            seen.append(None if last is None else last.read_text())
            if x == 1:
                (Path.cwd() / "last.ckpt").write_text("weights of x=1")
                return dict(v=1.0)
            if mushin_resume.attempt == 1:
                raise RuntimeError("first attempt fails")
            return dict(v=float(x))

    W().run(x=multirun([1]), working_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(x=multirun([3]), working_dir=str(tmp_path), on_error="nan")
    W().run(x=multirun([3]), working_dir=str(tmp_path), resume=True)
    assert seen == [None, None, None]


@pytest.mark.parametrize("kind", ["dir", "Last.ckpt", "truncated"])
def test_a_foreign_checkpoint_of_any_shape_is_never_handed(tmp_path, kind):
    """A sharded checkpoint is a directory, a name may differ in case, and a
    copy may keep only whole seconds of a file's time: none of them is newer
    than the mark, so none is the new cell's (#355 review)."""
    write_cell_status(tmp_path, status="completed", combo={"x": 1}, attempt=1)
    old = 10**9 * 1_600_000_000 + 123_456_789
    if kind == "dir":
        path = tmp_path / "last.ckpt"
        path.mkdir()
        (path / "shard_0").write_text("x=1")
    else:
        path = tmp_path / ("Last.ckpt" if kind == "Last.ckpt" else "last.ckpt")
        path.write_text("x=1")
    os.utime(path, ns=(old, old))
    write_cell_status(tmp_path, status="running", combo={"x": 2}, attempt=1)
    if kind == "truncated":
        whole = old - old % 10**9
        os.utime(path, ns=(whole, whole))
    assert build_resume_context(tmp_path, {"x": 2}).last_ckpt is None


def test_an_unreadable_record_counts_as_another_cells(tmp_path):
    """A record that cannot be read may be another cell's: its checkpoints
    are not handed over (failing closed)."""
    _old_ckpt(tmp_path / "last.ckpt", "x=1")
    (tmp_path / STATUS_FILE).write_text("{not json")
    write_cell_status(tmp_path, status="running", combo={"x": 2}, attempt=1)
    assert build_resume_context(tmp_path, {"x": 2}).last_ckpt is None


def test_a_sample_fill_in_does_not_resume_from_an_earlier_cells_weights(tmp_path):
    """A cell `sample=` left out records its skip over the earlier cell's
    record; the run that fills it in is not handed that cell's checkpoint."""
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    seen = {}

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, mushin_resume=None):
            last = mushin_resume.last_ckpt
            seen[x] = None if last is None else last.read_text()
            (Path.cwd() / "last.ckpt").write_text(f"weights of x={x}")
            return dict(v=float(x))

    W().run(x=multirun([1, 2]), working_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(x=multirun([3, 4]), working_dir=str(tmp_path), sample=1)
    left_out = 4 if 3 in seen else 3
    W().run(x=multirun([3, 4]), working_dir=str(tmp_path), resume=True)
    assert seen[left_out] is None


def test_a_checkpoint_staged_with_an_old_time_is_the_cells_own(tmp_path):
    """`pre_task` may stage a checkpoint copied with its source's time
    (`shutil.copy2`), older than another cell's: it was not there when the
    cell took the dir over, so it is the cell's own (#390 review)."""
    import shutil

    write_cell_status(tmp_path, status="completed", combo={"x": 1}, attempt=1)
    (tmp_path / "last.ckpt").write_text("x=1")
    write_cell_status(tmp_path, status="running", combo={"x": 2}, attempt=1)
    source = tmp_path / "source"
    source.mkdir()
    _old_ckpt(source / "staged.ckpt", "x=2, staged")
    shutil.copy2(source / "staged.ckpt", tmp_path / "staged.ckpt")
    rc = build_resume_context(tmp_path, {"x": 2})
    assert rc.last_ckpt is not None and rc.last_ckpt.name == "staged.ckpt"


def test_the_guides_lightning_recipe_resumes_from_its_checkpoint(tmp_path):
    """#368: the resilience guide's Lightning recipe writes `last.ckpt` at the
    cell dir's top, where `last_ckpt` looks (and where another cell's
    checkpoints are set aside), so a resumed cell starts from it. Lightning's
    default folder, `lightning_logs/.../checkpoints/`, is not looked in.
    (tests/test_docs_claims.py checks that the guide shows this recipe.)"""
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import ModelCheckpoint

    from mushin import multirun
    from mushin.testing.lightning import SimpleLightningModule
    from mushin.workflows import MultiRunMetricsWorkflow

    _SEEN.clear()
    seen = _SEEN

    class Train(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed, mushin_resume=None):
            ckpt = mushin_resume.last_ckpt
            _SEEN.append(ckpt)
            trainer = pl.Trainer(
                default_root_dir=mushin_resume.dir,
                callbacks=[ModelCheckpoint(dirpath=mushin_resume.dir, save_last=True)],
                max_epochs=1 if ckpt is None else 2,
                limit_train_batches=2,
                limit_val_batches=1,
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
            )
            trainer.fit(SimpleLightningModule(), ckpt_path=ckpt)
            if ckpt is None:
                raise RuntimeError("preempted after its first epoch")
            return dict(epochs=float(trainer.current_epoch))

    wd = str(tmp_path / "s")
    with pytest.warns(UserWarning, match="failed"):
        Train().run(seed=multirun([0]), working_dir=wd, on_error="nan")
    resumed = Train()
    resumed.run(seed=multirun([0]), working_dir=wd, resume=True)
    assert seen[0] is None
    assert seen[1] is not None and Path(seen[1]).name == "last.ckpt"
    assert resumed.to_xarray()["epochs"].values.tolist() == [2.0]


@pytest.mark.parametrize("returns_none", [False, True], ids=["metrics", "none"])
def test_a_resume_whose_config_cannot_be_resolved_runs_the_cell(
    tmp_path, monkeypatch, returns_none
):
    """A resume whose config cannot be resolved has no fingerprint to check
    a completed cell's result against, so the cell runs (and fails, as its
    task cannot resolve the config either) instead of being reused, with a
    warning naming the cause; a later resume under a config that resolves
    runs it again. So too for a cell whose task returned None (#373).

    Regression: unreleased (E-core-04): the cell was reused in silence, a
    result presented as current under a config the run could not even
    compute. Before #396 the reuse also dropped the record's fingerprint,
    so a later resume under another config reused it unchecked; the record
    now keeps the one its result was computed under, since it is never
    reused under none."""
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    monkeypatch.delenv("MUSHIN_TEST_UNSET_VAR", raising=False)
    calls = []

    class T(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, lr):
            calls.append(lr)
            return None if returns_none else dict(v=float(lr))

    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T().run(lr=0.1, **sweep)
    with pytest.warns(UserWarning) as caught:
        unresolved = T()
        unresolved.run(lr="${oc.env:MUSHIN_TEST_UNSET_VAR}", resume=True, **sweep)
    said = [str(w.message) for w in caught]
    assert any(
        "its config could not be resolved" in m
        and "MUSHIN_TEST_UNSET_VAR" in m
        and "runs instead of being reused" in m
        for m in said
    ), said
    assert calls == [0.1]  # the task never ran: its config did not resolve
    assert not unresolved.is_complete
    record = json.loads((tmp_path / "0" / "mushin_cell_status.json").read_text())
    assert record["status"] == "failed"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = T()
        wf.run(lr=0.2, resume=True, **sweep)
    assert calls == [0.1, 0.2]
    assert wf.is_complete
    if not returns_none:
        assert float(wf.to_xarray()["v"].squeeze()) == 0.2


@pytest.mark.parametrize("then", ["changed", "unresolved"])
def test_a_record_without_fingerprints_is_not_reused_over_a_refused_one(
    tmp_path, monkeypatch, then
):
    """A sweep from before fingerprints, resumed by a mushin that records
    them on a narrower grid (its cell is reused into another dir, under the
    resume's fingerprint), then resumed under another lr, or one that cannot
    be resolved: the cell's fingerprinted record is refused, and its older
    record without fingerprints, which cannot be checked, is not reused in
    its place. The cell runs (or fails, when its config cannot be
    resolved), and the refusal is warned about.

    Regression: unreleased (R06): the record without fingerprints was
    reused, in silence, and stamped with the new lr's fingerprint, so every
    later resume under that lr kept the old lr's result; and a config that
    cannot be resolved was reused rather than run (the rule of
    `test_a_resume_whose_config_cannot_be_resolved_runs_the_cell`)."""
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    monkeypatch.delenv("MUSHIN_TEST_UNSET_VAR", raising=False)
    calls = []

    class T(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, lr):
            calls.append((x, lr))
            return dict(v=x * lr)

    wd = str(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        T().run(x=multirun([1, 2, 3, 4]), lr=1.0, working_dir=wd)
        for record in tmp_path.glob(f"*/{STATUS_FILE}"):  # before fingerprints
            data = json.loads(record.read_text())
            for key in ("config_hash", "code_hash", "code_deps", "format"):
                data.pop(key, None)
            record.write_text(json.dumps(data))
        T().run(x=multirun([4]), lr=1.0, working_dir=wd, resume=True)
    assert calls == [(1, 1.0), (2, 1.0), (3, 1.0), (4, 1.0)]  # x=4 reused
    lr = 2.0 if then == "changed" else "${oc.env:MUSHIN_TEST_UNSET_VAR}"
    wf = T()
    with pytest.warns(UserWarning) as caught:
        wf.run(x=multirun([4]), lr=lr, working_dir=wd, resume=True, on_error="nan")
    said = " ".join(str(w.message) for w in caught)
    if then == "changed":
        assert "completed under a different config" in said, said
        assert calls[-1] == (4, 2.0)
        assert wf.to_xarray()["v"].values.tolist() == [8.0]
    else:
        assert "its config could not be resolved" in said, said
        assert len(calls) == 4 and not wf.is_complete


def test_a_resume_reuses_a_completed_cell_that_returned_none(tmp_path):
    """#373: a cell whose task returned None wrote no metrics file, and its
    record says so (#364): a resume reuses it rather than running it again.
    A record that does not say so (an earlier version's) still runs."""
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    calls = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            calls.append(x)
            return None if x == 2 else dict(v=float(x))

    W().run(x=multirun([1, 2]), working_dir=str(tmp_path))
    calls.clear()
    wf = W()
    wf.run(x=multirun([1, 2]), working_dir=str(tmp_path), resume=True)
    assert calls == []
    values = wf.to_xarray()["v"].values.tolist()
    assert values[0] == 1.0 and values[1] != values[1] and wf.is_complete
    back = W().load_from_dir(tmp_path, "mushin_metrics.json")
    assert back.is_complete

    record = tmp_path / "1" / STATUS_FILE
    data = json.loads(record.read_text())
    del data["no_metrics"]
    record.write_text(json.dumps(data))
    W().run(x=multirun([1, 2]), working_dir=str(tmp_path), resume=True)
    assert calls == [2]


@pytest.mark.parametrize(
    "entry",
    [
        {"job_id": "12_3", "logs": "/s/.submitit/12_3", "unknown": "x"},
        {"logs": "/s/.submitit/12_3"},
        {"job_id": "", "logs": "/s"},
        {"job_id": "12_3", "logs": 5},
        "12_3",
    ],
    ids=["unknown key", "no job id", "empty", "not a string", "not a dict"],
)
def test_a_malformed_job_entry_is_not_written(tmp_path, entry):
    """Only an entry of the job's id, log folder, host and partition, each a
    non-empty string, is written; a malformed one carried from an old
    record is dropped (#345)."""
    write_cell_status(
        tmp_path, status="running", combo={"x": 1}, attempt=1, submitit=entry
    )
    assert "submitit" not in read_cell_status(tmp_path)


def test_a_job_entry_is_written_as_given(tmp_path):
    entry = {"job_id": "12_3", "logs": "/s/.submitit/12_3", "host": "n1"}
    write_cell_status(
        tmp_path, status="running", combo={"x": 1}, attempt=1, submitit=entry
    )
    assert read_cell_status(tmp_path)["submitit"] == entry


# A checkpoint written under one config or task code is not handed to an
# attempt under another (#391).


#: What the tasks `_ckpt_sweep` and `_table_sweep` make read: the list each
#: notes what it ran or was handed in, and whether it fails. Not values they
#: close over, which a task's code fingerprint covers: a task made to fail
#: would be another task's code, never handed the checkpoint the one before
#: it wrote, and a list it appends to another value at the resume.
_TASK_STATE: dict = {}


def _ckpt_sweep(seen, fail=False):
    """A workflow class whose task notes the checkpoint it was handed, writes
    its own naming its lr, and fails when ``fail``."""
    from mushin.workflows import MultiRunMetricsWorkflow

    _TASK_STATE.update(seen=seen, fail=fail)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, lr, mushin_resume=None):
            last = mushin_resume.last_ckpt
            _TASK_STATE["seen"].append(None if last is None else last.read_text())
            (Path.cwd() / "last.ckpt").write_text(f"lr={lr}")
            if _TASK_STATE["fail"]:
                raise RuntimeError("fails after its checkpoint")
            return dict(v=1.0)

    return W


def test_a_rerun_under_a_changed_config_is_not_handed_the_old_checkpoint(tmp_path):
    import warnings

    from mushin import multirun

    seen = []
    W = _ckpt_sweep(seen)
    W().run(x=multirun([1]), lr=0.1, working_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        W().run(x=multirun([1]), lr=0.2, working_dir=str(tmp_path), resume=True)
    assert seen == [None, None]


def test_an_interrupted_attempt_under_a_changed_config_starts_fresh(tmp_path):
    """Attempt 2 runs under a new lr and is not handed attempt 1's
    checkpoint; attempt 3, under attempt 2's lr, is handed attempt 2's."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, **sweep)
        _ckpt_sweep(seen, fail=True)().run(lr=0.2, resume=True, **sweep)
        _ckpt_sweep(seen)().run(lr=0.2, resume=True, **sweep)
    assert seen == [None, None, "lr=0.2"]


def test_a_rerun_with_changed_task_code_is_not_handed_the_old_checkpoint(tmp_path):
    import warnings

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    seen = []

    class First(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, mushin_resume=None):
            (Path.cwd() / "last.ckpt").write_text("first")
            raise RuntimeError("fails after its checkpoint")

    class Second(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, mushin_resume=None):
            last = mushin_resume.last_ckpt
            seen.append(None if last is None else last.read_text())
            return dict(v=2.0)

    sweep = dict(x=multirun([1]), working_dir=str(tmp_path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        First().run(on_error="nan", **sweep)
        Second().run(resume=True, **sweep)
    assert seen == [None]


# A sweep whose task trains in a module of its own: what it was handed goes to
# a file beside the sweep, one line an attempt.
_IMPORTED = """\
import os, sys
from pathlib import Path

import mushin
from recipe import LR

ROOT = Path(__file__).parent


@mushin.sweep
def exp(x, mushin_resume=None):
    last = mushin_resume.last_ckpt
    with open(ROOT / "handed.txt", "a") as f:
        print("nothing" if last is None else last.read_text(), file=f)
    ckpt = mushin_resume.dir / "last.ckpt"
    if last is None:
        ckpt.write_text(f"LR={LR}")
    end = os.environ["END"]
    if end == "raises":
        raise RuntimeError("fails after its checkpoint")
    if end == "killed":
        os._exit(1)
    return dict(lr=float(ckpt.read_text().removeprefix("LR=")))


if __name__ == "__main__":
    jobs = {}
    if os.environ["LAUNCHER"] != "basic":
        jobs = dict(
            launcher=os.environ["LAUNCHER"], launcher_config=dict(timeout_min=1)
        )
    ds = exp.run(x=mushin.multirun([1]), working_dir="s", resume=True, **jobs)
    print("LR", ds["lr"].item())
"""


@pytest.mark.parametrize(
    ("end", "launcher"),
    [
        ("completed", "basic"),
        ("raises", "basic"),
        ("killed", "basic"),
        # The driver outlives the job, and records its end over the record the
        # job left.
        pytest.param(
            "killed",
            "submitit_local",
            marks=pytest.mark.skipif(
                sys.platform == "win32",
                reason="submitit's local executor sends POSIX signals (SIGKILL) "
                "Windows lacks",
            ),
        ),
    ],
)
def test_a_rerun_after_an_edit_to_an_imported_module_starts_fresh(
    tmp_path, end, launcher
):
    """A cell run again after a module its task imports was edited is not
    handed the checkpoint the old module wrote, however the attempt that
    wrote it ended, and a warning names the module; one run again under the
    same module is handed it.

    Regression: 0.23.1: the cell was run again for the edit ("completed under
    a different code the task reaches"), and handed the old checkpoint, so a
    task that trains no further from a finished run's recorded the old
    module's result as the new one's."""
    (tmp_path / "exp.py").write_text(_IMPORTED)

    def run(lr, end):
        (tmp_path / "recipe.py").write_text(f"LR = {lr}\n")
        return subprocess.run(
            [sys.executable, "-B", "exp.py"],
            cwd=tmp_path,
            env={**os.environ, "END": end, "LAUNCHER": launcher},
            capture_output=True,
            text=True,
            timeout=120,
        )

    handed = tmp_path / "handed.txt"
    run(1.0, end)
    # A completed cell is reused, and waiting for a killed job takes a while.
    if end != "completed" and launcher == "basic":
        run(1.0, end)
        assert handed.read_text().splitlines() == ["nothing", "LR=1.0"]
    handed.write_text("")
    done = run(2.0, "completed")
    assert handed.read_text().splitlines() == ["nothing"], done.stderr
    assert "LR 2.0" in done.stdout
    said = " ".join(done.stderr.split())
    if launcher == "basic":  # a job's warnings are in its own log
        assert "code the task reaches (recipe (file)) changed since" in said


def test_a_job_that_recorded_nothing_keeps_the_code_of_the_checkpoints_there(
    tmp_path,
):
    """An attempt's record keeps the entries of the one it replaces that its
    own lacks, where that one's checkpoints go on: the next attempt compares
    its code with all the code they were written under. A completed cell's
    names its own attempt's code alone, which keys its cache entry."""
    from mushin._resume import checkpoint_of_other_code

    same = dict(config_hash="a", code_hash="c")

    def code(**files):
        return {"code": files}

    _write(tmp_path, "running", run_id="r1", code_deps=code(a="1", b="1"), **same)
    (tmp_path / "last.ckpt").write_text("own")
    # Its driver could not import b.
    _write(tmp_path, "failed", run_id="r2", code_deps=code(a="1", c="1"), **same)
    joined = code(a="1", b="1", c="1")
    assert read_cell_status(tmp_path)["code_deps"] == joined
    # Nor say what the job ran.
    _write(tmp_path, "failed", run_id="r3", code_deps=None, **same)
    assert read_cell_status(tmp_path)["code_deps"] == joined
    assert discover_last_ckpt(tmp_path).read_text() == "own"
    now = code(a="1", b="2")
    assert checkpoint_of_other_code(
        tmp_path, {"x": 1}, "r4", code_deps=now, **same
    ) == (tmp_path / "last.ckpt", ["b"])
    _write(tmp_path, "running", run_id="r4", code_deps=now, **same)
    assert discover_last_ckpt(tmp_path) is None
    assert read_cell_status(tmp_path)["code_deps"] == now
    _write(tmp_path, "completed", run_id="r4", code_deps=code(a="1"), **same)
    assert read_cell_status(tmp_path)["code_deps"] == code(a="1")


def test_a_rerun_under_the_same_config_is_handed_its_checkpoint(tmp_path):
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1]), lr=0.1, working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(**sweep)
        _ckpt_sweep(seen)().run(resume=True, **sweep)
    assert seen == [None, "lr=0.1"]


def test_a_record_without_a_fingerprint_hands_its_checkpoint(tmp_path):
    """A record from before fingerprints (no config_hash or code_hash)
    cannot be compared, so its checkpoint is handed, as resume reuse treats
    a missing hash."""
    import json
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, **sweep)
        status = tmp_path / "0" / "mushin_cell_status.json"
        record = json.loads(status.read_text())
        # Before fingerprints, and before records had a format.
        record.pop("config_hash"), record.pop("code_hash"), record.pop("format")
        status.write_text(json.dumps(record))
        _ckpt_sweep(seen)().run(lr=0.2, resume=True, **sweep)
    assert seen == [None, "lr=0.1"]


def _write(d, status, *, run_id, config_hash, code_hash="c", code_deps=None):
    write_cell_status(
        d,
        status=status,
        combo={"x": 1},
        attempt=1,
        config_hash=config_hash,
        code_hash=code_hash,
        code_deps=code_deps,
        run_id=run_id,
    )


def test_a_record_of_the_same_run_keeps_its_checkpoints_whatever_its_hash(tmp_path):
    """A requeued attempt, or another task of the job, rebuilds its config
    and can resolve a clock or a rank differently; within one run the
    checkpoint is still this cell's own (#391)."""
    _write(tmp_path, "running", run_id="r1", config_hash="a")
    (tmp_path / "last.ckpt").write_text("own")
    _write(tmp_path, "running", run_id="r1", config_hash="b")
    assert discover_last_ckpt(tmp_path).read_text() == "own"


def test_a_record_without_a_fingerprint_does_not_hand_on_the_old_checkpoint(tmp_path):
    """An attempt whose config cannot be fingerprinted cannot be told from a
    changed one: it marks the checkpoints there, and a later attempt is not
    handed them either (#391)."""
    _write(tmp_path, "running", run_id="r1", config_hash="a")
    (tmp_path / "last.ckpt").write_text("lr=0.1")
    _write(tmp_path, "running", run_id="r2", config_hash=None)
    _write(tmp_path, "failed", run_id="r2", config_hash=None)
    _write(tmp_path, "running", run_id="r3", config_hash="b")
    assert discover_last_ckpt(tmp_path) is None


class _Optimizer:
    """An object a resolver builds into a config: mushin has no faithful
    text of it, so the config has no fingerprint."""

    def __init__(self, lr):
        self.lr = lr


@pytest.fixture
def optimizer():
    """``${mushin_test_optimizer:<lr>}`` resolves to a config that holds an
    `_Optimizer` (one that allows objects, as a task's resolution keeps
    it); the resolver is cleared after the test."""
    from omegaconf import OmegaConf

    def build(lr):
        held = {"optimizer": _Optimizer(lr)}
        return OmegaConf.create(held, flags={"allow_objects": True})

    OmegaConf.register_new_resolver("mushin_test_optimizer", build)
    yield "${mushin_test_optimizer:%s}"
    OmegaConf.clear_resolver("mushin_test_optimizer")


def test_a_resume_of_a_config_with_no_fingerprint_starts_fresh(tmp_path, optimizer):
    """A config a resolver fills with an object has no fingerprint, so the
    checkpoint an earlier run of it left cannot be shown to be this run's
    config: a resume is not handed it (here the object's settings changed),
    and a warning says the cell trains from scratch.

    Regression: a record with no config hash beside a new one with none
    counted as the same config, so the resume under lr=0.2 resumed from the
    checkpoint lr=0.1 left."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ckpt_sweep(seen, fail=True)().run(lr=optimizer % 0.1, **sweep)
        assert seen == [None]
        _ckpt_sweep(seen)().run(lr=optimizer % 0.2, resume=True, **sweep)
    assert seen == [None, None]
    said = [str(w.message) for w in caught if "trains from scratch" in str(w.message)]
    assert len(said) == 1, [str(w.message) for w in caught]
    assert "its config could not be fingerprinted" in said[0]
    assert "_Optimizer" in said[0] and "(last.ckpt)" in said[0]


@pytest.mark.parametrize(
    "earlier, now, refused",
    [
        pytest.param(
            dict(config_hash=None, code_hash="c"),
            dict(config_hash=None, code_hash="c"),
            ["config", "earlier config"],
            id="no config fingerprint",
        ),
        # The earlier run had none: a record of a format holds every
        # fingerprint its run had, so it is of no config this one can match.
        pytest.param(
            dict(config_hash=None, code_hash="c"),
            dict(config_hash="a", code_hash="c"),
            ["earlier config"],
            id="no config fingerprint earlier",
        ),
        pytest.param(
            dict(config_hash="a", code_hash=None),
            dict(config_hash="a", code_hash="c"),
            ["earlier task code"],
            id="no task source earlier",
        ),
        pytest.param(
            dict(config_hash="a", code_hash="c"),
            dict(config_hash="a", code_hash=None),
            ["task code"],
            id="task source lost since",
        ),
        # Neither run's task has source: its completed cells are reused
        # (a resume does not see an edit to such a task, which run() warns
        # of), so its checkpoints are handed on alike.
        pytest.param(
            dict(config_hash="a", code_hash=None),
            dict(config_hash="a", code_hash=None),
            None,
            id="no task source in either run",
        ),
    ],
)
def test_a_requeued_attempt_with_no_fingerprint_keeps_its_checkpoints(
    tmp_path, earlier, now, refused
):
    """Within one run an attempt's checkpoints stay its cell's, with no
    fingerprint of its config or of its task's code (a requeue of the job);
    an attempt of another run is not handed them where it cannot show it
    is of the config and task code that left them, and is warned of no more
    than the fingerprint it lacks."""
    from mushin._resume import checkpoint_refused

    _write(tmp_path, "running", run_id="r1", **earlier)
    (tmp_path / "last.ckpt").write_text("own")
    _write(tmp_path, "failed", run_id="r1", **earlier)
    assert checkpoint_refused(tmp_path, {"x": 1}, "r1", **earlier) is None
    _write(tmp_path, "running", run_id="r1", **earlier)  # the requeue
    assert discover_last_ckpt(tmp_path).read_text() == "own"
    assert checkpoint_refused(tmp_path, {"x": 1}, "r2", **now) == (
        None if refused is None else (tmp_path / "last.ckpt", refused)
    )
    _write(tmp_path, "running", run_id="r2", **now)  # another run's attempt
    found = discover_last_ckpt(tmp_path)
    assert (found is None) == (refused is not None)


def test_a_skipped_record_passes_on_the_checkpoint_it_found(tmp_path):
    """A cell left out of a run (``sample=``, the budget) records the
    fingerprint it found, and the checkpoints beside it go on to the next
    attempt as they would have from the record it replaced: here one under
    a config of the same hash, neither run's task having had source."""
    _write(tmp_path, "running", run_id="r1", config_hash="a", code_hash=None)
    (tmp_path / "last.ckpt").write_text("lr=0.1")
    _write(tmp_path, "failed", run_id="r1", config_hash="a", code_hash=None)
    _write(tmp_path, "skipped", run_id="r2", config_hash="a", code_hash=None)
    assert "foreign_ckpts" not in read_cell_status(tmp_path)
    _write(tmp_path, "running", run_id="r3", config_hash="a", code_hash=None)
    assert discover_last_ckpt(tmp_path).read_text() == "lr=0.1"


def test_a_skipped_record_passes_on_no_checkpoint_of_a_task_with_no_source(
    tmp_path,
):
    """The checkpoint of a run whose task had no source goes to no run whose
    task has one: that run cannot show its task's code is the code that
    wrote it. A record of a format holds each fingerprint its run had, so
    the one it lacks is no sign of a record from before fingerprints.

    Regression: the skipped record passed it on to the next run with task
    source, as one from before fingerprints, whatever its code."""
    from mushin._resume import checkpoint_refused

    _write(tmp_path, "running", run_id="r1", config_hash="a", code_hash=None)
    (tmp_path / "last.ckpt").write_text("lr=0.1")
    _write(tmp_path, "failed", run_id="r1", config_hash="a", code_hash=None)
    _write(tmp_path, "skipped", run_id="r2", config_hash="a", code_hash=None)
    assert checkpoint_refused(tmp_path, {"x": 1}, "r3", "a", "c") == (
        tmp_path / "last.ckpt",
        ["earlier task code"],
    )
    _write(tmp_path, "running", run_id="r3", config_hash="a", code_hash="c")
    assert discover_last_ckpt(tmp_path) is None


def test_a_record_from_before_fingerprints_still_hands_its_checkpoint(tmp_path):
    """A record with no format may be from before mushin took fingerprints:
    its checkpoints go to the next run as its completed result is reused,
    so a sweep begun under that mushin resumes after an upgrade."""
    from mushin._resume import checkpoint_refused, lacked_fingerprints

    _write(tmp_path, "running", run_id="r1", config_hash=None, code_hash=None)
    (tmp_path / "last.ckpt").write_text("lr=0.1")
    _write(tmp_path, "failed", run_id="r1", config_hash=None, code_hash=None)
    status = tmp_path / STATUS_FILE
    record = json.loads(status.read_text())
    assert lacked_fingerprints(record, "c") == ["config", "task code"]
    del record["format"]
    status.write_text(json.dumps(record))
    assert lacked_fingerprints(record, "c") == []
    assert checkpoint_refused(tmp_path, {"x": 1}, "r2", "a", "c") is None
    _write(tmp_path, "running", run_id="r2", config_hash="a", code_hash="c")
    assert discover_last_ckpt(tmp_path).read_text() == "lr=0.1"


@pytest.mark.parametrize("fails", [False, True], ids=["completed", "killed"])
def test_a_cell_whose_config_had_no_fingerprint_matches_no_later_config(
    tmp_path, optimizer, fails
):
    """T19 (#419): a config a resolver fills with an object has no
    fingerprint, and the record of its cell holds none. A resume under
    another config that has one neither reuses the cell's result nor hands
    it the cell's checkpoint: the cell trains from scratch, with a warning
    saying why.

    Regression: the record read as one from before fingerprints. The
    completed cell was reused unchecked, with a warning that it was recorded
    before mushin fingerprinted its config, and a killed one was handed the
    checkpoint the other config left."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=fails)().run(lr=optimizer % 0.1, **sweep)
    assert seen == [None]
    assert "config_hash" not in read_cell_status(tmp_path / "0")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf = _ckpt_sweep(seen)()
        wf.run(lr=0.2, resume=True, **sweep)
    said = [str(w.message) for w in caught]
    assert seen == [None, None], said
    assert wf.is_complete
    lacked = "the run that recorded it had no fingerprint of its config"
    scratch = [m for m in said if "trains from scratch" in m]
    assert len(scratch) == 1 and lacked in scratch[0], said
    if not fails:
        runs = [m for m in said if "runs instead of being reused" in m]
        assert len(runs) == 1 and lacked in runs[0], said
    assert not any("before mushin fingerprinted" in m for m in said), said
    # The cell now holds this run's fingerprint: a resume under it reuses
    # the cell, in silence.
    seen.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ckpt_sweep(seen)().run(lr=0.2, resume=True, **sweep)
    assert seen == []
    assert not [w for w in caught if "resume:" in str(w.message)]


def test_a_cell_sample_left_out_keeps_its_checkpoint_for_its_config(tmp_path):
    """A cell `sample=` leaves out records no attempt: its record keeps the
    fingerprint of the attempt that left the checkpoint, so a later run under
    that config is handed it, and one under another config is not (#391)."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1, 2]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, **sweep)
        _ckpt_sweep(seen, fail=True)().run(lr=0.2, sample=1, **sweep)
        seen.clear()
        _ckpt_sweep(seen)().run(lr=0.1, resume=True, **sweep)
    assert sorted(map(str, seen)) == ["None", "lr=0.1"]


def test_a_cell_sample_left_out_keeps_a_record_from_before_fingerprints(tmp_path):
    """A cell `sample=` leaves out over a record with no format (one that may
    be from before mushin took fingerprints) records no more than it did:
    the next run is handed the checkpoint, as a resume over that record is.

    Regression: unreleased (review of #600): the skipped record took this
    mushin's format with the old record's missing hashes, and so read as a
    run whose config had no fingerprint: the cell trained from scratch."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1, 2]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, **sweep)
    for cell in ("0", "1"):
        status = tmp_path / cell / STATUS_FILE
        record = json.loads(status.read_text())
        for key in ("format", "config_hash", "code_hash"):
            record.pop(key, None)
        status.write_text(json.dumps(record))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, sample=1, **sweep)
    left_out = [
        c for c in ("0", "1") if read_cell_status(tmp_path / c)["status"] == "skipped"
    ]
    assert len(left_out) == 1
    assert "format" not in read_cell_status(tmp_path / left_out[0])
    seen.clear()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _ckpt_sweep(seen)().run(lr=0.1, resume=True, **sweep)
    said = [str(w.message) for w in caught]
    assert seen == ["lr=0.1", "lr=0.1"], said
    assert not any("trains from scratch" in m for m in said), said


def test_a_cell_the_budget_skips_keeps_its_checkpoint_for_its_config(tmp_path):
    """A cell the wall-clock budget skips records no attempt either: a later
    run under the config that left its checkpoint is handed it (#391)."""
    import warnings

    from mushin import multirun

    seen = []
    sweep = dict(x=multirun([1, 2]), working_dir=str(tmp_path), on_error="nan")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ckpt_sweep(seen, fail=True)().run(lr=0.1, **sweep)
        # The first cell starts the clock and runs; the second is past it.
        _ckpt_sweep(seen, fail=True)().run(
            lr=0.2, resume=True, max_total_seconds=1e-6, **sweep
        )
        assert len(seen) == 3
        seen.clear()
        _ckpt_sweep(seen)().run(lr=0.1, resume=True, **sweep)
    assert seen == [None, "lr=0.1"]


# --------------------------------------------------------------------------
# The config fingerprint: every config has one, and it tells configs apart by
# type. A record it cannot check against this run's config is never reused.


class _Split(enum.Enum):
    TRAIN = 1
    TEST = 2


@dataclass
class _EnumKeyed:
    """A structured config with an enum-keyed dict its task never reads."""

    labels: dict[_Split, str] = field(default_factory=lambda: {_Split.TRAIN: "t"})
    table: dict[str, int] = field(default_factory=lambda: {"k": 1})


def _config_of(kind: str, variant: int):
    """The workflow config of a sweep (``kind``), as run first (``variant``
    0) and then under a change the old fingerprint did not see (1)."""
    from hydra_zen import make_config

    if kind == "mixed keys":
        return make_config(table={0: "bg", "k": (1, 100)[variant]})
    if kind == "enum keys":
        return make_dataclass_config(variant)
    if kind == "int or str key":
        return make_config(table=({0: "bg"}, {"0": "bg"})[variant])
    return make_config(table={"zero": "bg", "k": (1, 100)[variant]})


def make_dataclass_config(variant: int):
    """`_EnumKeyed` whose table holds ``k`` 1, or 100."""

    @dataclass
    class Changed(_EnumKeyed):
        table: dict[str, int] = field(default_factory=lambda: {"k": (1, 100)[variant]})

    return Changed


def _table_sweep(calls: list):
    """A workflow whose task notes each ``x`` it runs in ``calls`` (module
    state, not a value it closes over: its code fingerprint covers those)."""
    from mushin.workflows import MultiRunMetricsWorkflow

    _TASK_STATE.update(calls=calls)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, table):
            _TASK_STATE["calls"].append(x)
            add = table.get("k", 1 if 0 in table else 100)
            return dict(v=float(10 * x + add))

    return W


_CONFIG_KINDS = ["plain", "mixed keys", "enum keys", "int or str key"]


@pytest.mark.parametrize("kind", _CONFIG_KINDS)
def test_a_resume_under_a_changed_config_of_any_keys_runs_the_cells(tmp_path, kind):
    """A resume under a changed config re-runs its cells, with a warning,
    whatever the config's keys; under the same config it reuses them in
    silence.

    Regression: a dict keyed by keys of mixed types, or by an enum (here one
    the task never reads), left the whole config with no fingerprint, and a
    resume under another config reused every cell in silence; and ``{0:
    ...}`` and ``{"0": ...}`` shared one fingerprint, so a resume after
    changing one to the other reused the old results too."""
    import warnings

    from mushin import multirun

    calls = []
    W = _table_sweep(calls)
    sweep = dict(x=multirun([1, 2]), working_dir=str(tmp_path))
    W(_config_of(kind, 0)).run(**sweep)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        same = W(_config_of(kind, 0))
        same.run(resume=True, **sweep)
    assert calls == [1, 2] and not caught, [str(w.message) for w in caught]
    assert same.to_xarray()["v"].values.tolist() == [11.0, 21.0]
    changed = W(_config_of(kind, 1))
    with pytest.warns(UserWarning, match="completed under a different config"):
        changed.run(resume=True, **sweep)
    assert calls == [1, 2, 1, 2]
    assert changed.to_xarray()["v"].values.tolist() == [110.0, 120.0]


def _earlier_mushins_payload(data) -> str:
    """The text mushin 0.22.1 and earlier hashed for a resolved config,
    written out here so it cannot move with the code: what it raised, the
    config had no fingerprint."""
    return json.dumps(data, sort_keys=True, default=str)


@pytest.mark.parametrize("kind", _CONFIG_KINDS)
def test_a_record_of_an_earlier_mushins_config_fingerprint(tmp_path, monkeypatch, kind):
    """A sweep recorded by mushin 0.22.1 or earlier resumes under the same
    config: a config of JSON's own types has the fingerprint it had, so its
    cells are reused; any other has a new one, which the old one cannot be
    checked against (it did not tell this config from others), so its cells
    run once, with a warning saying why, not that the config changed."""
    import warnings

    from mushin import _resume, multirun

    calls = []
    W = _table_sweep(calls)
    sweep = dict(x=multirun([1, 2]), working_dir=str(tmp_path))
    with monkeypatch.context() as earlier:
        earlier.setattr(_resume, "_config_payload", _earlier_mushins_payload)
        W(_config_of(kind, 0)).run(**sweep)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wf = W(_config_of(kind, 0))
        wf.run(resume=True, **sweep)
    said = [str(w.message) for w in caught]
    assert wf.to_xarray()["v"].values.tolist() == [11.0, 21.0]
    if kind == "plain":
        assert calls == [1, 2] and not said, said
        return
    assert calls == [1, 2, 1, 2]
    assert len(said) == 2 and all(
        "recorded by mushin 0.22.1 or earlier" in m and "runs again, once" in m
        for m in said
    ), said
    calls.clear()  # its records now hold this run's fingerprint
    W(_config_of(kind, 0)).run(resume=True, **sweep)
    assert calls == []


def test_a_record_with_no_config_fingerprint_is_not_reused_under_none(
    tmp_path, monkeypatch
):
    """A resume whose config has no fingerprint runs the cell whatever its
    record holds: one with no config fingerprint of its own either is not
    reused unchecked.

    Regression: a record and a run that both lacked one reused the cell in
    silence, the result of a config the run could not compare."""
    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    monkeypatch.delenv("MUSHIN_TEST_UNSET_VAR", raising=False)
    calls = []

    class T(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, lr):
            calls.append(lr)
            return dict(v=float(lr))

    sweep = dict(x=multirun([1]), working_dir=str(tmp_path), on_error="nan")
    T().run(lr=0.1, **sweep)
    record = tmp_path / "0" / STATUS_FILE
    data = json.loads(record.read_text())
    del data["config_hash"]
    record.write_text(json.dumps(data))
    unresolved = T()
    with pytest.warns(UserWarning) as caught:
        unresolved.run(lr="${oc.env:MUSHIN_TEST_UNSET_VAR}", resume=True, **sweep)
    said = " ".join(str(w.message) for w in caught)
    assert "its config could not be resolved" in said, said
    assert calls == [0.1] and not unresolved.is_complete


def _typed_same(a, b) -> bool:
    """Whether two resolved configs are the same values of the same types
    at every depth (``1``, ``1.0``, ``True`` and ``"1"`` differ, as do
    ``0.0`` and ``-0.0``; a dict's order does not matter; NaN is NaN)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        ka = {(type(k), repr(k)): v for k, v in a.items()}
        kb = {(type(k), repr(k)): v for k, v in b.items()}
        return ka.keys() == kb.keys() and all(_typed_same(ka[k], kb[k]) for k in ka)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_typed_same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        return repr(a) == repr(b)
    return a == b


_KEYS = st.one_of(
    st.text(max_size=2),
    st.integers(-2, 2),
    st.booleans(),
    st.floats(allow_nan=False, allow_infinity=False, width=16),
    st.sampled_from(list(_Split)),
    st.binary(max_size=2),
)
_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(-2, 2),
    st.floats(width=16),
    st.text(max_size=2),
    st.binary(max_size=2),
    st.sampled_from(list(_Split)),
    st.text(max_size=2).map(lambda t: PurePosixPath("data", t or "x")),
)
_CONFIGS = st.recursive(
    _LEAVES,
    lambda c: (
        st.lists(c, max_size=3)
        | st.lists(c, max_size=2).map(tuple)
        | st.dictionaries(_KEYS, c, max_size=3)
    ),
    max_leaves=6,
).map(lambda v: {"cfg": v})


@settings(deadline=None)
@given(data=st.data(), one=_CONFIGS)
@example(data=None, one={"cfg": {0: "a"}})
@example(data=None, one={"cfg": {True: "a"}})
@example(data=None, one={"cfg": PurePosixPath("data/x")})
@example(data=None, one={"cfg": _Split.TRAIN})
@example(data=None, one={"cfg": b"ab"})
def test_every_config_has_a_fingerprint_that_tells_it_apart(data, one):
    """Every config OmegaConf resolves to (keys and values of any type it
    holds) has a fingerprint, and two have one fingerprint exactly when they
    are the same values of the same types.

    Regression: keys of mixed types or of an enum or bytes left a config
    with none, and ``{0: x}`` and ``{"0": x}``, ``{True: x}`` and ``{"true":
    x}``, a path and its text, an enum member and its text, bytes and their
    ``str``, shared one."""
    from mushin._resume import resolved_config_hash

    if data is None:  # an example: against its look-alike in text
        cfg = one["cfg"]
        look_alike = {
            dict: lambda d: {str(k).lower(): v for k, v in d.items()},
            PurePosixPath: str,
            _Split: str,
            bytes: str,
        }[type(cfg)]
        other = {"cfg": look_alike(cfg)}
    else:
        other = data.draw(st.one_of(st.just(one), _CONFIGS))
    first, second = resolved_config_hash(one), resolved_config_hash(other)
    assert first is not None and second is not None
    assert (first == second) == _typed_same(one, other)


@settings(deadline=None)
@given(
    cfg=st.recursive(
        st.one_of(
            st.none(), st.booleans(), st.integers(), st.floats(), st.text(max_size=3)
        ),
        lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=2), c),
        max_leaves=8,
    )
)
def test_a_json_configs_fingerprint_is_the_one_earlier_mushins_recorded(cfg):
    """A config of JSON's own types, what an ordinary config resolves to, has
    the fingerprint mushin always took of it (written out here so it cannot
    move with the code): its recorded sweeps resume, and its ``cache_dir``
    entries hit."""
    import hashlib

    from mushin._resume import resolved_config_hash

    data = {"cfg": cfg}
    payload = json.dumps(data, sort_keys=True, default=str)
    assert (
        resolved_config_hash(data) == hashlib.sha256(payload.encode()).hexdigest()[:16]
    )


def test_a_config_value_with_no_faithful_text_has_no_fingerprint_and_says_why():
    """A value a resolver returns that mushin cannot write faithfully (an
    object of an arbitrary class) leaves the config with no fingerprint, and
    the resume's warning names it; its ``str`` (a memory address, or a text
    another value shares) is not taken for it."""
    from mushin._resume import resolved_config_error, resolved_config_hash
    from mushin.workflows import _config_failure

    class Opaque:
        pass

    cfg = {"model": {"head": Opaque()}}
    assert resolved_config_hash(cfg) is None
    assert isinstance(resolved_config_error(cfg), TypeError)
    assert "Opaque" in _config_failure(cfg)
    # A set and a tuple a resolver returns have a faithful text.
    assert resolved_config_hash({"s": {1, 2}}) == resolved_config_hash({"s": {2, 1}})
    assert resolved_config_hash({"t": (1, 2)}) != resolved_config_hash({"t": [1, 2]})
