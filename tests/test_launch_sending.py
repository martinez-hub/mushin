# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The sending record (`mushin._jobs.record_sending`): written before a
launch's jobs are sent, removed once its launch file names them. A driver
stopped in between leaves jobs nothing else names, and the record stops a
later run until someone has looked.

Found by a model of the launch protocol (checked with TLC); no release had
it. The runs that write the record through the local launcher are in
tests/test_submitit_local.py; these tests cover the record itself, its
readers, and how the launcher makes out what a submission that raised had
sent, on SLURM, which no test reaches.
"""

from __future__ import annotations

import inspect
import json
import logging
import re
import subprocess
from pathlib import Path

import pytest

import mushin
from mushin import _jobs, multirun

RUN = "ab" * 16
OTHER = "cd" * 16


@mushin.sweep
def _square(seed):
    return dict(v=float(seed) ** 2)


def _record(root: Path, run_id=RUN, first=0, executor="slurm", nums=(0, 1)):
    return _jobs.record_sending(
        _jobs.launch_path(root, run_id, first),
        run_id=run_id,
        executor=executor,
        folder=str(root / ".submitit"),
        host="node1",
        nums=nums,
    )


def test_a_record_is_read_back_as_written(tmp_path):
    path = _record(tmp_path)
    assert path == tmp_path / "mushin_jobs" / f"{RUN}.0.sending"
    records, bad = _jobs.read_sendings(tmp_path)
    assert bad == []
    assert records == [
        _jobs.Sending(path, RUN, "slurm", str(tmp_path / ".submitit"), "node1", (0, 1))
    ]
    # Not a launch file: the launch readers pass it over.
    assert _jobs.read_launches(tmp_path) == ([], [])


def test_a_record_beside_its_launch_file_says_nothing_more(tmp_path):
    """The driver wrote the launch file, and was stopped before it removed
    the record: the file names every job the record stands for."""
    path = _record(tmp_path)
    launch = path.with_suffix(".json")
    launch.write_text("{}", encoding="utf-8")
    assert _jobs.read_sendings(tmp_path) == ([], [])
    _jobs.forget_launch(launch)
    assert not path.exists()


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        json.dumps([]),
        json.dumps({"schema": 0}),
        json.dumps(
            {
                "schema": _jobs.SCHEMA,
                "run_id": RUN,
                "executor": "pbs",
                "folder": "f",
                "host": "h",
                "nums": [0],
            }
        ),
        json.dumps(
            {
                "schema": _jobs.SCHEMA,
                "run_id": RUN,
                "executor": "local",
                "folder": "f",
                "host": "h",
                "nums": [True],
            }
        ),
    ],
)
def test_a_record_that_cannot_be_read_is_reported_as_such(tmp_path, content):
    path = tmp_path / "mushin_jobs" / f"{RUN}.0.sending"
    path.parent.mkdir()
    path.write_text(content, encoding="utf-8")
    assert _jobs.read_sendings(tmp_path) == ([], [path])
    with pytest.raises(RuntimeError, match=re.escape(f"{path} (cannot be read)")):
        _jobs.refuse_live_launches(tmp_path)


def test_each_record_says_where_to_look_for_its_jobs(tmp_path):
    slurm = _record(tmp_path)
    local = _record(tmp_path, OTHER, 4, executor="local", nums=(4,))
    records, _ = _jobs.read_sendings(tmp_path)
    by_path = dict(zip((r.path for r in records), _jobs.sending_lines(records, [])))
    assert by_path[slurm].startswith(f"{slurm} (run {RUN}, 2 cells from number 0)")
    assert "`squeue --me`" in by_path[slurm]
    assert "`scancel <id>`" in by_path[slurm]
    assert repr(str(tmp_path / ".submitit")) in by_path[slurm]
    assert by_path[local].startswith(f"{local} (run {OTHER}, cell 4)")
    assert f"`ps -ef | grep {tmp_path / '.submitit'}`" in by_path[local]
    assert "on host 'node1'" in by_path[local]


def test_a_record_only_of_another_run_does_not_stop_collecting_this_one(tmp_path):
    _record(tmp_path, OTHER)
    _jobs._refuse_sending(tmp_path, "mushin.collect", RUN)
    with pytest.raises(RuntimeError, match="mushin.collect found that a run"):
        _jobs._refuse_sending(tmp_path, "mushin.collect", OTHER)


def test_a_record_it_cannot_remove_is_logged_with_its_path(
    tmp_path, monkeypatch, caplog
):
    path = _record(tmp_path)

    def unlink(self, missing_ok=False):
        raise PermissionError("read-only")

    monkeypatch.setattr(Path, "unlink", unlink)
    with caplog.at_level(logging.WARNING, logger="mushin"):
        _jobs.forget_sending(path)
    assert repr(str(path)) in caplog.text
    assert "refuses to start until it is deleted" in caplog.text


def test_a_left_record_stops_run_and_collect_and_show_and_cancel_warn(tmp_path):
    """A run left a record (its driver was stopped while it sent jobs):
    `run()` and `mushin.collect` refuse the dir, writing nothing, until it
    is deleted; `mushin.show` and `mushin.cancel` warn of it."""
    wd = tmp_path / "s"
    _square.run(seed=multirun([0, 1]), working_dir=str(wd))
    run_id = mushin.show(wd).progress.run_id
    path = _record(wd, run_id, first=0, nums=(0, 1))
    written = sorted(p.relative_to(wd) for p in wd.rglob("*"))
    with pytest.raises(RuntimeError, match=re.escape(str(path))) as refused:
        _square.run(seed=multirun([0, 1, 2]), working_dir=str(wd), resume=True)
    assert "run() found that a run stopped while it sent jobs" in str(refused.value)
    with pytest.raises(RuntimeError, match="mushin.collect found that a run"):
        mushin.collect(wd)
    assert sorted(p.relative_to(wd) for p in wd.rglob("*")) == written
    with pytest.warns(UserWarning, match=re.escape(str(path))) as shown:
        rows = mushin.show(wd).rows
    assert "no row lists their cells as queued" in str(shown[0].message)
    assert [r["status"] for r in rows] == ["completed", "completed"]
    with pytest.warns(UserWarning, match="cannot cancel the jobs of a run"):
        assert mushin.cancel(wd) == []
    path.unlink()
    ds = _square.run(seed=multirun([0, 1, 2]), working_dir=str(wd), resume=True)
    assert ds["v"].values.tolist() == [0.0, 1.0, 4.0]


# How the launcher makes out what a SLURM submission that raised had sent
# (`_MushinSubmititMixin._sending`), without a cluster.


@pytest.fixture
def slurm(tmp_path):
    """The launcher module, a SLURM launcher whose submitit folder is under
    ``tmp_path``, and the folder submitit writes its scripts into."""
    from hydra_plugins.mushin_submitit import launcher

    sender = object.__new__(launcher.MushinSlurmLauncher)
    sender.params = {"submitit_folder": str(tmp_path / ".submitit" / "%j")}
    return launcher, sender, tmp_path / ".submitit"


def _failed_sbatch(stderr: str):
    from submitit.core.utils import FailedJobError

    error = FailedJobError(stderr)
    error.__cause__ = subprocess.CalledProcessError(
        1, ["sbatch", "script.sh"], output="", stderr=stderr
    )
    return error


def _killed_sbatch():
    from submitit.core.utils import FailedJobError

    error = FailedJobError("Job got killed for an unknown reason.")
    error.__cause__ = OSError("broken pipe")
    return error


def _unparsed_output():
    from submitit.core.utils import FailedSubmissionError

    return FailedSubmissionError("could not parse the job id")


def _known(slurm, error, script: bool, earlier: bool = False) -> bool:
    launcher, sender, folder = slurm
    if earlier:
        # An earlier batch's, kept there as a link once sent.
        folder.mkdir(parents=True, exist_ok=True)
        (folder / ".submission_file_0earlier.sh").write_text("", encoding="utf-8")
    sent = launcher._Sent()
    with pytest.raises(type(error)), sender._sending(None, [], sent):
        if script:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / ".submission_file_1new.sh").write_text("", encoding="utf-8")
        raise error
    assert (sent.jobs, sent.params) == ([], [])
    return sent.known


@pytest.mark.parametrize("earlier", [False, True])
def test_no_new_script_means_nothing_was_sent(slurm, earlier):
    assert _known(slurm, ValueError("before sbatch"), script=False, earlier=earlier)


def test_an_sbatch_that_refused_the_script_sent_nothing(slurm):
    refused = _failed_sbatch(
        "sbatch: error: Batch job submission failed: Invalid partition name specified"
    )
    assert _known(slurm, refused, script=True)


@pytest.mark.parametrize(
    "error",
    [
        pytest.param(
            _failed_sbatch(
                "sbatch: error: Batch job submission failed: "
                "Socket timed out on send/recv operation"
            ),
            id="timed-out",
        ),
        pytest.param(
            _failed_sbatch("sbatch: error: Zero Bytes were transmitted or received"),
            id="zero-bytes",
        ),
        pytest.param(_killed_sbatch(), id="killed"),
        pytest.param(_unparsed_output(), id="queued-but-unparsed"),
        pytest.param(ValueError("after sbatch"), id="after-sbatch"),
    ],
)
def test_a_script_sent_without_a_plain_refusal_may_have_queued_jobs(slurm, error):
    assert not _known(slurm, error, script=True)


def test_a_folder_it_cannot_list_tells_nothing(slurm, monkeypatch):
    launcher, _, folder = slurm
    listdir = launcher.os.listdir

    def unlistable(path):
        if Path(path) == folder:
            raise PermissionError("no read")
        return listdir(path)

    monkeypatch.setattr(launcher.os, "listdir", unlistable)
    assert not _known(slurm, ValueError("before sbatch"), script=False)


@pytest.mark.parametrize("known", [True, False])
def test_a_failed_send_removes_its_record_only_once_what_it_sent_is_known(
    slurm, tmp_path, known
):
    launcher, sender, _ = slurm
    path = _record(tmp_path)
    sent = launcher._Sent()
    sent.known = known
    sender._after_failed_send(path, sent)
    assert path.exists() is not known


def test_a_send_that_never_began_sent_nothing(slurm, tmp_path):
    """A failure before the sending section (the executor, the sweep dir)
    leaves `_Sent` as made: known, and empty, so the record goes."""
    launcher, sender, _ = slurm
    path = _record(tmp_path)
    sent = launcher._Sent()
    assert (sent.known, sent.jobs, sent.params) == (True, [], [])
    sender._after_failed_send(path, sent)
    assert not path.exists()


def test_what_was_sent_is_not_known_from_the_start_of_the_sending_section(slurm):
    """Inside the section a job may be sent before the submission raises,
    as a BaseException (Ctrl-C) does, which nothing makes out."""
    launcher, sender, _ = slurm
    sent = launcher._Sent()
    with pytest.raises(KeyboardInterrupt), sender._sending(None, [], sent):
        assert not sent.known
        raise KeyboardInterrupt
    assert not sent.known


# What the launcher relies on in submitit (1.5.4), pinned so that a release
# that changes it fails here.


def test_submitit_writes_the_script_into_the_folder_before_sbatch():
    from submitit.core import core

    source = inspect.getsource(core.PicklingExecutor._submit_command)
    written = source.index(".submission_file_")
    assert "get_first_id_independent_folder(self.folder)" in source
    assert written < source.index("self._make_submission_command(")
    assert written < source.index("keep_as_symlink=True")


def test_submitit_raises_an_sbatch_error_from_its_exit():
    from submitit.core import utils

    source = inspect.getsource(utils.CommandFunction.__call__)
    assert "raise FailedJobError(stderr) from subprocess_error" in source
    assert "subprocess.CalledProcessError(" in source
