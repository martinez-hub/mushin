# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""mushin's submitit launchers as a Hydra plugin (#345).

The sweeps that run on them are in tests/test_submitit_local.py; these tests
cover the plugin module itself, which Hydra imports in every application, and
how `run()` chooses it.
"""

import hashlib
import inspect
import json
import os
import pickle
import re
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

# At import, as test_submitit_local.py does, so that the OmegaConf resolvers
# this helper registers at import (for the submitit jobs, which import it)
# are registered before any test, on Windows too, where that module skips
# before importing it: imported by a test, they were that test's leak.
import _submitit_tasks as tasks
from mushin.workflows import _route_to_mushin_launchers


def test_without_the_plugin_the_module_imports_silently_and_defines_nothing():
    """Hydra imports every `hydra_plugins` module whenever any Hydra app
    starts; an ImportError there is a warning in every one of them."""
    code = textwrap.dedent(
        """
        import sys
        sys.modules["hydra_plugins.hydra_submitit_launcher"] = None  # not installed
        import hydra_plugins.mushin_submitit.launcher as m
        assert not hasattr(m, "MushinSlurmLauncher"), dir(m)
        from mushin.workflows import _route_to_mushin_launchers
        o = ["hydra/launcher=submitit_slurm"]
        assert _route_to_mushin_launchers(o) == o  # Hydra names what was typed
        """
    )
    done = subprocess.run(
        [sys.executable, "-W", "error", "-c", code], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stderr


def test_hydra_finds_both_launchers_and_scans_without_a_warning(recwarn):
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from hydra.core.plugins import Plugins
    from hydra.plugins.launcher import Launcher

    found = {c.__name__ for c in Plugins.instance().discover(Launcher)}
    assert {"MushinSlurmLauncher", "MushinLocalLauncher"} <= found
    assert not [w for w in recwarn if "mushin_submitit" in str(w.message)]


# One job's life between requeues: load what the last checkpoint pickled (or
# make the launcher, as the driver submits it, with a config typed by its
# queue conf), run Hydra's plugin scan, as a job's first `run_job` does, and
# pickle the checkpoint, as submitit does at the timeout signal.
_REQUEUED_JOB = textwrap.dedent(
    """
    import pickle
    import sys

    import cloudpickle
    from omegaconf import OmegaConf

    import hydra_plugins.mushin_submitit.launcher as m

    path, group = sys.argv[1], sys.argv[2] == "group"
    try:
        with open(path, "rb") as f:
            function = pickle.load(f).function
    except FileNotFoundError:
        launcher = m.MushinSlurmLauncher.__new__(m.MushinSlurmLauncher)
        launcher.__dict__.update(
            params={"max_num_timeout": 3},
            config=OmegaConf.create(
                {"hydra": {"launcher": OmegaConf.structured(m.MushinSlurmQueueConf)}}
            ),
            _cells_per_job=2,
        )
        function = m._CellGroup(launcher, {0: ("raised", "x")}) if group else launcher
    from hydra.core.plugins import Plugins

    Plugins.instance()  # executes the launcher module again, in place
    # What a driver composes its config from, of the classes kept.
    from hydra.core.config_store import ConfigStore

    for name, conf in [
        ("mushin_submitit_slurm", m.MushinSlurmQueueConf),
        ("mushin_submitit_local", m.MushinLocalQueueConf),
    ]:
        stored = ConfigStore.instance().load(f"hydra/launcher/{name}.yaml").node
        assert OmegaConf.get_type(stored) is conf, name
    checkpoint = function.checkpoint([("cell",)] if group else "cell")
    data = cloudpickle.dumps(checkpoint)
    with open(path, "wb") as f:
        f.write(data)
    # Nothing of the module's pickled by value: a class rebuilt from such a
    # pickle failed to pickle again.
    assert b"_make_skeleton_class" not in data
    launcher = checkpoint.function.launcher if group else checkpoint.function
    assert type(launcher) is m.MushinSlurmLauncher
    assert launcher.params == {"max_num_timeout": 3}, vars(launcher)
    assert OmegaConf.get_type(launcher.config.hydra.launcher) is m.MushinSlurmQueueConf
    assert not group or checkpoint.function.done == {0: ("raised", "x")}
    """
)


@pytest.mark.parametrize("group", [False, True], ids=["one-cell", "cells_per_job"])
def test_a_job_can_be_requeued_more_than_once(tmp_path, group):
    """Each job's first `run_job` runs Hydra's plugin scan, which executes
    the launcher module again and rebound its classes, so a checkpoint
    pickled the launcher's class and its config's queue conf by value; the
    classes the requeued job rebuilt from that pickle failed to pickle at
    its next checkpoint ("cannot pickle 'weakref.ReferenceType' object"),
    failing the cell the job was in where it should have been requeued a
    second time (seen on SLURM, #419). Each job runs in a process of its
    own, as on a cluster: within one, cloudpickle hands back the class it
    pickled, which hides the failure. Mutants caught: the classes not kept;
    kept after the configs are stored."""
    script = tmp_path / "job.py"
    script.write_text(_REQUEUED_JOB)
    submitted = tmp_path / "submitted.pkl"
    for _ in range(3):
        done = subprocess.run(
            [sys.executable, str(script), str(submitted), "group" if group else ""],
            capture_output=True,
            text=True,
            cwd=tmp_path,
        )
        assert done.returncode == 0, done.stderr


def test_mushins_config_has_the_plugins_fields_and_only_another_target():
    """`launcher_config` and `submitit_slurm_config` keys stay valid: mushin's
    config is the plugin's, with another target, plus `cells_per_job`."""
    import dataclasses

    import hydra_plugins.hydra_submitit_launcher.config as stock

    from hydra_plugins.mushin_submitit import launcher as ours

    for mine, theirs in [
        (ours.MushinSlurmQueueConf, stock.SlurmQueueConf),
        (ours.MushinLocalQueueConf, stock.LocalQueueConf),
    ]:
        a = {f.name: f.default for f in dataclasses.fields(mine)}
        b = {f.name: f.default for f in dataclasses.fields(theirs)}
        # #348: mushin's one field of its own, one cell per job by default.
        assert a.keys() == b.keys() | {"cells_per_job"}
        assert a.pop("cells_per_job") == 1
        assert {k for k in a if a[k] != b[k]} == {"_target_"}
        assert a["_target_"].startswith("hydra_plugins.mushin_submitit.launcher.")


def test_the_submission_is_the_plugins_own():
    """mushin copies the plugin's `launch()` up to its submission. A plugin
    release that changes `launch()` fails the digest: compare the new body
    with `_submit`, update the copy, then the digest."""
    import hydra_plugins.hydra_submitit_launcher as stock
    from hydra_plugins.hydra_submitit_launcher.submitit_launcher import (
        BaseSubmititLauncher,
    )

    from hydra_plugins.mushin_submitit import launcher as ours

    theirs = inspect.getsource(BaseSubmititLauncher.launch)
    # Code lines only: a reformat or a comment does not change what runs.
    code = "\n".join(
        line.strip()
        for line in theirs.splitlines()
        if line.strip() and not line.strip().startswith("#")
    )
    # Each release's `launch()` that `_submit` has been compared with.
    known = {
        "51b35854f952463663508f230f5a860c435689c329bb2a184b1cc876ffb69a2e": "1.2.0",
        "6a92ac106952a8f62ca91b0192a4844c68f0e4cb05eeea03241f533be1342cd7": "1.4",
    }
    assert hashlib.sha256(code.encode()).hexdigest() in known, (
        f"hydra-submitit-launcher {stock.__version__} changed launch()"
    )

    def body(source, start, end):
        lines = textwrap.dedent(source).splitlines()
        i = next(n for n, line in enumerate(lines) if start in line)
        j = next(n for n, line in enumerate(lines) if end in line)
        # Lint comments on the copy are not part of the code.
        return "\n".join(line.split("  # noqa")[0].strip() for line in lines[i : j + 1])

    copied = body(
        inspect.getsource(ours._MushinSubmititMixin._submit),
        "import submitit",
        "jobs = executor.map_array",
    )
    original = body(theirs, "import submitit", "jobs = executor.map_array")
    # mushin's edits, exactly: a local job's controller makes its log folder
    # first; a cell settled in the driver needs no job; an array larger than
    # the cluster's `MaxArraySize` is refused before anything is sent
    # (#419); what a submission that raises had sent is made out
    # (`_sending`); and (#348) a job of several cells is submitted as
    # `_submit_groups` submits it, just before the plugin's own submission.
    lines = copied.splitlines()
    for edit in (
        [
            "# mushin's: each local job's controller makes its log folder first.",
            "_make_log_folders_first(executor)",
        ],
        [
            "# mushin's: a cell settled in the driver needs no job.",
            "if idx in skip:",
            "continue",
        ],
        [
            "# mushin's: an array too large for the cluster is refused (#419).",
            "_refuse_array_past_max(",
            "self._EXECUTOR, self.params, len(job_params), self._cells_per_job",
            ")",
        ],
        [
            "# mushin's: what a submission that raises had sent is made out.",
            "with self._sending(executor, job_params, sent or _Sent()):",
        ],
        [
            "# mushin's: several cells per job (#348).",
            "if self._cells_per_job > 1:",
            "return self._submit_groups(executor, job_params), job_params",
        ],
    ):
        at = lines.index(edit[0])
        assert lines[at : at + len(edit)] == edit
        del lines[at : at + len(edit)]
    assert lines[-1].startswith("jobs = executor.map_array")
    copied = "\n".join(lines)
    # The copy's only edits: names it reaches through the plugin's modules,
    # and the builtin generic (1.2.0's spelling; 1.4 has the copy's). The
    # copy is 1.4's: 1.2.0 leaves `python` out of the executor's init keys,
    # and its config has no `python` field, so there the key changes nothing.
    original = (
        original.replace(
            "structured(BaseQueueConf)", "structured(_plugin_config.BaseQueueConf)"
        )
        .replace("List[Any]", "list[Any]")
        .replace(
            'specific_init_keys = {"max_num_timeout"}',
            'specific_init_keys = {"max_num_timeout", "python"}',
        )
    )
    assert copied == original


def test_a_local_jobs_controller_is_submitits_own():
    """mushin's launcher starts each `submitit_local` job's controller as
    submitit does, but as `_controller`, which makes the job's log folder
    first. A submitit release that changes the code copied, or that
    `_controller` runs as submitit's entry does, fails the digest: compare
    it with `_start_controller`, `_local_executor` and `_controller`, update
    them, then the digests (the launcher then runs submitit's own)."""
    import importlib

    import submitit
    from submitit.local import local

    from hydra_plugins.mushin_submitit import launcher as ours

    def code(obj) -> list[str]:
        # Code lines only: a reformat or a comment does not change what runs.
        return [
            line.strip()
            for line in inspect.getsource(obj).splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]

    def digest(obj) -> str:
        return hashlib.sha256("\n".join(code(obj)).encode()).hexdigest()

    installed = tuple(
        digest(obj)
        for obj in (
            local.start_controller,
            local.LocalExecutor._submit_command,
            local.Controller.__init__,
            local.Controller.start_tasks,
            importlib.import_module("submitit.local._local"),
        )
    )
    assert installed in ours._COPIED_CONTROLLER_CODE, (
        f"submitit {submitit.__version__} changed its local controller"
    )
    executor = ours._local_executor()
    assert executor is not None and executor.__mro__[1] is local.LocalExecutor

    def body(lines, start, end=None) -> str:
        """From the line that starts with ``start`` to the one that starts
        with ``end``, or to the last."""
        i = next(n for n, line in enumerate(lines) if line.startswith(start))
        j = next(
            (n for n, line in enumerate(lines) if end and line.startswith(end)),
            len(lines) - 1,
        )
        return "\n".join(lines[i : j + 1])

    def signature(fn) -> list:
        return [
            (p.name, p.kind, p.default)
            for p in inspect.signature(fn).parameters.values()
        ]

    # The copies' only edits: the controller's module, and the names they
    # reach submitit's through.
    assert signature(ours._start_controller) == signature(local.start_controller)
    theirs = body(code(local.start_controller), "env = ", "return process")
    assert body(code(ours._start_controller), "env = ", "return process") == (
        theirs.replace(
            'proc_cmd: tp.Any = [sys.executable, "-m", "submitit.local._local", '
            "str(folder)]",
            "proc_cmd = [sys.executable, _CONTROLLER, str(folder)]",
        )
    )
    theirs = body(code(local.LocalExecutor._submit_command), "ntasks = ", "return job")
    assert body(code(executor._submit_command), "ntasks = ") == (
        theirs.replace(
            "process = start_controller(", "process = _start_controller("
        ).replace(
            "job: LocalJob[R] = LocalJob(\nfolder=self.folder, "
            "job_id=str(process.pid), process=process, tasks=list(range(ntasks))\n)"
            "\nreturn job",
            # Kept as started, for a submission that raises after it.
            "return _started(\nself,\nlocal.LocalJob(\nfolder=self.folder,"
            "\njob_id=str(process.pid),\nprocess=process,"
            "\ntasks=list(range(ntasks)),\n),\n)",
        )
    )
    assert signature(executor._submit_command) == signature(
        local.LocalExecutor._submit_command
    )


def test_a_local_jobs_end_is_seen_at_once():
    """submitit looks at a job once a second, so a sweep of quick cells on
    `submitit_local` slept for most of its time. A job on this machine is
    looked at more often; a job of a scheduler, as submitit does."""
    from submitit.local.local import LocalJob

    from hydra_plugins.mushin_submitit import launcher as ours

    class Local(LocalJob):
        def __init__(self):
            self.looks = 0

        def done(self, force_check=False):
            self.looks += 1
            return self.looks > 3

        def __del__(self):  # LocalJob's reads what its __init__ sets
            pass

    class Scheduled:
        waited = False

        def wait(self):
            self.waited = True

    local, scheduled = Local(), Scheduled()
    before = time.monotonic()
    ours._wait_until_done(local)
    assert local.looks == 4
    assert time.monotonic() - before < 1.5  # submitit's `wait` sleeps 3 s here
    ours._wait_until_done(scheduled)
    assert scheduled.waited


def test_python_goes_to_the_executor_as_the_plugin_sends_it(tmp_path, monkeypatch):
    """hydra-submitit-launcher 1.4's `python` (the interpreter a SLURM job
    runs) is an argument of the executor's constructor, which
    `update_parameters` refuses: `_submit` sends it as 1.4's `launch()`."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    import submitit
    from omegaconf import OmegaConf

    from hydra_plugins.mushin_submitit.launcher import MushinSlurmLauncher

    seen = {}

    class Executor:
        def __init__(self, cluster, **kwargs):
            self.cluster = cluster  # as submitit's AutoExecutor sets it
            seen["init"] = kwargs

        def update_parameters(self, **kwargs):
            seen["params"] = kwargs

        def map_array(self, fn, *args):
            return []

    monkeypatch.setattr(submitit, "AutoExecutor", Executor)
    launcher = MushinSlurmLauncher(
        submitit_folder=str(tmp_path / "%j"), python="/opt/py", timeout_min=1
    )
    launcher.config = OmegaConf.create({"hydra": {"sweep": {"dir": str(tmp_path)}}})
    launcher._submit([["seed=0"]], 0)
    assert seen["init"]["slurm_python"] == "/opt/py"
    assert not [k for k in seen["params"] if k.endswith("python")]


def test_the_job_is_composed_as_hydras_run_job_composes_it():
    """`_composed` mirrors the part of Hydra's `run_job` that places a job
    (its dir, `runtime.output_dir`, the JobReturn's fields, `env_set`, the
    chdir rule). A hydra-core release that changes that part fails here:
    compare it with `_composed`, then add its digest, with whether it
    resolves `hydra.job.env_set` before copying the Hydra config."""
    from hydra.core import utils

    from hydra_plugins.mushin_submitit import launcher as ours

    def digest_of(text):
        code = "\n".join(
            line.strip()
            for line in text.splitlines()
            if line.strip() and not line.strip().startswith("#")
        )
        return hashlib.sha256(code.encode()).hexdigest()

    # Hydra 1.4 moved run_job's body into `_run_job`, which run_job calls
    # under the launch's execution whitelist. `_composed` leaves that out (it
    # governs `instantiate`, which composing calls none of), so a wrapper that
    # comes to do more fails here too.
    if hasattr(utils, "_run_job"):
        assert digest_of(inspect.getsource(utils.run_job)) in {
            # hydra-core 1.4
            "ab369535d836ef384cc1770ede9d6af832439ceeae40e1c37e1ab5985e8d2b0e",
        }
    source = inspect.getsource(getattr(utils, "_run_job", utils.run_job))
    lines = source.splitlines()
    i = next(n for n, line in enumerate(lines) if "job_dir_key))" in line)
    j = next(
        n for n, line in enumerate(lines) if "ret.working_dir = os.getcwd()" in line
    )
    # Each run_job compared with `_composed`, and whether it resolves
    # `hydra.job.env_set` in place before it copies the Hydra config.
    known = {
        # hydra-core 1.3.7, 1.3.8
        "7990aa89eac439de7d4fffa47c6f5efa2c54eceb00d79664060797ee743e91fa": False,
        # hydra-core 1.4
        "16085383eec8a2c445a994cd5fcfbe1904d3bc8ec51d95279bbec3a6e89f77dc": True,
    }
    digest = digest_of("\n".join(lines[i : j + 1]))
    assert digest in known
    if ours._plugin_launcher is not None:
        assert ours._RUN_JOB_RESOLVES_ENV_SET is known[digest]


def test_recording_a_dead_cell_never_fails_the_run(tmp_path):
    """Recording is best-effort: whatever goes wrong there, the run still
    has the failure through the job's return."""
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    from mushin.workflows import _DeadJob, _record_dead_cell

    ret = JobReturn()
    ret.working_dir = "0"
    # A hydra node with no `output_subdir` or `job`: reading them raises.
    ret.hydra_cfg = OmegaConf.create({"hydra": {"runtime": {"cwd": str(tmp_path)}}})
    OmegaConf.set_struct(ret.hydra_cfg, True)
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('x')")
    _record_dead_cell(
        ret,
        dead,
        combo={},
        status="failed",
        on_error="nan",
        prior={},
        run_id="r",
        launched={"attempt": 1, "config_hash": None, "code_hash": None},
    )


def test_a_dead_cell_records_this_sweeps_combo(tmp_path):
    """A `running` record an earlier sweep left in a reused dir names that
    sweep's combo; the failed record names this one's."""
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _record_dead_cell

    write_cell_status(tmp_path / "0", status="running", combo={"lr": 0.1}, attempt=1)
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
    # This sweep's combo, even an empty one (nothing swept); the prior
    # record's only when this one could not be computed.
    for combo, recorded in (({"lr": 0.2}, {"lr": 0.2}), ({}, {}), (None, {"lr": 0.1})):
        write_cell_status(
            tmp_path / "0", status="running", combo={"lr": 0.1}, attempt=1
        )
        _record_dead_cell(
            ret,
            dead,
            combo=combo,
            status="failed",
            on_error="raise",
            prior=read_cell_status(tmp_path / "0"),
            run_id="r",
            launched={"attempt": 1, "config_hash": None, "code_hash": None},
        )
        status = read_cell_status(tmp_path / "0")
        assert status["status"] == "failed" and status["combo"] == recorded


def _dead_ret(root, *, output_subdir=None, job_id="7", stamp="this"):
    from hydra.core.utils import JobReturn
    from omegaconf import OmegaConf

    ret = JobReturn()
    ret.working_dir = "0"
    ret.cfg = OmegaConf.create({"lr": 0.2})
    ret.overrides = ["+lr=0.2"]
    ret.hydra_cfg = OmegaConf.create(
        {
            "hydra": {
                "runtime": {"cwd": str(root)},
                "output_subdir": output_subdir,
                "job": {"num": 0, "id": job_id, "mushin_run_id": stamp},
            }
        }
    )
    return ret


def test_a_dead_cell_is_recorded_as_350_did_with_its_run_and_job(tmp_path):
    """Over a 'running' record the attempt, fingerprints and snapshot stay,
    as #350 recorded them; the record now names this run and the job."""
    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _record_dead_cell

    cell = tmp_path / "0"
    snapshot = cell / ".hydra"
    snapshot.mkdir(parents=True)
    # The job's own: Hydra wrote it, naming this run, before the runner's
    # 'running' record.
    (snapshot / "hydra.yaml").write_text("hydra:\n  job:\n    mushin_run_id: this\n")
    (snapshot / "config.yaml").write_text("lr: 0.1\n")
    write_cell_status(
        cell,
        status="running",
        combo={"lr": 0.2},
        attempt=3,
        config_hash="c",
        code_hash="k",
        run_id="this",
    )
    _record_dead_cell(
        _dead_ret(tmp_path, output_subdir=".hydra"),
        _DeadJob(RuntimeError("x"), "RuntimeError('died')"),
        combo={"lr": 0.2},
        status="failed",
        on_error="raise",
        prior=read_cell_status(cell),
        run_id="this",
        # What `_launched_attempt` gives for this run's own record.
        launched={"attempt": 3, "config_hash": "c", "code_hash": "k"},
    )
    status = read_cell_status(cell)
    assert status["status"] == "failed" and status["attempt"] == 3
    assert (status["config_hash"], status["code_hash"]) == ("c", "k")
    assert status["run_id"] == "this" and status["job_id"] == "7"
    assert (snapshot / "config.yaml").read_text() == "lr: 0.1\n"


@pytest.mark.parametrize(
    "earlier",
    ["hydra:\n  job:\n    mushin_run_id: earlier\n", "earlier: true\n"],
    ids=["another-run", "before-the-stamp"],
)
def test_a_dead_cell_gets_this_jobs_snapshot_over_an_earlier_runs(tmp_path, earlier):
    """A job that died before Hydra made its dir, in a dir an earlier run
    used: the snapshot there names another run (or none, from before the
    stamp), so it is this job's that a reload must find beside its record."""
    from mushin._hydra_yaml import hydra_run_stamp, load_hydra_record
    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _record_dead_cell

    cell = tmp_path / "0"
    snapshot = cell / ".hydra"
    snapshot.mkdir(parents=True)
    (snapshot / "hydra.yaml").write_text(earlier)
    (snapshot / "config.yaml").write_text("lr: 0.1\n")
    write_cell_status(cell, status="running", combo={"lr": 0.1}, attempt=1)
    _record_dead_cell(
        _dead_ret(tmp_path, output_subdir=".hydra"),
        _DeadJob(RuntimeError("x"), "RuntimeError('died')"),
        combo={"lr": 0.2},
        status="failed",
        on_error="raise",
        prior=read_cell_status(cell),
        run_id="this",
        launched={"attempt": 1, "config_hash": None, "code_hash": None},
    )
    assert hydra_run_stamp(load_hydra_record(snapshot / "hydra.yaml")) == "this"
    assert "lr: 0.2" in (snapshot / "config.yaml").read_text()
    assert read_cell_status(cell)["run_id"] == "this"


@pytest.mark.parametrize(
    ("given", "routed"),
    [
        (["hydra/launcher=submitit_slurm"], ["hydra/launcher=mushin_submitit_slurm"]),
        (["hydra/launcher=submitit_local"], ["hydra/launcher=mushin_submitit_local"]),
        (["+hydra/launcher=submitit_slurm"], ["+hydra/launcher=mushin_submitit_slurm"]),
        (["hydra/launcher= submitit_slurm"], ["hydra/launcher=mushin_submitit_slurm"]),
        (["hydra/launcher=joblib"], ["hydra/launcher=joblib"]),
        (["hydra/launcher=basic"], ["hydra/launcher=basic"]),
        (["x=submitit_slurm"], ["x=submitit_slurm"]),
        (["hydra.launcher.timeout_min=5"], ["hydra.launcher.timeout_min=5"]),
    ],
)
def test_only_the_submitit_launcher_choices_are_routed(given, routed):
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    assert _route_to_mushin_launchers(given) == routed


class _Job:
    """A stand-in for a submitit job: `results()` returns or raises."""

    def __init__(self, outcome, done=True):
        self.outcome, self.waited, self._done = outcome, False, done

    def done(self):
        return self._done

    def results(self):
        self.waited = True
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return [self.outcome]


@pytest.fixture
def launcher(monkeypatch):
    """mushin's local launcher for a mushin runner, with `_dead_return`
    reduced to a marker."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher
    from mushin.workflows import _TaskRunner

    launcher = MushinLocalLauncher()
    launcher.task_function = object.__new__(_TaskRunner)
    monkeypatch.setattr(
        launcher, "_dead_return", lambda job, overrides, idx, exc: ("dead", idx, exc)
    )
    return launcher


PARAMS = [([f"seed={i}"], "hydra.sweep.dir", 10 + i) for i in range(4)]


@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_job_of_several_tasks_returns_its_failing_task(launcher, on_error):
    """A task that raised before the runner's fail-soft guard comes back
    FAILED. Under "nan" the job's return is the runner's failure, which
    fails the cell; a FAILED return would stop the whole sweep (#365)."""
    from hydra.core.utils import JobReturn, JobStatus

    from mushin.workflows import _FailedRun

    launcher.task_function.on_error, launcher.task_function.run_id = on_error, "r"
    ok, bad = JobReturn(), JobReturn()
    ok.status, ok._return_value = JobStatus.COMPLETED, {"v": 1.0}
    bad.status, bad._return_value = JobStatus.FAILED, RuntimeError("task 1")

    class Several(_Job):
        job_id = "7"

        def results(self):
            self.waited = True
            return [ok, bad]

    (ret,) = launcher._wait([Several(None)], PARAMS[:1])
    if on_error == "raise":
        assert ret.status is JobStatus.FAILED
    else:
        assert ret.status is JobStatus.COMPLETED
        assert isinstance(ret._return_value, _FailedRun)
        assert str(ret._return_value.exception) == "task 1"


def test_every_job_is_waited_on_and_each_dead_one_comes_back(launcher):
    """The plugin waited in submission order and stopped at the first job
    that ended without a result; every job is waited on here, in order."""
    from submitit.core.utils import FailedJobError, UncompletedJobError

    lost, broken = UncompletedJobError("no result"), FailedJobError("unpickle")
    unreadable = EOFError("truncated result")
    jobs = [_Job(lost), _Job("r1"), _Job(broken), _Job(unreadable, done=True)]
    returns = launcher._wait(jobs, PARAMS)
    assert all(j.waited for j in jobs)
    assert returns == [
        ("dead", 10, lost),
        "r1",
        ("dead", 12, broken),
        ("dead", 13, unreadable),
    ]

    # Any other task function gets the plugin's behavior: the error, raised.
    launcher.task_function = print
    with pytest.raises(UncompletedJobError):
        launcher._wait([_Job(lost), _Job("r1")], PARAMS[:2])


def test_an_error_it_cannot_record_is_raised_after_every_job(launcher, monkeypatch):
    """A job not known to have ended is not recorded (its cell may still be
    written to), nor one whose cell does not compose; each is raised once
    every job has been waited on."""
    from submitit.core.utils import UncompletedJobError

    unsure = OSError("scheduler did not answer")
    jobs = [_Job(unsure, done=False), _Job("r1"), _Job(UncompletedJobError("x"))]
    with pytest.raises(OSError, match="scheduler"):
        launcher._wait(jobs, PARAMS[:3])
    assert all(j.waited for j in jobs)

    def no_compose(job, overrides, idx, exc):
        raise KeyError("cannot compose")

    monkeypatch.setattr(launcher, "_dead_return", no_compose)
    jobs = [_Job(UncompletedJobError("x")), _Job("r1")]
    with pytest.raises(KeyError, match="compose"):
        launcher._wait(jobs, PARAMS[:2])
    assert all(j.waited for j in jobs)


def test_a_long_submitit_message_keeps_its_start_and_end():
    """submitit puts a dead job's whole error stream in its error, which a
    long run can make megabytes long; mushin keeps a bounded copy."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import FailedJobError, UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _bounded

    short, other = UncompletedJobError("no result"), EOFError("x" * 100_000)
    assert _bounded(short, "log") is short and _bounded(other, "log") is other
    for kind in (UncompletedJobError, FailedJobError):
        try:
            raise kind("head\n" + "x" * 1_000_000 + "\nkilled: out of memory")
        except kind as raised:
            long = raised
        kept = _bounded(long, "/logs")
        assert type(kept) is kind and len(str(kept)) < 23_000
        assert str(kept).startswith("head\n")
        assert str(kept).endswith("killed: out of memory")
        # The cut text may be stderr or stdout: name the folder of both.
        assert "cut by mushin; the job's logs are in /logs" in str(kept)
        # No traceback: the original's frames hold the whole message.
        assert long.__traceback__ is not None and kept.__traceback__ is None


class _Paths:
    folder = "/logs"
    stderr, stdout = "/logs/1_0_log.err", "/logs/1_0_log.out"


class _Ended:
    """A submitit job that has ended, for `_summary`."""

    job_id, state, paths = "1", "COMPLETED", _Paths()

    def __init__(self, num_tasks=1):
        self.num_tasks = num_tasks


def _failed_job_error(trace):
    """A FailedJobError as submitit's `Job.exception()` builds it."""
    from submitit.core.utils import FailedJobError

    rule = "----------------------"
    return FailedJobError(
        f"Job (task=0) failed during processing with trace:\n{rule}\n{trace}\n"
        f"{rule}\nYou can check full logs with 'job.stderr(0)'"
    )


def test_the_summary_names_what_ended_the_job_and_its_log():
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _summary

    lost = _summary(_Ended(), UncompletedJobError("no output\nlog"), {})
    assert lost == (
        "UncompletedJobError('submitit job 1 gave no result (state: COMPLETED);"
        " its log: /logs/1_0_log.err')"
    )
    assert "its log: /logs/1_0_log.out" in _summary(
        _Ended(), UncompletedJobError("x"), {"stderr_to_stdout": True}
    )

    # A FailedJobError: the job pickled an error instead of a result. The
    # line does not name it (the traceback is in mushin_error.txt).
    trace = "Traceback (most recent call last):\n  File ...\nModuleNotFoundError: x\n"
    raised = _summary(_Ended(), _failed_job_error(trace), {})
    assert raised == (
        "FailedJobError('submitit job 1 raised an error instead of returning"
        " (state: COMPLETED); its log: /logs/1_0_log.err')"
    )

    # A job of several tasks has a log per task: name their folder.
    several = _summary(_Ended(num_tasks=2), UncompletedJobError("x"), {})
    assert "its log: /logs (one per task)" in several


def test_a_job_that_never_ran_is_not_sent_to_a_log_it_never_wrote(tmp_path):
    """A job cancelled while pending ended before its runner started, and
    wrote no log: its summary says so and names its folder, where it named
    the log file it would have written (seen on SLURM, #419). One that
    started and died before its runner (its log written) keeps naming it.
    Mutant caught: the existence check dropped."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _summary

    class Paths:
        folder = tmp_path
        stderr, stdout = tmp_path / "1_0_log.err", tmp_path / "1_0_log.out"

    class Pending(_Ended):
        paths = Paths()

    def shown(path):
        # As the summary, an error's repr, shows it: a Windows path's
        # backslashes doubled.
        return repr(str(path))[1:-1]

    exc = UncompletedJobError("x")
    never = _summary(Pending(), exc, {}, unstarted=True)
    assert never == (
        "UncompletedJobError('submitit job 1 ended before its runner started "
        f"(state: COMPLETED); it wrote no log (its folder: {shown(tmp_path)})')"
    )
    # The summary of a job that gave no result names its log as before.
    assert f"its log: {shown(Paths.stderr)}" in _summary(Pending(), exc, {})
    Paths.stdout.write_text("")
    started = _summary(Pending(), exc, {}, unstarted=True)
    assert started.endswith(f"its log: {shown(Paths.stderr)}')")


@pytest.mark.parametrize(
    ("executor", "params", "environ", "refused"),
    [
        # The plugin's default delay (120 s) against SLURM time limits.
        ("slurm", {"timeout_min": 1, "signal_delay_s": 120}, {}, "60 s"),
        ("slurm", {"timeout_min": 2, "signal_delay_s": 120}, {}, "120 s"),
        ("slurm", {"timeout_min": 3, "signal_delay_s": 120}, {}, None),
        ("slurm", {"timeout_min": 2, "signal_delay_s": 60}, {}, None),
        # 0 asks SLURM for no time limit, which is never signalled.
        ("slurm", {"timeout_min": 0, "signal_delay_s": 120}, {}, None),
        # sbatch reads its environment over the script, and the script's
        # additional_parameters over submitit's own lines.
        (
            "slurm",
            {"timeout_min": 2, "signal_delay_s": 120},
            {"SBATCH_TIMELIMIT": "10"},
            None,
        ),
        (
            "slurm",
            {"timeout_min": 60, "signal_delay_s": 120},
            {"SBATCH_TIMELIMIT": "2"},
            "SBATCH_TIMELIMIT='2'",
        ),
        (
            "slurm",
            {
                "timeout_min": 60,
                "signal_delay_s": 120,
                "additional_parameters": {"time": "1:30"},
            },
            {},
            "time='1:30' in additional_parameters, 90 s",
        ),
        (
            "slurm",
            {
                "timeout_min": 2,
                "signal_delay_s": 120,
                "additional_parameters": {"time": "0-01:00:00"},
            },
            {},
            None,
        ),
        # A signal set elsewhere is the user's own: not judged.
        (
            "slurm",
            {
                "timeout_min": 2,
                "signal_delay_s": 120,
                "additional_parameters": {"signal": "B:USR2@30"},
            },
            {},
            None,
        ),
        (
            "slurm",
            {"timeout_min": 2, "signal_delay_s": 120},
            {"SBATCH_SIGNAL": "USR2@30"},
            None,
        ),
        # A limit sbatch cannot read is left to sbatch to refuse.
        ("slurm", {"timeout_min": -1, "signal_delay_s": 120}, {}, None),
        # A local job is killed when its limit ends.
        ("local", {"timeout_min": 0}, {}, "submitit_local job no time"),
        ("local", {"timeout_min": 1}, {}, None),
    ],
)
def test_a_time_limit_the_timeout_signal_does_not_fit_in_is_refused(
    executor, params, environ, refused
):
    """SLURM signals a job `signal_delay_s` before its time limit, and
    submitit reads that as the job timing out; with the plugin's default
    delay of 120 s, a `timeout_min` of 1 or 2 signalled each job as it
    started, and every cell failed before its task ran ("timed-out too many
    times", seen on SLURM, #419). The limit judged is the one sbatch
    applies. Mutants caught: no check; the environment or
    additional_parameters not read; 0 refused."""
    from hydra_plugins.mushin_submitit.launcher import _refuse_no_time_before_signal

    if refused is None:
        _refuse_no_time_before_signal(executor, params, environ)
        return
    with pytest.raises(ValueError) as info:
        _refuse_no_time_before_signal(executor, params, environ)
    assert refused in str(info.value)


@pytest.mark.parametrize(
    ("launcher", "config", "message"),
    [
        ("submitit_slurm", {"timeout_min": 2}, "signal_delay_s=120 leaves no time"),
        ("submitit_local", {"timeout_min": 0}, "timeout_min=0 gives each"),
    ],
    ids=["slurm", "local"],
)
def test_run_refuses_a_time_limit_before_anything_is_written(
    tmp_path, launcher, config, message
):
    """Refused in the launcher's `setup`, before Hydra writes the sweep's
    `multirun.yaml` or anything is submitted (no SLURM is needed to see it).
    Mutant caught: the check not called from `setup`."""
    from mushin import multirun

    wd = tmp_path / "s"
    with pytest.raises(ValueError, match=message):
        tasks.record_pid.run(
            seed=multirun([0, 1]),
            working_dir=str(wd),
            launcher=launcher,
            launcher_config=config,
        )
    assert not (wd / "multirun.yaml").exists()


@pytest.mark.parametrize(
    ("executor", "params", "cells", "per_job", "limit", "refused"),
    [
        # One job per cell, past the limit: refused, naming what fits.
        (
            "slurm",
            {},
            250,
            1,
            201,
            "sends 250 cells to SLURM as 250 jobs, one job array, but an array "
            "here holds at most 201 jobs (MaxArraySize=201",
        ),
        ("slurm", {}, 250, 1, 201, "2 or more, which runs them in 125 jobs"),
        ("slurm", {}, 403, 1, 201, "3 or more, which runs them in 135 jobs"),
        # Several cells per job, the jobs still past it.
        ("slurm", {}, 1000, 4, 201, "as 250 jobs"),
        ("slurm", {}, 1000, 4, 201, "5 or more, which runs them in 200 jobs"),
        # A cluster that takes no array: one job of every cell.
        ("slurm", {}, 5, 1, 0, "takes no job array (MaxArraySize=0"),
        ("slurm", {}, 5, 1, 0, "5, which runs them in one job"),
        # At the limit, under it, or packed under it: sent.
        ("slurm", {}, 201, 1, 201, None),
        ("slurm", {}, 250, 2, 201, None),
        ("slurm", {}, 250, 25, 201, None),
        # One job is no array.
        ("slurm", {}, 1, 1, 0, None),
        ("slurm", {}, 5, 5, 0, None),
        # The limit not read: sbatch decides.
        ("slurm", {}, 250, 1, None, None),
        # Another cluster's limit is not this one's to read.
        (
            "slurm",
            {"additional_parameters": {"clusters": "other"}},
            250,
            1,
            201,
            None,
        ),
        # A local launch sends no array.
        ("local", {}, 250, 1, 201, None),
    ],
)
def test_an_array_larger_than_the_cluster_takes_is_refused_naming_what_fits(
    executor, params, cells, per_job, limit, refused
):
    """submitit sends a launch's jobs as one array, which sbatch refuses
    past the cluster's `MaxArraySize` with only "Invalid job array
    specification": a 250-cell sweep on a cluster of `MaxArraySize=201`
    failed so, the message naming neither the limit nor `cells_per_job`
    (#419). Mutants caught: no check; the limit off by one; `cells_per_job`
    not counted; the advice not bringing the jobs under the limit."""
    from hydra_plugins.mushin_submitit.launcher import _refuse_array_past_max

    if refused is None:
        _refuse_array_past_max(executor, params, cells, per_job, limit)
        return
    with pytest.raises(ValueError) as info:
        _refuse_array_past_max(executor, params, cells, per_job, limit)
    message = str(info.value)
    assert refused in message
    assert "Nothing was sent" in message and "cells_per_job" in message
    # The advice fits: that many cells per job makes jobs the array holds.
    need = int(re.search(r"cells_per_job=\.\.\.\)`\): (\d+)", message).group(1))
    assert -(-cells // need) <= max(limit, 1)
    assert need == 1 or -(-cells // (need - 1)) > max(limit, 1)


@pytest.mark.parametrize(
    ("text", "limit"),
    [
        # As `scontrol show config` prints it: the name padded to a column.
        ("MaxArraySize            = 201\nMaxJobCount             = 10000\n", 201),
        ("JobRequeue              = 0\nMaxArraySize            = 0\n", 0),
        ("MaxArraySizeX           = 5\n", None),
        ("MaxJobCount             = 10000\n", None),
        ("", None),
    ],
)
def test_max_array_size_is_read_from_scontrols_config(text, limit):
    from mushin._slurm import _parse_max_array_size

    assert _parse_max_array_size(text) == limit


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in sbatch and srun")
def test_run_refuses_an_array_too_large_before_anything_is_sent(tmp_path, monkeypatch):
    """Refused in the launch, once the cells needing a job are known (a
    resume or `sample=` sends fewer), and before submitit writes or sends
    anything: no sending record is left to stop the next run, and sbatch
    (a stand-in, as is the srun submitit looks for) is never called. Mutant
    caught: the check not called from the launch."""
    from mushin import _slurm, multirun

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    sent = tmp_path / "sent"
    (bin_dir / "sbatch").write_text(
        f'#!/bin/sh\ntouch "{sent}"\necho "Submitted batch job 4242"\n'
    )
    (bin_dir / "srun").write_text("#!/bin/sh\nexit 0\n")
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setattr(_slurm, "max_array_size", lambda: 2)
    wd = tmp_path / "s"
    with pytest.raises(ValueError, match=r"as 3 jobs.*MaxArraySize=2"):
        tasks.record_pid.run(
            seed=multirun([0, 1, 2]),
            working_dir=str(wd),
            launcher="submitit_slurm",
            launcher_config={"timeout_min": 10},
        )
    assert not list((wd / "mushin_jobs").glob("*.sending"))
    assert not list((wd / ".submitit").glob(".submission_file_*"))
    assert not sent.exists()


def test_a_waiting_driver_asks_sacct_about_its_jobs_at_least_once_a_minute(
    monkeypatch,
):
    """submitit's watcher asks sacct at 2, 4, 8 ... seconds after a launch,
    then at most every `delay_s`, which its SLURM job's watcher sets to 600:
    a job killed at its time limit three minutes in was seen ended almost
    three minutes later (#419), and one of hours, up to ten. Mutant caught:
    submitit's 600 kept."""
    import time

    from hydra_plugins.mushin_submitit.launcher import _slurm_watcher

    watcher = _slurm_watcher()()
    asked = []
    monkeypatch.setattr(watcher, "update", lambda: asked.append(True))
    now = time.time()
    watcher._start_time = now - 3600  # a launch an hour ago
    watcher._last_status_check = now - 55
    watcher.update_if_long_enough("standard")
    assert not asked  # not more often than submitit asks a young launch
    watcher._last_status_check = now - 65
    watcher.update_if_long_enough("standard")
    assert asked


@pytest.mark.parametrize(
    ("executor", "params", "environ", "extra"),
    [
        # Requeued at its time limit: the job is submitted with --requeue.
        ("slurm", {"max_num_timeout": 2}, {}, {"requeue": True}),
        (
            "slurm",
            {"max_num_timeout": 1, "additional_parameters": {"qos": "low"}},
            {},
            {"qos": "low", "requeue": True},
        ),
        (
            "slurm",
            {"max_num_timeout": 1, "additional_parameters": None},
            {},
            {"requeue": True},
        ),
        # Not requeued at its time limit: nothing added.
        ("slurm", {"max_num_timeout": 0}, {}, None),
        ("slurm", {}, {}, None),
        ("slurm", {"max_num_timeout": True}, {}, None),
        # The local controller requeues a job itself, without SLURM.
        ("local", {"max_num_timeout": 2}, {}, None),
        # A requeue the config gives, in either spelling, is left as given.
        (
            "slurm",
            {"max_num_timeout": 2, "additional_parameters": {"requeue": True}},
            {},
            {"requeue": True},
        ),
        (
            "slurm",
            {"max_num_timeout": 2, "additional_parameters": {"requeue": "x"}},
            {},
            {"requeue": "x"},
        ),
        (
            "slurm",
            {"max_num_timeout": 2, "additional_parameters": {"requeue": False}},
            {},
            {"requeue": False},
        ),
        # A no_requeue submitit would not write as the bare flag: sbatch's
        # to refuse.
        (
            "slurm",
            {"max_num_timeout": 2, "additional_parameters": {"no_requeue": False}},
            {},
            {"no_requeue": False, "requeue": True},
        ),
        # SBATCH_REQUEUE asks for what the flag does.
        ("slurm", {"max_num_timeout": 2}, {"SBATCH_REQUEUE": "1"}, {"requeue": True}),
    ],
)
def test_a_job_requeued_at_its_time_limit_is_submitted_requeueable(
    executor, params, environ, extra
):
    """submitit requeues a timed-out job with `scontrol requeue`, which a
    cluster whose `JobRequeue` is 0 refuses for a job submitted without
    `--requeue`: on such a SLURM (#419), `max_num_timeout=2` failed the cell
    a job was running at its limit with that command's error, and the job
    was never requeued. Mutants caught: no flag added; added with
    `max_num_timeout=0`; a given `requeue` overwritten; the config's other
    `additional_parameters` dropped."""
    from hydra_plugins.mushin_submitit.launcher import _requeue_for_timeouts

    params = {
        key: dict(value) if isinstance(value, dict) else value
        for key, value in params.items()
    }
    before = params.get("additional_parameters")
    _requeue_for_timeouts(executor, params, environ)
    if extra is None:
        assert params.get("additional_parameters") == before
    else:
        assert params["additional_parameters"] == extra


@pytest.mark.parametrize(
    ("params", "environ", "named"),
    [
        (
            {"max_num_timeout": 2, "additional_parameters": {"no_requeue": True}},
            {},
            "no_requeue=True in additional_parameters",
        ),
        (
            {"max_num_timeout": 2, "additional_parameters": {"no-requeue": True}},
            {},
            "no_requeue=True in additional_parameters",
        ),
        # sbatch takes any value of it, an empty one included, as the flag.
        ({"max_num_timeout": 1}, {"SBATCH_NO_REQUEUE": ""}, "SBATCH_NO_REQUEUE"),
        # The environment wins over the script's lines, a given requeue too.
        (
            {"max_num_timeout": 1, "additional_parameters": {"requeue": True}},
            {"SBATCH_NO_REQUEUE": "0"},
            "SBATCH_NO_REQUEUE",
        ),
    ],
)
def test_a_requeue_at_the_time_limit_that_slurm_is_told_to_refuse_is_refused(
    params, environ, named
):
    """`no_requeue` (or `SBATCH_NO_REQUEUE`) with `max_num_timeout` above
    0 has SLURM refuse each requeue submitit asks for, failing the cell the
    job was running: the two contradict, and the launch is refused. Without
    `max_num_timeout`, they are the config's own."""
    from hydra_plugins.mushin_submitit.launcher import _requeue_for_timeouts

    with pytest.raises(ValueError, match=f"max_num_timeout=.*{named}.* forbids"):
        _requeue_for_timeouts("slurm", dict(params), environ)
    _requeue_for_timeouts("slurm", {**params, "max_num_timeout": 0}, environ)


THIS, OTHER = {"lr": 0.2}, {"lr": 0.1}


def _without_code(runner):
    """Give a bare `_TaskRunner` what one has whose task has no code
    fingerprint and reaches no project code."""
    runner.code_hash, runner._code_token = None, "no code"
    runner.code_roots, runner.code_body_roots, runner.script_entries = (), (), {}


@pytest.mark.parametrize(
    ("prior", "metrics", "keepable", "returns", "recorded"),
    [
        # This run's record of this cell.
        (
            dict(status="completed", run_id="this", metrics="OURS"),
            True,
            True,
            "metrics",
            False,
        ),
        # A completed record of the job's own that cannot stand for its result
        # is recorded failed, as the run reports the cell (#406): before, it
        # stayed completed, and a reload and a resume took the value the run
        # had failed.
        (
            dict(status="completed", run_id="this", metrics="OURS"),
            True,
            False,
            "dead",
            True,
        ),
        (dict(status="completed", run_id="this"), False, True, "dead", True),
        # A file the record does not claim (the result was not whole).
        (dict(status="completed", run_id="this"), True, True, "dead", True),
        # A file other than the one it wrote (another job's, in a shared dir):
        # that job's coming record names it, so it stays (#406).
        (
            dict(status="completed", run_id="this", metrics="0" * 16),
            True,
            True,
            "dead",
            "failed, file kept",
        ),
        # The file the record names is gone: recorded failed too (#406).
        (
            dict(status="completed", run_id="this", metrics="OURS"),
            False,
            True,
            "dead",
            True,
        ),
        (dict(status="skipped", run_id="this"), False, True, "skipped", False),
        (dict(status="failed", run_id="this"), False, True, "dead", False),
        (dict(status="running", run_id="this"), False, True, "dead", True),
        # This run's record of another cell in the same dir.
        (
            dict(status="completed", run_id="this", combo=OTHER, metrics="OURS"),
            True,
            True,
            "dead",
            False,
        ),
        # An earlier run's records, whatever they say, this cell's or
        # another's: this run's attempt replaces them, and the file goes. A
        # resume submits a cell only when such a record cannot stand for it.
        # Before, all but a 'running' one stayed, and a reload took the
        # earlier run's end for the cell this run failed.
        (
            dict(status="completed", run_id="earlier", metrics="OURS"),
            True,
            True,
            "dead",
            True,
        ),
        (
            dict(status="completed", run_id="earlier", combo=OTHER),
            True,
            True,
            "dead",
            True,
        ),
        (dict(status="failed", run_id="earlier"), False, True, "dead", True),
        (
            dict(status="failed", run_id="earlier", combo=OTHER),
            False,
            True,
            "dead",
            True,
        ),
        (
            dict(status="running", run_id="earlier", combo=OTHER),
            False,
            True,
            "dead",
            True,
        ),
        (None, False, True, "dead", True),
        # This run's record of another cell of the same job, in the same dir
        # (a job that runs several cells in turn shares its id among them):
        # the job's id is this cell's, but the job number is not, so it is not
        # this cell's end. Before, the job id alone made it so, and the cell
        # took the other cell's result.
        pytest.param(
            dict(
                status="completed",
                run_id="this",
                job_id="7",
                job_num=1,
                choices={},
                combo=OTHER,
                metrics="OURS",
            ),
            True,
            True,
            "dead",
            False,
            id="same-job-other-num",
        ),
        # Guard (it passes before the number was read): this cell's number,
        # under a combo that resolved anew (#384's clock), is still its own.
        pytest.param(
            dict(
                status="completed",
                run_id="this",
                job_id="7",
                job_num=0,
                choices={},
                combo=OTHER,
                metrics="OURS",
            ),
            True,
            True,
            "metrics",
            False,
            id="guard-same-job-same-num",
        ),
    ],
)
def test_a_dead_job_keeps_its_own_end_and_records_only_over_what_it_may(
    tmp_path, prior, metrics, keepable, returns, recorded
):
    """Which record a dead job keeps as its own end, and which it records its
    end over or leaves: a 'running' record or none as #350 did, a completed
    one of its own that cannot stand for its result as the run reports it
    (#406), any record another run left, and this run's records of another
    cell not at all (#355)."""
    from hydra.core.utils import JobStatus

    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _SkippedRun, _TaskRunner

    cell = tmp_path / "0"
    cell.mkdir()
    from mushin._sweep_io import _digest

    file = '{"v": 1.0}'
    if prior is not None:
        fields = {"combo": THIS, "attempt": 1, **prior}
        if fields.get("metrics") == "OURS":
            fields["metrics"] = _digest(file)
        write_cell_status(cell, **fields)
        (cell / "mushin_error.txt").write_text("boom\n")
    if metrics:
        (cell / "mushin_metrics.json").write_text(file)
    before = read_cell_status(cell)
    if prior is not None and "job_num" in prior:
        # The record holds the number the row means it to.
        assert before["job_num"] == prior["job_num"]

    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('died')", keepable=keepable)
    status, value = runner.record_dead_cell(_dead_ret(tmp_path), dead)

    assert status is JobStatus.COMPLETED
    if returns == "metrics":
        assert value == {"v": 1.0}
    elif returns == "skipped":
        assert isinstance(value, _SkippedRun)
    else:
        assert value is dead
    after = read_cell_status(cell)
    if recorded:
        assert after["status"] == "failed" and after["combo"] == THIS
        assert after["run_id"] == "this" and after["job_id"] == "7"
        assert "died" in (cell / "mushin_error.txt").read_text()
        if recorded == "failed, file kept":
            # Another job's file, which its own record will name (#406).
            assert (cell / "mushin_metrics.json").read_text() == file
        else:
            assert not (cell / "mushin_metrics.json").exists()
    else:
        assert after == before
        if prior is not None:
            assert (cell / "mushin_error.txt").read_text() == "boom\n"
        assert (cell / "mushin_metrics.json").exists() == metrics


@pytest.mark.parametrize(
    ("record_run", "combo", "status", "sampled", "interpolated"),
    [
        pytest.param("earlier", THIS, "completed", None, False, id="earlier"),
        pytest.param("earlier", THIS, "skipped", None, False, id="earlier-skipped"),
        pytest.param("earlier", THIS, "failed", None, False, id="earlier-failed"),
        pytest.param(
            "earlier", OTHER, "completed", None, False, id="earlier-other-cell"
        ),
        pytest.param(
            "earlier", OTHER, "failed", None, False, id="earlier-other-failed"
        ),
        pytest.param("earlier", THIS, "failed", None, True, id="earlier-interpolated"),
        # A cell `sample=` leaves out, over an earlier run's skip.
        pytest.param("earlier", THIS, "skipped", {1}, False, id="left-out-skipped"),
        # Guard: this run's record of another cell, in a dir the cells of one
        # job share, is that cell's: it stays, and so does its snapshot.
        pytest.param(
            "this", OTHER, "completed", None, False, id="guard-this-runs-other"
        ),
    ],
)
def test_a_dead_job_replaces_another_runs_end_with_this_runs(
    tmp_path, record_run, combo, status, sampled, interpolated
):
    """Whatever end another run left in the cell's dir, a job of this run
    that ended without a result replaces it with this run's: its verdict,
    this run's id, the cell's combo, the attempt counted over that record as
    the job's runner counts it, and this run's `.hydra/` snapshot; the
    metrics file goes. A resume submits a cell only when that record cannot
    stand for it, so a reload, `show` and a later resume must see this run's
    end. Before, an earlier record that already said 'failed' or 'skipped'
    stayed (any other kept this run's snapshot beside it), and a reload that
    did not set it aside reported the cell as the earlier run left it."""
    from hydra.core.utils import JobStatus

    from mushin._resume import read_cell_status, snapshot_run_stamp, write_cell_status
    from mushin.workflows import _DeadJob, _SkippedRun, _TaskRunner

    cell = tmp_path / "0"
    hydra_dir = cell / ".hydra"
    hydra_dir.mkdir(parents=True)
    write_cell_status(
        cell, status=status, combo=combo, attempt=2, run_id=record_run, job_id="3"
    )
    (cell / "mushin_metrics.json").write_text('{"v": 1.0}')
    (cell / "mushin_error.txt").write_text("boom\n")
    (hydra_dir / "hydra.yaml").write_text(
        f"hydra:\n  job:\n    mushin_run_id: {record_run}\n"
    )
    config = "lr: 0.1\n" if combo == OTHER else "lr: 0.2\n"
    (hydra_dir / "config.yaml").write_text(config)
    ends = ("mushin_cell_status.json", "mushin_metrics.json", "mushin_error.txt")
    before = {name: (cell / name).read_bytes() for name in ends}

    ret = _dead_ret(tmp_path, output_subdir=".hydra")
    if interpolated:
        # As Hydra's sweeper writes a job's override: the interpolation escaped.
        ret.overrides = ["+x=$\\{hydra\\:job.num\\}", "+lr=0.2"]
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], sampled
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    dead = _DeadJob(
        RuntimeError("x"),
        "RuntimeError('died')",
        unstarted_summary="RuntimeError('died before its runner')",
    )
    returned, value = runner.record_dead_cell(ret, dead)

    assert returned is JobStatus.COMPLETED
    stamp = snapshot_run_stamp(hydra_dir / "hydra.yaml")
    if record_run == "this":
        # Its job wrote nothing of its own either: it never started.
        assert value.summary == "RuntimeError('died before its runner')"
        assert {name: (cell / name).read_bytes() for name in ends} == before
        assert stamp == "this"  # this run's, already
        return
    record = read_cell_status(cell)
    assert (record["run_id"], record["job_id"], record["combo"]) == ("this", "7", THIS)
    assert stamp == "this"
    assert (hydra_dir / "config.yaml").read_text() == "lr: 0.2\n"
    assert not (cell / "mushin_metrics.json").exists()
    if sampled:
        assert isinstance(value, _SkippedRun)
        assert (record["status"], record["attempt"]) == ("skipped", 1)
        return
    # No record of its own: the job's runner never started, and says so.
    assert value.summary == "RuntimeError('died before its runner')"
    assert record["status"] == "failed"
    assert record["attempt"] == (3 if combo == THIS else 1)
    # Its first line names this run (`split_error_file`), then the error.
    from _sweep_files import split_error_file

    run, error = split_error_file((cell / "mushin_error.txt").read_text())
    assert run == "this"
    assert error.startswith("RuntimeError('died before its runner')")


def test_a_snapshot_it_cannot_write_never_fails_the_run(tmp_path):
    """A guard (it passes before #406 too): writing this run's snapshot
    beside another run's end is best-effort, as recording a dead cell is;
    the run has the failure through the job's return whatever happens."""
    from hydra.core.utils import JobStatus

    from mushin._resume import write_cell_status
    from mushin.workflows import _DeadJob, _TaskRunner

    cell = tmp_path / "0"
    write_cell_status(cell, status="completed", combo=THIS, attempt=1, run_id="earlier")
    (cell / "blocker").write_text("a file, where the snapshot's dir would go\n")
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('died')")
    ret = _dead_ret(tmp_path, output_subdir="blocker/.hydra")
    assert runner.record_dead_cell(ret, dead) == (JobStatus.COMPLETED, dead)


def test_a_dead_jobs_completed_record_takes_its_cache_entry_with_it(tmp_path):
    """A completed record of the job's own that cannot stand for its result
    is recorded failed, and the entry its attempt wrote to `cache_dir` goes
    with it, as for a job one of whose tasks raised (#389): a later run with
    the same cache would take the value this run failed (#406)."""
    from mushin._resume import read_cell_status, write_cell_status
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.workflows import _DeadJob, _TaskRunner

    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    runner.cache_dir, runner.cache_ok = str(tmp_path / "cache"), True
    runner.code_hash, runner.code_roots = "k", ()
    deps = {"code": {"pkg/a.py": "1"}}
    entry = tmp_path / "cache" / runner._cache_key("c", deps)
    write_metrics_sidecar(entry, {"v": 1.0})
    another = tmp_path / "cache" / runner._cache_key("d", deps)
    write_metrics_sidecar(another, {"v": 2.0})
    cell = tmp_path / "0"
    write_cell_status(
        cell,
        status="completed",
        combo=THIS,
        attempt=1,
        config_hash="c",
        code_hash="k",
        code_deps=deps,
        run_id="this",
        metrics=write_metrics_sidecar(cell, {"v": 1.0}),
    )
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('died')", keepable=False)
    assert runner.record_dead_cell(_dead_ret(tmp_path), dead)[1] is dead
    assert read_cell_status(cell)["status"] == "failed"
    assert not (entry / "mushin_metrics.json").exists()
    assert (another / "mushin_metrics.json").exists()  # another cell's entry


def test_only_a_one_task_job_that_gave_no_result_may_keep_its_record():
    from submitit.core.utils import UncompletedJobError

    from hydra_plugins.mushin_submitit import launcher as ours

    gave_none = UncompletedJobError("Job 1 (task: 0) has not produced any output")
    assert ours._keepable(_Ended(), gave_none)
    assert ours._keepable(_Ended(), OSError("unreadable result"))
    assert not ours._keepable(_Ended(num_tasks=2), gave_none)
    assert not ours._keepable(_Ended(), _failed_job_error("RuntimeError: x"))


_A = {"code": {"pkg/a.py": "1"}}
_AB = {"code": {"pkg/a.py": "1", "pkg/b.py": "2"}}


def _resuming_runner(tmp_path, monkeypatch, prior, *, code_hash=None, deps=None):
    """A `_TaskRunner` resuming a sweep whose cell ``lr=0.2`` completed in
    dir 0 with the record ``prior``; its own project-code record is
    ``deps``. The record has no ``format`` unless ``prior`` names one: it is
    from before 0.22.0, its fingerprints those it holds, where one of a
    format lacks a fingerprint only if its run had none
    (`_resume.lacked_fingerprints`)."""
    from mushin import _resume
    from mushin._resume import write_cell_status
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.workflows import _PriorCells, _TaskRunner

    monkeypatch.setattr(_resume, "cell_project_record", lambda *a, **k: deps)
    cell = tmp_path / "0"
    prior = dict(prior)
    of_a_format = prior.pop("format", None) is not None
    write_cell_status(cell, status="completed", combo={"lr": 0.2}, attempt=1, **prior)
    if not of_a_format:
        record = json.loads((cell / _resume.STATUS_FILE).read_text())
        del record["format"]
        (cell / _resume.STATUS_FILE).write_text(json.dumps(record))
    write_metrics_sidecar(cell, {"v": 1.0})
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.code_hash, runner.cache_dir, runner.cache_ok = code_hash, None, True
    runner._code_token, runner.code_roots, runner.code_body_roots = "t", (), ()
    runner.script_entries = {}
    runner.prior_manifest = _PriorCells(str(tmp_path), ("lr",), {"lr=0.2": "0"})
    return runner


def _strictly(runner, cwd, chash):
    """`_settle(strict=True)` for cell ``lr=0.2`` in ``cwd``: its value, and
    the records its record function writes."""
    import warnings

    written = []
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the driver leaves warning to the job
        value, _, record = runner._settle(
            {"lr": 0.2},
            cwd,
            {"lr": 0.2},
            chash,
            0,
            lambda *a, **k: written.append(k),
            strict=True,
        )
    assert written == []  # nothing is recorded before the driver decides
    if record is not None:
        record()
    return value, written


@pytest.mark.parametrize(
    ("prior", "chash", "code_hash", "deps", "settles"),
    [
        (dict(config_hash="c"), "c", None, None, True),
        (dict(config_hash="c"), None, None, None, False),  # cannot resolve it
        (dict(), "c", None, None, True),  # a sweep from before the fingerprint
        # One from before it is no more this config's than another, when this
        # config has none (cannot be resolved, or holds what has no text).
        (dict(), None, None, None, False),
        (dict(config_hash="c"), "d", None, None, False),  # changed
        (dict(code_hash="x"), "c", "x", None, True),
        (dict(code_hash="x"), "c", None, None, False),  # cannot take it
        (dict(code_hash="x"), "c", "y", None, False),  # changed
        (dict(code_deps=_A), "c", None, _AB, True),
        (dict(code_deps=_AB), "c", None, _AB, True),
        (dict(code_deps=_AB), "c", None, _A, False),  # a file only the job reaches
        (dict(code_deps=_A), "c", None, None, False),  # cannot compare
        (dict(code_deps=_A), "c", None, {"code": {"pkg/a.py": "9"}}, False),
        (dict(code_deps="garbled"), "c", None, _A, False),  # not comparable
        # A record of a format lacks a fingerprint only where its run had
        # none: nothing says that run's config or task code was this one's.
        (dict(format=1), "c", None, None, False),
        (dict(config_hash="c", format=1), "c", "x", None, False),
        (dict(config_hash="c", format=1), "c", None, None, True),  # no source
        (dict(config_hash="c", code_hash="x", format=1), "c", "x", None, True),
        (dict(config_hash="c", code_hash="x", format=1), "c", "y", None, False),
    ],
)
def test_the_driver_reuses_only_what_it_can_judge_as_the_job_would(
    tmp_path, monkeypatch, prior, chash, code_hash, deps, settles
):
    """`_settle(strict=True)`: a fingerprint the prior record has and the
    driver cannot take, or a project-code record that lacks a file the prior
    one names, is not 'unchanged' there, as it is in the job."""
    from mushin.workflows import _COMPUTE

    runner = _resuming_runner(
        tmp_path, monkeypatch, prior, code_hash=code_hash, deps=deps
    )
    value, written = _strictly(runner, tmp_path / "1", chash)
    assert (value is not _COMPUTE) is settles
    # A reuse records 'running' before its metrics file, then 'completed'.
    assert [w["status"] for w in written] == (
        ["running", "completed"] if settles else []
    )
    if settles:
        assert (tmp_path / "1" / "mushin_metrics.json").is_file()


def test_a_reused_cell_from_before_the_field_takes_the_drivers_record(
    tmp_path, monkeypatch
):
    """A prior record with no project-code record takes the driver's, as it
    takes the job's: a later resume then compares every file it names."""
    runner = _resuming_runner(tmp_path, monkeypatch, dict(), deps=_AB)
    value, written = _strictly(runner, tmp_path / "1", "c")
    assert value == {"v": 1.0}
    assert written[-1]["status"] == "completed"
    assert written[-1]["code_deps"] == _AB


@pytest.mark.parametrize("lacking", [False, True], ids=["comparable", "lacking-a-file"])
def test_a_changed_cell_may_still_be_a_cache_hit_in_the_driver(
    tmp_path, monkeypatch, lacking
):
    """As in the job, a resume that will not reuse a changed cell still looks
    in the cache, unless the driver's project-code record lacks a file the
    prior one names (its cache key may then be another code's)."""
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.workflows import _COMPUTE

    if lacking:  # the driver's record lacks pkg/b.py
        prior, deps = dict(config_hash="c", code_deps=_AB), _A
    else:
        prior, deps = dict(config_hash="c"), None
    runner = _resuming_runner(tmp_path, monkeypatch, prior, code_hash="x", deps=deps)
    runner.cache_dir = str(tmp_path / "cache")
    write_metrics_sidecar(tmp_path / "cache" / runner._cache_key("d", deps), {"v": 2.0})
    value, written = _strictly(runner, tmp_path / "1", "d")
    if lacking:
        assert (value, written) == (_COMPUTE, [])
    else:
        assert value == {"v": 2.0}
        assert [w["status"] for w in written] == ["running", "completed"]


def test_the_driver_composes_cells_only_when_one_may_be_reused(tmp_path):
    from mushin.workflows import _PriorCells, _TaskRunner

    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.prior_manifest, runner.cache_dir, runner.cache_ok = None, None, True
    assert not runner._reuses()
    # A cache that holds nothing yet: nothing to reuse.
    runner.cache_dir = str(tmp_path / "cache")
    assert not runner._reuses()
    (tmp_path / "cache").mkdir()
    assert not runner._reuses()
    (tmp_path / "cache" / "k").mkdir()
    assert runner._reuses()
    runner.cache_ok = False
    assert not runner._reuses()
    # A resume over another grid shape matches no cell.
    runner.prior_manifest = _PriorCells(str(tmp_path), ("lr", "seed"), {"x": "0"})
    assert not runner._reuses()
    runner.prior_manifest = _PriorCells(str(tmp_path), ("lr",), {"x": "0"})
    assert runner._reuses()
    runner.prior_manifest = _PriorCells(str(tmp_path), ("lr",), {})
    assert not runner._reuses()
    # sample= leaves cells out whatever else holds.
    runner.sampled_indices = {0}
    assert runner.settles_in_driver()
    assert runner.may_settle(1) and not runner.may_settle(0)


@pytest.mark.parametrize(
    ("cfg", "env_set", "reads"),
    [
        ({"a": 1, "b": "${x}"}, {}, False),
        ({"a": "${oc.env:HOME}"}, {}, True),
        ({"a": {"b": ["x", "${ oc.env : HOME }"]}}, {}, True),  # spaced, nested
        ({"a": "path/${env:HOME}/x"}, {}, True),  # OmegaConf's older name
        ({"a": "${oc.decode:${oc.env:N}}"}, {}, True),
        ({"a": "environment"}, {}, False),
        ({"a": 1}, {"N": "8"}, False),  # a fixed value: applied in the driver
        ({"a": 1}, {"N": "${oc.env:SLURM_JOB_ID}"}, True),  # the job's own
    ],
)
def test_a_config_that_reads_the_environment_is_seen(cfg, env_set, reads):
    from types import SimpleNamespace

    from omegaconf import OmegaConf

    from mushin.workflows import _reads_environment

    ret = SimpleNamespace(
        cfg=OmegaConf.create(cfg),
        hydra_cfg=OmegaConf.create({"hydra": {"job": {"env_set": env_set}}}),
    )
    assert _reads_environment(ret) is reads


def test_judging_in_the_driver_keeps_every_warn_once_memory():
    """A later run in the driver's process must still give the warnings the
    driver's judging held back."""
    import warnings

    from mushin import _resume

    key = ("a test module",)
    _resume._LOAD_BASELINE[key] = ((), "digest", [False])
    before = list(_resume._TRUNCATION_WARNED)
    try:
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            with _resume.judging_quietly():
                warnings.warn("held back", UserWarning)
                _resume._TRUNCATION_WARNED.append(True)
                _resume._LOAD_BASELINE[key][2][0] = True
        assert not seen
        assert _resume._TRUNCATION_WARNED == before
        assert _resume._LOAD_BASELINE[key][2][0] is False
        # A module reloaded since is a new load, seen anew inside: its entry
        # starts unwarned, whatever the old load's flag was.
        _resume._LOAD_BASELINE[key][2][0] = True
        with _resume.judging_quietly():
            _resume._LOAD_BASELINE[key] = ((), "digest 2", [True])
        assert _resume._LOAD_BASELINE[key][2][0] is False
    finally:
        _resume._LOAD_BASELINE.pop(key, None)
        _resume._TRUNCATION_WARNED[:] = before


@pytest.mark.parametrize("x", [float("inf"), float("nan")], ids=["inf", "nan"])
def test_a_dead_job_keeps_a_swept_non_finite_cells_own_result(tmp_path, x):
    """The record stores the combo's NaN or inf tagged; the dead job still
    knows the cell's completed record as its own (#355)."""
    from hydra.core.utils import JobStatus
    from omegaconf import OmegaConf

    from mushin._resume import write_cell_status
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.workflows import _DeadJob, _TaskRunner

    cell = tmp_path / "0"
    written = write_metrics_sidecar(cell, {"v": 1.0})
    write_cell_status(
        cell,
        status="completed",
        combo={"lr": x},
        attempt=1,
        run_id="this",
        metrics=written,
    )
    ret = _dead_ret(tmp_path)
    ret.cfg = OmegaConf.create({"lr": x})
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('died')", keepable=True)
    status, value = runner.record_dead_cell(ret, dead)
    assert status is JobStatus.COMPLETED
    assert value == {"v": 1.0}


def test_a_dead_job_keeps_its_result_when_its_value_resolves_anew(tmp_path):
    """A swept value that resolves differently each time (a clock): the
    driver's composition of the job's config does not give the value the
    job recorded, but the record names this run and this job, so it is the
    job's own, and its result stands (#384)."""
    from hydra.core.utils import JobStatus
    from omegaconf import OmegaConf

    from mushin._resume import write_cell_status
    from mushin._sweep_io import write_metrics_sidecar
    from mushin.workflows import _DeadJob, _TaskRunner

    cell = tmp_path / "0"
    written = write_metrics_sidecar(cell, {"v": 1.0})
    write_cell_status(
        cell,
        status="completed",
        combo={"lr": "12-00-00-000001"},
        attempt=1,
        run_id="this",
        job_id="7",
        metrics=written,
    )
    ret = _dead_ret(tmp_path)
    ret.cfg = OmegaConf.create({"lr": "12-00-05-000002"})  # resolved again
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    dead = _DeadJob(RuntimeError("x"), "RuntimeError('died')", keepable=True)
    status, value = runner.record_dead_cell(ret, dead)
    assert status is JobStatus.COMPLETED and value == {"v": 1.0}


# A completed record of the job's own that cannot stand for its result (the
# job is not keepable) is recorded failed too, with its job's combo (#406).
@pytest.mark.parametrize("status", ["running", "completed"])
def test_a_dead_jobs_record_keeps_the_combo_its_job_resolved(tmp_path, status):
    from omegaconf import OmegaConf

    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _TaskRunner

    cell = tmp_path / "0"
    cell.mkdir()
    write_cell_status(
        cell, status=status, combo={"lr": "t1"}, attempt=1, run_id="this", job_id="7"
    )
    ret = _dead_ret(tmp_path)
    ret.cfg = OmegaConf.create({"lr": "t2"})  # resolved again in the driver
    runner = object.__new__(_TaskRunner)
    runner.swept_names, runner.sampled_indices = ["lr"], None
    runner.on_error, runner.run_id = "nan", "this"
    _without_code(runner)
    runner.record_dead_cell(ret, _DeadJob(RuntimeError("x"), "died"))
    record = read_cell_status(cell)
    assert record["status"] == "failed" and record["combo"] == {"lr": "t1"}


@pytest.mark.parametrize(
    ("run_id", "entry_job", "host"),
    [("this", "7", "n1"), ("this", "3", None), ("earlier", "7", None)],
    ids=["its-own", "a-reused-cells", "another-runs"],
)
def test_a_dead_cell_names_its_job_and_only_its_own_host(
    tmp_path, run_id, entry_job, host
):
    """The dead job's id and log folder come from the launcher; a host only
    from the cell's record of this job, in this run, whose entry is that
    job's own: a cell the job reused names the job that computed it (#345)."""
    from mushin._resume import read_cell_status, write_cell_status
    from mushin.workflows import _DeadJob, _record_dead_cell

    cell = tmp_path / "0"
    cell.mkdir()
    write_cell_status(
        cell,
        status="running",
        combo={"lr": 0.2},
        attempt=1,
        run_id=run_id,
        job_id="7",
        submitit={"job_id": entry_job, "logs": "/s/.submitit/x", "host": "n1"},
    )
    _record_dead_cell(
        _dead_ret(tmp_path),
        _DeadJob(
            RuntimeError("x"), "died", job={"job_id": "7", "logs": "/s/.submitit/7"}
        ),
        combo={"lr": 0.2},
        status="failed",
        on_error="raise",
        prior=read_cell_status(cell),
        run_id="this",
        launched={"attempt": 1, "config_hash": None, "code_hash": None},
    )
    entry = read_cell_status(cell)["submitit"]
    assert (entry["job_id"], entry["logs"]) == ("7", "/s/.submitit/7")
    assert entry.get("host") == host


# Several cells per job (#348). A job of several cells runs a `_CellGroup`,
# which calls the launcher's own `__call__` for each cell in turn; `_wait`
# unpacks what it returns. The sweeps are in tests/test_submitit_local.py.


def test_cells_per_job_is_kept_out_of_the_executors_parameters():
    """submitit's `update_parameters` refuses a key it does not know, and
    `_submit` hands it the launcher's params."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher

    launcher = MushinLocalLauncher(cells_per_job=3, timeout_min=1)
    assert "cells_per_job" not in launcher.params
    assert launcher.params["timeout_min"] == 1
    assert launcher._cells_per_job == 3
    assert MushinLocalLauncher()._cells_per_job == 1


class _Collects:
    """A stand-in for mushin's runner, as `setup` reads it."""

    _mushin_collects_dead_jobs = True


@pytest.mark.parametrize(
    ("cells_per_job", "params", "task", "match"),
    [
        (0, {}, _Collects(), "cells_per_job must be a whole number >= 1"),
        (-1, {}, _Collects(), "cells_per_job must be a whole number >= 1"),
        (True, {}, _Collects(), "cells_per_job must be a whole number >= 1"),
        (1.5, {}, _Collects(), "cells_per_job must be a whole number >= 1"),
        ("2", {}, _Collects(), "cells_per_job must be a whole number >= 1"),
        (2, {"tasks_per_node": 2}, _Collects(), "cells_per_job=2 .* 2 tasks"),
        (2, {"nodes": 2}, _Collects(), "cells_per_job=2 .* 2 tasks"),
        (2, {}, print, "cells_per_job=2 .* mushin"),
    ],
    ids=["0", "-1", "True", "1.5", "str", "tasks_per_node", "nodes", "plain-task"],
)
def test_cells_per_job_refusals(cells_per_job, params, task, match):
    """Refused in `setup`, which Hydra calls before it writes anything for
    the sweep, so a raw `hydra.launcher.cells_per_job=` override is judged
    as `launcher_config` is."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from omegaconf import OmegaConf

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher

    launcher = MushinLocalLauncher(cells_per_job=cells_per_job, **params)
    with pytest.raises(ValueError, match=match):
        launcher.setup(
            hydra_context=None, task_function=task, config=OmegaConf.create({})
        )


@pytest.mark.parametrize(
    ("params", "task"),
    [({}, _Collects()), ({"tasks_per_node": 2}, print), ({"nodes": 3}, _Collects())],
)
def test_one_cell_per_job_is_never_refused(params, task):
    """A guard: the default, one cell per job, keeps every launch the
    plugin's launcher takes."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from omegaconf import OmegaConf

    from hydra_plugins.mushin_submitit.launcher import MushinLocalLauncher

    launcher = MushinLocalLauncher(**params)
    launcher.setup(hydra_context=None, task_function=task, config=OmegaConf.create({}))
    assert launcher.task_function is task


def test_run_refuses_cells_per_job_on_another_launcher(tmp_path):
    """Hydra's own error for a key a launcher's config lacks says to append
    it with `+`, which would only fail later: `run()` names the launchers
    that have the field instead, before anything is written."""
    from mushin import multirun

    wd = tmp_path / "s"
    with pytest.raises(ValueError, match="submitit_slurm.*submitit_local"):
        tasks.record_pid.run(
            seed=multirun([0, 1]),
            working_dir=str(wd),
            launcher="joblib",
            launcher_config={"cells_per_job": 2},
        )
    assert not (wd / "multirun.yaml").exists()


class _Cells:
    """A stand-in for the launcher a job of several cells calls once per
    cell: each cell's return by its job number (``ret<n>`` by default), an
    exception to raise, or a function whose result is the return."""

    def __init__(self, outcomes=None):
        self.outcomes, self.calls = dict(outcomes or {}), []

    def __call__(self, overrides, job_dir_key, num, job_id, singleton_state):
        self.calls.append(num)
        outcome = self.outcomes.get(num, self.default(num))
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome() if callable(outcome) else outcome

    @staticmethod
    def default(num):
        return f"ret{num}"


def _returned(value, status="COMPLETED"):
    """A cell's Hydra job return, as the launcher's `__call__` gives it:
    ``status`` (a `JobStatus` name) holding ``value``."""
    from hydra.core.utils import JobReturn, JobStatus

    ret = JobReturn()
    ret.status = JobStatus[status]
    ret._return_value = value
    return ret


class _Completed(_Cells):
    """`_Cells` whose cells complete, as Hydra returns a task that did:
    only such a cell is saved for a job run again."""

    @staticmethod
    def default(num):
        return _returned(f"ret{num}")


def _value(data):
    """The value of a cell's pickled return."""
    return pickle.loads(data).return_value


def _cells(*nums):
    """The plugin's per-cell job params, as `_submit` builds them."""
    return [([f"seed={n}"], "hydra.sweep.dir", n, f"job_id_for_{n}", {}) for n in nums]


def test_each_run_of_a_job_records_itself_before_its_cells_run(monkeypatch):
    """A job of one cell (the launcher's `__call__`) and one of several
    (`_CellGroup`) each begin by removing the result an earlier run of the
    job left and recording which run this is (`_begin_run`, #419), before
    any cell runs."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit import launcher as module

    fake = _Cells()
    calls = fake.calls
    monkeypatch.setattr(module, "_begin_run", lambda: calls.append("begin"))
    module._CellGroup(fake)(_cells(1, 2))
    assert calls == ["begin", 1, 2]
    calls.clear()
    # The plugin's `__call__`, as the launcher's class reaches it: Hydra's
    # plugin scan executes this module again, so the plugin's module this
    # one names may not be the one the class was built on.
    cls = module.MushinSlurmLauncher
    after = cls.__mro__[cls.__mro__.index(module._MushinSubmititMixin) + 1 :]
    plugin = next(c for c in after if "__call__" in vars(c))
    monkeypatch.setattr(plugin, "__call__", lambda self, *args: calls.append(args))
    cls.__call__(object.__new__(cls), "a")
    assert calls == ["begin", ("a",)]


def test_a_jobs_cells_run_in_turn_through_the_launchers_call():
    """Every cell runs, in order, through the launcher's own `__call__`. A
    cell whose Hydra job raises outside its task, or whose return would not
    load in the driver, is that cell's `_Unreturned`, and the job goes on to
    its next cell; its result stays one the driver can load."""
    import threading

    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import (
        _CellGroup,
        _GroupReturns,
        _Unreturned,
    )

    fake = _Cells(
        {
            2: RuntimeError("outside the task"),
            3: {"lock": threading.Lock()},  # does not pickle
            # Returned (as a FAILED return holds a task's error): it pickles,
            # but does not unpickle.
            5: lambda: tasks.TwoArgError(1, 3.0),
        }
    )
    out = _CellGroup(fake)(_cells(1, 2, 3, 4, 5, 6))
    assert fake.calls == [1, 2, 3, 4, 5, 6]
    assert type(out) is _GroupReturns
    # Each return a pickle of its own, which the driver loads apart.
    returned = {n: pickle.loads(out[n]) for n in (1, 4, 6)}
    assert returned == {1: "ret1", 4: "ret4", 6: "ret6"}
    for num, error in [
        (2, "RuntimeError: outside the task"),
        (3, "cannot pickle '_thread.lock' object"),
        (5, "TypeError"),
    ]:
        assert isinstance(out[num], _Unreturned), num
        assert out[num].why == "raised" and error in out[num].text
    pickle.loads(cloudpickle.dumps(out))  # the job's result, as submitit saves it


@pytest.mark.parametrize("stop", [SystemExit(0), KeyboardInterrupt()])
def test_a_cell_that_ends_its_process_ends_the_job(stop):
    """submitit's requeue exits with SystemExit, and the local controller
    stops a job with SIGINT: neither is a cell's error."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    fake = _Cells({2: stop})
    with pytest.raises(type(stop)):
        _CellGroup(fake)(_cells(1, 2, 3))
    assert fake.calls == [1, 2]


def test_an_error_between_cells_marks_the_rest_not_run():
    """An error outside any cell's Hydra job (a time limit's signal landing
    while the job notes a cell done) stops the job: it returns the cells it
    finished, and the rest as not run."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.core.utils import UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _CellGroup, _Unreturned

    class Interrupted(_CellGroup):
        @property
        def done(self):
            return self._done

        @done.setter
        def done(self, value):
            if 2 in value:
                raise UncompletedJobError(
                    "Job not requeued because: timed-out too many times."
                )
            self._done = value

    fake = _Cells()
    out = Interrupted(fake)(_cells(1, 2, 3, 4))
    assert fake.calls == [1, 2]
    assert (pickle.loads(out[1]), pickle.loads(out[2])) == ("ret1", "ret2")
    for num in (3, 4):
        assert isinstance(out[num], _Unreturned) and out[num].why == "not run"
        assert "timed-out too many times" in out[num].text


def test_a_checkpoint_carries_the_finished_cells():
    """A requeued job (a preemption, or a time limit with retries left) runs
    again from `checkpoint()`'s submission: it skips the cells it finished
    and runs again the one it was in, as that cell's one-cell job would."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip
    from submitit.helpers import DelayedSubmission

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    cells, held = _cells(1, 2, 3), {}
    fake = _Cells()
    group = _CellGroup(fake)

    def requeued():
        # submitit's signal handler, in the middle of cell 2: it dumps
        # `checkpoint()`'s submission, then exits for the requeue.
        held["delayed"] = group.checkpoint(cells)
        raise SystemExit(0)

    fake.outcomes[2] = requeued
    with pytest.raises(SystemExit):
        group(cells)
    delayed = held["delayed"]
    assert isinstance(delayed, DelayedSubmission) and delayed.args == (cells,)
    del fake.outcomes[2]
    fake.calls.clear()
    returned = {n: pickle.loads(data) for n, data in delayed.result().items()}
    assert returned == {1: "ret1", 2: "ret2", 3: "ret3"}
    assert fake.calls == [2, 3]


def _in_a_job(monkeypatch, folder, executor):
    """The environment submitit runs a job's process in, as its
    `JobEnvironment` reads it: SLURM's task 0 of array 4242, or local job
    77, logging under ``folder``; returns that job's own folder."""
    for name in ("SLURM_ARRAY_JOB_ID", "SLURM_ARRAY_TASK_ID", "_TEST_CLUSTER_"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SUBMITIT_EXECUTOR", executor)
    monkeypatch.setenv("SUBMITIT_FOLDER", str(folder / "%j"))
    if executor == "slurm":
        monkeypatch.setenv("SLURM_JOB_ID", "4243")
        monkeypatch.setenv("SLURM_ARRAY_JOB_ID", "4242")
        monkeypatch.setenv("SLURM_ARRAY_TASK_ID", "0")
        return folder / "4242_0"
    monkeypatch.setenv("SUBMITIT_LOCAL_JOB_ID", "77")
    return folder / "77"


@pytest.mark.parametrize("executor", ["slurm", "local"])
def test_a_job_run_again_from_its_submission_skips_the_cells_it_completed(
    tmp_path, monkeypatch, executor
):
    """SLURM runs a requeued job again from the submission it last saved,
    which is the one it was sent with when nothing checkpointed the job: a
    preemption without a signal first (SLURM's default) or a node failure.
    Each cell the job completes is saved as it ends, in the job's log
    folder, so the job run again skips those and runs again the cell it was
    in, as that cell's one-cell job would, where it ran every cell again
    (seen on SLURM, #419). A cell that failed is not saved: it runs again
    too. Mutants caught: nothing saved; saved but not read back."""
    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup, _Unreturned

    _in_a_job(monkeypatch, tmp_path, executor)
    cells = _cells(1, 2, 3, 4)
    fake = _Completed({2: RuntimeError("its own"), 3: KeyboardInterrupt()})
    submitted = cloudpickle.dumps(_CellGroup(fake))
    first = cloudpickle.loads(submitted)
    with pytest.raises(KeyboardInterrupt):  # the job, killed in cell 3
        first(cells)
    assert first.launcher.calls == [1, 2, 3]
    again = cloudpickle.loads(submitted)
    del again.launcher.outcomes[3]
    out = again(cells)
    assert again.launcher.calls == [2, 3, 4]
    returned = {n: _value(out[n]) for n in (1, 3, 4)}
    assert returned == {1: "ret1", 3: "ret3", 4: "ret4"}
    assert isinstance(out[2], _Unreturned) and out[2].why == "raised"
    assert "RuntimeError: its own" in out[2].text
    # And once more, as a job requeued after it had run every cell.
    last = cloudpickle.loads(submitted)
    assert {n: _value(last(cells)[n]) for n in (1, 3, 4)} == returned
    assert last.launcher.calls == [2]


def _failed(how):
    """A cell that failed, each way a job sees one fail: its Hydra job
    raised outside the task (``raised``), Hydra's FAILED return of a task
    that raised (``failed``), or the runner's failure under
    ``on_error="nan"`` (``nan``), which Hydra returns as COMPLETED."""
    from mushin.workflows import _FailedRun

    error = RuntimeError("killed with the job")
    return {
        "raised": error,
        "failed": lambda: _returned(error, "FAILED"),
        "nan": lambda: _returned(_FailedRun(error)),
    }[how]


@pytest.mark.parametrize("how", ["raised", "failed", "nan"])
def test_a_cell_that_failed_runs_again_when_the_job_does(tmp_path, monkeypatch, how):
    """SLURM requeues a job without submitit's signal by sending each of its
    processes SIGTERM: submitit's own ignores it, but the task's own (a
    DataLoader's workers) die of it, so the cell the job was in may fail of
    the requeue itself. Saved, it would stay failed in the job run again;
    it is not, so it runs again, and completes.

    Regression: found in a review of #419's saved cells: every cell was
    saved as it ended, failed or not, so a cell the requeue's SIGTERM
    failed stayed failed, where it had run again before."""
    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    folder = _in_a_job(monkeypatch, tmp_path, "slurm")
    cells = _cells(1, 2, 3)
    fake = _Completed({2: _failed(how), 3: KeyboardInterrupt()})
    submitted = cloudpickle.dumps(_CellGroup(fake))
    first = cloudpickle.loads(submitted)
    with pytest.raises(KeyboardInterrupt):
        first(cells)
    assert [p.name for p in folder.rglob("*") if p.is_file()] == ["1.pkl"]
    again = cloudpickle.loads(submitted)
    again.launcher.outcomes.clear()
    out = again(cells)
    assert again.launcher.calls == [2, 3]
    assert {n: _value(out[n]) for n in (1, 2, 3)} == {
        1: "ret1",
        2: "ret2",
        3: "ret3",
    }


def test_a_checkpoint_still_carries_the_cells_that_failed(tmp_path, monkeypatch):
    """A checkpoint is taken at submitit's signal, so every cell that failed
    before it failed of its own: the job requeued from it skips that cell,
    saved or not, as its one-cell job, which had ended, would not run."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup, _Unreturned

    _in_a_job(monkeypatch, tmp_path, "slurm")
    cells, held = _cells(1, 2, 3), {}
    fake = _Completed({1: RuntimeError("its own")})
    group = _CellGroup(fake)

    def requeued():
        held["delayed"] = group.checkpoint(cells)
        raise SystemExit(0)

    fake.outcomes[2] = requeued
    with pytest.raises(SystemExit):
        group(cells)
    fake.outcomes.clear()
    fake.calls.clear()
    out = held["delayed"].result()
    assert fake.calls == [2, 3]
    assert isinstance(out[1], _Unreturned) and "its own" in out[1].text


def test_cells_another_launch_saved_are_run(tmp_path, monkeypatch):
    """A local job's id is its controller's pid, which a later launch into
    the same sweep can be given again, so its log folder can hold what an
    earlier launch's job saved: those cells are not this job's to skip.
    Mutant caught: the saved cells keyed by the job alone."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    _in_a_job(monkeypatch, tmp_path, "local")
    _CellGroup(_Completed({2: lambda: _returned("old")}))(_cells(1, 2))
    assert len(list(tmp_path.rglob("*.pkl"))) == 2
    fake = _Completed()
    out = _CellGroup(fake)(_cells(1, 2))
    assert fake.calls == [1, 2]
    assert _value(out[2]) == "ret2"


@pytest.mark.parametrize("saved", ["not a pickle", "cut short", "failed", "empty"])
def test_a_saved_cell_that_does_not_load_runs_again(tmp_path, monkeypatch, saved):
    """What a job saved is read back by the same job, but a file that does
    not load whole (cut short by a full disk, say), or loads as anything but
    a cell's completed return, is no reason to fail the job, nor to skip
    its cell: the cell runs again."""
    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    folder = _in_a_job(monkeypatch, tmp_path, "slurm")
    submitted = cloudpickle.dumps(_CellGroup(_Completed()))
    cloudpickle.loads(submitted)(_cells(1, 2))
    files = [path for path in folder.rglob("*") if path.is_file()]
    assert sorted(path.name for path in files) == ["1.pkl", "2.pkl"]
    for path in files:
        data = path.read_bytes()
        assert _value(data) == f"ret{path.stem}"
        path.write_bytes(
            {
                "not a pickle": b"not a pickle",
                "cut short": data[: len(data) // 2],
                "failed": cloudpickle.dumps(_returned(RuntimeError("x"), "FAILED")),
                "empty": b"",
            }[saved]
        )
    again = cloudpickle.loads(submitted)
    out = again(_cells(1, 2))
    assert again.launcher.calls == [1, 2]
    assert _value(out[1]) == "ret1"


def test_a_cell_that_cannot_be_saved_still_returns(tmp_path, monkeypatch, caplog):
    """Saving a completed cell only spares a job run again from running it
    again: a folder the job cannot write in leaves each cell's return to
    the job's result, as before, and says why in the job's log."""
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    folder = _in_a_job(monkeypatch, tmp_path, "slurm")
    folder.write_text("")  # a file where the job's folder should be
    fake = _Completed()
    with caplog.at_level("WARNING", logger="hydra_plugins.mushin_submitit.launcher"):
        out = _CellGroup(fake)(_cells(1, 2))
    assert fake.calls == [1, 2]
    assert {n: _value(out[n]) for n in (1, 2)} == {1: "ret1", 2: "ret2"}
    assert "could not save" in caplog.text


def test_a_saved_cell_is_synced_to_disk_first(tmp_path, monkeypatch, caplog):
    """A saved cell is synced to disk before it is put in place, so a node
    that fails just after leaves the whole file or none. One that cannot be
    synced is not saved (and the file begun is removed): the job run again
    runs that cell again."""
    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    folder = _in_a_job(monkeypatch, tmp_path, "slurm")
    submitted = cloudpickle.dumps(_CellGroup(_Completed()))

    def unsynced(fd):
        raise OSError(5, "Input/output error")

    with monkeypatch.context() as patched, caplog.at_level("WARNING"):
        patched.setattr(os, "fsync", unsynced)
        out = cloudpickle.loads(submitted)(_cells(1, 2))
    assert {n: _value(out[n]) for n in (1, 2)} == {1: "ret1", 2: "ret2"}
    assert caplog.text.count("could not save") == 2
    assert [path for path in folder.rglob("*") if path.is_file()] == []
    again = cloudpickle.loads(submitted)
    again(_cells(1, 2))
    assert again.launcher.calls == [1, 2]


def test_a_cell_group_pickled_without_a_token_saves_nothing(tmp_path, monkeypatch):
    """A job queued before mushin 0.22.4 carries a `_CellGroup` pickled with
    no token, which the job, run with the upgraded mushin, unpickles into
    the new class: it runs its cells and saves none, as it did then, and
    its checkpoint is given a token.

    Regression: found in a review of #419's saved cells: the job read the
    token it did not have, and failed."""
    import cloudpickle
    import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

    from hydra_plugins.mushin_submitit.launcher import _CellGroup

    _in_a_job(monkeypatch, tmp_path, "slurm")
    old = _CellGroup(_Completed())
    del old.token  # as mushin 0.22.3 pickled it
    group = cloudpickle.loads(cloudpickle.dumps(old))
    out = group(_cells(1, 2))
    assert group.launcher.calls == [1, 2]
    assert {n: _value(out[n]) for n in (1, 2)} == {1: "ret1", 2: "ret2"}
    assert list(tmp_path.rglob("*.pkl")) == []
    delayed = group.checkpoint(_cells(1, 2))
    assert delayed.function.token and delayed.function.done == group.done


@pytest.mark.skipif(sys.platform == "win32", reason="stand-in sbatch and srun")
def test_slurm_running_a_job_again_runs_only_the_cells_it_had_not_finished(
    tmp_path, monkeypatch
):
    """End to end on the job's side: a sweep of three cells in one job,
    submitted through a stand-in sbatch, whose job is then run as SLURM runs
    it (submitit's `_submit` under SLURM's environment), twice: killed in its
    second cell, as a preemption without a signal kills it, then to its end,
    as SLURM runs it requeued. The second run skips the first cell: its
    record says it ran once, and the job's result holds all three cells."""
    from mushin import multirun

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    (bin_dir / "sbatch").write_text('#!/bin/sh\necho "Submitted batch job 4242"\n')
    (bin_dir / "srun").write_text("#!/bin/sh\nexit 0\n")
    for tool in bin_dir.iterdir():
        tool.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    wd = tmp_path / "s"
    summary = tasks.die_when_told.run(
        seed=multirun([0, 1, 2]),
        working_dir=str(wd),
        launcher="submitit_slurm",
        launcher_config={"cells_per_job": 3},
        wait=False,
    )
    assert summary["job_ids"] == ["4242"]
    tests = str(Path(__file__).resolve().parent)
    # Only the job's own: a suite run inside a SLURM job (or a submitit
    # one) must not lend this job that job's ids.
    env = {
        **{
            key: value
            for key, value in os.environ.items()
            if not key.startswith(("SLURM_", "SUBMITIT_")) and key != "_TEST_CLUSTER_"
        },
        "PYTHONPATH": os.pathsep.join(
            p for p in (tests, os.environ.get("PYTHONPATH", "")) if p
        ),
        "SUBMITIT_EXECUTOR": "slurm",
        "SLURM_JOB_ID": "4242",
        "SLURM_NTASKS": "1",
        "SLURM_PROCID": "0",
        "SLURM_LOCALID": "0",
        "SLURM_NODEID": "0",
        "SLURM_JOB_NUM_NODES": "1",
        "SLURM_JOB_NODELIST": "localhost",
    }
    job = [
        sys.executable,
        "-u",
        "-m",
        "submitit.core._submit",
        str(wd / ".submitit" / "%j"),
    ]
    killed = subprocess.run(
        job, env={**env, "MUSHIN_TEST_DIE": "1"}, cwd=tmp_path, capture_output=True
    )
    assert killed.returncode == 9, killed.stderr
    result = wd / ".submitit" / "4242" / "4242_0_result.pkl"
    assert not result.exists()
    again = subprocess.run(job, env=env, cwd=tmp_path, capture_output=True, text=True)
    assert again.returncode == 0, again.stderr
    how, returns = pickle.loads(result.read_bytes())
    assert how == "success" and sorted(returns) == [0, 1, 2]
    attempts = [
        json.loads((wd / str(n) / "mushin_cell_status.json").read_text())["attempt"]
        for n in (0, 1, 2)
    ]
    assert attempts == [1, 2, 1]


def test_a_job_of_several_cells_is_waited_on_once(launcher):
    """The cells of a job share its `Job`, whose `results()` re-reads the
    result each time (and waits 15 s first on a job that has none): it is
    read once, and each cell takes its own return from it."""
    from submitit.core.utils import FailedJobError, UncompletedJobError

    from hydra_plugins.mushin_submitit.launcher import _GroupReturns, _Unreturned

    class Counted(_Job):
        job_id = "7"

        def __init__(self, outcome):
            super().__init__(outcome)
            self.calls = 0

        def results(self):
            self.calls += 1
            return super().results()

    group = _GroupReturns(
        {
            10: "r10",
            11: _Unreturned("raised", "Traceback ...\nRuntimeError: boom\n"),
            12: _Unreturned("not run", "Traceback ...\nUncompletedJobError: x\n"),
        }
    )
    lost = UncompletedJobError("no result")
    j, k = Counted(group), Counted(lost)
    returns = launcher._wait([j, j, j, j, k], [*PARAMS, (["seed=4"], "", 14)])
    assert (j.calls, k.calls) == (1, 1)
    assert returns[0] == "r10"
    # A cell with no return of its own is a dead job's cell: one that
    # raised as a job that pickled an error is, one not run (or missing)
    # as a job that gave no result is.
    kinds = [(r[0], r[1], type(r[2])) for r in returns[1:4]]
    assert kinds == [
        ("dead", 11, FailedJobError),
        ("dead", 12, UncompletedJobError),
        ("dead", 13, UncompletedJobError),
    ]
    assert "RuntimeError: boom" in str(returns[1][2])
    assert returns[4] == ("dead", 14, lost)


def test_a_cell_whose_return_the_driver_cannot_load_is_dead_alone(launcher):
    """In a job of several cells, a return that loaded in its job but does
    not load in the driver (a type from a module only the job imports) is
    that cell's error, read as a one-cell job's result that would not load:
    the job's other cells take their own returns."""
    from hydra_plugins.mushin_submitit.launcher import _GroupReturns

    # A pickle naming a module this process cannot import.
    unloadable = pickle.dumps(_Job("x")).replace(
        b"test_submitit_launcher", b"no_such_module_here___"
    )
    group = _GroupReturns(
        {10: pickle.dumps("r10"), 11: unloadable, 12: pickle.dumps("r12")}
    )
    returns = launcher._wait([_Job(group)] * 3, PARAMS[:3])
    assert returns[0] == "r10" and returns[2] == "r12"
    assert returns[1][:2] == ("dead", 11)
    assert isinstance(returns[1][2], ModuleNotFoundError)


def test_collect_refuses_a_group_cell_it_cannot_load(tmp_path):
    """collect loads each cell's return in a job of several cells before it
    writes anything, as it loads a one-cell job's result, and names the
    cell whose return does not load."""
    import cloudpickle

    from hydra_plugins.mushin_submitit.launcher import _GroupReturns, load_results

    path = tmp_path / "7_0_result.pkl"
    group = _GroupReturns({3: pickle.dumps("r3"), 4: b"not a pickle"})
    path.write_bytes(cloudpickle.dumps(("success", group)))
    paths = type("Paths", (), {"result_pickle": path})
    job = type("Job", (), {"_sub_jobs": [], "paths": paths})
    with pytest.raises(RuntimeError, match=r"7_0_result\.pkl \(cell #4\)"):
        load_results([job])
    path.write_bytes(cloudpickle.dumps(("success", _GroupReturns({3: b"\x80\x04N."}))))
    load_results([job])
