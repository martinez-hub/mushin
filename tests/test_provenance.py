# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
import enum
import shutil
from pathlib import Path

import pytest

from mushin.workflows import MultiRunMetricsWorkflow


def test_capture_provenance_no_git(tmp_path):
    from mushin._provenance import capture

    p = capture()
    assert "sha" in p["git"]  # must not raise even if git absent


def test_git_captured_once_per_sweep_not_per_cell(monkeypatch, tmp_path):
    # Regression / perf: the sweep-constant provenance (git state) is captured
    # ONCE per run(), not per cell — an N-cell sweep must not spawn 3N git
    # subprocesses. Every cell's record still carries the full git data.
    import json

    from mushin import _provenance, multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    calls = {"n": 0}
    real_git = _provenance._git

    def counting_git(*args):
        calls["n"] += 1
        return real_git(*args)

    monkeypatch.setattr(_provenance, "_git", counting_git)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return dict(y=float(x))

    wf = W()
    wf.run(x=multirun([0, 1, 2, 3, 4]), working_dir=str(tmp_path / "s"))

    assert calls["n"] == 1  # captured once for the whole 5-cell sweep
    # ...and every cell's provenance still has the full record
    for d in wf.multirun_working_dirs:
        prov = json.loads((d / "mushin_provenance.json").read_text())
        assert "python" in prov
        assert "sha" in prov["git"]
        assert prov["packages"]["mushin-py"]


def test_recorded_versions_are_the_codes_and_include_omegaconf(monkeypatch):
    """mushin's version is the imported code's: the installed distribution's
    metadata describes the install, which a checkout on PYTHONPATH or an
    editable install made before a version bump leaves behind the code that
    ran. omegaconf is recorded too, since its version decides how a config
    resolves and how the YAML Hydra writes reads back."""
    from importlib import metadata

    import mushin
    from mushin import _provenance

    real = metadata.version

    def stale_install(name):
        return "0.0.1" if name == "mushin-py" else real(name)

    monkeypatch.setattr(metadata, "version", stale_install)
    monkeypatch.setattr(_provenance, "version", stale_install)

    packages = _provenance.capture_base()["packages"]
    assert packages["mushin-py"] == mushin.__version__ != "0.0.1"
    assert packages["omegaconf"] == real("omegaconf")


def test_capture_records_this_process_accelerator():
    """GPU numerics depend on the CUDA/cuDNN build and the physical device,
    not just the torch wheel version -- the provenance record must carry them
    (None values on CPU-only builds, but the keys must exist) once torch is
    loaded in the process. The record is this process's view, whatever the
    sweep-constant base from another process carried."""
    import torch  # noqa: F401 - the accelerator is recorded only with torch loaded

    from mushin._provenance import capture, capture_base

    assert "accelerator" not in capture_base()
    acc = capture()["accelerator"]
    assert set(acc) == {"cuda", "cudnn", "device"}
    login_node = {"accelerator": {"cuda": "11.8", "cudnn": 8, "device": "login"}}
    assert capture(base=login_node)["accelerator"] == acc


def test_accelerator_does_not_import_torch_for_a_sweep_without_it(
    tmp_path, monkeypatch
):
    """A process that has not imported torch has no accelerator numerics to
    record, and importing torch to learn that is the dominant cost of a
    provenance capture; the record says "not recorded" (null) and torch stays
    unimported."""
    import json
    import sys

    from mushin import _provenance

    # An import attempt is observed at the finders, not through sys.modules:
    # re-importing torch over its loaded extension fails, and a failed import
    # leaves sys.modules as it was, which would look like no attempt.
    attempted = []

    class Recorder:
        @staticmethod
        def find_spec(name, path=None, target=None):
            if name == "torch" or name.startswith("torch."):
                attempted.append(name)
            return None

    monkeypatch.setattr(sys, "meta_path", [Recorder, *sys.meta_path])
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    assert _provenance._accelerator() is None
    # The parent's placeholder (a login node with torch, say) is not kept.
    assert (
        _provenance.capture(base={"accelerator": {"device": "x"}})["accelerator"]
        is None
    )
    # record_accelerator leaves the cell's record as written, and does not
    # import torch either.
    record = json.dumps({"git": {"sha": "x"}, "accelerator": None})
    (tmp_path / "mushin_provenance.json").write_text(record)
    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    _provenance.record_accelerator(tmp_path, None)
    assert (tmp_path / "mushin_provenance.json").read_text() == record
    assert attempted == []
    # Nothing is cached either: a later cell whose task imports torch must
    # still get its accelerator recorded.
    assert _provenance._ACCELERATOR_SEEN == {}


def test_accelerator_does_not_run_a_torch_loaded_lazily(tmp_path, monkeypatch):
    """A torch loaded through `importlib.util.LazyLoader` (`lazy_loader.load`)
    has not run until something reads it, so it counts as not imported: no
    accelerator is recorded, and its file does not run."""
    import importlib.util
    import sys

    from mushin import _provenance

    ran = tmp_path / "ran"
    stub = tmp_path / "torch_stub.py"
    stub.write_text(f"open({str(ran)!r}, 'w').close()\n")
    spec = importlib.util.spec_from_file_location("torch", stub)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, "torch", module)
    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    assert _provenance._accelerator() is None
    assert _provenance._seen_accelerator() is None
    assert not ran.exists()


def test_run_does_not_import_torch_for_a_sweep_without_it(tmp_path):
    """The whole run() path, in a fresh interpreter: a sweep whose task never
    imports torch finishes without mushin importing it, and records a null
    accelerator. Guards the run path, not just the provenance helpers."""
    import subprocess
    import sys

    code = f"""
import json, sys
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(y=float(x))

wf = W()
wf.run(x=multirun([0, 1]), working_dir={str(tmp_path / "s")!r})
prov = json.loads((wf.multirun_working_dirs[1] / "mushin_provenance.json").read_text())
print("torch" in sys.modules, json.dumps(prov["accelerator"]))
"""
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-2000:]
    # Hydra logs its launches to stdout; the probe's line comes last.
    assert result.stdout.strip().splitlines()[-1] == "False null"


def test_record_accelerator_rewrites_only_that_field(tmp_path, monkeypatch):
    """The cell's process rewrites the record's accelerator, keeping every
    other field, atomically, and does nothing when the record is missing (the
    best-effort write before the task failed). It never initializes CUDA:
    the device is named, and cuDNN's version read (which a recent torch does
    by asking every device for its compute capability), only once the task
    has, and each CUDA state's answer is queried once per process."""
    import json

    import torch

    from mushin import _provenance

    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    # An NVIDIA box, wherever the test runs.
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    # The query is best-effort (its exceptions are swallowed), so the calls
    # are recorded rather than made to raise.
    named, probed = [], []

    def get_device_name(i):
        named.append(i)
        return f"NVIDIA H100 #{i}"

    def is_available():
        probed.append(True)
        return True

    monkeypatch.setattr(torch.cuda, "get_device_name", get_device_name)
    monkeypatch.setattr(torch.cuda, "is_available", is_available)

    # cuDNN as a recent torch has it: its version reads every device's
    # compute capability first, through is_available, which initializes CUDA.
    def cudnn_version():
        if torch.cuda.is_available():
            torch.cuda.get_device_capability(0)
        return 91000

    monkeypatch.setattr(torch.backends.cudnn, "is_available", lambda: True)
    monkeypatch.setattr(torch.backends.cudnn, "version", cudnn_version)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda i: (9, 0))
    # A plain write leaves no residue either; the atomic one is observed by
    # the writer it goes through.
    atomic = []
    real_atomic_write_text = _provenance._atomic_write_text

    def atomic_write_text(path, text, **kwargs):
        atomic.append(path)
        real_atomic_write_text(path, text, **kwargs)

    monkeypatch.setattr(_provenance, "_atomic_write_text", atomic_write_text)
    before = {"git": {"sha": "x"}, "accelerator": None}
    (tmp_path / "mushin_provenance.json").write_text(json.dumps(before))
    _provenance.record_accelerator(tmp_path, None)
    after = json.loads((tmp_path / "mushin_provenance.json").read_text())
    assert after["git"] == {"sha": "x"}
    assert set(after["accelerator"]) == {"cuda", "cudnn", "device"}
    assert after["accelerator"]["device"] is None  # CUDA not initialized: no name
    assert after["accelerator"]["cudnn"] is None  # nor a version, read through it
    assert named == []  # get_device_name would have initialized it
    assert probed == []  # is_available alone fixes the visible devices
    # Cached for the uninitialized state only: a later cell may initialize it.
    assert set(_provenance._ACCELERATOR_SEEN) == {False}

    # The task initialized CUDA: the device is named (device 0, the pinned GPU,
    # whatever current_device says), and the answer cached for that state.
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 3)
    _provenance.record_accelerator(tmp_path, None)
    after = json.loads((tmp_path / "mushin_provenance.json").read_text())
    assert after["accelerator"]["device"] == "NVIDIA H100 #0"
    assert after["accelerator"]["cudnn"] == 91000
    assert named == [0]
    assert _provenance._ACCELERATOR_SEEN[True] == after["accelerator"]
    assert atomic == [tmp_path / "mushin_provenance.json"] * 2  # both rewrites
    assert not list(tmp_path.glob("*.tmp"))  # and no residue

    # Cached: a later cell reuses the answer without querying torch again...
    (tmp_path / "mushin_provenance.json").write_text(json.dumps(before))
    _provenance.record_accelerator(tmp_path, None)
    after = json.loads((tmp_path / "mushin_provenance.json").read_text())
    assert after["accelerator"]["device"] == "NVIDIA H100 #0"
    assert named == [0]
    # ...gets it at its first write, so there is nothing to rewrite...
    record = _provenance.capture(base=before)
    assert record["accelerator"] == after["accelerator"]
    # The record is the caller's to change; the cache is not.
    record["accelerator"]["device"] = "changed by the caller"
    assert _provenance._ACCELERATOR_SEEN[True]["device"] == "NVIDIA H100 #0"
    # ...and told so, does not even read the record back.
    stale = json.dumps({**before, "accelerator": {"device": "stale"}})
    (tmp_path / "mushin_provenance.json").write_text(stale)
    _provenance.record_accelerator(tmp_path, after["accelerator"])
    assert (tmp_path / "mushin_provenance.json").read_text() == stale
    # A first write that failed leaves whatever is there (a prior sweep's
    # record in a reused directory) alone, rather than stamping it.
    _provenance.record_accelerator(tmp_path, _provenance.NOT_WRITTEN)
    assert (tmp_path / "mushin_provenance.json").read_text() == stale

    # A record gone after its first write is left gone, and said so.
    with pytest.warns(UserWarning, match="could not record the accelerator"):
        _provenance.record_accelerator(tmp_path / "no-such-cell", None)
    assert not (tmp_path / "no-such-cell").exists()


def test_sweep_records_the_accelerator_the_cell_saw_after_its_task(
    tmp_path, monkeypatch
):
    """The accelerator in each cell's record is the one the cell's process
    reports after the task ran, for a completed and for a failed cell: a task
    that imports torch inside its body, or that runs on another node than the
    one that called run(), records what it used."""
    import json

    import torch  # noqa: F401 - record_accelerator acts only with torch loaded

    from mushin import _provenance, multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    def seen_by(x):
        return {"cuda": "12.8", "cudnn": 91000, "device": f"NVIDIA H100 for x={x}"}

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            # What a task body's `import torch` changes: the process's view
            # of the accelerator, after capture_base ran in the parent. Each
            # cell sees its own value, so a record that merely carries the
            # previous cell's cached answer from its first write is caught.
            monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
            monkeypatch.setattr(_provenance, "_accelerator", lambda: seen_by(x))
            if x == 1:
                raise RuntimeError("boom")
            return dict(y=float(x))

    wf = W()
    wf.run(x=multirun([0, 1]), working_dir=str(tmp_path / "s"), on_error="nan")
    for x, d in zip([0, 1], wf.multirun_working_dirs, strict=True):
        prov = json.loads((d / "mushin_provenance.json").read_text())
        assert prov["accelerator"] == seen_by(x), d
        assert "sha" in prov["git"]


def test_provenance_keeps_non_finite_config_values(tmp_path, monkeypatch):
    """The record is written atomically but as plain JSON, not through the
    metrics normalizer: a config value of inf stays `Infinity` and reads back
    as inf, as it always did (the normalizer would store a marker dict)."""
    import json

    import torch  # noqa: F401 - so record_accelerator has something to record
    from omegaconf import OmegaConf

    from mushin import _provenance
    from mushin._provenance import record_accelerator, write_provenance

    atomic = []
    real_atomic_write_text = _provenance._atomic_write_text

    def atomic_write_text(path, text, **kwargs):
        atomic.append(path)
        real_atomic_write_text(path, text, **kwargs)

    monkeypatch.setattr(_provenance, "_atomic_write_text", atomic_write_text)

    path = tmp_path / "mushin_provenance.json"
    cfg = OmegaConf.create({"clip": float("inf"), "lr": 0.1})
    written = write_provenance(tmp_path, config=cfg)
    prov = json.loads(path.read_text())
    assert prov["config"] == {"clip": float("inf"), "lr": 0.1}
    # The return value is what the runner hands record_accelerator to skip the
    # read-back: the accelerator the record now holds.
    assert isinstance(written, dict) and written == prov["accelerator"]
    # A rewrite (here forced by blanking the accelerator) keeps it too.
    path.write_text(json.dumps({**prov, "accelerator": None}))
    record_accelerator(tmp_path, None)
    prov = json.loads(path.read_text())
    assert prov["accelerator"] is not None
    assert prov["config"]["clip"] == float("inf")
    assert atomic == [path, path]  # the write and the rewrite, both atomic
    assert not list(tmp_path.glob("*.tmp"))
    # A cell directory that is not there is not invented: the write raises
    # into the runner's best-effort guard, as it always did.
    with pytest.raises(FileNotFoundError):
        write_provenance(tmp_path / "gone", config=cfg)
    assert not (tmp_path / "gone").exists()


def test_cell_in_a_worker_without_torch_records_null_even_if_the_driver_has_it(
    tmp_path,
):
    """Out of process, the record is the worker's view, never the driver's: a
    driver that imported torch (this test process has) running a task that
    does not, under joblib, writes `null` in every cell. Otherwise a login
    node's torch view would stand in for a cell that never used torch, and
    diff would compare it against real GPU records."""
    import json

    import torch  # noqa: F401 - the driver has torch loaded

    from mushin import multirun
    from mushin.workflows import MultiRunMetricsWorkflow

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            import sys

            return dict(torch_loaded=float("torch" in sys.modules))

    # loky keeps its worker processes across Parallel calls in this process,
    # so an earlier joblib test with a torch-importing task would hand over
    # workers that already loaded torch. Start from fresh ones.
    from joblib.externals.loky import get_reusable_executor

    get_reusable_executor().shutdown(wait=True, kill_workers=True)
    wf = W()
    wf.run(
        x=multirun([0, 1]),
        launcher="joblib",
        launcher_config={"n_jobs": 2},
        working_dir=str(tmp_path / "s"),
    )
    for d in wf.multirun_working_dirs:
        metrics = json.loads((d / "mushin_metrics.json").read_text())
        assert metrics["torch_loaded"] == 0.0, "the worker loaded torch; test moot"
        prov = json.loads((d / "mushin_provenance.json").read_text())
        assert prov["accelerator"] is None, d


def test_failed_device_query_is_not_cached(tmp_path, monkeypatch):
    """With CUDA initialized the device is always named, so a None device
    there is a query that failed; the answer is recorded for this cell but
    not kept for every later cell of the worker."""
    import json

    import torch

    from mushin import _provenance

    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )

    def broken(i):
        raise RuntimeError("CUDA error: device-side assert triggered")

    monkeypatch.setattr(torch.cuda, "get_device_name", broken)
    path = tmp_path / "mushin_provenance.json"
    path.write_text(json.dumps({"accelerator": None}))
    _provenance.record_accelerator(tmp_path, None)
    recorded = json.loads(path.read_text())["accelerator"]
    assert recorded["device"] is None
    # Recorded as a failed query, not as a box with no device.
    assert recorded["error"] == (
        "device: RuntimeError: CUDA error: device-side assert triggered"
    )
    assert _provenance._ACCELERATOR_SEEN == {}

    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: "NVIDIA H100")
    _provenance.record_accelerator(tmp_path, None)
    recorded = json.loads(path.read_text())["accelerator"]
    assert recorded["device"] == "NVIDIA H100"
    assert "error" not in recorded
    assert _provenance._ACCELERATOR_SEEN[True]["device"] == "NVIDIA H100"


def test_representative_record_prefers_a_cell_with_an_accelerator(tmp_path):
    """wf.provenance, show and diff stand one cell's record for the sweep. The
    accelerator varies per cell now (a first cell that failed before its task
    imported torch has none), so the first record with one is preferred, within
    the first few cells; a sweep without any keeps its first record."""
    import json

    from mushin._provenance import representative_record
    from mushin._resume import write_cell_status
    from mushin._show import _read_cells, _read_provenance

    def cell(i, record):
        d = tmp_path / str(i)
        # A cell of the sweep, as `diff` lists it: its status record.
        write_cell_status(d, status="completed", combo={"x": i}, attempt=1)
        if record is not None:
            (d / "mushin_provenance.json").write_text(json.dumps(record))
        return d / "mushin_provenance.json"

    gpu = {"git": {"sha": "b"}, "accelerator": {"cuda": "12.8", "device": "H100"}}
    paths = [
        cell(0, {"git": {"sha": "a"}, "accelerator": None}),
        cell(1, ["not a record"]),
        cell(2, gpu),
    ]
    cell(3, None)  # a cell without a provenance record
    assert representative_record(paths) == gpu
    assert _read_provenance(_read_cells(tmp_path)) == gpu
    # Only the first few cells are looked at: a sweep without torch is not
    # read whole for a record it does not have.
    far = [
        cell(i, {"git": {"sha": str(i)}, "accelerator": None}) for i in range(10, 30)
    ]
    assert representative_record(far + [paths[2]]) == {
        "git": {"sha": "10"},
        "accelerator": None,
    }
    # Cells without a record do not count toward that bound: a sampled sweep
    # has none in the cells it did not run, and its records are still found.
    missing = [tmp_path / "3" / "mushin_provenance.json"] * 10
    assert representative_record(missing + [paths[2]]) == gpu
    assert representative_record(missing + [paths[0]]) == {
        "git": {"sha": "a"},
        "accelerator": None,
    }
    assert representative_record([]) is None
    assert representative_record(missing[:1]) is None


def test_env_snapshot_never_overwrites_prior_run(tmp_path):
    """A resume runs in a possibly-different environment; it must not
    overwrite the snapshot recorded for the cells that ran earlier."""
    from mushin.workflows import _write_env_snapshot

    _write_env_snapshot(tmp_path)
    first = tmp_path / "mushin_env.txt"
    assert first.exists()
    first.write_text("SENTINEL-ORIGINAL-ENV")
    _write_env_snapshot(tmp_path)
    assert first.read_text() == "SENTINEL-ORIGINAL-ENV"
    siblings = sorted(p.name for p in tmp_path.glob("mushin_env*.txt"))
    assert len(siblings) == 2  # the new snapshot landed beside, not over, it


def test_env_snapshot_falls_back_past_uv_and_raises_past_its_fallback(
    tmp_path, monkeypatch
):
    """`uv` missing or timing out (an OSError, a SubprocessError) sends the
    snapshot to its importlib.metadata fallback; any other error, and a
    fallback that fails, reach the caller, which warns
    (`_capture_env_snapshot`), rather than leaving no file and no word."""
    import importlib.metadata
    import subprocess

    from mushin.workflows import _capture_env_snapshot, _write_env_snapshot

    def timed_out(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 60)

    monkeypatch.setattr(subprocess, "run", timed_out)
    _write_env_snapshot(tmp_path / "a")
    assert "==" in (tmp_path / "a" / "mushin_env.txt").read_text()

    def broken(*args, **kwargs):
        raise RuntimeError("not uv's to say")

    monkeypatch.setattr(subprocess, "run", broken)
    with pytest.raises(RuntimeError, match="not uv's"):
        _write_env_snapshot(tmp_path / "b")

    monkeypatch.setattr(subprocess, "run", timed_out)

    def unreadable():
        raise OSError("no metadata")

    monkeypatch.setattr(importlib.metadata, "distributions", unreadable)
    with pytest.warns(UserWarning, match=r"no environment snapshot .*no metadata"):
        _capture_env_snapshot(tmp_path / "c")
    assert not list((tmp_path / "c").glob("mushin_env*.txt"))


def test_env_snapshot_asks_for_the_running_interpreters_packages(tmp_path, monkeypatch):
    """uv is asked about `sys.executable`'s environment, then pip run by it;
    `uv export`, which exports the lockfile of whatever project the
    current directory is in, is not asked. The file's first line names the
    interpreter, its Python version and the tool."""
    import platform
    import subprocess
    import sys

    from mushin.workflows import _write_env_snapshot

    calls = []

    def uv_missing(cmd, **kwargs):
        calls.append(list(cmd))
        if cmd[0] == "uv":
            raise FileNotFoundError("uv")
        return subprocess.CompletedProcess(cmd, 0, stdout="pkg==1.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", uv_missing)
    _write_env_snapshot(tmp_path / "a")
    assert calls == [
        ["uv", "pip", "freeze", "--python", sys.executable],
        [sys.executable, "-m", "pip", "freeze"],
    ]
    assert (tmp_path / "a" / "mushin_env.txt").read_text().splitlines() == [
        f"# Packages of {sys.executable} (Python {platform.python_version()}), "
        "listed by pip freeze.",
        "pkg==1.0",
    ]

    def uv_lists(cmd, **kwargs):
        return subprocess.CompletedProcess(cmd, 0, stdout="pkg==2.0\n", stderr="")

    monkeypatch.setattr(subprocess, "run", uv_lists)
    _write_env_snapshot(tmp_path / "b")
    head, body = (tmp_path / "b" / "mushin_env.txt").read_text().splitlines()
    assert head.endswith("listed by uv pip freeze.")
    assert body == "pkg==2.0"

    def nothing_listed(cmd, **kwargs):
        # A venv uv made holds no pip, and an empty listing says nothing.
        return subprocess.CompletedProcess(cmd, 0, stdout="\n", stderr="")

    monkeypatch.setattr(subprocess, "run", nothing_listed)
    _write_env_snapshot(tmp_path / "c")
    lines = (tmp_path / "c" / "mushin_env.txt").read_text().splitlines()
    assert lines[0].endswith("listed by importlib.metadata.")
    assert any(line.startswith("omegaconf==") for line in lines)


@pytest.mark.parametrize("tool", ["uv", "pip"])
def test_env_snapshot_holds_no_credential_of_a_url(tmp_path, monkeypatch, tool):
    """`pip freeze` lists an editable install from a clone by its remote's
    URL, token and all, for a clone made with one. Regression: found in an
    invariant audit (the token landed in mushin_env.txt, beside results
    that are shared)."""
    import subprocess

    from mushin.workflows import _write_env_snapshot

    token = "ghp_FAKEFAKEFAKEFAKEFAKE1234567890abcd"
    listing = (
        f"-e git+https://someuser:{token}@github.com/org/private.git@bd926a0#egg=credpkg\n"
        f"pkg @ https://{token}@example.com/pkg-1.0.tar.gz\n"
        "-e git+ssh://git@github.com/org/public.git@bd926a0#egg=sshpkg\n"
        "numpy==2.0.0\n"
    )

    def freeze(cmd, **kwargs):
        if cmd[0] == "uv" and tool == "pip":
            raise FileNotFoundError("uv")
        return subprocess.CompletedProcess(cmd, 0, stdout=listing, stderr="")

    monkeypatch.setattr(subprocess, "run", freeze)
    _write_env_snapshot(tmp_path)
    text = (tmp_path / "mushin_env.txt").read_text(encoding="utf-8")
    assert token not in text and "someuser" not in text
    assert text.splitlines()[1:] == [
        "-e git+https://github.com/org/private.git@bd926a0#egg=credpkg",
        "pkg @ https://example.com/pkg-1.0.tar.gz",
        # ssh authenticates by key: the account name is no credential.
        "-e git+ssh://git@github.com/org/public.git@bd926a0#egg=sshpkg",
        "numpy==2.0.0",
    ]


@pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv on PATH")
def test_env_snapshot_lists_the_running_interpreters_packages_not_another_venvs(
    tmp_path, monkeypatch
):
    """Regression: uv, not told which interpreter, described the environment
    it found itself (``VIRTUAL_ENV`` here; a ``.venv`` near the current
    directory or a Python it manages elsewhere), so the snapshot of a sweep
    run with a venv's interpreter, not activated, listed another
    environment's packages: one, pip, beside 182 installed."""
    import sysconfig
    import venv

    from mushin.workflows import _write_env_snapshot

    decoy = tmp_path / "decoy"
    venv.create(decoy, with_pip=False)
    site = Path(sysconfig.get_path("purelib", vars={"base": decoy, "platbase": decoy}))
    dist_info = site / "mushin_decoy-1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: mushin-decoy\nVersion: 1.0\n"
    )
    monkeypatch.setenv("VIRTUAL_ENV", str(decoy))
    monkeypatch.chdir(tmp_path)  # in no project, so no lockfile to export
    _write_env_snapshot(tmp_path / "s")
    lines = (tmp_path / "s" / "mushin_env.txt").read_text().splitlines()
    assert not any("mushin-decoy" in line for line in lines)
    assert any(line.startswith("omegaconf==") for line in lines)


def test_a_sweep_whose_env_snapshot_fails_keeps_its_results_and_warns(
    tmp_path, monkeypatch
):
    from mushin import multirun, workflows

    def unwritable(working_dir):
        raise PermissionError(f"{working_dir} is read-only")

    monkeypatch.setattr(workflows, "_write_env_snapshot", unwritable)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return dict(v=float(x))

    wf = W()
    with pytest.warns(UserWarning, match="no environment snapshot was written"):
        wf.run(x=multirun([1, 2]), working_dir=str(tmp_path / "s"), capture_env=True)
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0]


def test_a_cell_whose_provenance_fails_runs_and_says_so_once(tmp_path, monkeypatch):
    """A record that cannot be written does not cost the cell its result;
    the cells' process warns once for each distinct failure (not once per
    cell), naming it, and under a filter that turns the warning into an
    error the same text is logged instead (`warn_best_effort`)."""
    import warnings

    from mushin import _provenance, multirun, workflows

    def broken(*args, **kwargs):
        raise RuntimeError("capture broke")

    monkeypatch.setattr(_provenance, "write_provenance", broken)
    monkeypatch.setattr(workflows, "_PROVENANCE_WARNED", set())

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x):
            return dict(v=float(x))

    wf = W()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        wf.run(x=multirun([1, 2, 3]), working_dir=str(tmp_path / "s"))
    told = [w for w in seen if "provenance record" in str(w.message)]
    assert len(told) == 1 and "RuntimeError: capture broke" in str(told[0].message)
    assert wf.to_xarray()["v"].values.tolist() == [1.0, 2.0, 3.0]
    assert not list((tmp_path / "s").glob("*/mushin_provenance.json"))

    # Hydra configures the job's logging, so the line lands in the job's log.
    monkeypatch.setattr(workflows, "_PROVENANCE_WARNED", set())
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*provenance record")
        again = W()
        again.run(x=multirun([1]), working_dir=str(tmp_path / "t"))
    assert again.is_complete
    (log,) = (tmp_path / "t" / "0").glob("*.log")
    assert "RuntimeError: capture broke" in log.read_text(encoding="utf-8")


def test_env_interpolated_secret_not_resolved_into_provenance(monkeypatch):
    # A `${oc.env:...}` interpolation must NOT be resolved into the record —
    # otherwise a secret env var is baked into mushin_provenance.json.
    import json

    from omegaconf import OmegaConf

    from mushin._provenance import capture

    monkeypatch.setenv("MUSHIN_TEST_SECRET", "sk-live-should-not-appear")
    cfg = OmegaConf.create({"token": "${oc.env:MUSHIN_TEST_SECRET}", "lr": 0.1})
    rec = capture(config=cfg)
    blob = json.dumps(rec)
    assert "sk-live-should-not-appear" not in blob
    assert rec["config"]["lr"] == 0.1  # non-secret values preserved


def test_literal_secret_valued_keys_are_redacted():
    from omegaconf import OmegaConf

    from mushin._provenance import capture

    cfg = OmegaConf.create(
        {
            "api_key": "sk-literal-secret",
            "nested": {"auth_token": "hf_abcdef", "width": 8},
            "lr": 0.1,
        }
    )
    rec = capture(config=cfg)
    assert rec["config"]["api_key"] == "***REDACTED***"
    assert rec["config"]["nested"]["auth_token"] == "***REDACTED***"
    assert rec["config"]["nested"]["width"] == 8  # non-secret preserved
    assert rec["config"]["lr"] == 0.1


def test_secret_shaped_value_under_innocent_key_is_redacted():
    from omegaconf import OmegaConf

    from mushin._provenance import capture

    cfg = OmegaConf.create({"note": "sk-ABCDEFGHIJKLMNOPQRSTUV", "ok": "hello"})
    rec = capture(config=cfg)
    assert rec["config"]["note"] == "***REDACTED***"
    assert rec["config"]["ok"] == "hello"


def test_mcp_get_provenance_serves_redacted_config(tmp_path):
    import json

    from mushin.mcp.server import _get_provenance

    d = tmp_path / "exp" / "0"
    d.mkdir(parents=True)
    (d / ".hydra").mkdir()
    (d / "mushin_provenance.json").write_text(
        json.dumps({"config": {"api_key": "***REDACTED***", "lr": 0.1}})
    )
    out = _get_provenance(tmp_path / "exp", include_config=True)
    served = json.dumps(out)
    assert "sk-" not in served
    assert "***REDACTED***" in served


def test_git_dirty_is_unknown_when_status_fails(monkeypatch):
    """A failed/timed-out `git status` must record dirty=None (unknown), never
    a confident dirty=False the tool could not verify."""
    import subprocess

    from mushin import _provenance

    real_run = subprocess.run

    def fake_run(args, **kwargs):
        if "status" in args:
            raise subprocess.TimeoutExpired(args, 5)
        return real_run(args, **kwargs)

    monkeypatch.setattr(subprocess, "run", fake_run)
    out = _provenance._git()
    assert out["sha"] is not None  # we ARE in a git repo
    assert out["dirty"] is None  # ...but cleanliness could not be verified


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError(2, "No such file or directory: 'git'"),
        PermissionError(13, "Permission denied: 'git'"),
        "timeout",
    ],
)
def test_git_that_cannot_answer_is_recorded_as_unknown(monkeypatch, error):
    """No git on PATH, one that cannot run, or a call past its timeout: the
    record says it does not know (every field None)."""
    import subprocess

    from mushin import _provenance

    def fake_run(args, **kwargs):
        if error == "timeout":
            raise subprocess.TimeoutExpired(args, 5)
        raise error

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert _provenance._git() == {
        "root": None,
        "sha": None,
        "dirty": None,
        "branch": None,
    }


def test_a_bug_in_the_git_probe_is_not_recorded_as_no_git(monkeypatch):
    """Only the errors a missing or slow git raises read as "no git"; any
    other is a bug, and propagates instead of being recorded as no git."""
    import subprocess

    from mushin import _provenance

    def fake_run(args, **kwargs):
        raise TypeError("a bug in the call")

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(TypeError, match="a bug in the call"):
        _provenance._git()


def test_accelerator_records_mps_when_available(monkeypatch):
    """On Apple Silicon (no CUDA), the accelerator record must not be all-None:
    an MPS-trained run's provenance should say what it ran on."""
    import torch

    from mushin import _provenance

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)
    out = _provenance._accelerator()
    assert out["device"] is not None and out["device"].startswith("mps")


def test_apple_chip_parses_only_apple_brands(monkeypatch):
    """_apple_chip must return the chip only for a successful sysctl reporting
    an Apple chip — an Intel CPU brand (Intel Macs can have MPS via a Metal
    GPU) or a failed command must yield None, not a wrong hardware label."""
    import subprocess as _subprocess
    from types import SimpleNamespace

    from mushin import _provenance

    def fake(args, **kwargs):
        return SimpleNamespace(returncode=0, stdout="Apple M3\n")

    monkeypatch.setattr(_subprocess, "run", fake)
    assert _provenance._apple_chip() == "Apple M3"

    monkeypatch.setattr(
        _subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(
            returncode=0, stdout="Intel(R) Core(TM) i9-9880H\n"
        ),
    )
    assert _provenance._apple_chip() is None

    monkeypatch.setattr(
        _subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=1, stdout="Apple M3\n"),
    )
    assert _provenance._apple_chip() is None


def test_accelerator_mps_labels(monkeypatch):
    """The MPS device label must be the real Apple chip when known, the CPU
    architecture otherwise — never a hardcoded 'Apple Silicon' claim that
    could mislabel an Intel Mac with a Metal GPU."""
    import platform

    import torch

    from mushin import _provenance

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True, raising=False)

    monkeypatch.setattr(_provenance, "_apple_chip", lambda: "Apple M3")
    assert _provenance._accelerator()["device"] == "mps (Apple M3)"

    monkeypatch.setattr(_provenance, "_apple_chip", lambda: None)
    assert _provenance._accelerator()["device"] == f"mps ({platform.machine()})"


def test_accelerator_device_none_without_cuda_or_mps(monkeypatch):
    import torch

    from mushin import _provenance

    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(
        torch.backends.mps, "is_available", lambda: False, raising=False
    )
    assert _provenance._accelerator()["device"] is None


class _Db(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x, db):
        return dict(v=float(x))


@pytest.mark.parametrize("raw", [False, True], ids=["zen", "raw"])
def test_a_sweep_records_an_env_interpolation_as_written(tmp_path, monkeypatch, raw):
    """#383: zen resolves the job's config in place before the task, and the
    record was written after that, so an `${oc.env:...}` value reached the
    disk under any key name. The record keeps the config as written."""
    import json

    from mushin import multirun

    monkeypatch.setenv("MUSHIN_TEST_DB", "postgres://user:pw@host")
    wrappers = dict(task_fn_wrapper=None, pre_task_fn_wrapper=None) if raw else {}
    wf = _Db()
    if raw:

        class Raw(MultiRunMetricsWorkflow):
            @staticmethod
            def task(x):  # raw: called with the whole config
                return dict(v=1.0)

        wf = Raw()
    wf.run(
        x=multirun([1]),
        db="${oc.env:MUSHIN_TEST_DB}",
        working_dir=tmp_path,
        **wrappers,
    )
    text = (tmp_path / "0" / "mushin_provenance.json").read_text()
    assert "postgres://" not in text
    assert json.loads(text)["config"]["db"] == "${oc.env:MUSHIN_TEST_DB}"


class _Rated(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, base_lr):
        return dict(v=float(lr))


def test_a_swept_interpolation_is_recorded_as_written(tmp_path):
    """#383: a swept element that is an interpolation is recorded as its
    text, as the rest of the config is."""
    import json

    from mushin import multirun

    _Rated().run(
        base_lr=0.01,
        lr=multirun(["${base_lr}", 0.5]),
        working_dir=tmp_path,
    )
    records = [
        json.loads((tmp_path / d / "mushin_provenance.json").read_text())["config"]
        for d in ("0", "1")
    ]
    assert records[0]["lr"] == "${base_lr}"
    assert records[1]["lr"] == 0.5
    assert records[0]["base_lr"] == 0.01


def test_an_escaped_interpolation_is_recorded_with_its_escape(tmp_path):
    """#383: an escaped interpolation keeps its escape in the record, which
    then does not read as a live interpolation."""
    import json

    from hydra_zen import make_config

    from mushin import multirun

    class Tmpl(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, tmpl):
            return dict(v=float(x))

    Tmpl(make_config(tmpl="\\${x}")).run(x=multirun([1]), working_dir=tmp_path)
    config = json.loads((tmp_path / "0" / "mushin_provenance.json").read_text())
    assert config["config"]["tmpl"] == "\\${x}"


class _Color(enum.Enum):
    RED = 1


def test_a_config_holding_an_enum_is_recorded(tmp_path):
    """#383: an Enum value is recorded by its name; the record was not
    written at all (json could not encode it, and the error was swallowed)."""
    import json

    from hydra_zen import make_config

    from mushin import multirun

    class Painted(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, color):
            return dict(v=float(x))

    Painted(make_config(color=_Color.RED)).run(x=multirun([1]), working_dir=tmp_path)
    record = json.loads((tmp_path / "0" / "mushin_provenance.json").read_text())
    assert record["config"]["color"] == "RED"


def test_a_config_holding_a_path_is_recorded(tmp_path):
    """#383: a value json cannot write (a Path) is recorded as its text; the
    cell got no record at all."""
    import json
    import pathlib
    from dataclasses import dataclass

    from omegaconf import OmegaConf

    from mushin._provenance import write_provenance

    @dataclass
    class Cfg:
        data: pathlib.Path = pathlib.Path("/data/train")

    write_provenance(tmp_path, OmegaConf.structured(Cfg))
    record = json.loads((tmp_path / "mushin_provenance.json").read_text())
    assert record["config"]["data"] == str(pathlib.Path("/data/train"))


def test_a_secret_shaped_value_json_cannot_write_is_redacted(tmp_path):
    """A value json cannot write (a Path) is written as its text, and that
    text is redacted as a string would be (#398)."""
    import json
    import pathlib
    from dataclasses import dataclass

    from omegaconf import OmegaConf

    from mushin._provenance import write_provenance

    @dataclass
    class Cfg:
        data: pathlib.Path = pathlib.Path("hf_123456789abcdef")

    write_provenance(tmp_path, OmegaConf.structured(Cfg))
    text = (tmp_path / "mushin_provenance.json").read_text()
    assert "hf_123456789abcdef" not in text
    assert json.loads(text)["config"]["data"] == "***REDACTED***"


def test_a_config_that_cannot_be_read_is_recorded_as_none_with_why(tmp_path):
    """An object OmegaConf cannot read as a config (`to_container` raises
    ValueError) is recorded as no config, and the record's ``error`` says
    why; it is never written as a made-up config. Any other error is a bug,
    and propagates (the next test)."""
    import json

    from omegaconf import OmegaConf

    from mushin._provenance import (
        UnreadableConfig,
        authored_config,
        capture,
        write_provenance,
    )

    unreadable = authored_config(object())
    assert isinstance(unreadable, UnreadableConfig)
    assert unreadable.reason.startswith("ValueError: ")
    assert authored_config(OmegaConf.create({"a": "${b}"})) == {"a": "${b}"}

    record = capture(unreadable, base={})
    assert record["config"] is None
    assert record["error"] == f"config: {unreadable.reason}"
    # The same through `capture`'s own read, and on disk.
    assert capture(object(), base={})["error"] == record["error"]
    write_provenance(tmp_path, unreadable, base={})
    written = json.loads((tmp_path / "mushin_provenance.json").read_text())
    assert written["config"] is None and written["error"] == record["error"]
    # A config that reads has no `error`.
    assert "error" not in capture(OmegaConf.create({"a": 1}), base={})


def test_a_bug_reading_the_config_is_not_recorded_as_unreadable(monkeypatch):
    from omegaconf import OmegaConf

    from mushin._provenance import authored_config

    def broken(*a, **k):
        raise TypeError("a bug in the read")

    monkeypatch.setattr(OmegaConf, "to_container", broken)
    with pytest.raises(TypeError, match="a bug in the read"):
        authored_config(OmegaConf.create({"a": 1}))


def test_a_torch_still_being_imported_is_recorded_as_unanswered(monkeypatch):
    """A torch another thread is still importing (a threaded launcher's other
    cell) has no ``cuda`` yet: the record says the query failed, and nothing
    is cached for a CUDA state no one could read."""
    import types

    from mushin import _provenance

    partial = types.ModuleType("torch")  # no `version`, no `cuda` yet
    monkeypatch.setattr(_provenance, "_loaded_torch", lambda: partial)
    monkeypatch.setattr(_provenance, "_ACCELERATOR_SEEN", {})
    record = _provenance._seen_accelerator()
    assert record["device"] is None
    assert record["error"].startswith("device: AttributeError: ")
    assert _provenance._ACCELERATOR_SEEN == {}


@pytest.mark.parametrize(
    "content", [b"{not json", b"\xff\xfe", b"[1, 2]"], ids=["text", "bytes", "list"]
)
def test_a_record_that_cannot_be_rewritten_is_left_and_named(
    tmp_path, monkeypatch, caplog, content
):
    """A cell's record that is not a JSON record when the accelerator is
    rewritten after the task is left as it is, with a warning naming it;
    under ``-W error`` the warning is logged, never raised, since the runner
    calls this in a ``finally``, where a raise would replace the task's own
    outcome."""
    import warnings

    from mushin import _provenance

    monkeypatch.setattr(
        _provenance, "_seen_accelerator", lambda: {"cuda": None, "device": "x"}
    )
    path = tmp_path / "mushin_provenance.json"
    path.write_bytes(content)
    with pytest.warns(UserWarning, match="could not record the accelerator") as said:
        _provenance.record_accelerator(tmp_path, None)
    assert str(path) in str(said[0].message)
    assert path.read_bytes() == content
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _provenance.record_accelerator(tmp_path, None)
    assert "could not record the accelerator" in caplog.text


def test_a_failed_rewrite_of_the_record_is_named(tmp_path, monkeypatch):
    """A disk that refuses the rewrite: the record keeps the view from before
    the task, and the warning says so."""
    import json

    from mushin import _provenance

    monkeypatch.setattr(
        _provenance, "_seen_accelerator", lambda: {"cuda": None, "device": "x"}
    )

    def refused(path, text, **kwargs):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_provenance, "_atomic_write_text", refused)
    path = tmp_path / "mushin_provenance.json"
    path.write_text(json.dumps({"accelerator": None}))
    with pytest.warns(UserWarning, match="No space left on device"):
        _provenance.record_accelerator(tmp_path, None)
    assert json.loads(path.read_text()) == {"accelerator": None}


def test_a_bug_in_the_git_status_probe_is_not_recorded_as_unknown(monkeypatch):
    """The status probe reads a git that cannot run, or a status past its
    timeout, as "could not verify"; any other error is a bug, and propagates
    instead of being recorded as an unknown dirty state."""
    import subprocess
    from types import SimpleNamespace

    from mushin import _provenance

    def fake_run(args, **kwargs):
        if "status" in args:
            raise TypeError("a bug in the status call")
        return SimpleNamespace(stdout="abc123\n", returncode=0)

    monkeypatch.setattr(subprocess, "run", fake_run)
    with pytest.raises(TypeError, match="a bug in the status call"):
        _provenance._git()


def _git_here(*args, cwd):
    import subprocess

    subprocess.run(
        ("git", "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args),
        cwd=cwd,
        check=True,
        capture_output=True,
    )


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_repository_with_no_commit_records_no_commit(tmp_path, monkeypatch):
    """`git rev-parse HEAD` exits 128 there but prints "HEAD", which the
    record took for the commit and the branch. Regression: found in an
    audit of provenance."""
    from mushin import _provenance

    _git_here("init", "-q", cwd=tmp_path)
    monkeypatch.chdir(tmp_path)
    git = _provenance._git()
    assert Path(git.pop("root")).resolve() == tmp_path.resolve()
    assert git == {"sha": None, "dirty": None, "branch": None}


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_dirty_counts_untracked_files_the_git_config_hides(tmp_path, monkeypatch):
    """With `status.showUntrackedFiles=no` (common in a large repository),
    `git status --porcelain` lists no untracked file, so a task importing an
    uncommitted module was recorded clean. Regression: found in an audit of
    provenance."""
    from mushin import _provenance

    _git_here("init", "-q", cwd=tmp_path)
    (tmp_path / "train.py").write_text("x = 1\n")
    _git_here("add", "train.py", cwd=tmp_path)
    _git_here("commit", "-q", "-m", "first", cwd=tmp_path)
    _git_here("config", "status.showUntrackedFiles", "no", cwd=tmp_path)
    monkeypatch.chdir(tmp_path)
    clean = _provenance._git()
    assert clean["sha"] is not None and clean["dirty"] is False
    (tmp_path / "helpers.py").write_text("y = 2\n")
    assert _provenance._git()["dirty"] is True


def _project_module(directory, name, monkeypatch):
    """The project's own module ``directory/<name>.py``, defining ``task``,
    imported under ``name`` (no bytecode left beside it)."""
    import importlib.util
    import sys

    path = directory / f"{name}.py"
    path.write_text("def task(x=0):\n    return dict(v=float(x))\n")
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setitem(sys.modules, name, module)
    return module


def _sweep_git(task, out):
    """The git state each cell of a two-cell sweep of ``task`` records. The
    sweep's workflow class is ``@mushin.sweep``'s, which is in the task's
    module: one defined here would be code of the sweep's own in this file,
    outside the trees the tests build."""
    import json

    from mushin import multirun, sweep

    sweep(task).run(x=multirun([0, 1]), working_dir=str(out))
    records = sorted(out.rglob("mushin_provenance.json"))
    assert len(records) == 2
    return [json.loads(record.read_text())["git"] for record in records]


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_git_state_is_that_of_the_tasks_source(tmp_path, monkeypatch):
    """``cd data && python ~/code/train.py``: each record names the work tree
    that holds the task's source, its commit, and its uncommitted work.

    Regression: found in an audit of provenance. git was read in the working
    directory, so the record named the data directory's tree, and called it
    clean while the task's own tree was not."""
    import subprocess

    code, data = tmp_path / "code", tmp_path / "data"
    for repo in (code, data):
        repo.mkdir()
        _git_here("init", "-q", cwd=repo)
    module = _project_module(code, "provenance_source_task", monkeypatch)
    _git_here("add", ".", cwd=code)
    _git_here("commit", "-q", "-m", "code", cwd=code)
    (code / "helpers.py").write_text("y = 2\n")  # uncommitted work
    _git_here("commit", "-q", "--allow-empty", "-m", "data", cwd=data)
    monkeypatch.chdir(data)
    head = subprocess.run(
        ("git", "rev-parse", "HEAD"), cwd=code, capture_output=True, text=True
    ).stdout.strip()
    for git in _sweep_git(module.task, tmp_path / "out"):
        assert (git["sha"], git["dirty"]) == (head, True)
        assert Path(git["root"]).resolve() == code.resolve()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_working_dir_inside_the_clean_tree_records_it_clean(tmp_path, monkeypatch):
    """A sweep whose working_dir lies inside the task's committed tree, not
    ignored: its first run records the tree clean, as the capture comes
    before the run writes anything there.

    Regression: found in review. The driver lock's file, made before the
    capture, read as an untracked file, and every cell recorded
    ``dirty=True``."""
    repo = tmp_path / "code"
    repo.mkdir()
    _git_here("init", "-q", cwd=repo)
    module = _project_module(repo, "provenance_inside_task", monkeypatch)
    _git_here("add", ".", cwd=repo)
    _git_here("commit", "-q", "-m", "code", cwd=repo)
    monkeypatch.chdir(repo)
    for git in _sweep_git(module.task, repo / "runs"):
        assert git["dirty"] is False


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_task_in_no_work_tree_records_the_launch_directorys(tmp_path, monkeypatch):
    """A task whose source is in no work tree (a script in a scratch
    directory) records the tree it was launched from, as before, but not
    that tree's commit as holding the code that ran: whether it is dirty is
    unknown (None).

    Regression: found in an audit of provenance. The record said clean, so
    `sha` and `dirty=False` vouched for code that commit does not hold."""
    scratch, data = tmp_path / "scratch", tmp_path / "data"
    scratch.mkdir()
    data.mkdir()
    _git_here("init", "-q", cwd=data)
    _git_here("commit", "-q", "--allow-empty", "-m", "data", cwd=data)
    module = _project_module(scratch, "provenance_scratch_task", monkeypatch)
    monkeypatch.chdir(data)
    for git in _sweep_git(module.task, tmp_path / "out"):
        assert Path(git["root"]).resolve() == data.resolve()
        assert git["sha"] is not None and git["dirty"] is None


def _committed_repo(path):
    """A repository at ``path`` whose one commit holds `train.py` and a
    `.gitignore` that ignores `scratch/`."""
    path.mkdir(exist_ok=True)
    _git_here("init", "-q", cwd=path)
    (path / "train.py").write_text("lr = 1\n")
    (path / ".gitignore").write_text("scratch/\n")
    _git_here("add", ".", cwd=path)
    _git_here("commit", "-q", "-m", "first", cwd=path)


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_committed_task_in_a_clean_tree_is_clean(tmp_path, monkeypatch):
    """The control for the cases below: a task its tree's commit holds, in a
    tree with nothing uncommitted, is recorded clean."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    module = _project_module(repo, "provenance_committed_task", monkeypatch)
    _git_here("add", ".", cwd=repo)
    _git_here("commit", "-q", "-m", "task", cwd=repo)
    monkeypatch.chdir(repo)
    for git in _sweep_git(module.task, tmp_path / "out"):
        assert Path(git["root"]).resolve() == repo.resolve()
        assert git["sha"] is not None and git["dirty"] is False


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_a_task_under_an_ignored_folder_is_dirty(tmp_path, monkeypatch):
    """A task in a folder `.gitignore` names (`scratch/`, `notebooks/`) is in
    no commit, and `git status` does not list it.

    Regression: found in an audit of provenance. The record said clean, so
    `sha` and `dirty=False` vouched for code that commit does not hold."""
    repo = tmp_path / "repo"
    _committed_repo(repo)
    (repo / "scratch").mkdir()
    module = _project_module(repo / "scratch", "provenance_ignored_task", monkeypatch)
    monkeypatch.chdir(repo)
    for git in _sweep_git(module.task, tmp_path / "out"):
        assert Path(git["root"]).resolve() == repo.resolve()
        assert git["sha"] is not None and git["dirty"] is True


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize("mark", ["--assume-unchanged", "--skip-worktree"])
def test_an_edit_git_status_is_told_to_skip_is_dirty(tmp_path, monkeypatch, mark):
    """`git update-index --assume-unchanged` or `--skip-worktree` (a common
    way to keep local edits out of `git status`) hides an edit from `git
    status`, not from the code that runs.

    Regression: found in an audit of provenance. The record said clean, so
    `sha` and `dirty=False` vouched for code that commit does not hold."""
    from mushin import _provenance

    _committed_repo(tmp_path)
    _git_here("update-index", mark, "train.py", cwd=tmp_path)
    monkeypatch.chdir(tmp_path)
    assert _provenance._git()["dirty"] is False  # marked, not edited
    (tmp_path / "train.py").write_text("lr = 3\n")
    assert _provenance._git()["dirty"] is True


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
@pytest.mark.parametrize(
    "mark, dirty", [("--assume-unchanged", True), ("--skip-worktree", False)]
)
def test_a_marked_file_that_is_gone_is_dirty_unless_sparse(
    tmp_path, monkeypatch, mark, dirty
):
    """A skip-worktree file absent from the tree is outside a sparse
    checkout, which is how git leaves one; an assume-unchanged one was
    deleted."""
    from mushin import _provenance

    _committed_repo(tmp_path)
    _git_here("update-index", mark, "train.py", cwd=tmp_path)
    (tmp_path / "train.py").unlink()
    monkeypatch.chdir(tmp_path)
    assert _provenance._git()["dirty"] is dirty


def test_the_source_is_the_first_of_the_sweeps_own_code(tmp_path, monkeypatch):
    """mushin's own code (a Study's task) is passed over, a partial is looked
    through, a ``@mushin.sweep`` task and its workflow class are the
    project's, and code with no file (a notebook cell's) is no source."""
    import functools

    from mushin import _provenance, show, sweep

    module = _project_module(tmp_path, "provenance_unit_task", monkeypatch)
    wrapped = functools.partial(module.task, x=1)
    assert _provenance._source_dir((show, wrapped)) == str(tmp_path)
    # The decorator's copy of the task, and the class it synthesizes, keep
    # the module of the function they were made from, not mushin's.
    workflow = sweep(module.task).workflow_cls
    assert _provenance._source_dir((show, workflow.task)) == str(tmp_path)
    assert _provenance._source_dir((show, workflow)) == str(tmp_path)
    notebook = {"__name__": "__main__"}
    exec("def task(x=0):\n    return dict(v=x)\n", notebook)
    assert _provenance._source_dir((notebook["task"],)) is None
    assert _provenance._source_dir((notebook["task"], module.task)) == str(tmp_path)


@pytest.mark.parametrize(
    "key",
    [
        "max_tokens",
        "maxNewTokens",
        "tokenizer",
        "pad_token_id",
        "eos_token",
        "eos_token_value",
        "author",
        "authority",
        "sort_key",
    ],
)
def test_a_key_holding_a_secret_word_inside_another_word_is_kept(key):
    """A secret is named by a whole word of its key: `max_tokens`,
    `tokenizer` or `author` holds `token` or `auth` only as text inside a
    word, and a tokenizer's special token (`eos_token`) is no credential.
    Regression: found in an audit of provenance (each was redacted, so a
    swept `max_tokens` left the records unable to tell its cells apart)."""
    from mushin._provenance import capture

    assert capture(config={key: 128, "lr": 0.1})["config"] == {key: 128, "lr": 0.1}


@pytest.mark.parametrize(
    "key",
    [
        "api_key",
        "apiKey",
        "APIKey",
        "API-KEY",
        "hf_token",
        "HF_TOKEN",
        "hfToken",
        "token",
        # `token` before another word: found by review, these were kept
        # while only a key ending in `token` was redacted.
        "access_token_value",
        "token_value",
        "hfTokenValue",
        "client_secret",
        "db_password",
        "credentials",
        "Authorization",
        "private_key",
    ],
)
def test_a_key_naming_a_secret_by_a_word_is_redacted(key):
    from mushin._provenance import capture

    assert capture(config={key: "plainvalue"})["config"] == {key: "***REDACTED***"}


@pytest.mark.parametrize(
    "value, redacted",
    [
        ("mask-rcnn_R_50_FPN_3x", False),
        ("glue-task-classification", False),
        ("/data/dataset_hf_mirror_v2", False),
        ("Bearer sk-ABCDEFGHIJKLMNOP", True),
        ("https://host/x?token=hf_abcdefghijklmn", True),
        ("/secrets/ghp_abcdefghijklmn", True),
    ],
)
def test_a_token_shape_is_read_at_the_start_of_a_word(value, redacted):
    """`mask-rcnn` holds `sk-` and `task-` too, as text inside a word;
    a provider token starts one. Regression: found in an audit of
    provenance (each such model or dataset name was redacted)."""
    from mushin._provenance import capture

    recorded = capture(config={"name": value})["config"]["name"]
    assert recorded == ("***REDACTED***" if redacted else value)


@pytest.mark.parametrize(
    "key, value",
    [
        ("access_key", "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY"),
        ("aws_secret_access_key", "wJalrXUtnFEMI"),
        ("db_pwd", "hunter2"),
        ("passphrase", "correct horse battery staple"),
        # A word that names only a credential redacts a number too.
        ("db_password", 123456),
        ("stripe_key", "sk_live_51HxAbCdEfGhIjKlMnOpQr"),
        ("gh_pat", "github_pat_11ABCDEFG0123456789_abcdefghijklmnop"),
        ("gh_app", "ghs_16C7e42F292c6912E7710c838347Ae178B4a"),
        ("google_maps", "AIzaSyA-1234567890abcdefghijklmnopqrstu"),
        ("gitlab", "glpat-xxxxxxxxxxxxxxxxxxxx"),
        ("aws_session", "ASIAIOSFODNN7EXAMPLE"),
        ("deploy", "-----BEGIN OPENSSH PRIVATE KEY-----b3BlbnNzaC1rZXktdjEAAAAA"),
    ],
)
def test_a_credential_by_its_key_or_its_shape_is_redacted(key, value):
    """Regression: found in an invariant audit (each was recorded as it
    was)."""
    from mushin._provenance import capture

    assert capture(config={key: value})["config"] == {key: "***REDACTED***"}


@pytest.mark.parametrize(
    "value, recorded",
    [
        (
            "postgresql://admin:hunter2@db.internal:5432/exp",
            "postgresql://***REDACTED***@db.internal:5432/exp",
        ),
        (
            "https://user:s3cretpass@mlflow.example.com",
            "https://***REDACTED***@mlflow.example.com",
        ),
        # A password with an `@` in it, unescaped, as written by hand.
        ("mysql://root:p@ss@db/x", "mysql://***REDACTED***@db/x"),
        # A token as the user name, and a URL inside other text.
        (
            "clone a_https://x-token@git.example.com/r",
            "clone a_https://***REDACTED***@git.example.com/r",
        ),
        # ssh authenticates by key: its bare user names an account.
        (
            "git+ssh://git@github.com/org/repo.git",
            "git+ssh://git@github.com/org/repo.git",
        ),
        ("https://example.com/x?email=a@b.c", "https://example.com/x?email=a@b.c"),
    ],
)
def test_a_urls_user_and_password_are_redacted_from_it(value, recorded):
    """The URL stays, so the record still names the host. Regression: found
    in an invariant audit (`database_url` kept its password)."""
    from mushin._provenance import capture

    assert capture(config={"database_url": value})["config"]["database_url"] == recorded


@pytest.mark.parametrize(
    "key, value",
    [
        ("token_dropout", 0.1),
        ("token_merging_ratio", 0.5),
        ("token_budget", 4096),
        ("num_token", 16),
        ("vision_token_count", 576),
        ("token_limit", 2048),
        ("auth_level", 2),
        ("secret_sauce_weight", 0.3),
        ("use_auth_token", True),
        ("aws_region", "ASIA_pacific_2020"),
    ],
)
def test_a_number_under_token_secret_or_auth_is_kept(key, value):
    """`token`, `secret` and `auth` name what hyperparameters are named after
    too; a credential is text, so a number or a boolean under them is kept,
    and cells swept over one stay apart. Regression: found in an invariant
    audit (each was redacted)."""
    from mushin._provenance import capture

    assert capture(config={key: value})["config"] == {key: value}
    if not isinstance(value, str):
        assert capture(config={key: "abc123"})["config"] == {key: "***REDACTED***"}


def test_the_record_names_the_cells_own_interpreter_and_platform():
    """The base a sweep captures once comes from the process that called
    run(), a login node under submitit; the cell runs on a compute node,
    perhaps under another interpreter, and its record named the login
    node's. Regression: found in an audit of provenance."""
    import platform

    from mushin._provenance import capture

    base = {
        "python": "2.7.18",
        "platform": "LOGIN-NODE",
        "git": {"sha": "abc", "dirty": False, "branch": "main"},
        "packages": {},
    }
    record = capture(config={"x": 1}, base=base)
    assert record["python"] == platform.python_version()
    assert record["platform"] == platform.platform()
    assert record["git"] == base["git"]
