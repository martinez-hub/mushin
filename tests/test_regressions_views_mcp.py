# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the bugs fixed in the readers of a directory of runs
other than `show` and its siblings: the read-only MCP server's tools (their
transport-agnostic functions, so the `mcp` extra is not needed),
`load_experiment` and `load_from_checkpoint`, and the refusal every reader
gives a directory that is not there.

Each test quantifies over the directories its bug lived in (any layout of
job dirs, any record beside a metrics file, any JSON in a manifest or a
provenance record, any unparsable config) and asserts what the fix
restored: the MCP server serves what `show` shows, every run of an
experiment stays queryable, and a reader refuses rather than reporting an
empty but valid result."""

from __future__ import annotations

import json
import os
import string
import tempfile
import warnings
from pathlib import Path

import hypothesis.strategies as st
import pytest
import torch
from hypothesis import HealthCheck, assume, example, given, settings
from omegaconf import OmegaConf

import mushin
from mushin import export
from mushin._hydra import load_yaml
from mushin._resume import STATUS_FILE, write_cell_status
from mushin._sweep_io import MANIFEST_FILE, write_metrics_sidecar
from mushin._utils import load_experiment, load_from_checkpoint
from mushin.mcp.server import (
    _describe_experiment,
    _get_config,
    _get_failures,
    _get_metrics,
    _get_provenance,
    _list_experiments,
    _read_dataset,
)
from mushin.workflows import MultiRunMetricsWorkflow

# Each example builds its own directory under the test's tmp_path, so the
# function-scoped fixture is shared on purpose.
_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)
_STATUSES = ("completed", "failed", "running", "skipped", "pending")
_JSON = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=5),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(st.text(max_size=5), inner, max_size=3)
    ),
    max_leaves=8,
)


def _fresh(tmp_path) -> Path:
    """A new directory per Hypothesis example: ``tmp_path`` is shared by
    every example of one test."""
    return Path(tempfile.mkdtemp(dir=tmp_path))


def _job(root: Path, name: str, cfg) -> Path:
    """A Hydra job dir holding ``.hydra/config.yaml``."""
    d = root / name
    (d / ".hydra").mkdir(parents=True)
    OmegaConf.save(OmegaConf.create(cfg), d / ".hydra" / "config.yaml")
    return d


def _snapshot(path: Path, stamp: str | None, task: list[str] | None = None) -> Path:
    """A job's ``.hydra/hydra.yaml`` at ``path``, as Hydra writes it, naming
    its run (``stamp``) as mushin's runs do, or no run, as a sweep from
    before them; and, given ``task``, the job's own overrides
    (``hydra.overrides.task``), which key a dir whose record does not stand,
    so a reader names its cell rather than warning that it cannot."""
    line = f"    mushin_run_id: {stamp}\n" if stamp is not None else ""
    overrides = (
        ""
        if task is None
        else "  overrides:\n    task:\n" + "".join(f"    - {t}\n" for t in task)
    )
    path.write_text(
        f"hydra:\n  job:\n    name: task\n{line}{overrides}", encoding="utf-8"
    )
    return path


def _age(path: Path, ns: int) -> None:
    os.utime(path, ns=(ns, ns))


# --- Every reader refuses a missing directory ----------------------------------


class _Task(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x))


def _readers(base: Path) -> dict:
    """Every reader of a sweep or experiment directory, called on a path;
    the MCP tools as the server calls them, confined to ``base``."""
    return {
        "load_experiment": load_experiment,
        "load_from_dir": lambda p: _Task().load_from_dir(p, "mushin_metrics.json"),
        "show": mushin.show,
        "best": lambda p: mushin.best(p, "v"),
        "diff a": lambda p: mushin.diff(p, base),
        "diff b": lambda p: mushin.diff(base, p),
        "export.table": export.table,
        "mcp list_experiments": lambda p: _list_experiments(p, base),
        "mcp describe_experiment": lambda p: _describe_experiment(p, base),
        "mcp get_metrics": lambda p: _get_metrics(p, root=base),
        "mcp get_config": lambda p: _get_config(p, root=base),
        "mcp get_failures": lambda p: _get_failures(p, base),
        "mcp get_provenance": lambda p: _get_provenance(p, base),
        "mcp read_dataset": lambda p: _read_dataset(p, base),
    }


# Windows' DOS device names: a path whose last part is one of them, in any
# case and before any extension or trailing spaces ("nul", "Con.txt",
# "LPT1 "), names the device, which exists in every directory. Which forms
# count varies across Windows versions, so this errs as Python's
# `ntpath.isreserved` does, and counts them all.
_DEVICE_NAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL"}
    | {f"{port}{n}" for port in ("COM", "LPT") for n in range(10)}
)


def _kept_as_written(name: str) -> bool:
    """Whether every OS reads ``name`` as a name of its own: Windows drops a
    name's trailing dots and spaces, so one of nothing else (".", "..",
    " ", ". .") is the directory it is in, and reads a device name as the
    device. Both exist, so neither is a missing directory. On Windows the
    nightly property run drew `parts=[" "]`, a path to the test's own
    directory, and then `parts=["NUL"]` (#543)."""
    return bool(name.strip(". ")) and (
        name.partition(".")[0].rstrip(" ").upper() not in _DEVICE_NAMES
    )


_NAMES = st.text(
    st.sampled_from(string.ascii_letters + string.digits + "_-. "),
    min_size=1,
    max_size=8,
).filter(_kept_as_written)


@pytest.mark.parametrize(
    ("name", "kept"),
    [
        ("no_such_sweep", True),
        ("NULL", True),
        ("CONSOLE", True),
        ("COM10", True),
        ("a.NUL", True),
        (" ", False),
        ("..", False),
        ("NUL", False),
        ("nul", False),
        ("Con.txt", False),
        ("aux .x", False),
        ("LPT1 ", False),
        ("com0", False),
    ],
)
def test_the_drawn_names_leave_out_what_windows_reads_as_existing(name, kept):
    """The names `test_every_reader_refuses_a_missing_directory` draws leave
    out those Windows reads as an existing directory or device, on every
    OS, so the property means the same everywhere.

    Regression: unreleased (#543): the Windows nightly drew `NUL`."""
    assert _kept_as_written(name) is kept


@_SETTINGS
@given(parts=st.lists(_NAMES, min_size=1, max_size=3))
# The reported input: a mistyped sweep directory (#147, #109).
@example(parts=["no_such_sweep"])
def test_every_reader_refuses_a_missing_directory(tmp_path, parts):
    """Whatever path is mistyped, every reader of a sweep directory (`show`,
    `best`, `diff`, the export, `load_from_dir`, `load_experiment` and each
    MCP tool) raises `FileNotFoundError` for one that is not there, rather
    than an empty but valid answer, or an `AssertionError` that `python -O`
    strips.

    Regression: 0.10.1 (#147): MCP `get_failures` and `get_provenance`
    reported zero failures and no runs for a missing path; 0.9.0 (78e8386,
    #109): `load_experiment` checked the path with an `assert`."""
    base = _fresh(tmp_path)
    missing = base.joinpath(*parts)
    assert not missing.exists()
    for name, read in _readers(base).items():
        with pytest.raises(FileNotFoundError):
            read(missing)
            pytest.fail(f"{name} read a missing directory")


# --- The MCP server serves what show shows -------------------------------------

# A dir's record, as ``(status, run_id)``, or None for a dir with no record
# (a plain Hydra run). Runs "R1" and "R2", or a record from before run ids.
_RECORDS = st.one_of(
    st.none(),
    st.tuples(st.sampled_from(_STATUSES), st.sampled_from([None, "R1", "R2"])),
)
_DIRS = st.tuples(
    _RECORDS,
    st.sampled_from([None, "R1", "R2"]),  # the run the snapshot names
    st.booleans(),  # whether the record is older than the snapshot
)


def _run_dir(exp: Path, i: int, record, stamp, older) -> Path:
    """Run dir ``i`` of an experiment: its config, its snapshot naming run
    ``stamp``, a metrics file holding ``acc=10+i``, and ``record`` (written
    a second before or after the snapshot)."""
    d = _job(exp, str(i), {"x": i})
    snapshot = _snapshot(d / ".hydra" / "hydra.yaml", stamp, [f"x={i}"])
    write_metrics_sidecar(d, {"acc": 10.0 + i})
    if record is not None:
        status, run_id = record
        write_cell_status(d, status=status, combo={"x": i}, attempt=1, run_id=run_id)
        t = snapshot.stat().st_mtime_ns
        _age(d / STATUS_FILE, t - 10**9 if older else t + 10**9)
    return d


def _served(exp: Path, root: Path | None = None) -> set:
    """The ``acc`` of each run whose metrics file `get_metrics` serves."""
    out = _get_metrics(exp, root=root)
    return {
        run["mushin_metrics"]["acc"]
        for run in out["per_run"]
        if "mushin_metrics" in run
    }


@_SETTINGS
@given(dirs=st.lists(_DIRS, min_size=1, max_size=3))
# The reported inputs (#407): a dir whose job died before its first record
# under an earlier run's completed record, and a failed and a running cell
# whose dir still holds a metrics file.
@example(dirs=[(("completed", "R1"), "R2", True)])
@example(dirs=[(("failed", "R2"), "R2", False), (("running", "R2"), "R2", False)])
# A mushin dir that lost its record (round 9, F16), and a plain Hydra run.
@example(dirs=[(None, "R1", False), (None, None, False)])
def test_mcp_serves_a_runs_metrics_as_show_lists_the_cell(tmp_path, dirs):
    """The MCP server's `get_metrics` serves a run dir's metrics file exactly
    when `show` lists that cell as completed (its record is completed, and is
    the run its snapshot names), or the dir has no record and its snapshot
    names no run (a plain Hydra run), whatever records, runs and ages the
    dirs hold. A dir with no record beside a snapshot that names a run is a
    cell whose job died before its first record (or lost it), which a reload
    counts as not run: no file of it is served.

    Regression: 0.20.0 (#409): `get_metrics` paired each dir's config with
    whatever metrics file was there, so a failed, running, or dead cell of a
    reused dir was served an earlier run's metrics as its own (#407).
    Regression: unreleased (round 9, F16): a mushin dir with no record kept
    its file, which the reload gave no cell."""
    exp = _fresh(tmp_path) / "exp"
    for i, (record, stamp, older) in enumerate(dirs):
        _run_dir(exp, i, record, stamp, older)
    shown = {row["x"]: row["status"] for row in mushin.show(exp).rows}
    expected = {
        10.0 + i
        for i, (record, stamp, _) in enumerate(dirs)
        if (record is None and stamp is None) or shown.get(i) == "completed"
    }
    assert _served(exp) == expected
    assert _served(exp, root=exp.parent) == expected


@_SETTINGS
@given(
    escaping=st.sampled_from(["record", "hydra-yaml", "both"]),
    record=st.tuples(st.sampled_from(_STATUSES), st.sampled_from([None, "R1", "R2"])),
    stamp=st.sampled_from([None, "R1", "R2"]),
    older=st.booleans(),
)
# The reported inputs (the review of #409): a record, and a snapshot older
# than the record, that read would vouch for the metrics, each a symlink out
# of --root.
@example(escaping="record", record=("completed", "R"), stamp="R", older=False)
@example(escaping="hydra-yaml", record=("completed", None), stamp="R", older=False)
def test_mcp_never_judges_a_runs_metrics_by_files_outside_its_root(
    tmp_path, escaping, record, stamp, older
):
    """A run dir whose record or snapshot is a symlink out of the server's
    `--root` has no metrics file served, whatever those files say: the files
    that decide whose the metrics are are read only within the root.

    Regression: 0.20.0 (#409): the check read the record and hydra.yaml
    through a symlink out of the root, so a file outside could decide what
    was served."""
    base = _fresh(tmp_path)
    root, outside = base / "allowed", base / "outside"
    outside.mkdir()
    run = _job(root / "exp", "0", {"x": 0})
    write_metrics_sidecar(run, {"acc": 10.0})
    status, run_id = record
    # Each file is written where it lives: outside the root when it escapes
    # (the run dir then holds a symlink to it), else in the run dir.
    snapshot_out = escaping in ("hydra-yaml", "both")
    record_out = escaping in ("record", "both")
    snapshot = _snapshot(
        (outside if snapshot_out else run / ".hydra") / "hydra.yaml", stamp
    )
    record_home = outside if record_out else run
    write_cell_status(
        record_home, status=status, combo={"x": 0}, attempt=1, run_id=run_id
    )
    t = snapshot.stat().st_mtime_ns
    _age(record_home / STATUS_FILE, t - 10**9 if older else t + 10**9)
    if record_out:
        (run / STATUS_FILE).symlink_to(outside / STATUS_FILE)
    if snapshot_out:
        (run / ".hydra" / "hydra.yaml").symlink_to(snapshot)
    assert _served(root / "exp", root=root) == set()


class _FailsAt2(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        if x == 2:
            raise RuntimeError("boom")
        return dict(v=float(x))


def _lost_failed_cell(wd: Path) -> Path:
    """A sweep in ``wd`` whose failed cell x=2 (dir 0) lost its record, so
    only its snapshot's overrides say which cell its dir ran. Its snapshot
    dir."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _FailsAt2().run(x=mushin.multirun([2, 5]), working_dir=str(wd), on_error="nan")
    (wd / "0" / STATUS_FILE).unlink()
    return wd / "0" / ".hydra"


def test_get_failures_reads_no_overrides_file_out_of_its_root(tmp_path):
    """A cell dir's ``.hydra/overrides.yaml`` that is a symlink out of the
    MCP server's ``--root`` is not read, though it is the one file that says
    which cell the dir ran: under the root, the dir names no cell, so its
    failure is not listed, and the warning says the file is outside the
    root. Without a root, the file is read and the failure listed.

    Regression: unreleased (round 12, J12): round 11 read the file with no
    `--root` check, and quoted what it held in the warning."""
    root, outside = tmp_path / "root", tmp_path / "outside"
    outside.mkdir()
    snapshot = _lost_failed_cell(root / "s")
    hydra = snapshot / "hydra.yaml"
    # Not the snapshot's other list of the job's overrides either.
    text = hydra.read_text(encoding="utf-8")
    hydra.write_text(text.replace("    task:", "    tasks:", 1), encoding="utf-8")
    (outside / "overrides.yaml").write_bytes((snapshot / "overrides.yaml").read_bytes())
    (snapshot / "overrides.yaml").unlink()
    (snapshot / "overrides.yaml").symlink_to(outside / "overrides.yaml")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        under_root = _get_failures(root / "s", root=root)["failures"]
    assert under_root == []
    (said,) = [str(w.message) for w in caught if "names no cell" in str(w.message)]
    assert "overrides.yaml: OSError: outside the root" in said
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        unconfined = _get_failures(root / "s")["failures"]
    assert [(f["combo"], f["error"]) for f in unconfined] == [
        ("x=2", "RuntimeError('boom')")
    ]


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs to make here")
def test_every_reader_reads_past_an_overrides_file_that_is_a_fifo(tmp_path):
    """A cell dir's ``.hydra/overrides.yaml`` that is a FIFO (or any file
    that is not a regular one) is not read, as one that cannot be: every
    reader returns, and keys the dir by the same list in its ``hydra.yaml``,
    so its failure is listed failed by the reload, `show` and the MCP
    server's `get_failures` under its ``--root``.

    Regression: unreleased (round 12, J12): round 11 opened the file, so
    each reader blocked forever, waiting for a writer."""
    import threading

    wd = tmp_path / "s"
    snapshot = _lost_failed_cell(wd)
    fifo = snapshot / "overrides.yaml"
    fifo.unlink()
    os.mkfifo(fifo)
    readers = {
        "reload": lambda: [
            f["combo"]
            for f in _FailsAt2().load_from_dir(wd, "mushin_metrics.json").failures
        ],
        "show": lambda: [
            f"x={r['x']}" for r in mushin.show(wd).rows if r["status"] == "failed"
        ],
        "get_failures": lambda: [
            f["combo"] for f in _get_failures(wd, root=tmp_path)["failures"]
        ],
    }
    for name, read in readers.items():
        out: dict = {}

        def call(read=read, out=out):
            out["failed"] = read()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            reader = threading.Thread(target=call, daemon=True)
            reader.start()
            reader.join(60)
            if reader.is_alive():
                # Blocked opening the FIFO: a writer that opens and closes it
                # ends that read, so the test fails rather than hangs.
                os.close(os.open(fifo, os.O_WRONLY | os.O_NONBLOCK))
                reader.join(60)
                pytest.fail(f"{name} blocked reading the FIFO {fifo}")
        assert out["failed"] == ["x=2"], name


# --- Every run of an experiment stays queryable --------------------------------

_LEAVES = st.one_of(
    st.integers(-(2**53), 2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=5),
    st.booleans(),
)
# Keys biased to dots and short names, so that two paths join to one key
# (`{"a.b": ..}` beside `{"a": {"b": ..}}`), a key ends in a dot, or is one.
_KEYS = st.text("ab.", min_size=1, max_size=3) | st.text(min_size=1, max_size=5)
_METRICS = st.dictionaries(
    _KEYS,
    st.recursive(
        _LEAVES,
        lambda inner: (
            st.lists(inner, max_size=3) | st.dictionaries(_KEYS, inner, max_size=3)
        ),
        max_leaves=5,
    ),
    min_size=1,
    max_size=4,
)


def _paths(value, path=()):
    """The paths of a metrics payload's leaves: the keys from the top."""
    if isinstance(value, dict):
        for k, v in value.items():
            yield from _paths(v, (*path, k))
    else:
        yield path, value


def _scalar(leaf):
    """What `reduce` reduces a leaf to: a number, or a list's last number."""
    if isinstance(leaf, list) and leaf:
        leaf = leaf[-1]
    if isinstance(leaf, (int, float)) and not isinstance(leaf, bool):
        return leaf
    return None


@_SETTINGS
@given(runs=st.lists(st.tuples(_METRICS, st.booleans()), min_size=1, max_size=3))
# The reported input: a workflow sweep's cells, metrics in its JSON file
# (78e8386, #109).
@example(runs=[({"acc": 0.8}, True), ({"acc": 0.9}, True)])
# A key that ends in a dot, or is one, kept as written: the server stripped
# the dots ("mushin_metrics.." read "mushin_metrics"), as did this model.
@example(runs=[({".": 0}, False)])
@example(runs=[({"a.": 1}, True)])
@example(runs=[({".": 1}, True)])
# Two paths that join to one key, in one run and across two.
@example(runs=[({"a.b": 1, "a": {"b": 2}}, True)])
@example(runs=[({"a.b": 1}, True), ({"a": {"b": 2}}, True)])
def test_mcp_serves_a_workflow_sweeps_metrics_file(tmp_path, runs):
    """Whatever metrics a workflow sweep's cells wrote to their JSON metrics
    file, `get_metrics` serves each run's as written, and `show` reads the
    same values. Each leaf's key is its path joined with '.', nothing
    stripped: `describe_experiment` lists every key one path gives, and
    every key two paths give (in one run or across runs) under
    `ambiguous_metric_keys`, with its paths, and nowhere else; a filtered
    `per_run` and `reduced` hold the other keys' leaves, by key.

    Regression: 0.9.0 (78e8386, #109): the server read only MetricsCallback
    ``*.pt`` files, so a workflow sweep's runs reported no metrics. Round 2
    (D3): keys were stripped of trailing dots, so `{".": 0}` was listed as
    "mushin_metrics", and two paths that join to one key were served as one
    metric."""
    exp = _fresh(tmp_path) / "exp"
    for i, (metrics, recorded) in enumerate(runs):
        d = _job(exp, str(i), {"x": i})
        # Its own run's completed record; else a plain Hydra run's dir, whose
        # snapshot names no run.
        _snapshot(d / ".hydra" / "hydra.yaml", "R" if recorded else None, [f"x={i}"])
        write_metrics_sidecar(d, metrics)
        if recorded:
            write_cell_status(
                d, status="completed", combo={"x": i}, attempt=1, run_id="R"
            )
    out = _get_metrics(exp)
    assert [run["mushin_metrics"] for run in out["per_run"]] == [m for m, _ in runs]
    # The model: each run's leaves as path tuples, grouped by joined key.
    walks = [list(_paths({"mushin_metrics": m})) for m, _ in runs]
    by_key: dict[str, set] = {}
    for walk in walks:
        for path, _ in walk:
            by_key.setdefault(".".join(path), set()).add(path)
    ambiguous = {k: ps for k, ps in by_key.items() if len(ps) > 1}
    keys = set(by_key) - set(ambiguous)
    described = _describe_experiment(exp)
    assert set(described["metric_keys"]) == keys
    served = described.get("ambiguous_metric_keys", {})
    assert {k: {tuple(p) for p in ps} for k, ps in served.items()} == ambiguous
    assert all(len(ps) == len(set(map(tuple, ps))) for ps in served.values())
    # Filtered by every key one path gives: a leaf is kept when its full key,
    # or its own key, is one of them, and no ambiguous key's leaf is.
    wanted = sorted(keys)
    chosen = [
        {
            ".".join(path): leaf
            for path, leaf in walk
            if ".".join(path) in keys
            and (".".join(path) in wanted or path[-1] in wanted)
        }
        for walk in walks
    ]
    out = _get_metrics(exp, metrics=wanted, reduce="mean")
    assert out["per_run"] == chosen
    reduced = {
        k for run in chosen for k, leaf in run.items() if _scalar(leaf) is not None
    }
    assert set(out["reduced"]) == reduced
    assert out.get("ambiguous_metric_keys", {}) == served
    for row in mushin.show(exp).rows:
        # A metric named like a column `show` has (`x`, `status`) is renamed
        # there (the column tests pin that); the others keep their names.
        metrics = {
            k: v for k, v in runs[row["x"]][0].items() if k not in ("x", "status")
        }
        assert {k: row[k] for k in metrics} == metrics


# Bytes no YAML reader parses: not UTF-8, or an unclosed flow collection, as a
# job killed mid-write leaves its config.
_BROKEN = st.one_of(
    st.binary(max_size=6).map(lambda b: b"\x80" + b),
    st.text(max_size=6).map(lambda t: (":\n- [" + t).encode()),
    st.text(max_size=6).map(lambda t: ("lr: 0.1\nseed: {" + t).encode()),
)


def _unreadable(path: Path) -> bool:
    try:
        load_yaml(path)
    except Exception:  # noqa: BLE001 - whatever the reader raises, it is broken
        return True
    return False


@_SETTINGS
@given(
    n=st.integers(2, 4),
    broken=st.lists(st.tuples(st.integers(0, 3), _BROKEN), min_size=1, max_size=3),
)
# The reported input: one half-written config (78e8386, #109).
@example(n=2, broken=[(1, b":\n- [broken")])
def test_a_corrupt_config_leaves_every_other_run_queryable(tmp_path, n, broken):
    """Whichever runs' configs cannot be parsed, every MCP tool still answers
    for the whole experiment: those runs report no config, saying why, and
    every run keeps its metrics, the others their configs.

    Regression: 0.9.0 (78e8386, #109): one unparsable config made every
    tool raise for the whole experiment; unreleased: such a run read as one
    with no config, the error that refused it dropped."""
    exp = _fresh(tmp_path) / "exp"
    for i in range(n):
        d = _job(exp, str(i), {"x": i})
        write_metrics_sidecar(d, {"acc": float(i)})
    corrupt = set()
    for i, data in broken:
        if i < n:
            path = exp / str(i) / ".hydra" / "config.yaml"
            path.write_bytes(data)
            assume(_unreadable(path))
            corrupt.add(i)
    assume(corrupt)
    configs = [None if i in corrupt else {"x": i} for i in range(n)]
    out = _get_config(exp)
    assert out["configs"] == configs
    assert sorted(map(int, out["config_errors"])) == sorted(corrupt)
    for i in range(n):
        one = _get_config(exp, job=i)
        assert one["config"] == configs[i]
        assert one.get("config_error") == out["config_errors"].get(str(i))
    for why in out["config_errors"].values():
        assert why.startswith("YamlReadError: ") and "config.yaml" in why
    described = _describe_experiment(exp)
    assert described["num_runs"] == n
    assert {
        job: files[".hydra/config.yaml"]
        for job, files in described["unreadable"].items()
    } == out["config_errors"]
    out = _get_metrics(exp, reduce="mean")
    assert [run["mushin_metrics"] for run in out["per_run"]] == [
        {"acc": float(i)} for i in range(n)
    ]


# --- Any JSON in a manifest or a provenance record -----------------------------

_MANIFEST_ENTRY = st.fixed_dictionaries(
    {"status": st.sampled_from(["failed", "completed", "running"])},
    optional={"dir": st.sampled_from(["0", "1", "nope"]), "error": st.text(max_size=5)},
)


@st.composite
def _manifests(draw):
    """Any JSON as a manifest: of any shape, or one of cells keyed by the
    cells' own combos, as `run()` writes it, with any entries."""
    keys = st.sampled_from(["x=0", "x=1", "x=2"]) | st.text(max_size=6)
    return draw(
        st.one_of(
            _JSON,
            st.builds(lambda cells: {"cells": cells}, _JSON),
            st.builds(
                lambda cells: {"schema": 1, "cells": cells},
                st.dictionaries(keys, _MANIFEST_ENTRY | _JSON, max_size=4),
            ),
        )
    )


@_SETTINGS
@given(
    statuses=st.lists(st.sampled_from(_STATUSES), min_size=1, max_size=3),
    text=_manifests().map(json.dumps) | st.just("{not json"),
)
# The reported inputs (313bed0, #118): a manifest that is a list, and one
# whose cells hold a value that is not an object.
@example(statuses=["failed"], text="[1, 2]")
@example(
    statuses=["completed", "failed"],
    text='{"cells": {"x=0": 5, "x=1": {"dir": "1", "status": "failed"}}}',
)
# Unreleased: an unreadable manifest gave {"count": 0} for a failed cell.
@example(statuses=["failed"], text="{not json")
# Unreleased (R15's follow-up): a damaged entry of a listed cell hid it.
@example(
    statuses=["failed"],
    text='{"schema": 1, "cells": {"x=0": null, "": {"status": "failed"}}}',
)
def test_mcp_lists_the_failed_cells_show_lists_whatever_the_manifest(
    tmp_path, statuses, text
):
    """`get_failures` lists exactly the cells `show` lists as failed (those
    of the sweep whose records say so), in dir order, each with its traceback when its dir
    holds one that a manifest dates as its own, and with the manifest's
    error only when the manifest's entry for that cell names its dir;
    whatever the manifest holds (any shape, entries that disagree with the
    records, or no JSON at all) it neither raises nor changes which cells
    failed.

    Regression: 0.10.0 (313bed0, #118): valid JSON of the wrong shape (a
    list, cells that are not objects) raised out of the tool; unreleased: the
    failures were the manifest's, so one it could not read listed none."""
    exp = _fresh(tmp_path) / "exp"
    for i, status in enumerate(statuses):
        d = _job(exp, str(i), {"x": i})
        write_cell_status(d, status=status, combo={"x": i}, attempt=1)
        (d / "mushin_error.txt").write_text(f"boom {i}", encoding="utf-8")
    (exp / MANIFEST_FILE).write_text(text, encoding="utf-8")
    try:
        payload = json.loads(text)
    except ValueError:
        payload = None
    out = _get_failures(exp)
    shown = [r["x"] for r in mushin.show(exp).rows if r["status"] == "failed"]
    cells = payload.get("cells") if isinstance(payload, dict) else None
    cells = cells if isinstance(cells, dict) else {}

    def dir_of(entry):
        """The dir a cell entry names, read as mushin writes it: a
        non-empty string, else none (an entry that is not a mapping, or one
        whose dir is missing or of another type)."""
        d = entry.get("dir") if isinstance(entry, dict) else None
        return d if isinstance(d, str) and d else None

    # With no run named (hand-written cells), a manifest that lists cells
    # scopes the dir to them (`latest_run_dirs`): each in the dir its entry
    # names, or, with no dir to read (a damaged entry), in the dir whose
    # record holds its combo; one that lists none scopes nothing.
    listed = [
        i
        for i, _ in enumerate(statuses)
        if not cells
        or (f"x={i}" in cells and dir_of(cells[f"x={i}"]) in (None, str(i)))
    ]
    assert sorted(shown) == [i for i in listed if statuses[i] == "failed"]
    assert out["count"] == len(shown)
    for f, x in zip(out["failures"], sorted(shown), strict=True):
        assert (f["combo"], f["dir"]) == (f"x={x}", str(x))
        # Its traceback names no run (as before files named theirs), so it is
        # the failure's by the documented age rule: it dates between the
        # cell's record and a manifest that lists cells. With no such
        # manifest to date it by, it is not shown, and the reply says why.
        if cells:
            assert f["traceback"] == f"boom {x}"
        else:
            assert "traceback" not in f and "another run's" in f["traceback_error"]
        entry = cells.get(f"x={x}")
        error = entry.get("error") if dir_of(entry) == str(x) else None
        assert f["error"] == (error if isinstance(error, str) else None)
    assert ("unreadable" in out) == (text == "{not json")


#: Records that are not JSON: cut short, and nested past the parser's depth.
_NOT_JSON = ("{not json", "[" * 10_000)


@_SETTINGS
@given(
    records=st.lists(
        st.one_of(_JSON.map(json.dumps), st.sampled_from(_NOT_JSON)),
        min_size=1,
        max_size=3,
    ),
    include_config=st.booleans(),
)
# The reported input (313bed0, #118): a record that is a list.
@example(
    records=["[1, 2]", '{"git": {"sha": "a"}, "config": {"lr": 1}}'],
    include_config=False,
)
# Unreleased: a record nested too deep raised RecursionError out of the tool.
@example(records=["[" * 10_000], include_config=False)
def test_mcp_lists_every_provenance_record_that_is_an_object(
    tmp_path, records, include_config
):
    """`get_provenance` lists every run's provenance record that is a JSON
    object (its config left out unless asked for), and the others apart,
    under `unreadable`, whatever they hold, rather than raising.

    Regression: 0.10.0 (313bed0, #118): a record of the wrong shape raised
    out of the tool."""
    exp = _fresh(tmp_path) / "exp"
    expected = {}
    for i, text in enumerate(records):
        d = _job(exp, str(i), {"x": i})
        (d / "mushin_provenance.json").write_text(text, encoding="utf-8")
        rec = None if text in _NOT_JSON else json.loads(text)
        if isinstance(rec, dict):
            expected[str(i)] = {
                k: v for k, v in rec.items() if include_config or k != "config"
            }
    out = _get_provenance(exp, include_config=include_config)
    assert out["runs"] == expected and out["num_runs"] == len(expected)
    # The others are listed apart, with why, not left out in silence.
    unread = sorted(set(map(str, range(len(records)))) - set(expected))
    assert sorted(out.get("unreadable", {})) == unread


# --- load_experiment ------------------------------------------------------------

_SEGMENTS = st.sampled_from(["0", "1", "2", "10", "run", "a b", "ü"])
_EXTRAS = st.sampled_from([".pl_hydra_rank_1", ".pl_hydra_rank_2", "sub", "x/deeper"])


@_SETTINGS
@given(
    jobs=st.lists(
        st.lists(_SEGMENTS, min_size=1, max_size=3).map(tuple),
        min_size=1,
        max_size=4,
        unique=True,
    ),
    extras=st.lists(st.tuples(st.integers(0, 3), _EXTRAS), max_size=4),
)
# The reported inputs (#49): a DDP job, whose rank config sits beside its
# `.hydra`, and a multirun of two jobs.
@example(jobs=[("0",)], extras=[(0, ".pl_hydra_rank_1")])
@example(jobs=[("0",), ("1",)], extras=[])
def test_load_experiment_loads_each_jobs_own_config_and_dir(tmp_path, jobs, extras):
    """Whatever the layout of job dirs (nested in each other or not) and
    whatever other `config.yaml` files sit below them (a DDP rank's, say),
    `load_experiment` returns one experiment per job, labelled with that
    job's own dir and holding the config of its own `.hydra/`.

    Regression: 0.4.0 (cf10162, #49): a job with another config.yaml below
    it (a DDP rank config, or a nested job's) loaded no config, and every job
    was labelled with its parent dir, which in a multirun is the shared
    root."""
    exp = _fresh(tmp_path) / "exp"
    expected = {}
    for i, parts in enumerate(jobs):
        d = _job(exp, os.path.join(*parts), {"job": i})
        expected[str(d.absolute())] = {"job": i}
    for i, sub in extras:
        if i < len(jobs):
            d = exp.joinpath(*jobs[i], sub)
            d.mkdir(parents=True, exist_ok=True)
            OmegaConf.save(OmegaConf.create({"rank": sub}), d / "config.yaml")
    loaded = load_experiment(exp)
    loaded = loaded if isinstance(loaded, list) else [loaded]
    got = {
        e.working_dir: (None if e.cfg is None else OmegaConf.to_container(e.cfg))
        for e in loaded
    }
    assert len(loaded) == len(jobs)
    assert got == expected


# --- load_from_checkpoint -------------------------------------------------------


@_SETTINGS
@given(
    keys=st.lists(st.text(min_size=1, max_size=6), max_size=3, unique=True),
    wanted=st.text(min_size=1, max_size=6),
    attr=st.from_regex(r"[a-z_][a-z0-9_]{0,8}", fullmatch=True),
)
# The reported inputs (78e8386, #109).
@example(keys=["state_dict"], wanted="model", attr="backbone")
def test_load_from_checkpoint_names_what_it_cannot_find(tmp_path, keys, wanted, attr):
    """A `weights_key` the checkpoint does not hold raises `KeyError`, and a
    `model_attr` the model does not have raises `AttributeError`, each
    naming it, whatever they are: not an `AssertionError` that `python -O`
    strips (the load then fails somewhere else, or not at all).

    Regression: 0.9.0 (78e8386, #109): both were bare asserts."""
    assume(wanted not in keys)
    model = torch.nn.Linear(2, 1)
    assume(not hasattr(model, attr))
    ckpt = _fresh(tmp_path) / "model.ckpt"
    torch.save({k: model.state_dict() for k in keys}, ckpt)
    with pytest.raises(KeyError) as raised:
        load_from_checkpoint(model, ckpt=ckpt, weights_key=wanted)
    assert repr(wanted) in raised.value.args[0]  # str() would repr it again
    torch.save(model.state_dict(), ckpt)
    with pytest.raises(AttributeError) as raised:
        load_from_checkpoint(model, ckpt=ckpt, model_attr=attr)
    assert repr(attr) in raised.value.args[0]
