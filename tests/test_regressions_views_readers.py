# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the bugs fixed in the readers of a directory of runs
other than `show` and its siblings (`load_experiment` and
`load_from_checkpoint`), and what every reader does with a directory that is
not there or a file it cannot read.

Each test quantifies over the inputs its bug lived in (any layout of job
dirs, any mistyped path, any checkpoint key) and asserts what the fix
restored: each run of an experiment is loaded with its own config, and a
reader refuses rather than reporting an empty but valid result."""

from __future__ import annotations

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
from mushin._resume import STATUS_FILE
from mushin._utils import load_experiment, load_from_checkpoint
from mushin.workflows import MultiRunMetricsWorkflow

# Each example builds its own directory under the test's tmp_path, so the
# function-scoped fixture is shared on purpose.
_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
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


# --- Every reader refuses a missing directory ----------------------------------


class _Task(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(x))


def _readers(base: Path) -> dict:
    """Every reader of a sweep or experiment directory, called on a path."""
    return {
        "load_experiment": load_experiment,
        "load_from_dir": lambda p: _Task().load_from_dir(p, "mushin_metrics.json"),
        "show": mushin.show,
        "best": lambda p: mushin.best(p, "v"),
        "diff a": lambda p: mushin.diff(p, base),
        "diff b": lambda p: mushin.diff(base, p),
        "export.table": export.table,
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
    `best`, `diff`, the export, `load_from_dir` and `load_experiment`)
    raises `FileNotFoundError` for one that is not there, rather than an
    empty but valid answer, or an `AssertionError` that `python -O` strips.

    Regression: 0.9.0 (78e8386, #109): `load_experiment` checked the path
    with an `assert`."""
    base = _fresh(tmp_path)
    missing = base.joinpath(*parts)
    assert not missing.exists()
    for name, read in _readers(base).items():
        with pytest.raises(FileNotFoundError):
            read(missing)
            pytest.fail(f"{name} read a missing directory")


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


@pytest.mark.skipif(not hasattr(os, "mkfifo"), reason="no FIFOs to make here")
def test_every_reader_reads_past_an_overrides_file_that_is_a_fifo(tmp_path):
    """A cell dir's ``.hydra/overrides.yaml`` that is a FIFO (or any file
    that is not a regular one) is not read, as one that cannot be: every
    reader returns, and keys the dir by the same list in its ``hydra.yaml``,
    so its failure is listed failed by the reload and `show`.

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
