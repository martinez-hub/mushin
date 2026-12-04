# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The names of the layout Hydra writes (``multirun.yaml`` at the sweep root,
each job's ``.hydra/`` snapshot), which `mushin._sweep_io` holds for every
reader and writer (the Hydra inventory's step 2): no other module spells
one, and they name the files a sweep writes."""

from __future__ import annotations

import ast
import textwrap
from pathlib import Path

import pytest

from mushin import MultiRunMetricsWorkflow, multirun
from mushin._sweep_io import (
    MULTIRUN_FILE,
    SNAPSHOT_CONFIG,
    SNAPSHOT_DIR,
    SNAPSHOT_HYDRA,
    SNAPSHOT_OVERRIDES,
    job_override_texts,
    multirun_path,
    read_multirun,
    snapshot_job_dirs,
    snapshot_path,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
LAYOUT = SRC / "mushin" / "_sweep_io.py"
NAMES = (
    MULTIRUN_FILE,
    SNAPSHOT_DIR,
    SNAPSHOT_CONFIG,
    SNAPSHOT_HYDRA,
    SNAPSHOT_OVERRIDES,
)


def _docstrings(tree: ast.AST) -> set[int]:
    nodes = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)
    return {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, nodes)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }


def _names_a_layout_path(text: str) -> bool:
    """Whether ``text`` is a layout name, or a piece of a path that holds
    one (``/hydra.yaml``, ``.hydra/config.yaml``, ``**/.hydra``); prose that
    mentions one (an error message) is not."""
    return any(
        text == name
        or text.endswith(f"/{name}")
        or text.startswith((f"{name}/", f"/{name}"))
        for name in NAMES
    )


def _layout_spellings(path: Path) -> list[int]:
    """Lines of ``path`` whose code (not a docstring) spells a layout name
    as a path, in a string or a piece of an f-string."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = _docstrings(tree)
    return sorted(
        {
            node.lineno
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docs
            and _names_a_layout_path(node.value)
        }
    )


def test_only_the_layout_module_spells_the_layout():
    """A later change to Hydra's layout (a runner of mushin's own that
    writes another) is then one module's change."""
    spelled = {
        path.relative_to(ROOT).as_posix(): lines
        for path in sorted(SRC.rglob("*.py"))
        if path != LAYOUT
        and "__pycache__" not in path.parts
        and (lines := _layout_spellings(path))
    }
    assert spelled == {}, (
        "Build the path with mushin._sweep_io's multirun_path or snapshot_path "
        "(and its MULTIRUN_FILE, SNAPSHOT_* names)."
    )


def test_the_layout_scan_finds_each_spelling(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            '''
            """A docstring naming multirun.yaml and .hydra/hydra.yaml."""
            root / "multirun.yaml"
            job / ".hydra" / "config.yaml"
            job / f"{sub}/overrides.yaml"
            sorted(root.glob("**/.hydra"))
            "a/.hydra/hydra.yaml"
            raise OSError(f"{job} still holds its .hydra/config.yaml.")
            warn("read from overrides.yaml (gone) nor from hydra.yaml (gone)")
            '''
        )
    )
    assert _layout_spellings(probe) == [3, 4, 5, 6, 7]


def test_the_snapshot_paths(tmp_path):
    job = tmp_path / "3"
    assert snapshot_path(job) == job / ".hydra"
    assert snapshot_path(job, SNAPSHOT_HYDRA) == job / ".hydra" / "hydra.yaml"
    assert snapshot_path(job, SNAPSHOT_CONFIG, "rec") == job / "rec" / "config.yaml"
    assert snapshot_path(job, output_subdir="a/b") == job / "a" / "b"
    # hydra.output_subdir=null: the job wrote no snapshot.
    assert snapshot_path(job, SNAPSHOT_HYDRA, None) is None
    assert snapshot_path(job, output_subdir=None) is None
    assert multirun_path(tmp_path) == tmp_path / "multirun.yaml"


def test_the_job_dirs_are_found_at_any_depth_by_their_snapshot(tmp_path):
    for job in ("0", "1", "a_0/b_1"):
        (tmp_path / job / ".hydra").mkdir(parents=True)
    (tmp_path / "2").mkdir()  # no snapshot: no job's
    (tmp_path / "x" / "rec").mkdir(parents=True)
    found = sorted(
        d.relative_to(tmp_path).as_posix() for d in snapshot_job_dirs(tmp_path)
    )
    assert found == ["0", "1", "a_0/b_1"]
    assert [d.name for d in snapshot_job_dirs(tmp_path, "rec")] == ["x"]
    # Without a snapshot folder no dir is a job's: not one named "None".
    (tmp_path / "y" / "None").mkdir(parents=True)
    assert snapshot_job_dirs(tmp_path, None) == []


def test_a_job_without_a_snapshot_names_no_overrides():
    texts, errors = job_override_texts(None)
    assert texts is None
    assert [type(e) for e in errors] == [FileNotFoundError, FileNotFoundError]
    assert all("hydra.output_subdir=null" in str(e) for e in errors)


def test_read_multirun_raises_what_load_yaml_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_multirun(tmp_path)


def test_the_names_are_what_a_sweep_writes(tmp_path):
    """A sweep's files are where the helpers say: Hydra writes the record at
    the root and a snapshot per job, and a cell mushin settles in the driver
    (`sample=` leaves it out) gets the same snapshot from mushin."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(v=float(a))

    root = tmp_path / "s"
    W().run(a=multirun([1, 2, 3]), working_dir=str(root))
    assert read_multirun(root).hydra.output_subdir == SNAPSHOT_DIR
    jobs = sorted(snapshot_job_dirs(root), key=lambda d: int(d.name))
    assert [d.name for d in jobs] == ["0", "1", "2"]
    for job in jobs:
        for name in (SNAPSHOT_CONFIG, SNAPSHOT_HYDRA, SNAPSHOT_OVERRIDES):
            assert snapshot_path(job, name).is_file(), (job, name)

    sampled = tmp_path / "t"
    with pytest.warns(UserWarning, match=r"2 cell\(s\) were not run"):
        W().run(a=multirun([1, 2, 3]), working_dir=str(sampled), sample=1, seed=0)
    for job in snapshot_job_dirs(sampled):
        for name in (SNAPSHOT_CONFIG, SNAPSHOT_HYDRA, SNAPSHOT_OVERRIDES):
            assert snapshot_path(job, name).is_file(), (job, name)
    assert len(snapshot_job_dirs(sampled)) == 3
