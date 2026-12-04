# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A sweep's cell dirs at any depth (`mushin._sweep_io.cell_dirs`), each
named by its path under the sweep root (`cell_name`). A nested
``hydra.sweep.subdir`` (``a_${a}/b_${b}``, or ``${hydra:job.override_dirname}``
over a value holding ``/``) puts cells below the root, where cells of
different parents can share their last part. Before, the readers listed the
root's direct children (`show`, a resume's manifest, the set-aside entries,
the launch checks) and named a dir by its last part (the manifest), so a
nested sweep showed no cells, a resume ran every cell again, and two cells
were named by one dir. These tests build such trees by hand."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest
from hypothesis import given
from hypothesis import strategies as st

import mushin
from mushin import MultiRunMetricsWorkflow, multirun
from mushin._resume import STATUS_FILE, write_cell_status
from mushin._sweep_io import (
    MANIFEST_FILE,
    Manifest,
    cell_dirs,
    cell_name,
    cell_sort_key,
    combo_key,
    manifest_entry_of,
    set_aside,
    snapshot_job_dirs,
    unclaimed_displaced,
    write_metrics_sidecar,
)


def _names(root: Path, dirs) -> list[str]:
    return [cell_name(root, d) for d in dirs]


def _record(
    d: Path, combo: dict, *, status="completed", run_id=None, num=None, metrics=None
):
    d.mkdir(parents=True, exist_ok=True)
    write_cell_status(
        d,
        status=status,
        combo=combo,
        attempt=1,
        job_num=num,
        choices=None if num is None else {},
        run_id=run_id,
        metrics=metrics,
    )


def test_cell_dirs_finds_cells_at_any_depth(tmp_path):
    root = tmp_path
    (root / "0" / ".hydra").mkdir(parents=True)
    _record(root / "1", {"a": 1})  # a record, no snapshot
    for parent in ("a_1", "a_2"):  # one last part under two parents
        (root / parent / "b_2" / ".hydra").mkdir(parents=True)
    (root / "deep" / "x" / "y" / "z" / ".hydra").mkdir(parents=True)
    (root / "empty").mkdir()  # a direct child holding nothing
    (root / "noise" / "logs").mkdir(parents=True)  # nothing below either
    # Inside a cell: its job's output (a Hydra app the task ran), no cell.
    (root / "0" / "outputs" / "run" / ".hydra").mkdir(parents=True)
    # The resume's store and the launch files: no cells.
    _record(root / ".mushin" / "displaced" / "e-0", {"a": 9})
    (root / "mushin_jobs").mkdir()
    (root / "multirun.yaml").write_text("{}")

    found = _names(root, cell_dirs(root))
    assert found == [
        "0",
        "1",
        "a_1",
        "a_1/b_2",
        "a_2",
        "a_2/b_2",
        "deep",
        "deep/x/y/z",
        "empty",
        "noise",
    ]
    assert _names(root, snapshot_job_dirs(root)) == [
        "0",
        "a_1/b_2",
        "a_2/b_2",
        "deep/x/y/z",
    ]


def test_a_cell_is_found_by_its_own_snapshot_folder(tmp_path):
    (tmp_path / "x" / "rec").mkdir(parents=True)
    (tmp_path / "y" / "z" / "rec").mkdir(parents=True)
    (tmp_path / "w" / "v" / ".hydra").mkdir(parents=True)
    assert _names(tmp_path, snapshot_job_dirs(tmp_path, "rec")) == ["x", "y/z"]
    # With no snapshot folder, only records (none here) and direct children.
    assert _names(tmp_path, cell_dirs(tmp_path, None)) == ["w", "x", "y"]


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_a_symlinked_dir_is_read_where_it_stands_but_not_walked(tmp_path):
    """A symlink to a cell's dir is a cell (its reader checks where it
    leads, as the MCP server's --root does); one to a dir of cells is not
    walked into, so no walk leaves the root or loops."""
    root, elsewhere = tmp_path / "s", tmp_path / "elsewhere"
    root.mkdir()
    (elsewhere / "cell" / ".hydra").mkdir(parents=True)
    (elsewhere / "tree" / "c" / ".hydra").mkdir(parents=True)
    (root / "mid").mkdir()
    os.symlink(elsewhere / "cell", root / "mid" / "linked")
    os.symlink(elsewhere / "tree", root / "tree")
    os.symlink(root, root / "mid" / "loop")
    assert _names(root, cell_dirs(root)) == ["mid", "mid/linked", "tree"]


def test_a_root_that_cannot_be_listed_raises(tmp_path):
    with pytest.raises(OSError):
        cell_dirs(tmp_path / "gone")


@pytest.mark.parametrize(
    ("names", "ordered"),
    [
        pytest.param(["10", "2", "1"], ["1", "2", "10"], id="numbers"),
        pytest.param(["00", "0"], ["0", "00"], id="padded"),
        pytest.param(["b", "10", "a"], ["10", "a", "b"], id="numbers-first"),
        pytest.param(
            ["a_1/b_10", "a_1/b_2", "a_10/b_1", "a_1"],
            ["a_1", "a_1/b_10", "a_1/b_2", "a_10/b_1"],
            id="parts",
        ),
        pytest.param(["2/10", "2/9", "10/1"], ["2/9", "2/10", "10/1"], id="nums"),
        # Not ASCII digits: no int() of it (which "²" would fail).
        pytest.param(["²", "1"], ["1", "²"], id="superscript"),
    ],
)
def test_cell_sort_key_orders_by_part(names, ordered):
    assert sorted(names, key=cell_sort_key) == ordered


@given(
    parts=st.lists(
        st.text(st.characters(blacklist_characters="/\\\0"), min_size=1),
        min_size=1,
        max_size=4,
    )
)
def test_cell_sort_key_takes_any_name(parts):
    """Any dir name sorts, numbers or not: never an error for a name."""
    cell_sort_key("/".join(parts))


def test_cell_name_is_the_path_under_the_root(tmp_path, monkeypatch):
    root = tmp_path / "s"
    assert cell_name(root, root / "3") == "3"
    assert cell_name(root, root / "a_1" / "b_2") == "a_1/b_2"
    # A relative root and an absolute dir, or the other way round.
    monkeypatch.chdir(tmp_path)
    assert cell_name(Path("s"), root / "a" / "b") == "a/b"
    assert cell_name(root, Path("s") / "a") == "a"
    # Not under the root: its last part.
    assert cell_name(root, tmp_path / "other" / "7") == "7"


@pytest.mark.skipif(sys.platform == "win32", reason="symlinks need privileges")
def test_cell_name_through_a_symlinked_root(tmp_path):
    (tmp_path / "real" / "a" / "b").mkdir(parents=True)
    os.symlink(tmp_path / "real", tmp_path / "link")
    assert cell_name(tmp_path / "link", tmp_path / "real" / "a" / "b") == "a/b"


def test_a_resume_reads_nested_cells_by_their_own_names(tmp_path):
    """`Manifest.from_cell_status`, what a resume reuses cells by, reads
    records at any depth and names each cell's dir by its path: two cells
    in dirs of one last part (``b_2``) are two dirs. Before, it read the
    root's direct children, found no cell, and a resume ran them all."""
    root = tmp_path
    _record(root / "a_1" / "b_2", {"a": 1, "b": 2})
    _record(root / "a_2" / "b_2", {"a": 2, "b": 2})
    _record(root / "a_2" / "b_3", {"a": 2, "b": 3}, status="failed")
    m = Manifest.from_cell_status(root, ["a", "b"])
    assert m.cells == {
        combo_key({"a": 1, "b": 2}): {"dir": "a_1/b_2", "status": "completed"},
        combo_key({"a": 2, "b": 2}): {"dir": "a_2/b_2", "status": "completed"},
        combo_key({"a": 2, "b": 3}): {"dir": "a_2/b_3", "status": "failed"},
    }
    m.save()
    loaded = Manifest.load_or_new(root, [])
    for parent in ("a_1", "a_2"):
        key, _ = manifest_entry_of(loaded, root / parent / "b_2")
        assert key == combo_key({"a": int(parent[-1]), "b": 2})


def test_a_manifest_naming_a_dir_by_its_last_part_names_no_nested_dir(tmp_path):
    """An entry names a dir by its path under the root; ``b_2`` is not the
    dir ``a_1/b_2``, and so it names neither of two such dirs."""
    m = Manifest(tmp_path, ["a", "b"])
    m.mark({"a": 1, "b": 2}, dir="b_2", status="failed")
    assert manifest_entry_of(m, tmp_path / "a_1" / "b_2") is None
    assert manifest_entry_of(m, tmp_path / "b_2") is not None


def test_a_set_aside_cell_recorded_again_in_a_nested_dir_is_claimed(tmp_path):
    """An entry a resume set aside is let go once its cell is recorded
    completed, with its result, in a cell dir again: one at any depth.
    Before, a nested dir's record was not read, so every entry stayed, and
    `show` said each might be its cell's only result."""
    root = tmp_path
    combo = {"a": 1, "b": 2}
    cell = root / "a_1" / "b_2"
    cell.mkdir(parents=True)
    # The record names the metrics file it wrote (`metrics_not_recorded`).
    _record(cell, combo, metrics=write_metrics_sidecar(cell, {"v": 1.0}))
    set_aside(root, combo_key(combo), "a_1/b_2")
    assert unclaimed_displaced(root) == {}


class _W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b):
        return dict(v=float(10 * a + b))


def _nest(root: Path, subdir: str, where) -> None:
    """Move a depth-1 sweep's cell dirs to the nested dirs ``where(cfg)``
    gives (its swept values), as a sweep with ``hydra.sweep.subdir=subdir``
    lays them out, rewriting multirun.yaml's subdir and the manifest's dirs
    to match: a nested sweep's tree, from a run of depth 1."""
    from mushin._resume import read_cell_status

    moved = {}
    for d in sorted(p for p in root.iterdir() if p.name.isdigit()):
        combo = read_cell_status(d)["combo"]
        target = root / where(combo)
        target.parent.mkdir(parents=True, exist_ok=True)
        d.rename(target)
        moved[d.name] = cell_name(root, target)
    path = root / "multirun.yaml"
    text = path.read_text()
    assert "subdir: ${hydra.job.num}" in text
    path.write_text(text.replace("subdir: ${hydra.job.num}", f"subdir: {subdir}"))
    manifest = json.loads((root / MANIFEST_FILE).read_text())
    for entry in manifest["cells"].values():
        entry["dir"] = moved[entry["dir"]]
    (root / MANIFEST_FILE).write_text(json.dumps(manifest))


def test_show_lists_the_cells_of_a_nested_sweep(tmp_path):
    """Before, `show` listed the root's direct children: "(no cells found)"."""
    root = tmp_path / "s"
    _W().run(a=multirun([1, 2]), b=multirun([2, 3]), working_dir=str(root))
    _nest(root, "a_${a}/b_${b}", lambda c: f"a_{c['a']}/b_{c['b']}")
    shown = mushin.show(root)
    assert sorted((r["a"], r["b"], r["v"], r["status"]) for r in shown.rows) == [
        (1, 2, 12.0, "completed"),
        (1, 3, 13.0, "completed"),
        (2, 2, 22.0, "completed"),
        (2, 3, 23.0, "completed"),
    ]
    assert shown.progress.completed == 4
    best = mushin.best(root, "v")
    assert (best.value, best.dir) == (23.0, root / "a_2" / "b_3")


def test_reload_reads_no_cell_from_a_snapshot_inside_a_cell(tmp_path):
    """A Hydra app a task runs inside its cell dir leaves a snapshot there,
    which is the app's, not a cell of the sweep: neither a reload nor
    `show` reads it. Before, a reload's glob of ``**/.hydra`` took it for
    one more job dir of the cell."""
    import shutil

    root = tmp_path / "s"
    _W().run(a=multirun([1, 2]), b=multirun([2]), working_dir=str(root))
    inner = root / "0" / "outputs" / "app"
    inner.mkdir(parents=True)
    shutil.copytree(root / "0" / ".hydra", inner / ".hydra")
    w = _W()
    w.load_from_dir(str(root), metrics_filename="mushin_metrics.json")
    assert [cell_name(root, d) for d in w.multirun_working_dirs] == ["0", "1"]
    assert w.to_xarray()["v"].values.tolist() == [[12.0], [22.0]]
    assert len(mushin.show(root).rows) == 2


def test_the_status_file_name_is_the_records(tmp_path):
    """`cell_dirs` finds a record by the name the runner writes it under."""
    d = tmp_path / "x" / "y"
    _record(d, {"a": 1})
    assert (d / STATUS_FILE).is_file()
    assert _names(tmp_path, cell_dirs(tmp_path)) == ["x", "x/y"]
