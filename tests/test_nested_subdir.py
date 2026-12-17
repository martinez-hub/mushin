# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A sweep whose ``hydra.sweep.subdir`` puts its cells below the sweep root
(``a_${a}/b_${b}``, or ``${hydra:job.override_dirname}`` over a value holding
``/``), end to end: the run, a reload, a resume, `show` and its siblings,
the export and the MCP server each read every cell, by its path under the
root. Before, run() raised once every cell had run (it looked for the root
in the first cell's parent), and the readers named a dir by its last part
or listed the root's direct children (`tests/test_cell_dirs.py`)."""

from __future__ import annotations

import shutil
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
from omegaconf import OmegaConf

import mushin
from mushin import MultiRunMetricsWorkflow, multirun
from mushin._sweep_io import MANIFEST_FILE, Manifest
from mushin.workflows import _sweep_root

NESTED = "hydra.sweep.subdir=a_${a}/b_${b}"
CALLS: list[tuple] = []


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b):
        CALLS.append((a, b))
        if (a, b) == (2, 3):
            raise RuntimeError("boom")
        return dict(v=float(10 * a + b))


def _run(root: Path, **kwargs) -> W:
    w = W()
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "1 run.s. failed", UserWarning)
        w.run(
            a=multirun([1, 2]),
            b=multirun([2, 3]),
            working_dir=str(root),
            overrides=[NESTED],
            on_error="nan",
            **kwargs,
        )
    return w


def _values(w) -> list:
    return [[None if v != v else v for v in row] for row in w.to_xarray()["v"].values]


EXPECTED = [[12.0, 13.0], [22.0, None]]


def test_a_nested_sweep_runs_and_names_each_cell_by_its_path(tmp_path):
    root = tmp_path / "s"
    w = _run(root)
    assert w.working_dir == root
    assert _values(w) == EXPECTED
    cells = Manifest.load_or_new(root, []).cells
    assert {k: (e["dir"], e["status"]) for k, e in cells.items()} == {
        "a=1,b=2": ("a_1/b_2", "completed"),
        "a=1,b=3": ("a_1/b_3", "completed"),
        "a=2,b=2": ("a_2/b_2", "completed"),
        "a=2,b=3": ("a_2/b_3", "failed"),
    }
    assert {f["combo"]: Path(f["working_dir"]) for f in w.failures} == {
        "a=2,b=3": root / "a_2" / "b_3"
    }


def test_a_nested_sweep_reloads(tmp_path):
    root = tmp_path / "s"
    _run(root)
    w = W()
    w.load_from_dir(str(root), metrics_filename="mushin_metrics.json")
    assert _values(w) == EXPECTED


def test_a_resume_of_a_nested_sweep_reuses_its_completed_cells(tmp_path):
    """Before, a resume ran every cell again, then said each completed
    result it had set aside might be the only copy of it."""
    root = tmp_path / "s"
    _run(root)
    CALLS.clear()
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        w = _run(root, resume=True)
    assert CALLS == [(2, 3)]  # only the failed cell runs again
    assert _values(w) == EXPECTED
    assert not [x for x in seen if "set aside" in str(x.message)]
    assert not (root / ".mushin" / "displaced").exists() or not any(
        (root / ".mushin" / "displaced").iterdir()
    )


def test_the_views_read_a_nested_sweep(tmp_path):
    root = tmp_path / "s"
    _run(root)
    shown = mushin.show(root)
    assert sorted((r["a"], r["b"], r["status"]) for r in shown.rows) == [
        (1, 2, "completed"),
        (1, 3, "completed"),
        (2, 2, "completed"),
        (2, 3, "failed"),
    ]
    p = shown.progress
    assert (p.completed, p.failed, p.finished) == (3, 1, True)
    best = mushin.best(root, "v")
    assert (best.value, best.dir) == (22.0, root / "a_2" / "b_2")

    other = tmp_path / "t"
    _run(other)
    d = mushin.diff(root, other, metrics=["v"])
    assert not d.only_in_a and not d.only_in_b

    from mushin.export import table

    assert table(root, metrics=["v"]).splitlines() == [
        "a,b,status,v",
        "1,2,completed,12.0",
        "1,3,completed,13.0",
        "2,2,completed,22.0",
        "2,3,failed,",
    ]


def test_the_mcp_server_reads_a_nested_sweep(tmp_path):
    from mushin.mcp.server import _describe_experiment, _get_failures, _load_runs

    root = tmp_path / "s"
    _run(root)
    failures = _get_failures(root)
    assert [(f["combo"], f["dir"]) for f in failures["failures"]] == [
        ("a=2,b=3", "a_2/b_3")
    ]
    assert _describe_experiment(root)["num_runs"] == 4
    # Each run is named by its own dir, not the one above it.
    assert sorted(r.working_dir for r in _load_runs(root)) == [
        str(root / a / b) for a in ("a_1", "a_2") for b in ("b_2", "b_3")
    ]


def test_the_mcp_server_serves_a_copied_nested_cell_once(tmp_path):
    """Copies of a cell are grouped by the sweep they are in, the dir
    holding its multirun.yaml: under a nested subdir a copy can sit under
    another parent than the cell's. Before, the server grouped them by
    their parents and served the cell twice."""
    from mushin.mcp.server import _describe_experiment

    root = tmp_path / "s"
    _run(root)
    shutil.copytree(root / "a_1" / "b_2", root / "a_9" / "b_2")
    with pytest.warns(UserWarning, match="more than one dir"):
        assert _describe_experiment(root)["num_runs"] == 4


class V(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=float(len(x)))


def test_a_value_holding_a_slash_under_override_dirname(tmp_path):
    """Hydra makes a dir per part of such a value, so cells sit at
    different depths: the root is found from each (`_sweep_root` climbs
    past the levels the subdir's text counts), and every reader finds each
    cell. Before, run() raised once every cell had run."""
    root = tmp_path / "s"
    w = V()
    w.run(
        x=multirun(["w", "u/v", "p/q/r"]),
        working_dir=str(root),
        overrides=["hydra.sweep.subdir=${hydra:job.override_dirname}"],
    )
    assert w.working_dir == root
    assert w.to_xarray()["v"].values.tolist() == [1.0, 3.0, 5.0]
    dirs = sorted(e["dir"] for e in Manifest.load_or_new(root, []).cells.values())
    assert dirs == ["+x=p/q/r", "+x=u/v", "+x=w"]
    again = V()
    again.load_from_dir(str(root), metrics_filename="mushin_metrics.json")
    assert again.to_xarray()["v"].values.tolist() == [1.0, 3.0, 5.0]
    assert len(mushin.show(root).rows) == 3


def test_a_cell_dir_inside_another_cells_is_warned_of(tmp_path):
    """One value a path prefix of another puts a cell's dir inside the
    other's, where no reader of the sweep looks: run() says so."""
    root = tmp_path / "s"
    w = V()
    with pytest.warns(UserWarning, match=r"inside another cell's dir.*'\+x=a/b'"):
        w.run(
            x=multirun(["a", "a/b"]),
            working_dir=str(root),
            overrides=["hydra.sweep.subdir=${hydra:job.override_dirname}"],
        )
    assert w.to_xarray()["v"].values.tolist() == [1.0, 3.0]


def _job(run: str | None, subdir: str = "a_${a}/b_${b}"):
    hydra = {"sweep": {"dir": "s", "subdir": subdir}, "job": {}}
    if run is not None:
        hydra["job"]["mushin_run_id"] = run
    return SimpleNamespace(hydra_cfg=OmegaConf.create({"hydra": hydra}))


def _record(root: Path, run: str | None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    job = {} if run is None else {"mushin_run_id": run}
    (root / "multirun.yaml").write_text(
        OmegaConf.to_yaml({"hydra": {"job": job}}), encoding="utf-8"
    )


def test_sweep_root_climbs_to_its_runs_record(tmp_path):
    root = tmp_path / "s"
    _record(root, "r1")
    # A value holding "/" puts a job deeper than its subdir's text counts
    # (`${y}`, one part, over y=a/b), so its climb starts at `a`: a record
    # there of another run (an earlier sweep into `s/a`) is passed over, as
    # is one that cannot be read.
    _record(root / "a", "r0")
    assert _sweep_root([_job("r1", "${y}")], [root / "a" / "b"]) == root
    (root / "c").mkdir()
    (root / "c" / "multirun.yaml").write_text("hydra: [", encoding="utf-8")
    assert _sweep_root([_job("r1", "${y}")], [root / "c" / "d"]) == root
    # The cells of a two-part subdir climb past their parents.
    dirs = [root / "a_1" / "b_2", root / "a_2" / "b_2"]
    assert _sweep_root([_job("r1"), _job("r1")], dirs) == root
    # A job that names no run takes the nearest record from its level.
    _record(root / "x", None)
    assert _sweep_root([_job(None, "${y}")], [root / "x" / "y"]) == root / "x"


def test_sweep_root_refuses_jobs_that_disagree_or_find_none(tmp_path):
    for root in (tmp_path / "s", tmp_path / "t"):
        _record(root, "r1")
    with pytest.raises(FileNotFoundError, match="different dirs"):
        _sweep_root(
            [_job("r1"), _job("r1")],
            [tmp_path / "s" / "a" / "b", tmp_path / "t" / "a" / "b"],
        )
    with pytest.raises(FileNotFoundError, match=r"subdir='a_\$\{a\}/b_\$\{b\}'"):
        _sweep_root([_job("r2")], [tmp_path / "s" / "a" / "b"])


def test_a_nested_sweep_s_manifest_is_written_once_per_cell(tmp_path):
    """Two cells whose dirs share their last part (``b_2``) are two
    entries, each naming its own dir; the file is the run's."""
    root = tmp_path / "s"
    _run(root)
    text = (root / MANIFEST_FILE).read_text()
    assert '"a_1/b_2"' in text and '"a_2/b_2"' in text


@pytest.mark.parametrize("launcher", ["basic", "submitit_local"])
@pytest.mark.parametrize("on_error", ["raise", "nan"])
def test_a_subdir_that_cannot_be_resolved_fails_the_launch_naming_it(
    tmp_path, monkeypatch, launcher, on_error
):
    """``hydra.sweep.subdir`` is resolved in each job's config, as Hydra
    resolves it: one reading an unset environment variable fails the launch
    under either `on_error`, with OmegaConf's error naming the subdir and
    why, before any cell's task runs. Under the basic launcher, run()'s
    check of where the jobs run raises it before the launch; under
    submitit's, which runs each job in a process of its own, where the
    variable may be set, the job raises it. The workflows guide said it was
    refused, a sentence about the ``working_dir`` that had come to follow
    the subdir's."""
    from omegaconf.errors import InterpolationResolutionError

    kwargs = {}
    if launcher != "basic":
        pytest.importorskip("submitit")
        kwargs = dict(launcher=launcher, launcher_config={"timeout_min": 1})
    monkeypatch.delenv("MUSHIN_TEST_UNSET_SUBDIR", raising=False)
    CALLS.clear()
    with pytest.raises(InterpolationResolutionError) as err:
        W().run(
            a=multirun([1, 2]),
            b=multirun([3]),
            working_dir=tmp_path / "s",
            on_error=on_error,
            overrides=["hydra.sweep.subdir=a_${a}_${oc.env:MUSHIN_TEST_UNSET_SUBDIR}"],
            **kwargs,
        )
    assert "full_key: hydra.sweep.subdir" in str(err.value)
    assert "MUSHIN_TEST_UNSET_SUBDIR" in str(err.value)
    assert CALLS == []
