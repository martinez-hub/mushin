# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Two cells of one sweep never share a dir, and every cell's dir lies
strictly below the sweep's. Each cell's job writes Hydra's snapshot, its
records and its results in its dir, where every reader (a reload, a resume,
`show`) finds it, so cells sharing one wrote over one another's and a cell
in the sweep's own dir, or outside it, was found by none.

run() reads where each job will run once Hydra has composed the sweep's
config (`mushin._hydra.job_dirs`) and refuses such a layout before any job
runs (`_refuse_cells_sharing_a_dir`); where it cannot tell (another sweeper,
a subdir naming the scheduler's job id), each job claims its dir for its run
and the second job of a run there fails its cell (`_claim_cell_dir`).

Before, a subdir leaving a swept key out (Hydra's
``hydra.job.config.override_dirname.exclude_keys``), two values naming one
path (``data`` and ``data/``), or a fixed value holding ``..`` ran every
cell and kept one per dir on disk, saying nothing; ``a/..`` ran a cell in
the sweep's own dir; and ``..`` in a cell's dir left the manifest naming a
dir no reader finds, and run() raised once every cell had run."""

from __future__ import annotations

import json
import os
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from omegaconf import OmegaConf

import mushin
from mushin import MultiRunMetricsWorkflow, multirun
from mushin._sweep_io import Manifest

BY_OVERRIDES = "hydra.sweep.subdir=${hydra:job.override_dirname}"
CALLS: list[tuple] = []
ROOTS: list[Path] = []


class LrSeed(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, seed):
        CALLS.append((lr, seed))
        return dict(v=float(lr) + seed)


class X(MultiRunMetricsWorkflow):
    """Takes a path-like swept value; records the sweep root its runner
    reads (`_cell_sweep_root`, which its budget and cache use)."""

    @staticmethod
    def task(x):
        from mushin.workflows import _cell_sweep_root

        CALLS.append((x,))
        ROOTS.append(_cell_sweep_root())
        return dict(v=float(len(x)))


@pytest.fixture(autouse=True)
def _cleared():
    CALLS.clear()
    ROOTS.clear()
    yield
    CALLS.clear()
    ROOTS.clear()


def _manifest_dirs(root: Path) -> list[str]:
    return sorted(e["dir"] for e in Manifest.load_or_new(root, []).cells.values())


#: The fields of a job's hydra.yaml that say where, and in which run and
#: place of its sweep, the job ran, not which cell it ran: they differ
#: between a sweep and one that ran the cell alone.
_WHERE_FIELDS = (
    ("sweep", "dir"),
    ("runtime", "output_dir"),
    ("job", "id"),
    ("job", "num"),
    ("job", "mushin_run_id"),
    ("overrides", "hydra"),
)


def _hydra_yaml(cell: Path) -> dict:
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
        del node[key]
    folder = cell / ".hydra"
    return (
        (folder / "config.yaml").read_bytes(),
        (folder / "overrides.yaml").read_bytes(),
        hydra,
    )


# --- refused before the launch --------------------------------------------------


def test_a_subdir_leaving_a_swept_key_out_is_refused_before_any_cell_runs(tmp_path):
    """Hydra's override_dirname with ``exclude_keys=[seed]`` gives each seed
    of an lr one dir: refused, naming the cells of each dir, before any job
    runs or the sweep's dir is made. Before, every cell ran, each dir kept
    the last seed's files, `show` called 6 cells done with 2 rows and a
    reload filled the rest with NaN."""
    root = tmp_path / "s"
    with pytest.raises(ValueError, match="share the dir") as err:
        LrSeed().run(
            lr=multirun([0.1, 0.2]),
            seed=multirun([0, 1, 2]),
            working_dir=str(root),
            overrides=[
                "hydra.sweep.subdir=${hydra.job.override_dirname}",
                "hydra.job.config.override_dirname.exclude_keys=[seed]",
            ],
        )
    message = str(err.value)
    assert (
        "the cells '+lr=0.1 +seed=0', '+lr=0.1 +seed=1' and '+lr=0.1 +seed=2' "
        "share the dir '+lr=0.1'"
    ) in message
    assert "share the dir '+lr=0.2'" in message
    assert "exclude_keys" in message
    assert CALLS == []
    assert not root.exists()


@pytest.mark.parametrize(
    ("values", "shared"),
    [
        pytest.param(["data", "data/"], "+x=data", id="trailing-slash"),
        pytest.param(["a/b", "a//b"], os.path.join("+x=a", "b"), id="doubled-slash"),
        pytest.param(["a", "a/b/.."], "+x=a", id="dotdot-back"),
    ],
)
def test_two_values_naming_one_path_are_refused(tmp_path, values, shared):
    """Dirs are compared as the file system resolves them, not as Hydra
    writes them; the message names the dir by its path below the sweep's,
    in the platform's spelling."""
    with pytest.raises(ValueError, match="share the dir") as err:
        X().run(
            x=multirun(values),
            working_dir=str(tmp_path / "s"),
            overrides=[BY_OVERRIDES],
        )
    assert f"share the dir {shared!r}" in str(err.value)
    assert CALLS == []


def test_a_fixed_value_holding_dotdot_gives_every_cell_one_dir(tmp_path):
    """``root=../../data`` climbs out of each cell's own dir to one shared
    by all (``data'``: Hydra quotes the value). Before, every cell ran there and run() then raised
    FileNotFoundError, its compute spent."""

    class Data(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, root):
            CALLS.append((lr, root))
            return dict(v=float(lr))

    with pytest.raises(ValueError, match='share the dir "data\'"'):
        Data().run(
            lr=multirun([0.1, 0.2]),
            root="../../data",
            working_dir=str(tmp_path / "s"),
            overrides=[BY_OVERRIDES],
        )
    assert CALLS == []


@pytest.mark.parametrize(
    ("values", "where"),
    [
        pytest.param(["a/..", "b"], "runs in the sweep's own dir", id="own"),
        pytest.param(["../../../out", "b"], "outside it", id="outside"),
    ],
)
def test_a_cell_dir_not_below_the_sweep_s_is_refused(tmp_path, values, where):
    """A cell in the sweep's own dir writes its records beside the run's;
    one outside it is found by no reader. Before, ``a/..`` ran its cell in
    the sweep's own dir."""
    with pytest.raises(ValueError, match="the cell") as err:
        X().run(
            x=multirun(values),
            working_dir=str(tmp_path / "s"),
            overrides=[BY_OVERRIDES],
        )
    assert where in str(err.value)
    assert CALLS == []


def test_a_subdir_the_config_itself_sets_is_checked(tmp_path):
    """The check reads the config Hydra composes, so a subdir set by the
    task config's own ``hydra`` node is read as one given by an override."""
    config = OmegaConf.create(
        {"x": 1, "seed": 0, "hydra": {"sweep": {"subdir": "x_${x}"}}}
    )

    class Seeded(MultiRunMetricsWorkflow):
        @staticmethod
        def task(x, seed):
            CALLS.append((x, seed))
            return dict(v=float(seed))

    with pytest.raises(ValueError, match="share the dir 'x_1'"):
        Seeded(config).run(seed=multirun([0, 1]), working_dir=str(tmp_path / "s"))
    assert CALLS == []


def _folds(where: Path) -> bool:
    """Whether the file system at ``where`` ignores case, told apart from
    `_folds_case`."""
    (where / "Probe").write_text("")
    try:
        return (where / "probe").exists()
    finally:
        (where / "Probe").unlink()


def test_dirs_differing_in_case_share_one_where_the_file_system_ignores_case(
    tmp_path,
):
    """``A`` and ``a`` are one dir on a file system that ignores case
    (macOS's and Windows' by default): refused there, two cells elsewhere."""
    root = tmp_path / "s"
    sweep = dict(
        x=multirun(["A", "a"]), working_dir=str(root), overrides=[BY_OVERRIDES]
    )
    if _folds(tmp_path):
        with pytest.raises(ValueError, match=r"share the dir '\+x=A'"):
            X().run(**sweep)
        assert CALLS == []
    else:
        X().run(**sweep)
        assert _manifest_dirs(root) == ["+x=A", "+x=a"]


def test_dirs_differing_in_case_are_compared_folded_where_told_so(
    tmp_path, monkeypatch
):
    """Where `_folds_case` says the file system ignores case, ``A`` and
    ``a`` are refused, whatever the file system the test runs on."""
    import mushin.workflows as workflows

    asked = []
    monkeypatch.setattr(
        workflows, "_folds_case", lambda where: asked.append(where) or True
    )
    root = tmp_path / "s"
    with pytest.raises(ValueError, match=r"share the dir '\+x=A'"):
        X().run(x=multirun(["A", "a"]), working_dir=str(root), overrides=[BY_OVERRIDES])
    assert asked == [str(root)]
    assert CALLS == []


def test_folds_case_tells_the_file_system_and_leaves_nothing(tmp_path):
    """Told by a file of its own in the nearest dir that exists, removed at
    once, the dirs on the way to ``where`` not made."""
    from mushin.workflows import _folds_case

    folds = _folds(tmp_path)
    assert _folds_case(str(tmp_path)) is folds
    assert _folds_case(str(tmp_path / "missing" / "deeper")) is folds
    assert list(tmp_path.iterdir()) == []


# --- run: `..` folded away ------------------------------------------------------


def test_a_value_holding_dotdot_below_the_root_runs_named_by_its_dir(tmp_path):
    """``a/b/..`` puts its cell in ``+x=a``, one level down: the manifest
    names that dir, a reload and `show` find the cell, and its runner reads
    the sweep's root. Before, the manifest named ``+x=a/b/..``, and the
    runner climbed three levels from its dir, past the root."""
    root = tmp_path / "s"
    w = X()
    w.run(x=multirun(["a/b/..", "c"]), working_dir=str(root), overrides=[BY_OVERRIDES])
    assert w.working_dir == root
    assert w.to_xarray()["v"].values.tolist() == [6.0, 1.0]
    assert _manifest_dirs(root) == ["+x=a", "+x=c"]
    assert ROOTS == [root, root]
    again = X()
    again.load_from_dir(str(root), metrics_filename="mushin_metrics.json")
    assert again.to_xarray()["v"].values.tolist() == [6.0, 1.0]
    assert len(mushin.show(root).rows) == 2


def test_a_nested_subdir_whose_value_climbs_back_finds_its_root(tmp_path):
    """``a_${a}/${b}`` with ``b=../c`` puts that cell one level down, not
    two: the run finds its root from each cell. Before, run() climbed from
    two levels up, past the root, and raised once every cell had run."""

    class AB(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a, b):
            CALLS.append((a, b))
            return dict(v=float(len(b)))

    root = tmp_path / "s"
    w = AB()
    w.run(
        a=1,
        b=multirun(["../c", "d"]),
        working_dir=str(root),
        overrides=["hydra.sweep.subdir=a_${a}/${b}"],
    )
    assert w.working_dir == root
    assert w.to_xarray()["v"].values.ravel().tolist() == [4.0, 1.0]
    assert _manifest_dirs(root) == ["a_1/d", "c"]


def test_the_dirs_read_before_the_launch_are_where_the_jobs_run(tmp_path, monkeypatch):
    """`job_dirs` predicts each job's dir as Hydra makes it, for a subdir
    that is not Hydra's default; for the default, nothing is composed."""
    import mushin.workflows as workflows

    seen = []
    check = workflows._refuse_cells_sharing_a_dir

    def recording(dirs):
        seen.append(dirs)
        check(dirs)

    monkeypatch.setattr(workflows, "_refuse_cells_sharing_a_dir", recording)
    root = tmp_path / "s"
    w = LrSeed()
    w.run(
        lr=multirun([0.1, 0.2]),
        seed=multirun([0, 1]),
        working_dir=str(root),
        overrides=["hydra.sweep.subdir=lr_${lr}/${hydra.job.num}_${seed}"],
    )
    (dirs,) = seen
    assert dirs.root == str(root)
    assert [d for _, d in dirs.jobs] == [
        os.path.abspath(d) for d in w.multirun_working_dirs
    ]
    assert [os.path.relpath(d, root) for _, d in dirs.jobs] == [
        os.path.join("lr_0.1", "0_0"),
        os.path.join("lr_0.1", "1_1"),
        os.path.join("lr_0.2", "2_0"),
        os.path.join("lr_0.2", "3_1"),
    ]
    assert [o for o, _ in dirs.jobs] == [
        ["+lr=0.1", "+seed=0"],
        ["+lr=0.1", "+seed=1"],
        ["+lr=0.2", "+seed=0"],
        ["+lr=0.2", "+seed=1"],
    ]
    seen.clear()
    LrSeed().run(lr=multirun([0.1, 0.2]), seed=0, working_dir=str(tmp_path / "t"))
    assert seen == []


def test_reading_where_the_jobs_run_leaves_the_sweep_s_config_as_it_was(
    tmp_path, monkeypatch
):
    """The config Hydra composed for the sweep is read through a copy:
    installing it as the HydraConfig makes its ``hydra`` node read-only,
    and Hydra 1.4's multirun writes ``hydra.mode`` into it after, so every
    sweep with a subdir of its own failed there."""
    import mushin._hydra as hydra_internals

    flags = []
    real = hydra_internals.job_dirs

    def reading(hydra, cfg):
        try:
            return real(hydra, cfg)
        finally:
            flags.append(OmegaConf.is_readonly(cfg.hydra))

    monkeypatch.setattr(hydra_internals, "job_dirs", reading)
    w = X()
    w.run(
        x=multirun(["a", "b"]),
        working_dir=str(tmp_path / "s"),
        overrides=[BY_OVERRIDES],
    )
    assert flags == [False]
    assert w.to_xarray()["v"].values.tolist() == [1.0, 1.0]


# --- the claim: where the layout is not known before the launch -----------------


def test_a_cell_dir_is_claimed_per_run_and_job(tmp_path):
    """The first job of a run takes the dir; it again (a requeue, another
    task of its job) may run there; another job of the run may not, and is
    told whose cell holds it; a later run (a resume) takes it over,
    removing the earlier run's claim."""
    from mushin.workflows import _claim_cell_dir

    cell = tmp_path / "cell"
    cell.mkdir()
    assert _claim_cell_dir(cell, "r1", 0, ["+lr=0.1"]) is None
    claim = cell / ".mushin_claim.r1"
    assert json.loads(claim.read_text()) == {
        "num": 0,
        "overrides": ["+lr=0.1"],
        "snapshot": {},
    }
    assert _claim_cell_dir(cell, "r1", 0, ["+lr=0.1"]) is None
    refused = _claim_cell_dir(cell, "r1", 1, ["+lr=0.2"])
    assert refused is not None
    assert "job 1 (+lr=0.2)" in refused and "job 0 (+lr=0.1)" in refused
    assert repr(str(cell)) in refused and "claimed first" in refused
    assert _claim_cell_dir(cell, "r2", 1, ["+lr=0.2"]) is None
    assert sorted(p.name for p in cell.iterdir()) == [".mushin_claim.r2"]


def test_a_claim_that_cannot_be_read_is_another_job_s(tmp_path, monkeypatch):
    """One left unwritten by a job that died between its create and its
    write, read again for a while first."""
    import mushin.workflows as workflows
    from mushin.workflows import _claim_cell_dir

    monkeypatch.setattr(workflows, "_CLAIM_READS", 2)
    cell = tmp_path / "cell"
    cell.mkdir()
    (cell / ".mushin_claim.r1").write_text('{"num": 0')  # its creator died
    refused = _claim_cell_dir(cell, "r1", 0, ["+lr=0.1"])
    assert refused is not None and "cannot be read" in refused


def test_the_sweep_s_own_dir_is_no_cell_s(tmp_path):
    """A job in the dir whose multirun.yaml names its run runs in the
    sweep's own dir; a multirun.yaml of another run (an earlier sweep into
    what is now a cell's dir) does not stop it."""
    from mushin.workflows import _claim_cell_dir

    cell = tmp_path / "cell"
    cell.mkdir()
    record = cell / "multirun.yaml"
    record.write_text(OmegaConf.to_yaml({"hydra": {"job": {"mushin_run_id": "r1"}}}))
    refused = _claim_cell_dir(cell, "r1", 0, ["+x=a/.."])
    assert refused is not None and "the sweep's own dir" in refused
    assert not (cell / ".mushin_claim.r1").exists()
    assert _claim_cell_dir(cell, "r2", 0, ["+x=a/.."]) is None


def _hydra_writes(cell: Path, texts: dict[str, str]) -> None:
    """Write ``texts`` into ``cell`` as Hydra's ``run_job`` writes a job's
    snapshot there, before the job's task (so before its claim) runs."""
    for name, text in texts.items():
        (cell / name).parent.mkdir(parents=True, exist_ok=True)
        (cell / name).write_text(text, encoding="utf-8")


def _snapshot_texts(lr: float) -> dict[str, str]:
    return {
        os.path.join(".hydra", "config.yaml"): f"lr: {lr}\n",
        os.path.join(".hydra", "hydra.yaml"): f"hydra:\n  job:\n    id: '{lr}'\n",
        os.path.join(".hydra", "overrides.yaml"): f"- +lr={lr}\n",
    }


def _on_disk(cell: Path, texts: dict[str, str]) -> dict[str, str]:
    return {name: (cell / name).read_text(encoding="utf-8") for name in texts}


@pytest.mark.parametrize("order", ["claimed-then-written", "written-then-claimed"])
def test_the_snapshot_in_a_claimed_dir_is_its_holder_s(tmp_path, order):
    """Hydra writes each job's snapshot into its dir before the job's
    task runs: the second job's over the first's, whether before or after
    the first claims the dir. The claim holds its job's snapshot; the job
    that holds the dir writes it again once it has claimed it, and the job
    refused writes it back before it returns, so in either order the dir
    holds the holder's snapshot whole, and no file of the writes is left.

    Regression: the dir kept the snapshot of the cell refused it, so
    ``overrides.yaml`` named a cell whose records were not there."""
    from mushin.workflows import _claim_cell_dir

    cell = tmp_path / "cell"
    cell.mkdir()
    first, second = _snapshot_texts(0.1), _snapshot_texts(0.2)
    _hydra_writes(cell, first)
    if order == "written-then-claimed":
        _hydra_writes(cell, second)
    assert _claim_cell_dir(cell, "r1", 0, ["+lr=0.1"], first) is None
    assert _on_disk(cell, first) == first
    claim = json.loads((cell / ".mushin_claim.r1").read_text())
    assert claim["snapshot"] == first
    if order == "claimed-then-written":
        _hydra_writes(cell, second)
    assert _claim_cell_dir(cell, "r1", 1, ["+lr=0.2"], second) is not None
    assert _on_disk(cell, first) == first
    assert sorted(p.name for p in (cell / ".hydra").iterdir()) == [
        "config.yaml",
        "hydra.yaml",
        "overrides.yaml",
    ]


def test_a_job_refused_the_sweep_s_own_dir_takes_its_snapshot_out(tmp_path):
    """The snapshot a job refused the sweep's own dir wrote there is
    removed, and its folder with it once empty: nothing of the cell is left
    beside the sweep's multirun.yaml, where a reader would take ``.hydra``
    for a cell's dir. A file another job wrote since stays."""
    from mushin.workflows import _claim_cell_dir

    root = tmp_path / "s"
    root.mkdir()
    (root / "multirun.yaml").write_text(
        OmegaConf.to_yaml({"hydra": {"job": {"mushin_run_id": "r1"}}})
    )
    first = _snapshot_texts(0.1)
    _hydra_writes(root, first)
    assert _claim_cell_dir(root, "r1", 0, ["+x=a/.."], first) is not None
    assert sorted(p.name for p in root.iterdir()) == ["multirun.yaml"]
    _hydra_writes(root, first)
    other = {os.path.join(".hydra", "config.yaml"): "lr: 0.2\n"}
    _hydra_writes(root, other)
    assert _claim_cell_dir(root, "r1", 0, ["+x=a/.."], first) is not None
    assert _on_disk(root, other) == other
    assert sorted(p.name for p in (root / ".hydra").iterdir()) == ["config.yaml"]


def test_a_dir_that_takes_no_claim_runs_its_cell(tmp_path):
    from mushin.workflows import _claim_cell_dir

    assert _claim_cell_dir(tmp_path / "missing", "r1", 0, []) is None


@pytest.mark.parametrize("on_error", ["nan", "raise"])
def test_the_second_cell_of_a_run_in_a_claimed_dir_fails(
    tmp_path, monkeypatch, on_error
):
    """With the check before the launch passed over (as for a layout it
    cannot read), the first cell of each dir runs and the others fail,
    saying why, and record nothing there: the first cell's record and
    result stay its own."""
    import mushin.workflows as workflows
    from mushin._resume import read_cell_status

    monkeypatch.setattr(workflows, "_refuse_cells_sharing_a_dir", lambda dirs: None)
    root = tmp_path / "s"
    sweep = dict(
        lr=multirun([0.1, 0.2]),
        seed=multirun([0, 1]),
        working_dir=str(root),
        on_error=on_error,
        overrides=[
            "hydra.sweep.subdir=${hydra.job.override_dirname}",
            "hydra.job.config.override_dirname.exclude_keys=[seed]",
        ],
    )
    w = LrSeed()
    if on_error == "raise":
        with pytest.raises(RuntimeError, match="claimed first"):
            w.run(**sweep)
    else:
        with pytest.warns(UserWarning, match="2 run"):
            w.run(**sweep)
        v = w.to_xarray()["v"].values
        assert v[0, 0] == 0.1 and v[1, 0] == 0.2
        assert np.isnan(v[0, 1]) and np.isnan(v[1, 1])
        assert [f["combo"] for f in w.failures] == ["lr=0.1,seed=1", "lr=0.2,seed=1"]
        assert all("claimed first" in f["exception"] for f in w.failures)
    assert CALLS[:1] == [(0.1, 0)]
    record = read_cell_status(root / "+lr=0.1")
    assert record["status"] == "completed"
    assert record["combo"] == {"lr": 0.1, "seed": 0}
    assert json.loads((root / "+lr=0.1" / "mushin_metrics.json").read_text()) == {
        "v": 0.1
    }
    # Each dir's snapshot is its cell's, as a sweep of that cell alone
    # writes it: not that of the cell refused the dir, which Hydra wrote
    # over it before that cell's job found the dir claimed.
    held = {0.1: 0} if on_error == "raise" else {0.1: 0, 0.2: 2}
    for lr, num in held.items():
        alone = tmp_path / f"alone_{lr}"
        LrSeed().run(
            lr=multirun([lr]),
            seed=0,
            working_dir=str(alone),
            overrides=sweep["overrides"],
        )
        cell = f"+lr={lr}"
        assert _snapshot(root / cell) == _snapshot(alone / cell)
        assert _hydra_yaml(root / cell)["job"]["num"] == num


def test_every_reader_lists_a_cell_failed_in_a_claimed_dir_as_the_run_did(
    tmp_path, monkeypatch
):
    """The cells the run failed for finding their dir claimed hold no dir of
    their own: only the run's manifest says they failed, in the dir another
    cell holds. A reload lists each failed with the run's error and dir, as
    the run did, and `show`, the export, `diff` and the MCP server's
    `get_failures` list a failed row of it (no traceback: the dir's files
    are the other cell's).

    Regression: `show`, the export and `diff` listed no row of them (while
    `show`'s progress line counted them failed), and a reload counted them
    not run, in no dir."""
    import mushin.workflows as workflows
    from mushin import export
    from mushin.mcp.server import _get_failures

    monkeypatch.setattr(workflows, "_refuse_cells_sharing_a_dir", lambda dirs: None)
    root = tmp_path / "s"
    w = LrSeed()
    with pytest.warns(UserWarning, match="2 run"):
        w.run(
            lr=multirun([0.1, 0.2]),
            seed=multirun([0, 1]),
            working_dir=str(root),
            on_error="nan",
            overrides=[
                "hydra.sweep.subdir=${hydra.job.override_dirname}",
                "hydra.job.config.override_dirname.exclude_keys=[seed]",
            ],
        )
    ran = [(f["combo"], f["exception"], f["working_dir"]) for f in w.failures]
    assert [c for c, _, _ in ran] == ["lr=0.1,seed=1", "lr=0.2,seed=1"]
    back = LrSeed().load_from_dir(root, "mushin_metrics.json")
    assert [
        (f["combo"], f["exception"], f["working_dir"]) for f in back.failures
    ] == ran
    assert back.skipped == []
    assert (
        back.to_xarray().attrs["mushin_failures"]
        == w.to_xarray().attrs["mushin_failures"]
    )

    shown = mushin.show(root)
    assert [(r["lr"], r["seed"], r["status"]) for r in shown.rows] == [
        (0.1, 0, "completed"),
        (0.1, 1, "failed"),
        (0.2, 0, "completed"),
        (0.2, 1, "failed"),
    ]
    rows = [line.split(",")[:3] for line in export.table(root).splitlines()[1:]]
    assert rows == [
        ["0.1", "0", "completed"],
        ["0.1", "1", "failed"],
        ["0.2", "0", "completed"],
        ["0.2", "1", "failed"],
    ]
    assert [(r["lr"], r["seed"]) for r in mushin.diff(root, root).rows] == [
        (0.1, 0),
        (0.1, 1),
        (0.2, 0),
        (0.2, 1),
    ]
    served = _get_failures(root)["failures"]
    assert [(f["combo"], f["dir"], f["error"]) for f in served] == [
        (c, Path(d).name, e) for c, e, d in ran
    ]
    assert not any("traceback" in f for f in served)


def test_a_job_writes_its_snapshot_again_as_hydra_wrote_it(tmp_path, monkeypatch):
    """The job that claims its dir writes its snapshot again
    (`_write_snapshot`), made as Hydra's ``run_job`` made it: every byte of
    each file is as Hydra wrote it, for a config holding text past ASCII,
    an interpolation, a list and a null, and a ``hydra.job.env_set`` that
    Hydra 1.4 resolves before it writes hydra.yaml."""
    import mushin.workflows as workflows

    write = workflows._write_snapshot
    seen = []

    def comparing(cell_dir, files):
        before = {name: (cell_dir / name).read_bytes() for name in files}
        write(cell_dir, files)
        seen.append((before, {n: (cell_dir / n).read_bytes() for n in files}))

    monkeypatch.setattr(workflows, "_write_snapshot", comparing)
    config = OmegaConf.create(
        {"lr": 0.1, "name": "\u00e9t\u00e9 ${lr}", "tags": ["\u00fc: x", 1, None]}
    )
    w = Named(config)
    w.run(
        lr=multirun([0.1, 0.2]),
        working_dir=str(tmp_path / "s"),
        overrides=["++hydra.job.env_set.MUSHIN_TEST_SNAPSHOT=n${hydra:job.num}"],
    )
    assert w.to_xarray()["v"].values.tolist() == [0.1, 0.2]
    assert len(seen) == 2
    for before, after in seen:
        assert sorted(os.path.basename(name) for name in before) == [
            "config.yaml",
            "hydra.yaml",
            "overrides.yaml",
        ]
        assert after == before


class Named(MultiRunMetricsWorkflow):
    @staticmethod
    def task(lr, name, tags):
        CALLS.append((lr, name, tuple(tags)))
        return dict(v=float(lr))


# --- where a job's dir may read its own process ---------------------------------


def _job(subdir: str, overrides: tuple[str, ...] = ()):
    """A job's config as the driver composes it, as far as
    `reads_job_process` reads it (Hydra 1.4's raw override_dirname)."""
    return OmegaConf.create(
        {
            "a": 1,
            "b": "${oc.env:MUSHIN_TEST_UNSET_B}",
            "c": "${a}",
            "hydra": {
                "sweep": {"dir": "s", "subdir": subdir, "x": "${a}"},
                "job": {
                    "id": "0",
                    "num": 0,
                    "override_dirname": "${hydra_override_dirname:}",
                    "config": {"override_dirname": {"exclude_keys": ["seed"]}},
                },
                "runtime": {
                    "cwd": "/x",
                    "output_dir": "???",
                    "choices": {"hydra/launcher": "basic"},
                },
                "overrides": {"task": list(overrides)},
            },
        }
    )


@pytest.mark.parametrize(
    ("subdir", "reads"),
    [
        ("${hydra.job.num}", False),
        ("a_${a}", False),
        ("a_${c}", False),
        ("${.x}", False),
        ("${...a}", False),
        ("${now:%H}", False),
        ("${hydra:job.override_dirname}", False),
        ("${hydra.job.override_dirname}", False),
        ("${hydra_override_dirname:{exclude_keys:[seed]}}", False),
        ("${hydra:runtime.choices.hydra/launcher}", False),
        ("${hydra: job.num}", False),
        ("x\\${b}", False),
        ("${b}", True),
        ("${oc.env:X,0}", True),
        ("${hydra:job.id}", True),
        ("job_${hydra.job.id}", True),
        ("${..job.id}", True),
        ("${hydra:runtime.cwd}", True),
        ("${hydra_override_dirname:{element_resolver:f}}", True),
        ("${now:${b}}", True),
        ("${....a}", True),
        ("${missing}", True),
        ("${a[0]}", True),
        ("${hydra:job.${a}}", True),
        ("${foo.${a}}", True),
    ],
)
def test_where_a_job_s_dir_may_read_its_own_process(subdir, reads):
    """What a job's dir reads is followed through the config as written,
    without resolving it: a resolver but Hydra's ``hydra``, ``now`` and
    ``hydra_override_dirname`` (a job's dir reads alike in the driver
    through these), the job's id or where it composes and runs, or anything
    the walk cannot follow, may read the job's process."""
    from mushin._hydra import reads_job_process

    assert reads_job_process(_job(subdir)) is reads


def test_an_override_holding_an_interpolation_may_read_the_job_s_process():
    """Hydra 1.4's ``hydra_override_dirname`` resolves an override holding
    an interpolation, which may read anything."""
    from mushin._hydra import reads_job_process

    subdir = "${hydra:job.override_dirname}"
    assert reads_job_process(_job(subdir, ("+x=${oc.env:Y}",)))
    assert not reads_job_process(_job(subdir, ("+x=1",)))


def test_a_job_dir_that_does_not_resolve_fails_the_launch_before_any_cell_runs(
    tmp_path, monkeypatch
):
    """Under Hydra's basic launcher each job resolves its dir in the
    driver's process, so a dir that does not resolve there for one job (an
    environment variable unset) fails the launch with OmegaConf's error
    before any job runs, as run() reads every job's dir before the launch.
    Regression: the jobs before it ran, and their cells were left done in a
    sweep that failed."""
    from omegaconf.errors import InterpolationResolutionError

    monkeypatch.setenv("MUSHIN_TEST_DIR_a", "first")
    monkeypatch.delenv("MUSHIN_TEST_DIR_b", raising=False)
    root = tmp_path / "s"
    with pytest.raises(InterpolationResolutionError, match="MUSHIN_TEST_DIR_b"):
        X().run(
            x=multirun(["a", "b"]),
            working_dir=str(root),
            overrides=["hydra.sweep.subdir='${oc.env:MUSHIN_TEST_DIR_${x}}'"],
        )
    assert CALLS == []
    assert not (root / "first").exists()


def test_a_dir_reading_the_environment_is_checked_under_the_basic_launcher(
    tmp_path, monkeypatch
):
    """Hydra's basic launcher runs each job in the driver's process, where
    its dir resolves as there: one reading the environment is checked
    before the launch, and refused where it gives the cells one dir."""
    monkeypatch.delenv("MUSHIN_TEST_UNSET_CELL", raising=False)
    with pytest.raises(ValueError, match="share the dir 'cell_0'"):
        X().run(
            x=multirun(["a", "b"]),
            working_dir=str(tmp_path / "s"),
            overrides=["hydra.sweep.subdir=cell_${oc.env:MUSHIN_TEST_UNSET_CELL,0}"],
        )
    assert CALLS == []


# --- two jobs, one cell ---------------------------------------------------------


class Opt(MultiRunMetricsWorkflow):
    @staticmethod
    def task(opt):
        CALLS.append((dict(opt),))
        return dict(v=float(opt["lr"] + opt["mom"]))


def test_two_dicts_merged_into_one_value_are_one_cell_and_said_so(tmp_path):
    """``{"lr": 0.1}`` and ``{"mom": 0.9}`` merged into the default
    ``{"lr": 0.1, "mom": 0.9}`` reach the task as one value: both jobs run
    it (run() cannot tell before the launch without composing each job), the
    results hold it once, and run() says so. Before, nothing was said."""
    config = OmegaConf.create({"opt": {"lr": 0.1, "mom": 0.9}})
    w = Opt(config)
    with pytest.warns(UserWarning, match="2 jobs of this sweep ran 1 cell") as caught:
        w.run(
            opt=multirun([{"lr": 0.1}, {"mom": 0.9}]),
            working_dir=str(tmp_path / "s"),
        )
    message = next(str(c.message) for c in caught if "2 jobs" in str(c.message))
    assert "each received opt={'lr': 0.1, 'mom': 0.9}" in message
    assert "'++opt={lr:0.1}' and '++opt={mom:0.9}' each received" in message
    assert CALLS == [({"lr": 0.1, "mom": 0.9},)] * 2
    assert w.to_xarray()["v"].size == 1


def test_distinct_cells_are_not_warned_of(tmp_path):
    w = Opt(OmegaConf.create({"opt": {"lr": 0.1, "mom": 0.9}}))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w.run(
            opt=multirun([{"lr": 0.2}, {"mom": 0.5}]), working_dir=str(tmp_path / "s")
        )
    assert w.to_xarray()["v"].size == 2
