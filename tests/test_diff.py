# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`mushin.diff(a, b)` compares two sweep directories — per-cell metric deltas,
which cells are unique to each, and what changed in the environment."""

from __future__ import annotations

from pathlib import Path

import pytest

import mushin
from _sweep_files import rewrite_metrics
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def _run(wd, *, bump=0.0, seeds=(0, 1)):
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(acc=float(seed) + bump)

    W().run(seed=multirun(list(seeds)), working_dir=str(wd))


def test_diff_reports_metric_deltas(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, bump=0.0)
    _run(b, bump=10.0)
    d = mushin.diff(a, b)
    assert len(d.rows) == 2  # both grids share seed 0 and 1
    row = next(r for r in d.rows if r["seed"] == 1)
    va, vb, delta = row["deltas"]["acc"]
    assert va == pytest.approx(1.0)
    assert vb == pytest.approx(11.0)
    assert delta == pytest.approx(10.0)
    assert "acc" in str(d)  # the rendered table names the metric


def test_diff_reports_cells_unique_to_each(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, seeds=(0, 1, 2))
    _run(b, seeds=(0, 1))
    d = mushin.diff(a, b)
    assert {c["seed"] for c in d.only_in_a} == {2}
    assert d.only_in_b == []
    assert len(d.rows) == 2  # shared cells only


def test_diff_keeps_a_param_named_deltas(tmp_path):
    """A swept param named ``deltas`` must not be overwritten by the row's
    deltas (the #306 clash in ``diff``): it is the column ``deltas (param)``."""

    def run(wd, bump, values):
        class W(MultiRunMetricsWorkflow):
            @staticmethod
            def task(deltas):
                return dict(acc=float(len(deltas)) + bump)

        W().run(deltas=multirun(values), working_dir=str(wd))

    a, b = tmp_path / "a", tmp_path / "b"
    run(a, 0.0, ["a", "bb"])
    run(b, 10.0, ["a", "bb", "ccc"])
    d = mushin.diff(a, b)
    assert [r["deltas (param)"] for r in d.rows] == ["a", "bb"]
    assert [r["deltas"]["acc"] for r in d.rows] == [
        (1.0, 11.0, 10.0),
        (2.0, 12.0, 10.0),
    ]
    assert "deltas (param)" in d.table.splitlines()[0]
    # The cells unique to one side are combos, under the param's own name.
    assert d.only_in_b == [{"deltas": "ccc"}]


def test_diff_identical_env_has_no_provenance_change(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    _run(a)
    _run(b)
    d = mushin.diff(a, b)
    assert d.provenance == {}  # same process/env; volatile timestamp excluded


def test_diff_provenance_helper_flattens_and_excludes_volatile():
    from mushin._show import _diff_provenance

    a = {
        "timestamp": "t1",
        "git": {"sha": "aaa", "dirty": False},
        "packages": {"torch": "2.2"},
    }
    b = {
        "timestamp": "t2",
        "git": {"sha": "bbb", "dirty": False},
        "packages": {"torch": "2.3"},
    }
    ch = _diff_provenance(a, b)
    assert ch["git.sha"] == ("aaa", "bbb")
    assert ch["packages.torch"] == ("2.2", "2.3")
    assert "timestamp" not in ch  # volatile field excluded
    assert "git.dirty" not in ch  # unchanged field omitted


def test_diff_provenance_compares_the_accelerator_only_when_both_recorded_one():
    """A null accelerator is "not recorded" (the cell's process never imported
    torch), not a different machine: a scikit-learn sweep against a torch sweep
    reports no hardware change. A dict is recorded whenever torch was loaded
    (all None on a CPU-only build), so a CPU-only torch build against a GPU box
    is reported, as it always was."""
    from mushin._show import _diff_provenance

    gpu = {"accelerator": {"cuda": "13.0", "cudnn": 92400, "device": "NVIDIA A100"}}
    unrecorded = {"accelerator": None}
    assert _diff_provenance(gpu, unrecorded) == {}
    assert _diff_provenance(unrecorded, gpu) == {}
    assert _diff_provenance(gpu, {}) == {}  # a record with no accelerator at all
    # A sweep with no provenance record at all reports every field, this one too.
    assert "accelerator.device" in _diff_provenance(None, gpu)
    cpu = {"accelerator": {"cuda": None, "cudnn": None, "device": None}}
    assert _diff_provenance(cpu, gpu) == {
        "accelerator.cuda": (None, "13.0"),
        "accelerator.cudnn": (None, 92400),
        "accelerator.device": (None, "NVIDIA A100"),
    }
    other = {"accelerator": {"cuda": "13.0", "cudnn": 92400, "device": "NVIDIA H100"}}
    assert _diff_provenance(gpu, other) == {
        "accelerator.device": ("NVIDIA A100", "NVIDIA H100")
    }
    # The rest of the record is still compared when the accelerator is not.
    assert _diff_provenance(
        {**gpu, "python": "3.11"}, {**unrecorded, "python": "3.12"}
    ) == {"python": ("3.11", "3.12")}


def test_diff_compares_the_provenance_of_the_cells_it_lists(tmp_path):
    """A dir an earlier run left in a reused working_dir is not one of the
    sweep's cells, so its provenance record does not stand for the sweep,
    even one that recorded an accelerator where the sweep's cells did not."""
    import json

    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, seeds=(0, 1, 2))
    _run(a, seeds=(0,))  # the latest run: dirs 1 and 2 are the earlier one's
    _run(b, seeds=(0,))
    # The sweep's cell recorded no accelerator; the earlier run's dirs did.
    own = json.loads((a / "0" / "mushin_provenance.json").read_text())
    own["accelerator"] = None
    (a / "0" / "mushin_provenance.json").write_text(json.dumps(own))
    for name in ("1", "2"):
        stale = json.loads((a / name / "mushin_provenance.json").read_text())
        stale.update(accelerator={"device": "stale-gpu"}, git={"sha": "stale"})
        (a / name / "mushin_provenance.json").write_text(json.dumps(stale))
    d = mushin.diff(a, b)
    assert not any("stale" in str(v) for v in d.provenance.values())


def test_diff_missing_dir_raises(tmp_path):
    _run(tmp_path / "a")
    with pytest.raises(FileNotFoundError):
        mushin.diff(tmp_path / "a", tmp_path / "nope")


def test_diff_excludes_non_completed_cells(tmp_path):
    """A failed cell that still has a stale metrics sidecar on disk must not
    produce metric deltas as if it were an unchanged completed result — on
    EITHER side of the diff."""
    import json

    def _mark_failed(root, seed):
        target = next(
            p
            for p in sorted(root.glob("*/mushin_cell_status.json"))
            if json.loads(p.read_text())["combo"] == {"seed": seed}
        )
        payload = json.loads(target.read_text())
        payload["status"] = "failed"
        target.write_text(json.dumps(payload))

    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, bump=0.0, seeds=(0, 1, 2))
    _run(b, bump=0.0, seeds=(0, 1, 2))

    _mark_failed(b, 1)  # b-side failure, stale metrics sidecar remains
    _mark_failed(a, 2)  # a-side failure likewise

    d = mushin.diff(a, b)
    assert next(r for r in d.rows if r["seed"] == 1)["deltas"] == {}
    assert next(r for r in d.rows if r["seed"] == 2)["deltas"] == {}
    ok_row = next(r for r in d.rows if r["seed"] == 0)
    assert "acc" in ok_row["deltas"]


def test_diff_prints_no_delta_for_an_infinite_metric(tmp_path):
    """An infinite value on either side gives no delta (it used to print an inf
    or NaN one); finite cells in the same sweep keep theirs."""
    import json

    a, b = tmp_path / "a", tmp_path / "b"
    _run(a, bump=0.0, seeds=(0, 1))
    _run(b, bump=0.0, seeds=(0, 1))
    target = next(
        p
        for p in sorted(b.glob("*/mushin_cell_status.json"))
        if json.loads(p.read_text())["combo"] == {"seed": 1}
    ).with_name("mushin_metrics.json")
    payload = json.loads(target.read_text())
    payload["acc"] = float("inf")
    rewrite_metrics(target.parent, json.dumps(payload))

    d = mushin.diff(a, b)
    assert "acc" not in next(r for r in d.rows if r["seed"] == 1)["deltas"]
    assert "acc" in next(r for r in d.rows if r["seed"] == 0)["deltas"]


def _alike(wd, values, bump):
    """Sweep ``lr`` over ``values`` beside ``base=0.1``, scoring each cell by
    its job's number (its dir's name) plus ``bump``, so two cells whose
    values resolve alike still score apart."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr, base=0.1):
            return dict(score=10.0 * int(Path.cwd().name) + bump)

    W().run(lr=multirun(values), base=0.1, working_dir=str(wd))


def test_diff_pairs_two_cells_of_one_combo_by_the_value_each_ran(tmp_path):
    """``${base}`` and 0.1 resolve alike, so two cells of each sweep hold the
    combo ``lr=0.1`` (each its own cell in ``show`` and the dataset, #386).
    Each is compared with the cell of the other sweep that ran its value;
    keyed by combo alone, one cell's comparison was dropped with no word."""
    a, b = tmp_path / "a", tmp_path / "b"
    _alike(a, ["${base}", 0.1, 0.2], 0.0)
    _alike(b, ["${base}", 0.1, 0.2], 1.0)
    d = mushin.diff(a, b)
    assert [(r["lr"], r["deltas"]["score"]) for r in d.rows] == [
        (0.1, (0.0, 1.0, 1.0)),
        (0.1, (10.0, 11.0, 1.0)),
        (0.2, (20.0, 21.0, 1.0)),
    ]
    assert d.only_in_a == d.only_in_b == []


def test_diff_lists_a_cell_whose_value_the_other_sweep_did_not_run(tmp_path):
    """Sweep b ran 0.1 but not ``${base}``: a's 0.1 cell pairs with it, and
    a's ``${base}`` cell, whose combo b's cell also holds, is a's only."""
    a, b = tmp_path / "a", tmp_path / "b"
    _alike(a, ["${base}", 0.1, 0.2], 0.0)
    _alike(b, [0.1, 0.2], 100.0)
    d = mushin.diff(a, b)
    assert [(r["lr"], r["deltas"]["score"]) for r in d.rows] == [
        (0.1, (10.0, 100.0, 90.0)),
        (0.2, (20.0, 110.0, 90.0)),
    ]
    assert d.only_in_a == [{"lr": 0.1}]
    assert d.only_in_b == []


def test_diff_names_the_combos_whose_cells_it_cannot_pair(tmp_path):
    """Two cells of one combo whose records hold no overrides (a mushin
    before 0.22) beside no Hydra snapshot cannot say which value each ran:
    none of the combo's cells is paired, each is listed as of its sweep
    only, and a warning names the combo."""
    import json
    import shutil

    a, b = tmp_path / "a", tmp_path / "b"
    _alike(a, ["${base}", 0.1, 0.2], 0.0)
    _alike(b, ["${base}", 0.1, 0.2], 1.0)
    for record in sorted(a.glob("*/mushin_cell_status.json")):
        payload = json.loads(record.read_text())
        payload.pop("overrides")
        record.write_text(json.dumps(payload))
        shutil.rmtree(record.parent / ".hydra")
    with pytest.warns(UserWarning, match=r"'lr=0\.1'.*not aligned"):
        d = mushin.diff(a, b)
    assert [(r["lr"], r["deltas"]["score"]) for r in d.rows] == [
        (0.2, (20.0, 21.0, 1.0)),
    ]
    assert d.only_in_a == d.only_in_b == [{"lr": 0.1}, {"lr": 0.1}]
