# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Where a Study's checkpoints go, and what happens to the ones it is given.

The training sweep moved every checkpoint a method returned into
``study_checkpoints``, wherever it was. A method that returned one file for
every seed (a pretrained baseline) lost it at the first seed, and the next
seed failed with ``FileNotFoundError``; a file kept in the caller's own
models dir was gone from it. A checkpoint is now moved only if it was saved
under the run's own directory, and copied from anywhere else.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from mushin.study import _sweep
from mushin.study._sweep import place_checkpoint, run_training_sweep


def _saved_here(tag):
    """Saves in the run's own directory (the current one while it runs)."""

    def train(seed):
        p = Path(f"{tag}_{seed}.bin")
        p.write_text(f"{tag}-{seed}")
        return str(p.resolve())

    return train


@pytest.mark.usefixtures("cleandir")
def test_a_file_returned_for_every_seed_is_copied_and_kept(tmp_path):
    """Regression: the first seed moved the shared file away, so the second
    raised FileNotFoundError and the caller's file was gone."""
    baseline = tmp_path / "models" / "pretrained.bin"
    baseline.parent.mkdir()
    baseline.write_text("pretrained")

    ckpts = run_training_sweep(
        {"base": lambda seed: str(baseline), "trained": _saved_here("t")},
        seeds=[0, 1, 2],
        ckpt_dir=tmp_path / "ck",
        working_dir=str(tmp_path / "wd"),
    )
    assert baseline.read_text() == "pretrained"
    assert [Path(p).read_text() for p in ckpts["base"]] == ["pretrained"] * 3
    assert [Path(p).read_text() for p in ckpts["trained"]] == ["t-0", "t-1", "t-2"]


@pytest.mark.usefixtures("cleandir")
def test_a_checkpoint_saved_in_the_run_dir_is_moved(tmp_path):
    wd = tmp_path / "wd"
    ckpts = run_training_sweep(
        {"m": _saved_here("m")},
        seeds=[0, 1],
        ckpt_dir=tmp_path / "ck",
        working_dir=str(wd),
    )
    assert [Path(p).read_text() for p in ckpts["m"]] == ["m-0", "m-1"]
    assert not list(wd.glob("*/m_*.bin"))  # moved, not copied
    assert not list((tmp_path / "ck").glob(".*.tmp"))


@pytest.mark.usefixtures("cleandir")
@pytest.mark.parametrize("where", ["run dir", "elsewhere"])
def test_a_directory_checkpoint_lands_whole(tmp_path, where):
    """A checkpoint may be a directory (``save_pretrained``'s): it is moved
    or copied whole, and a re-run replaces the earlier one rather than
    nesting inside it, as ``shutil.move`` onto an existing directory did."""
    outside = tmp_path / "outside"

    def train(seed):
        d = Path(f"model_{seed}") if where == "run dir" else outside / f"{seed}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "weights.bin").write_text(f"w-{seed}")
        return str(d.resolve())

    for _ in range(2):  # the second run writes over the first's
        ckpts = run_training_sweep(
            {"m": train},
            seeds=[0, 1],
            ckpt_dir=tmp_path / "ck",
            working_dir=str(tmp_path / "wd"),
        )
    for seed, p in enumerate(ckpts["m"]):
        assert sorted(x.name for x in Path(p).iterdir()) == ["weights.bin"]
        assert (Path(p) / "weights.bin").read_text() == f"w-{seed}"
    assert (outside / "0" / "weights.bin").exists() == (where == "elsewhere")


@pytest.mark.usefixtures("cleandir")
def test_a_link_in_the_run_dir_moves_the_checkpoint_it_names(tmp_path):
    """A relative link (Lightning's ``last.ckpt``) moved as it is would name
    nothing from ``study_checkpoints``: the checkpoint it names goes."""

    try:
        (tmp_path / "probe").symlink_to("nothing")
    except OSError:  # no symlinks for this user (Windows)
        pytest.skip("cannot make a symlink here")

    def train(seed):
        Path(f"epoch_{seed}.bin").write_text(f"e-{seed}")
        last = Path("last.bin")
        last.symlink_to(f"epoch_{seed}.bin")
        return str(last.absolute())

    ckpts = run_training_sweep(
        {"m": train},
        seeds=[0],
        ckpt_dir=tmp_path / "ck",
        working_dir=str(tmp_path / "wd"),
    )
    (path,) = ckpts["m"]
    assert not Path(path).is_symlink()
    assert Path(path).read_text() == "e-0"


@pytest.mark.usefixtures("cleandir")
def test_the_run_dir_itself_is_copied_not_moved(tmp_path):
    """A function that saved into "." and returned it: moving the run's own
    directory would take its status record and Hydra snapshot with it."""
    wd = tmp_path / "wd"

    def train(seed):
        Path("weights.bin").write_text(f"w-{seed}")
        return "."

    ckpts = run_training_sweep(
        {"m": train}, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=str(wd)
    )
    (path,) = ckpts["m"]
    assert (Path(path) / "weights.bin").read_text() == "w-0"
    (cell,) = [d for d in wd.iterdir() if d.name.isdigit()]
    assert (cell / ".hydra").is_dir()
    assert (cell / "weights.bin").read_text() == "w-0"


@pytest.mark.usefixtures("cleandir")
def test_a_directory_holding_the_checkpoints_is_refused(tmp_path):
    """A copy of the sweep dir into its own ``study_checkpoints`` would hold
    the copy itself."""
    wd = tmp_path / "wd"
    with pytest.raises(ValueError, match="holds the study's checkpoints"):
        run_training_sweep(
            {"m": lambda seed: ".."},
            seeds=[0],
            ckpt_dir=wd / "study_checkpoints",
            working_dir=str(wd),
        )


@pytest.mark.usefixtures("cleandir")
def test_a_path_with_nothing_there_is_named(tmp_path):
    with pytest.raises(FileNotFoundError, match="'nowhere.bin', which does not exist"):
        run_training_sweep(
            {"m": lambda seed: "nowhere.bin"},
            seeds=[0],
            ckpt_dir=tmp_path / "ck",
            working_dir=str(tmp_path / "wd"),
        )


@pytest.mark.usefixtures("cleandir")
def test_a_sweep_run_refuses_leaves_no_checkpoint_dir(tmp_path):
    """The dir was made before the launch, so a refused sweep left it."""
    with pytest.raises(ValueError):
        run_training_sweep(
            {"m": _saved_here("m")},
            seeds=[0],
            ckpt_dir=tmp_path / "ck",
            working_dir=str(tmp_path / "wd"),
            on_error="sometimes",
        )
    assert not (tmp_path / "ck").exists()


# --------------------------------------------------------------------------
# `place_checkpoint` itself.


@pytest.mark.parametrize("own", [True, False])
def test_a_failed_placement_leaves_the_source_and_no_stage(tmp_path, monkeypatch, own):
    """A moved checkpoint goes back where the function saved it; a copied
    one was never touched. Nothing is left half-written beside ``dest``."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    src = (run_dir if own else tmp_path) / "w.bin"
    src.write_text("w")
    dest = tmp_path / "ck" / "m0__seed0.ckpt"
    dest.parent.mkdir()
    dest.write_text("earlier")
    real = os.replace

    def refuse(a, b):
        if Path(b) == dest:
            raise OSError("disk full")
        return real(a, b)

    monkeypatch.setattr(_sweep.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert src.read_text() == "w"
    # The earlier checkpoint stays whole: a file goes over a file at once.
    assert dest.read_text() == "earlier"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m0__seed0.ckpt"]


def _put(path, kind, text):
    if kind == "file":
        path.write_text(text)
    else:
        path.mkdir()
        (path / "w").write_text(text)


def _held(path, kind):
    return (path if kind == "file" else path / "w").read_text()


@pytest.mark.parametrize("own", [True, False])
@pytest.mark.parametrize(
    "earlier, new", [("dir", "dir"), ("dir", "file"), ("file", "dir")]
)
def test_a_failed_replacement_keeps_the_earlier_checkpoint(
    tmp_path, monkeypatch, own, earlier, new
):
    """A re-run cell's earlier checkpoint that `os.replace` cannot put a new
    one over at once (a directory, or a file a directory replaces) is set
    aside, not deleted, until the new one is in place: a replacement that
    fails puts it back.

    Regression (Codex review of #488): it was deleted first, so a
    replacement that failed lost it."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    src = (run_dir if own else tmp_path) / "w.ckpt"
    _put(src, new, "new")
    dest = tmp_path / "ck" / "m0__seed0.ckpt"
    dest.parent.mkdir()
    _put(dest, earlier, "earlier")
    real = os.replace

    def refuse(a, b):
        if Path(b) == dest:
            raise OSError("disk full")
        return real(a, b)

    monkeypatch.setattr(_sweep.os, "replace", refuse)
    with pytest.raises(OSError, match="disk full"):
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert _held(dest, earlier) == "earlier"
    assert _held(src, new) == "new"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m0__seed0.ckpt"]

    monkeypatch.setattr(_sweep.os, "replace", real)
    place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert _held(dest, new) == "new"
    # The earlier checkpoint, set aside, is gone once the new one is in.
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m0__seed0.ckpt"]


def test_an_earlier_checkpoint_that_cannot_be_removed_warns(tmp_path, monkeypatch):
    """The new checkpoint is in place; the earlier one, set aside beside it,
    is named, not raised over."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "w.ckpt").write_text("new")
    dest = tmp_path / "ck" / "m0__seed0.ckpt"
    dest.parent.mkdir()
    _put(dest, "dir", "earlier")
    real = _sweep._clear

    def refuse(path):
        if path.name.endswith(".old"):
            raise PermissionError("read-only")
        return real(path)

    monkeypatch.setattr(_sweep, "_clear", refuse)
    with pytest.warns(UserWarning, match="the earlier one it replaced"):
        place_checkpoint(run_dir / "w.ckpt", dest, run_dir.resolve(), "train_fn")
    assert dest.read_text() == "new"
    (left,) = (p for p in dest.parent.iterdir() if p != dest)
    assert left.name.startswith(".m0__seed0.ckpt.") and left.name.endswith(".old")
    assert (left / "w").read_text() == "earlier"


def test_a_file_replaces_a_directory_and_back(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    dest = tmp_path / "m0__seed0.ckpt"
    dest.mkdir()
    (dest / "old").write_text("old")
    (tmp_path / "w.bin").write_text("w")
    place_checkpoint(tmp_path / "w.bin", dest, run_dir, "train_fn")
    assert dest.read_text() == "w"

    (run_dir / "d").mkdir()
    (run_dir / "d" / "x").write_text("x")
    place_checkpoint(run_dir / "d", dest, run_dir.resolve(), "train_fn")
    assert (dest / "x").read_text() == "x"
    assert not (run_dir / "d").exists()


def test_a_checkpoint_already_at_its_place_stays(tmp_path):
    dest = tmp_path / "m0__seed0.ckpt"
    dest.write_text("w")
    place_checkpoint(dest, dest, tmp_path, "train_fn")
    assert dest.read_text() == "w"
    assert os.listdir(tmp_path) == ["m0__seed0.ckpt"]


# --------------------------------------------------------------------------
# Across devices, where a rename cannot move the run's checkpoint.


def _across_devices(monkeypatch):
    """A rename into the stage fails as it does across filesystems."""
    import errno

    real = os.rename

    def rename(a, b):
        if Path(b).name.endswith(".tmp"):
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(a, b)

    monkeypatch.setattr(_sweep.os, "rename", rename)


def _setup(tmp_path, kind):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    if kind == "file":
        src = run_dir / "w.bin"
        src.write_text("whole checkpoint")
    else:
        src = run_dir / "ckpts"
        src.mkdir()
        (src / "epoch=1.ckpt").write_text("whole checkpoint")
        (src / "last.ckpt").symlink_to("epoch=1.ckpt")
    dest = tmp_path / "ck" / "m0__seed0.ckpt"
    dest.parent.mkdir()
    return run_dir, src, dest


@pytest.mark.parametrize("kind", ["file", "dir"])
def test_a_move_across_devices_copies_then_removes_the_source(
    tmp_path, monkeypatch, kind
):
    run_dir, src, dest = _setup(tmp_path, kind)
    _across_devices(monkeypatch)
    place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert not src.exists()
    if kind == "file":
        assert dest.read_text() == "whole checkpoint"
    else:
        # A link inside stays a link, as a rename would keep it.
        assert (dest / "last.ckpt").is_symlink()
        assert (dest / "last.ckpt").read_text() == "whole checkpoint"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m0__seed0.ckpt"]


@pytest.mark.parametrize("kind", ["file", "dir"])
def test_a_copy_across_devices_that_fails_partway_leaves_the_source_whole(
    tmp_path, monkeypatch, kind
):
    """Regression: `shutil.move` copied, failed partway (a full disk) with
    the source still whole, and the rollback then moved the partial stage
    back over the source, so the only whole checkpoint was lost."""
    run_dir, src, dest = _setup(tmp_path, kind)
    dest.write_text("earlier")
    _across_devices(monkeypatch)

    def partial_file(a, b, **k):
        Path(b).write_text("whole")  # a part of it
        raise OSError(28, "No space left on device")

    def partial_tree(a, b, **k):
        Path(b).mkdir()
        (Path(b) / "epoch=1.ckpt").write_text("whole")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_sweep.shutil, "copy2", partial_file)
    monkeypatch.setattr(_sweep.shutil, "copytree", partial_tree)
    with pytest.raises(OSError, match="No space left"):
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    whole = src if kind == "file" else src / "epoch=1.ckpt"
    assert whole.read_text() == "whole checkpoint"
    assert dest.read_text() == "earlier"
    assert sorted(p.name for p in dest.parent.iterdir()) == ["m0__seed0.ckpt"]


def test_a_source_that_cannot_be_removed_after_the_copy_warns(tmp_path, monkeypatch):
    """The checkpoint is in place; the copy left in the run's dir is named,
    not raised over."""
    run_dir, src, dest = _setup(tmp_path, "file")
    _across_devices(monkeypatch)
    real = _sweep._clear

    def refuse(path):
        if path == src.resolve():
            raise PermissionError("read-only")
        return real(path)

    monkeypatch.setattr(_sweep, "_clear", refuse)
    with pytest.warns(UserWarning, match="could not be removed"):
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert dest.read_text() == "whole checkpoint"
    assert src.read_text() == "whole checkpoint"


def test_a_source_left_behind_does_not_fail_the_cell_under_w_error(
    tmp_path, monkeypatch, caplog
):
    """Under ``-W error`` the notice is logged on the ``mushin`` logger, not
    raised: the checkpoint is in place, so raising would fail a cell whose
    result is whole.

    Regression: a plain `warnings.warn` raised there and failed the cell."""
    import logging
    import warnings

    run_dir, src, dest = _setup(tmp_path, "file")
    _across_devices(monkeypatch)
    real = _sweep._clear

    def refuse(path):
        if path == src.resolve():
            raise PermissionError("read-only")
        return real(path)

    monkeypatch.setattr(_sweep, "_clear", refuse)
    with warnings.catch_warnings(), caplog.at_level(logging.WARNING, "mushin"):
        warnings.simplefilter("error")
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert dest.read_text() == "whole checkpoint"
    assert any("could not be removed" in r.getMessage() for r in caplog.records)


def test_a_failed_rename_other_than_across_devices_is_raised(tmp_path, monkeypatch):
    run_dir, src, dest = _setup(tmp_path, "file")
    real = os.rename

    def rename(a, b):
        if Path(b).name.endswith(".tmp"):
            raise PermissionError("denied")
        return real(a, b)

    monkeypatch.setattr(_sweep.os, "rename", rename)
    with pytest.raises(PermissionError, match="denied"):
        place_checkpoint(src, dest, run_dir.resolve(), "train_fn")
    assert src.read_text() == "whole checkpoint"
    assert sorted(p.name for p in dest.parent.iterdir()) == []
