import os
from pathlib import Path

import pytest

from mushin.study._sweep import run_training_sweep


def _make_train(tag):
    def train(seed):
        p = Path(f"_tmp_{tag}_{seed}.bin")  # saved in the Hydra job cwd
        p.write_text(f"{tag}-{seed}")
        return str(p.resolve())

    return train


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_recovers_paths(tmp_path):
    methods = {"a": _make_train("a"), "b": _make_train("b")}
    ckpts = run_training_sweep(methods, seeds=[0, 1, 2], ckpt_dir=tmp_path / "ck")

    assert set(ckpts) == {"a", "b"}
    assert all(len(v) == 3 for v in ckpts.values())
    for m, paths in ckpts.items():
        for s, p in enumerate(paths):
            assert Path(p).exists()
            assert Path(p).read_text() == f"{m}-{s}"


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_rejects_none_path(tmp_path):
    methods = {"a": lambda seed: None}  # train_fn that returns no path
    with pytest.raises(ValueError, match="returned no checkpoint path"):
        run_training_sweep(methods, seeds=[0], ckpt_dir=tmp_path / "ck")


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_handles_hydra_scalar_method_names(tmp_path):
    # names that Hydra would otherwise parse as scalars or split on commas
    names = ["1", "true", "a,b"]
    methods = {n: _make_train(n.replace(",", "_")) for n in names}
    ckpts = run_training_sweep(methods, seeds=[0, 1], ckpt_dir=tmp_path / "ck")

    assert set(ckpts) == set(names)
    for n in names:
        assert len(ckpts[n]) == 2
        for p in ckpts[n]:
            assert Path(p).exists()


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_moves_checkpoints_across_devices(tmp_path, monkeypatch):
    """A checkpoint saved in the run's own directory reaches ``ckpt_dir``
    when the two are on different filesystems (a tmpfs or NFS run dir),
    where a rename raises ``EXDEV``: it is copied, then removed from the
    run's dir."""
    import errno
    import re

    import mushin.study._sweep as sweep_mod

    real = os.rename
    refused = []

    def rename(a, b):
        if re.fullmatch(r"\.m\d+__seed\d+\.ckpt\.[0-9a-f]+\.tmp", Path(b).name):
            refused.append(a)
            raise OSError(errno.EXDEV, "Invalid cross-device link")
        return real(a, b)

    monkeypatch.setattr(sweep_mod.os, "rename", rename)

    methods = {"a": _make_train("a")}
    out = run_training_sweep(methods, seeds=[0, 1], ckpt_dir=tmp_path / "ck")

    assert len(refused) == 2
    assert [Path(p).read_text() for p in out["a"]] == ["a-0", "a-1"]
    assert not any(Path(a).exists() for a in refused)


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_raises_incomplete_sweep_error_on_failures(tmp_path):
    """A fail-soft (on_error="nan") sweep with recorded failures must never hand
    back checkpoints for a downstream Study to silently compare — it raises
    IncompleteSweepError instead, before any checkpoint dict is returned."""
    from mushin.benchmark import IncompleteSweepError

    def flaky(seed):
        if seed == 1:
            raise RuntimeError("boom")
        p = Path(f"_tmp_flaky_{seed}.bin")
        p.write_text(f"flaky-{seed}")
        return str(p.resolve())

    methods = {"a": flaky}
    with pytest.raises(IncompleteSweepError, match="fail"):
        run_training_sweep(
            methods, seeds=[0, 1, 2], ckpt_dir=tmp_path / "ck", on_error="nan"
        )


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_on_error_raise_raises_the_runs_own_error(tmp_path):
    """Default on_error="raise": the original exception propagates rather
    than being swallowed into a failures list, once every run has trained
    (Hydra's launchers run each job to its end)."""

    def flaky(seed):
        if seed == 1:
            raise RuntimeError("boom")
        p = Path(f"_tmp_flaky2_{seed}.bin")
        p.write_text(f"flaky2-{seed}")
        return str(p.resolve())

    methods = {"a": flaky}
    with pytest.raises(RuntimeError, match="boom"):
        run_training_sweep(methods, seeds=[0, 1, 2], ckpt_dir=tmp_path / "ck")
    assert (tmp_path / "ck" / "m0__seed2.ckpt").read_text() == "flaky2-2"


@pytest.mark.usefixtures("cleandir")
def test_run_training_sweep_relocates_from_separate_tmp_dir(tmp_path):
    """Train fn saves to a separate temp directory; sweep must still land checkpoints.

    A checkpoint outside the run's own directory is the caller's: it is
    copied, and left where it was saved.
    """
    import tempfile

    def train_in_own_tmpdir(seed):
        # Each job gets its own isolated temp dir (simulates cross-dir save)
        d = Path(tempfile.mkdtemp(dir=tmp_path / "train_tmp"))
        p = d / f"ckpt_{seed}.bin"
        p.write_text(f"a-{seed}")
        return str(p)

    (tmp_path / "train_tmp").mkdir(parents=True, exist_ok=True)
    methods = {"a": train_in_own_tmpdir}
    ckpt_dir = tmp_path / "ck"
    ckpts = run_training_sweep(methods, seeds=[0, 1], ckpt_dir=ckpt_dir)

    assert set(ckpts) == {"a"}
    assert len(ckpts["a"]) == 2
    for s, p in enumerate(ckpts["a"]):
        assert Path(p).exists(), f"checkpoint for seed={s} not found at {p}"
        assert Path(p).read_text() == f"a-{s}"
    saved = sorted(p.read_text() for p in (tmp_path / "train_tmp").rglob("*.bin"))
    assert saved == ["a-0", "a-1"]


def _train_v1(seed):
    p = Path(f"_tmp_v_{seed}.bin")
    p.write_text(f"v1-{seed}")
    return str(p.resolve())


def _train_v2(seed):
    p = Path(f"_tmp_v_{seed}.bin")
    p.write_text(f"v2-{seed}")
    return str(p.resolve())


@pytest.mark.usefixtures("cleandir")
def test_resume_reruns_when_a_method_body_changes(tmp_path):
    """Resuming after editing a method's training code must re-run its cells —
    silently reusing checkpoints trained by the OLD code would mix
    implementations in the statistical comparison."""
    wd = str(tmp_path / "wd")
    run_training_sweep(
        {"m": _train_v1}, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=wd
    )

    with pytest.warns(UserWarning, match="fingerprint mismatch"):
        ckpts = run_training_sweep(
            {"m": _train_v2},
            seeds=[0],
            ckpt_dir=tmp_path / "ck",
            working_dir=wd,
            resume=True,
        )
    assert Path(ckpts["m"][0]).read_text() == "v2-0"


@pytest.mark.usefixtures("cleandir")
def test_resume_not_fooled_by_method_reordering(tmp_path):
    """Reordering the methods dict shifts every method_index; a resume must not
    return old checkpoints under the wrong method names."""
    wd = str(tmp_path / "wd")
    methods = {"a": _make_train("a"), "b": _make_train("b")}
    run_training_sweep(methods, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=wd)

    reordered = {"b": _make_train("b"), "a": _make_train("a")}
    with pytest.warns(UserWarning, match="fingerprint mismatch"):
        ckpts = run_training_sweep(
            reordered, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=wd, resume=True
        )
    assert Path(ckpts["a"][0]).read_text() == "a-0"
    assert Path(ckpts["b"][0]).read_text() == "b-0"


@pytest.mark.usefixtures("cleandir")
def test_resume_reruns_when_partial_method_changes(tmp_path):
    """functools.partial has no readable source; the methods fingerprint must
    still change when the partial's bound arguments change, not silently
    degrade to a constant and reuse stale checkpoints."""
    import functools

    def train(seed, tag=""):
        p = Path(f"_tmp_p_{seed}.bin")
        p.write_text(f"{tag}-{seed}")
        return str(p.resolve())

    wd = str(tmp_path / "wd")
    run_training_sweep(
        {"m": functools.partial(train, tag="v1")},
        seeds=[0],
        ckpt_dir=tmp_path / "ck",
        working_dir=wd,
    )
    with pytest.warns(UserWarning, match="fingerprint mismatch"):
        ckpts = run_training_sweep(
            {"m": functools.partial(train, tag="v2")},
            seeds=[0],
            ckpt_dir=tmp_path / "ck",
            working_dir=wd,
            resume=True,
        )
    assert Path(ckpts["m"][0]).read_text() == "v2-0"


class _Settings:
    """A value with no faithful text: an object of a class of the test's."""

    tag = "s"


def _train_over(settings):
    def train(seed):
        p = Path(f"_tmp_{settings.tag}_{seed}.bin")
        p.write_text(f"{settings.tag}-{seed}")
        return str(p.resolve())

    return train


@pytest.mark.usefixtures("cleandir")
def test_what_the_methods_fingerprint_leaves_out_is_said_only_on_a_resume(tmp_path):
    """A method closing over a value with no faithful text: a plain run
    records the methods fingerprint in silence; a resume, the one run that
    reads it, says what it leaves out.

    Regression: every run warned, a plain one too."""
    import warnings

    wd = str(tmp_path / "wd")
    methods = {"m": _train_over(_Settings())}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run_training_sweep(methods, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=wd)
    assert [str(w.message) for w in caught] == []
    with pytest.warns(UserWarning, match="resume cannot detect every change"):
        run_training_sweep(
            methods, seeds=[0], ckpt_dir=tmp_path / "ck", working_dir=wd, resume=True
        )


def test_the_methods_fingerprint_of_plain_names_is_the_one_recorded_before():
    """Names without ``,`` or ``:`` keep the text the fingerprint always
    hashed, so a sweep recorded before resumes without re-training; a name
    holding either is written as JSON, where it cannot read as two."""
    from mushin.study._sweep import _fingerprint_text

    ids = {"a": "ia", "b": "ib", "a:ia,b": "ib"}
    assert _fingerprint_text(["a", "b"], ids) == "a:ia,b:ib"
    assert _fingerprint_text(["a:ia,b"], ids) != "a:ia,b:ib"
