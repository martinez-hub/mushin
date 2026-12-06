# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A tuner's pin in a job's own directory belongs to that job's config.

A later run on the same ``working_dir`` puts its job ``0`` in the same
directory, whatever that job's config. The pin there recorded only the
found value, so a job of another config (an edited default, another grid)
read the first config's learning rate or batch probe and trained with it,
silently. A pin in a job's directory now records the config it was found
for, and a job of another config warns and searches again.
"""

from __future__ import annotations

import os
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest

from mushin import MultiRunMetricsWorkflow, multirun
from mushin._tuning import (
    _job_config,
    _pinned,
    _read_pin,
    tune_batch_size,
    tune_learning_rate,
)


class _Mod:
    def __init__(self):
        self.lr = 0.0
        self.batch_size = 2


def _patch_tuner(monkeypatch, calls):
    """The tuner's searches, faked: the learning rate found is the job's
    ``scale`` (so a value from another config shows), and the batch probe
    is ``8 * scale``. ``calls`` counts the searches."""
    from pytorch_lightning.tuner.tuning import Tuner

    def lr_find(self, *a, **k):
        calls["lr"] += 1
        return SimpleNamespace(suggestion=lambda: calls["scale"] / 100)

    def scale_batch_size(self, *a, **k):
        calls["batch"] += 1
        return 8 * calls["scale"]

    monkeypatch.setattr(Tuner, "lr_find", lr_find)
    monkeypatch.setattr(Tuner, "scale_batch_size", scale_batch_size)


def _sweep(calls, outcomes, fail=()):
    """A workflow whose task tunes both values with the trainer's default
    pin dir (the job's own) and records what it got, and the warnings."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(scale, seed):
            calls["scale"] = scale
            trainer = SimpleNamespace(
                default_root_dir=os.getcwd(), num_devices=1, num_nodes=1
            )
            module = _Mod()
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                lr = tune_learning_rate(trainer, module).learning_rate
                batch = tune_batch_size(
                    trainer, module, effective_batch_size=1024
                ).device_batch
            outcomes[seed] = dict(
                lr=lr,
                batch=batch,
                warned=[
                    str(w.message) for w in caught if "auto-tuning" in str(w.message)
                ],
            )
            if seed in fail:
                fail.discard(seed)
                raise RuntimeError("diverged after tuning")
            return dict(lr=lr)

    return W


@pytest.fixture
def calls(monkeypatch):
    counts = {"lr": 0, "batch": 0, "scale": None}
    _patch_tuner(monkeypatch, counts)
    return counts


def test_a_later_run_of_another_config_searches_again(tmp_path, calls):
    """Regression: the second run's job 0 read the first run's pins, so it
    trained at scale 1's learning rate and batch, with no warning."""
    wd = str(tmp_path / "wd")
    outcomes = {}
    W = _sweep(calls, outcomes)
    W().run(scale=1, seed=multirun([0]), working_dir=wd)
    assert outcomes[0] == dict(lr=0.01, batch=8, warned=[])

    W().run(scale=2, seed=multirun([0]), working_dir=wd)
    assert calls["lr"] == calls["batch"] == 2  # searched again
    assert outcomes[0]["lr"] == 0.02
    assert outcomes[0]["batch"] == 16
    assert len(outcomes[0]["warned"]) == 2
    assert all("tuned for another config" in w for w in outcomes[0]["warned"])
    # The pins now belong to scale 2's config.
    pin = _read_pin(Path(wd) / "0" / "mushin_lr_pin.yaml")
    assert pin["learning_rate"] == 0.02
    assert pin["config"].startswith("mushin:")


def test_a_rerun_of_the_same_config_reuses_its_pins(tmp_path, calls):
    """Find once, then pin: the same config in the same job dir searches
    no more, with no warning (Hydra's saved config is the same bytes)."""
    wd = str(tmp_path / "wd")
    outcomes = {}
    W = _sweep(calls, outcomes)
    W().run(scale=3, seed=multirun([0, 1]), working_dir=wd)
    assert calls["lr"] == calls["batch"] == 2
    W().run(scale=3, seed=multirun([0, 1]), working_dir=wd)
    assert calls["lr"] == calls["batch"] == 2
    assert [outcomes[s]["warned"] for s in (0, 1)] == [[], []]
    assert outcomes[1]["lr"] == 0.03


def test_a_resumed_cell_reuses_the_pins_its_failed_attempt_wrote(tmp_path, calls):
    """A cell that failed after tuning re-runs under resume with the value
    its first attempt found, not a fresh (stochastic) search."""
    wd = str(tmp_path / "wd")
    outcomes = {}
    W = _sweep(calls, outcomes, fail={1})
    W().run(scale=4, seed=multirun([0, 1]), working_dir=wd, on_error="nan")
    assert calls["lr"] == 2
    W().run(scale=4, seed=multirun([0, 1]), working_dir=wd, resume=True)
    assert calls["lr"] == calls["batch"] == 2
    assert outcomes[1] == dict(lr=0.04, batch=32, warned=[])


def test_a_pin_from_an_earlier_mushin_is_searched_again(tmp_path, calls):
    """A pin written before pins named their config cannot be told apart
    from another config's: warned about, searched again, rewritten."""
    wd = tmp_path / "wd"
    outcomes = {}
    W = _sweep(calls, outcomes)
    W().run(scale=5, seed=multirun([0]), working_dir=str(wd))
    for name, key, value in (
        ("mushin_lr_pin.yaml", "learning_rate", 0.5),
        ("mushin_batch_pin.yaml", "found_max_device_batch", 512),
    ):
        (wd / "0" / name).write_text(f"{key}: {value}\n")
    W().run(scale=5, seed=multirun([0]), working_dir=str(wd))
    assert outcomes[0]["lr"] == 0.05
    assert all("names no config" in w for w in outcomes[0]["warned"])
    assert _read_pin(wd / "0" / "mushin_batch_pin.yaml")["config"].startswith("mushin:")


def test_a_pin_outside_the_job_dir_is_the_callers(tmp_path, calls):
    """An explicit pin_path elsewhere (one the caller commits) records no
    config and is read by any config, as before."""
    shared = tmp_path / "pins" / "lr.yaml"
    seen = []

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(scale):
            calls["scale"] = scale
            trainer = SimpleNamespace(default_root_dir=os.getcwd())
            seen.append(tune_learning_rate(trainer, _Mod(), pin_path=shared))
            return dict(v=0.0)

    W().run(scale=multirun([6, 7]), working_dir=str(tmp_path / "wd"))
    assert calls["lr"] == 1
    assert [p.learning_rate for p in seen] == [0.06, 0.06]
    assert _read_pin(shared) == {"learning_rate": 0.06}


def test_turning_hydras_snapshot_off_or_on_keeps_a_pin(tmp_path, calls):
    """The pin names the config fingerprint mushin's runner checks on a
    resume, the same whether or not Hydra saves a snapshot
    (``hydra.output_subdir=null``, where the dir may hold an earlier run's
    ``.hydra/config.yaml``): the same config reuses its pin across the
    switch, and another searches again."""
    wd = str(tmp_path / "wd")
    outcomes = {}
    W = _sweep(calls, outcomes)
    no_snapshot = ["hydra.output_subdir=null"]
    steps = [(8, (), 1), (8, no_snapshot, 1), (9, no_snapshot, 2), (9, (), 2)]
    for scale, overrides, searches in steps:
        W().run(
            scale=scale,
            seed=multirun([0]),
            working_dir=wd,
            overrides=list(overrides),
        )
        assert calls["lr"] == calls["batch"] == searches, (scale, overrides)
        assert outcomes[0]["lr"] == scale / 100


def test_a_file_that_is_no_pin_is_still_refused_in_a_job_dir(tmp_path, monkeypatch):
    """The config check comes after the key check: a file without the
    tuner's key is refused, not overwritten as another config's pin."""
    _fake_job(monkeypatch, tmp_path, config=b"a: 1\n")
    path = tmp_path / "mushin_lr_pin.yaml"
    path.write_text("something: else\n")
    with pytest.raises(ValueError, match="is missing 'learning_rate'"):
        _pinned(path, "learning_rate", _job_config(path))


# --------------------------------------------------------------------------
# `_job_config` itself, with a stand-in for the running job.


def _fake_job(monkeypatch, own, config=None, output_subdir=".hydra"):
    import mushin._hydra as h

    if config is not None:
        (own / ".hydra").mkdir(parents=True, exist_ok=True)
        (own / ".hydra" / "config.yaml").write_bytes(config)
    job = SimpleNamespace(output_dir=str(own), output_subdir=output_subdir)
    monkeypatch.setattr(h, "job_context", lambda: job)


def test_job_config_is_the_running_cells_fingerprint(tmp_path, monkeypatch):
    """In a task mushin's runner runs: the fingerprint it set, whatever the
    snapshot holds or whether there is one."""
    from mushin._resume import _CURRENT_CONFIG

    for output_subdir in (".hydra", None):
        _fake_job(monkeypatch, tmp_path, config=b"a: 1\n", output_subdir=output_subdir)
        token = _CURRENT_CONFIG.set("abc123")
        try:
            assert _job_config(tmp_path / "pin.yaml") == "mushin:abc123"
        finally:
            _CURRENT_CONFIG.reset(token)


def test_job_config_elsewhere_is_the_saved_configs_hash(tmp_path, monkeypatch):
    """In a Hydra app mushin's runner did not launch: a hash of the config
    Hydra saved as the job started, and none without a snapshot."""
    _fake_job(monkeypatch, tmp_path, config=b"a: 1\n")
    one = _job_config(tmp_path / "pin.yaml")
    assert one.startswith("hydra:")
    # Inside the job's dir, at any depth: the same job's config.
    assert _job_config(tmp_path / "lightning_logs" / "pin.yaml") == one
    (tmp_path / ".hydra" / "config.yaml").write_bytes(b"a: 2\n")
    assert _job_config(tmp_path / "pin.yaml") not in (None, one)
    _fake_job(monkeypatch, tmp_path, output_subdir=None)
    assert _job_config(tmp_path / "pin.yaml") is None


def test_job_config_is_none_outside_the_job_and_its_dir(tmp_path, monkeypatch):
    import mushin._hydra as h

    monkeypatch.setattr(h, "job_context", lambda: None)
    assert _job_config(tmp_path / "pin.yaml") is None
    _fake_job(monkeypatch, tmp_path / "job", config=b"a: 1\n")
    assert _job_config(tmp_path / "elsewhere" / "pin.yaml") is None
