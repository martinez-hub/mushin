# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Override names are validated against the task signature before launch, so a
typo'd sweep axis (`lrate=` for a `lr` parameter) fails loudly instead of
silently adding a bogus constant dimension to the dataset."""

from __future__ import annotations

import pytest

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


def test_typod_override_name_raises_with_suggestion(tmp_path):
    # `lrate` is a typo for the `lr` parameter (which has a default). Previously
    # this ran fine and the dataset gained a fake `lrate` dimension of constant
    # values; now it must raise before launching, and point at the real name.
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr=0.1, seed=0):
            return dict(v=float(lr) + float(seed))

    wf = W()
    with pytest.raises(
        ValueError,
        match=r"override `lrate` does not match any task parameter; "
        r"did you mean 'lr'\?",
    ):
        wf.run(
            lrate=multirun([1.0, 2.0]),
            seed=multirun([0, 1]),
            working_dir=str(tmp_path / "s"),
        )
    # Refused before launch: no job ran, so nothing was written.
    assert not (tmp_path / "s").exists()


def test_typod_override_name_raises_for_decorator_sweep(tmp_path):
    @mushin.sweep
    def exp(lr=0.1, seed=0):
        return dict(v=float(lr) + float(seed))

    with pytest.raises(
        ValueError,
        match=r"override `lrate` does not match any task parameter; "
        r"did you mean 'lr'\?",
    ):
        exp.run(lrate=multirun([1.0, 2.0]), working_dir=str(tmp_path / "s"))
    assert not (tmp_path / "s").exists()


def test_valid_override_names_still_run(tmp_path):
    # Real parameter names (and a nested dotted path whose head is a real
    # parameter) must pass validation unharmed.
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(lr=0.1, model=None):
            return dict(v=float(lr))

    wf = W()
    wf.run(lr=multirun([0.1, 0.2]), working_dir=str(tmp_path / "s"))
    ds = wf.to_xarray()
    assert set(ds["v"].sizes) == {"lr"}


def test_deliberate_extra_override_not_a_typo_is_allowed(tmp_path):
    # mushin allows overrides beyond the task's own parameters (consumed by
    # pre_task, config groups, interpolations). A name that is NOT a near-miss of
    # a real parameter must pass — only likely typos are rejected.
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(epsilon=0.0, acc=0):
            return dict(v=float(epsilon))

    wf = W()
    wf.run(
        epsilon=multirun([0.1, 0.2]),
        extra_knob=multirun([1, 2]),
        working_dir=str(tmp_path / "s"),
    )
    ds = wf.to_xarray()
    assert {"epsilon", "extra_knob"} <= set(ds["v"].sizes)


def test_kwargs_task_accepts_any_override_name(tmp_path):
    # A name that is a near miss of no parameter is a deliberate extra, as
    # for any task. Under the default wrapper (mushin's `zen`) the task's
    # **kwargs receives none of the config's fields, so it reads its default:
    # `tests/test_swept_value_types.py` refuses a near miss for such a task.
    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(**kwargs):
            return dict(v=float(kwargs.get("anything", 0.0)))

    wf = W()
    wf.run(anything=multirun([1.0, 2.0]), working_dir=str(tmp_path / "s"))
    ds = wf.to_xarray()
    assert set(ds["v"].sizes) == {"anything"}
    assert ds["v"].values.tolist() == [0.0, 0.0]


def test_duplicate_sweep_values_via_raw_overrides_rejected(tmp_path):
    """Duplicate values in a raw `overrides=` sweep collapse to one combo key
    (silently dropping cells) — they must be rejected exactly like duplicate
    `multirun` kwarg values already are."""
    import pytest

    from mushin.workflows import MultiRunMetricsWorkflow

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            return dict(m=float(a))

    with pytest.raises(ValueError, match="duplicate sweep values"):
        W().run(overrides=["+a=1.0,1.0"], working_dir=str(tmp_path / "s"))
