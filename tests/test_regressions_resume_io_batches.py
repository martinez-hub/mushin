# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for the fixes that the resume_io batch entries hold
outside the sweep records themselves: the rest of 0.10.0's defensive batch
(#118: a plot's figure, a tuning pin, the lazy submodules, an unknown
`correction=`, the MCP tools, a validation message), the rest of the
exploration review (#140: the cell count, `allow_incomplete`, `show`'s
sort), and the battery's scalar check (#115).

They live in other areas' code; they are here because the changelog entries
that hold them were assigned whole to this area."""

from __future__ import annotations

import importlib
import json
import math
import string
import tempfile
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

import mushin
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow, RobustnessCurve

_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


_json_values = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(max_size=6),
    lambda c: (
        st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=6), c, max_size=3)
    ),
    max_leaves=10,
)


# --------------------------------------------------------------------------
# #118 (0.10.0)


class _Curve(RobustnessCurve):
    @staticmethod
    def task(epsilon):
        return dict(result=100 - epsilon**2)


@pytest.fixture(scope="module")
def _curve(tmp_path_factory):
    wf = _Curve()
    wf.run(epsilon=[0, 1, 2], working_dir=str(tmp_path_factory.mktemp("curve")))
    return wf


@_SETTINGS
@given(
    # Neither of the curve's variables: `epsilon` plots, as a coordinate.
    metric=st.text(string.ascii_letters + "_", min_size=1, max_size=8).filter(
        lambda m: m not in ("result", "epsilon")
    ),
    group=st.none() | st.just("epsilon"),
)
@example(metric="does_not_exist", group=None)
def test_a_plot_that_raises_leaves_no_figure_open(_curve, metric, group):
    """Plotting a metric the curve does not have raises, and leaves as many
    matplotlib figures open as before, whatever the metric and grouping.

    Regression: 0.10.0 (313bed0, #118): `RobustnessCurve.plot` leaked the
    figure it created when assembling or plotting raised."""
    import matplotlib.pyplot as plt

    before = plt.get_fignums()
    with pytest.raises(KeyError, match=f"No variable named {metric!r}"):
        _curve.plot(metric, group=group)
    assert plt.get_fignums() == before


_yaml_documents = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | st.text(string.ascii_letters, max_size=6),
    lambda c: (
        st.lists(c, max_size=3)
        | st.dictionaries(
            st.text(string.ascii_letters, min_size=1, max_size=6), c, max_size=3
        )
    ),
    max_leaves=8,
)


@_SETTINGS
@given(
    document=st.lists(_yaml_documents, max_size=3)
    | st.dictionaries(
        st.text(string.ascii_letters, min_size=1, max_size=6),
        _yaml_documents,
        max_size=3,
    )
)
@example(document=[1, 2])
def test_a_tuning_pin_reads_back_as_written_whatever_its_shape(tmp_path, document):
    """A tuning pin file holding any YAML list or mapping reads back as that
    document, never raising, so the callers' `isinstance(pin, dict)` guard
    gives its "delete it or pass retune=True" error for a list.

    Regression: 0.10.0 (313bed0, #118): `_read_pin` wrapped the document in
    `dict(...)`, which raised an opaque TypeError or ValueError first."""
    import yaml

    from mushin._tuning import _read_pin

    path = _fresh(tmp_path) / "pin.yaml"
    path.write_text(yaml.safe_dump(document))
    assert _read_pin(path) == document


# A pin holding a bare YAML scalar (`64`), or bytes that are no YAML, is
# refused through both public tuners in tests/test_regressions_launchers_misc.py.


@pytest.mark.parametrize("name", ["llm", "lightning", "benchmark", "mcp", "testing"])
def test_every_subpackage_is_reached_lazily_from_the_package(name):
    """Each lazy subpackage name, asked of `mushin` (its module
    `__getattr__`), gives that subpackage's module. A finite set, so every
    member is checked rather than sampled.

    Regression: 0.10.0 (313bed0, #118): only `mushin.llm` was reachable this
    way; `mushin.benchmark` and the rest raised AttributeError after a bare
    `import mushin`."""
    assert mushin.__getattr__(name) is importlib.import_module(f"mushin.{name}")


@_SETTINGS
@given(
    correction=st.one_of(
        st.text(max_size=10),
        st.integers(),
        st.lists(st.sampled_from(["holm", "none"]), max_size=2),
    ).filter(lambda c: c not in ("holm", "bonferroni", "fdr_bh", "none"))
)
@example(correction="nope")
@example(correction="Holm")
def test_an_unknown_correction_is_refused_before_any_system_runs(correction):
    """`compare_llms` with any `correction=` that is not one it knows raises
    ValueError before calling a single system.

    Regression: 0.10.0 (313bed0, #118): the correction was checked after
    every (possibly token-spending) system call."""
    from mushin.llm import compare_llms

    calls = []

    def system(prompt, seed):
        calls.append(prompt)
        return prompt

    with pytest.raises(ValueError, match="unknown correction"):
        compare_llms(
            {"a": system, "b": system},
            [("q", "q")],
            metric=lambda out, ref: float(out == ref),
            correction=correction,
        )
    assert calls == []


@_SETTINGS
@given(manifest=_json_values, record=_json_values)
@example(manifest=[1, 2, 3], record="just a string")
@example(manifest={"cells": {"x=1": "failed"}}, record=[1])
def test_the_mcp_failure_and_provenance_tools_survive_any_json(
    tmp_path, manifest, record
):
    """The MCP server's `get_failures` and `get_provenance` read a run
    directory whose manifest and provenance record hold any JSON without
    raising, and list nothing they cannot read as a record.

    Regression: 0.10.0 (313bed0, #118): a manifest or record of the wrong
    type raised out of the tool."""
    from mushin.mcp.server import _get_failures, _get_provenance

    root = _fresh(tmp_path)
    (root / "mushin_sweep_manifest.json").write_text(json.dumps(manifest))
    (root / "0").mkdir()
    (root / "0" / "mushin_provenance.json").write_text(json.dumps(record))
    failures = _get_failures(root)
    provenance = _get_provenance(root, include_config=True)
    cells = manifest.get("cells") if isinstance(manifest, dict) else None
    if not isinstance(cells, dict):
        assert failures["count"] == 0
    assert provenance["num_runs"] == (1 if isinstance(record, dict) else 0)


@_SETTINGS
@given(
    name=st.text(min_size=1, max_size=8),
    value=st.integers() | st.floats(allow_nan=False) | st.binary(max_size=4),
    optional=st.booleans(),
)
@example(name="x", value=1, optional=True)
def test_a_type_error_message_reads_as_a_sentence(name, value, optional):
    """`value_check` refusing any value of the wrong type says "must be None
    or of type(s)" when None is allowed and "must be of type(s)" when not,
    never running words together.

    Regression: 0.10.0 (313bed0, #118): the optional message read "None
    orof type"."""
    from mushin._validate import value_check

    with pytest.raises(TypeError) as raised:
        value_check(name, value, type_=str, optional=optional)
    message = str(raised.value)
    lead = f"`{name}` must be {'None or ' if optional else ''}of type(s) `str`"
    assert message.startswith(lead), message


# --------------------------------------------------------------------------
# #140 (0.10.0)


class _Plain(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a, b=0, c=0):
        return dict(v=float(a + b + c))


@_SETTINGS
@given(
    axes=st.dictionaries(
        st.sampled_from(["a", "b", "c"]),
        st.lists(st.integers(0, 9), min_size=1, max_size=3, unique=True),
        min_size=1,
    ),
    raw=st.sets(st.sampled_from(["a", "b", "c"])),
)
@example(axes={"a": [0, 1, 2, 3]}, raw={"a"})
def test_the_cell_count_counts_an_axis_however_it_is_given(tmp_path, axes, raw):
    """A dry run counts the product of every swept axis's size as the
    sweep's cells, whether an axis is a `param=multirun(...)` keyword or a
    raw `overrides=[...]` entry.

    Regression: 0.10.0 (39bfef2, #140): an axis given only in `overrides=`
    was not counted, so `sample=`, the cell-count gate and the dry run all
    undercounted the grid."""
    assume("a" in axes)  # the task needs `a`
    kwargs = {k: multirun(v) for k, v in axes.items() if k not in raw}
    overrides = [f"+{k}={','.join(map(str, v))}" for k, v in axes.items() if k in raw]
    summary = _Plain().run(
        overrides=overrides,
        dry_run=True,
        working_dir=str(_fresh(tmp_path) / "s"),
        **kwargs,
    )
    assert summary["num_cells"] == math.prod(len(v) for v in axes.values())


@st.composite
def _incomplete(draw):
    """Scores of 2 or 3 methods over some seeds, with some cells missing.
    A method's scores are distinct, so none is constant over any seeds: a
    constant method is masked, over its own completed seeds (#147), which is
    another rule than the one this property checks."""
    methods = draw(st.integers(2, 3))
    seeds = draw(st.integers(3, 6))
    scores = draw(
        st.lists(
            st.lists(
                st.integers(0, 1000).map(lambda v: v / 1000),
                min_size=seeds,
                max_size=seeds,
                unique=True,
            ),
            min_size=methods,
            max_size=methods,
        )
    )
    missing = draw(
        st.sets(st.tuples(st.integers(0, methods - 1), st.integers(0, seeds - 1)))
    )
    for m, s in missing:
        scores[m][s] = math.nan
    return np.array(scores)


def _dataset(scores, methods, seeds) -> xr.Dataset:
    return xr.Dataset(
        {"acc": (("method", "seed"), scores)},
        coords={"method": list(methods), "seed": list(seeds)},
    )


@_SETTINGS
@given(scores=_incomplete(), test=st.sampled_from(["welch", "ttest_rel"]))
@example(
    scores=np.array([[1.0, 2.0, 3.0, 4.0, 5.0], [1.4, 2.6, 3.3, 4.5, np.nan]]),
    test="welch",
)
def test_an_incomplete_comparison_is_the_one_over_the_seeds_both_completed(
    scores, test
):
    """`compare_methods(allow_incomplete=True)` on a sweep with missing
    cells gives each pair of methods the p-value and effect size of the
    complete comparison of those two methods over the seeds both completed.

    Regression: 0.10.0 (39bfef2, #140): the missing cells went into the test,
    and every statistic came out NaN."""
    from mushin.benchmark import compare_methods

    names = [f"m{i}" for i in range(scores.shape[0])]
    seeds = list(range(scores.shape[1]))
    ds = _dataset(scores, names, seeds)
    ds.attrs["mushin_skipped"] = json.dumps(["some cell"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = compare_methods(ds, test=test, allow_incomplete=True)
        for _, row in out.iterrows():
            a, b = names.index(row.method_a), names.index(row.method_b)
            both = np.isfinite(scores[a]) & np.isfinite(scores[b])
            if both.sum() < 2:
                assert math.isnan(row.p_value)
                continue
            alone = compare_methods(
                _dataset(
                    scores[[a, b]][:, both],
                    [row.method_a, row.method_b],
                    [s for s, k in zip(seeds, both, strict=True) if k],
                ),
                test=test,
            ).iloc[0]
            for col in ("p_value", "effect_size", "mean_diff"):
                x, y = float(row[col]), float(alone[col])
                assert (math.isnan(x) and math.isnan(y)) or x == pytest.approx(y), (
                    col,
                    row,
                    alone,
                )


_SHOWN: dict = {}


class _Shown(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=_SHOWN[x])


@settings(_SETTINGS, max_examples=min(settings.default.max_examples, 25))
@given(
    values=st.lists(
        st.floats(-5, 5, allow_nan=False) | st.just(math.nan), min_size=1, max_size=5
    )
)
@example(values=[math.nan, 1.0, 3.0, 2.0])
def test_show_sorts_a_metric_with_nan_last(tmp_path, values):
    """`show(sort=metric)` lists the cells by that metric ascending, every
    NaN after every number, whatever the values; an unknown sort column
    raises rather than being ignored.

    Regression: 0.10.0 (39bfef2, #140): NaN broke the sort's total order
    (the order then depended on where the NaNs were), and an unknown column
    was silently ignored."""
    _SHOWN.clear()
    _SHOWN.update(enumerate(values))
    wd = _fresh(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _Shown().run(x=multirun(list(range(len(values)))), working_dir=str(wd))
    shown = [r["v"] for r in mushin.show(wd, sort="v").rows]
    numbers = sorted(v for v in values if not math.isnan(v))
    assert shown[: len(numbers)] == numbers
    assert all(math.isnan(v) for v in shown[len(numbers) :])
    assert len(shown) == len(values)
    with pytest.raises(ValueError, match="sort"):
        mushin.show(wd, sort="not_a_column")


# --------------------------------------------------------------------------
# #115 (0.10.0)


_many = st.lists(st.floats(allow_nan=False), max_size=5).filter(lambda v: len(v) != 1)


@_SETTINGS
@given(
    value=st.one_of(
        _many.map(np.array),
        _many.map(lambda v: np.array(v).reshape(-1, 1)),
        _many,
        _many.map(tuple),
        st.floats(allow_nan=False).map(np.array),  # a 0-d array: one value
        st.floats(allow_nan=False).map(np.float32),
    )
)
@example(value=np.array([1.0, 2.0]))
@example(value=[0.5, 0.25])
def test_a_battery_metric_is_refused_unless_it_is_one_value(value):
    """A battery metric's value is a float when it is a scalar (a numpy
    scalar or 0-d array), and any numpy array, list or tuple of another
    size than one is refused with the "must return scalar values" message.

    Regression: 0.10.0 (1d4b320, #115): a non-scalar numpy array or list
    failed with a raw cast error instead."""
    from mushin.benchmark._inference import _as_float

    if np.ndim(value) == 0:
        assert _as_float(value) == float(value)
    else:
        with pytest.raises(TypeError, match="battery metrics must return scalar"):
            _as_float(value)
