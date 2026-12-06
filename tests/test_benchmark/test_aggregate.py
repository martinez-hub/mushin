import json
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from hypothesis import example, given
from hypothesis import strategies as st

from mushin.benchmark import compare_methods
from mushin.benchmark._aggregate import to_dataset
from mushin.benchmark._result import BenchmarkResult


def test_to_dataset_shape_and_values():
    results = {
        "ours": [{"accuracy": 0.9, "f1": 0.8}, {"accuracy": 0.92, "f1": 0.81}],
        "base": [{"accuracy": 0.7, "f1": 0.6}, {"accuracy": 0.72, "f1": 0.61}],
    }
    ds = to_dataset(results)

    assert set(ds.dims) == {"method", "seed"}
    assert ds.sizes == {"method": 2, "seed": 2}
    assert set(ds.data_vars) == {"accuracy", "f1"}
    assert list(ds["method"].values) == ["ours", "base"]
    assert float(ds["accuracy"].sel({"method": "ours"}).isel(seed=0)) == 0.9


def test_to_dataset_rejects_ragged_seed_counts():
    results = {"a": [{"acc": 0.9}, {"acc": 0.8}], "b": [{"acc": 0.7}]}
    with pytest.raises(ValueError, match="ragged"):
        to_dataset(results)


def test_to_dataset_rejects_mismatched_metric_keys():
    results = {"a": [{"acc": 0.9}], "b": [{"f1": 0.7}]}
    with pytest.raises(ValueError, match="ragged"):
        to_dataset(results)


def test_to_dataset_rejects_empty_seed_list_for_first_method():
    """Empty seed list for the first method should raise ValueError, not IndexError."""
    results = {"a": [], "b": [{"acc": 1.0}]}
    with pytest.raises(ValueError, match="a"):
        to_dataset(results)


# Method names numpy could store alike: short texts over an alphabet with NUL
# (numpy's fixed-width strings drop trailing NULs), and small integers (a mix
# of names of both types is stored as strings).
_NAME = st.one_of(st.text(alphabet="ab\x00", max_size=3), st.integers(-2, 2))


def _stored_as(name):
    """The text a name reads as once stored: str(), then numpy's NUL drop.
    Independent of numpy, so it checks numpy's conversion rather than
    repeating it."""
    return str(name).rstrip("\x00")


@given(names=st.lists(_NAME, min_size=1, max_size=5, unique=True))
@example(names=["a", "a\x00"])
@example(names=[1, "1"])
@example(names=["a", "a\x00", "b", "b\x00\x00"])
@example(names=[0, 1, 2])
def test_method_names_are_refused_iff_they_collide_as_labels(names):
    """`to_dataset` refuses method names that would share a `method` label,
    naming every colliding name; otherwise every method keeps its own label
    and its own values, and the comparison table and summary name each method
    by its label, whatever the labels' type (integer ids included).

    Regression: S04. Names differing only by a trailing NUL collapsed to one
    label, and compare_methods then compared a method with itself; integer
    labels made compare_methods and summary() raise KeyError."""
    results = {
        name: [{"x": float(10 * i + s)} for s in range(3)]
        for i, name in enumerate(names)
    }
    groups = {}
    for name in names:
        groups.setdefault(_stored_as(name), []).append(name)
    colliding = [g for g in groups.values() if len(g) > 1]
    if colliding:
        with pytest.raises(ValueError, match="method names collide") as e:
            to_dataset(results)
        for group in colliding:
            for name in group:
                assert repr(name) in str(e.value)
        return
    ds = to_dataset(results)
    labels = [str(v) for v in ds["method"].values]
    assert labels == [_stored_as(n) for n in names]
    for i, name in enumerate(names):
        assert ds["x"].isel({"method": i}).values.tolist() == [
            10 * i + s for s in range(3)
        ]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # seed-count and constancy notices
        table = compare_methods(ds, test="welch")
    for row in table.itertuples():
        a, b = labels.index(row.method_a), labels.index(row.method_b)
        assert row.mean_diff == pytest.approx(10.0 * (a - b))
    result = BenchmarkResult(ds, table)
    summary = result.summary(reference=labels[-1])
    assert summary["method"].tolist() == labels
    assert summary["mean"].tolist() == [10 * i + 1 for i in range(len(names))]
    if all(isinstance(n, int) for n in names):  # an integer id names its method
        assert result.summary(reference=names[-1]).equals(summary)


def test_metric_names_that_read_alike_are_refused():
    results = {"a": [{1: 1.0, "1": 2.0}], "b": [{1: 1.0, "1": 3.0}]}
    with pytest.raises(ValueError, match=re.escape("1 and '1' read '1'")):
        to_dataset(results)


def test_compare_methods_refuses_a_dataset_whose_labels_read_alike():
    values = np.arange(10.0).reshape(2, 5)
    ds = xr.Dataset(
        {"acc": (("method", "seed"), values)},
        coords={"method": ["a", "a"], "seed": range(5)},
    )
    with pytest.raises(ValueError, match=r"'a' \(2 labels\)"):
        compare_methods(ds, test="welch")
    ds = xr.Dataset(
        {1: (("method", "seed"), values), "1": (("method", "seed"), values)},
        coords={"method": ["a", "b"], "seed": range(5)},
    )
    with pytest.raises(ValueError, match="metric names collide"):
        compare_methods(ds, test="welch")


def test_no_code_selects_a_method_with_the_sel_keyword():
    """Selecting with ``.sel(method=...)`` passes ``method`` as xarray's own
    keyword (how to match inexact labels), not as the coordinate: it selects
    nothing and returns every method. Four tests did so, and still passed,
    reading the first method's value with ``.values.ravel()[0]``; they
    checked less than they seemed to. Code selects a method with
    ``.sel({"method": name})``."""
    root = Path(__file__).resolve().parents[2]
    keyword = re.compile(r"\.sel\(\s*method\s*=\s*[\"'\w]")
    offenders = []
    for top in ("src", "tests", "examples"):
        for path in sorted((root / top).rglob("*.py")):
            for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if keyword.search(line):
                    offenders.append(f"{path.relative_to(root)}:{n}")
    for path in sorted((root / "docs" / "notebooks").glob("*.ipynb")):
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for k, cell in enumerate(cells):
            if cell["cell_type"] == "code" and keyword.search("".join(cell["source"])):
                offenders.append(f"{path.relative_to(root)} cell {k}")
    assert offenders == []
