# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Property tests for fixed bugs in the on-disk sweep records, at the seams
where each fix lives: the metrics file's JSON coercion and its reader, the
atomic write and the Windows wait, the sweep manifest, a cell's status record
and the resume context built from it, and the checkpoint a cell is handed.

The sweep-level properties (reload against run, resume against fresh run) are
in ``test_regressions_resume_io_reload.py`` and
``test_regressions_resume_io_resume.py``."""

from __future__ import annotations

import datetime
import functools
import json
import math
import os
import tempfile
import types
import warnings
from collections import UserDict
from collections.abc import Mapping
from pathlib import Path, PurePosixPath
from unittest import mock

import numpy as np
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from omegaconf import ListConfig, OmegaConf
from omegaconf.errors import OmegaConfBaseException

from _sweep_files import as_before_records
from mushin import _sweep_io, multirun
from mushin._resume import (
    STATUS_FILE,
    ResumeContext,
    build_resume_context,
    discover_last_ckpt,
    read_cell_status,
    sidecar_state,
    write_cell_status,
)
from mushin._sweep_io import (
    MANIFEST_FILE,
    METRICS_FILE,
    Manifest,
    combo_key,
    read_metrics_sidecar,
    remove_sidecar,
    write_metrics_sidecar,
)
from mushin.workflows import MultiRunMetricsWorkflow, _kept_fingerprint, _PriorCells

# Each example writes into a fresh directory of its own under the test's
# tmp_path, so the function-scoped fixture is safe to share across examples.
_SETTINGS = settings(
    deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture]
)


def _fresh(tmp_path) -> Path:
    return Path(tempfile.mkdtemp(dir=tmp_path))


# --------------------------------------------------------------------------
# What a metrics file reads back as, computed without mushin: the oracle the
# round-trip properties compare the sidecar's reader against.

_TAG = "__mushin_nonfinite__"
# Biased to the names numpy's and torch's values answer to: a mapping that
# answers attribute access with its keys (a DictConfig) holds them as keys.
_ARRAY_NAMES = ("item", "ndim", "tolist", "size")
_keys = (st.sampled_from(_ARRAY_NAMES) | st.text(max_size=6)).filter(
    lambda k: k != _TAG
)
_floats = st.floats(allow_nan=True, allow_infinity=True)
# The values OmegaConf can hold, for the DictConfig / ListConfig containers.
_plain_leaves = (
    st.none() | st.booleans() | st.integers() | _floats | st.text(max_size=6)
)
_numpy_leaves = st.one_of(
    _floats.map(np.float64),
    st.floats(width=32, allow_nan=True, allow_infinity=True).map(np.float32),
    st.integers(-(2**31), 2**31 - 1).map(np.int32),
    st.integers(-(2**63), 2**63 - 1).map(np.int64),
    st.booleans().map(np.bool_),
    st.lists(_floats, max_size=3).map(np.array),
    st.lists(st.integers(-100, 100), max_size=3).map(np.array),
)
_other_leaves = st.one_of(
    st.datetimes(),
    st.dates(),
    st.text(max_size=4).map(lambda t: PurePosixPath("runs", t or "a")),
)
_leaves = _plain_leaves | _numpy_leaves | _other_leaves
_plain_trees = st.recursive(
    _plain_leaves,
    lambda c: st.lists(c, max_size=3) | st.dictionaries(_keys, c, max_size=3),
    max_leaves=8,
)
# OmegaConf reads "???" as a missing value and "${...}" as an interpolation,
# which a task's metrics never hold as such: its containers get other text.
_config_trees = st.recursive(
    _plain_leaves.filter(
        lambda v: not (isinstance(v, str) and ("$" in v or "???" in v))
    ),
    lambda c: st.lists(c, max_size=3) | st.dictionaries(_keys, c, max_size=3),
    max_leaves=8,
)


def _containers(children):
    """Every container a task's metrics may nest: dicts, lists and tuples, the
    Mappings a run takes as metrics (#369), and OmegaConf's containers, which
    hold only the plain values they accept."""
    dicts = st.dictionaries(_keys, children, max_size=3)
    return st.one_of(
        dicts,
        st.lists(children, max_size=3),
        st.lists(children, max_size=3).map(tuple),
        dicts.map(UserDict),
        dicts.map(types.MappingProxyType),
        st.dictionaries(_keys, _config_trees, max_size=3).map(OmegaConf.create),
        st.lists(_config_trees, max_size=3).map(OmegaConf.create),
    )


_metric_trees = st.recursive(_leaves, _containers, max_leaves=10)
_metrics = st.dictionaries(_keys, _metric_trees, max_size=4) | _containers(
    _metric_trees
).filter(lambda m: isinstance(m, Mapping))


def _as_read_back(v):
    """``v`` as a metrics file holds it once read: a numpy scalar as its
    Python value and an array as a list, every Mapping as a dict with text
    keys, a tuple or ListConfig as a list, NaN and a None as NaN (the one
    lossy case), an infinity with its sign, and any other object as its
    text."""
    if isinstance(v, np.ndarray):
        return [_as_read_back(x) for x in v.tolist()]
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, Mapping):
        return {str(k): _as_read_back(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, ListConfig)):
        return [_as_read_back(x) for x in v]
    if v is None:
        return math.nan
    if isinstance(v, (bool, int, float, str)):
        return v
    return str(v)


def _same(a, b) -> bool:
    """Equality with NaN equal to NaN, and types kept apart that ``==``
    confuses (True and 1, 1 and 1.0)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    return a == b


def _strict_json(text: str):
    """Parse ``text`` as strict JSON: the NaN and Infinity literals Python's
    json module accepts are not JSON, and a strict parser rejects them."""

    def reject(literal):
        raise ValueError(f"not strict JSON: {literal}")

    return json.loads(text, parse_constant=reject)


@_SETTINGS
@given(metrics=_metrics)
@example(metrics={"counts": {"tp": np.int64(5), "rate": np.float32(0.5)}})
@example(metrics={"acc": math.nan, "loss": [1.0, math.inf], "gain": -math.inf})
@example(metrics={"when": datetime.datetime(2026, 1, 1), "where": PurePosixPath("r")})
@example(metrics={"nested": UserDict({"a": types.MappingProxyType({"b": 1.0})})})
@example(metrics=UserDict({"v": OmegaConf.create({"w": [1, 2]})}))
# The reported input (the Hydra 1.4 run): a DictConfig holding `tolist`,
# which attribute access answers with the key's value.
@example(metrics=OmegaConf.create({"tolist": None}))
def test_a_metrics_file_reads_back_what_the_task_returned(tmp_path, metrics):
    """Any metrics a task returns, of any nesting of dicts, lists, numpy,
    Mappings and OmegaConf containers, write without raising to a strict-JSON
    file that reads back as the same values (NaN and +-Inf as themselves,
    floats, so a resumed column stays float).

    Regression: 0.10.0 (1d4b320, #115): a nested numpy value crashed the write
    of a cell that had succeeded, and NaN/Infinity were written as non-JSON
    literals. Regression: 0.10.1 (b0ae7e0, #145): +-Inf read back as NaN.
    Regression: 0.20.0 (c3b578c, #387): a nested Mapping other than a dict
    was written as its text. Regression: unreleased: a DictConfig holding a
    `tolist` key was taken for a numpy array, and its value called."""
    d = _fresh(tmp_path)
    write_metrics_sidecar(d, metrics)
    stored = _strict_json((d / METRICS_FILE).read_text(encoding="utf-8"))
    assert isinstance(stored, dict)
    back = read_metrics_sidecar(d)
    assert _same(back, _as_read_back(metrics)), (back, metrics)


class _AttrDict(dict):
    """An attribute-access mapping, as addict's, Box's and EasyDict's are: an
    attribute it does not have is its key's value."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError:
            raise AttributeError(name) from None


class _Spy:
    """A value that records each call: a reader that takes the mapping
    holding it for a numpy or torch value calls it as that value's method."""

    calls: list = []

    def __call__(self, *args, **kwargs):
        _Spy.calls.append(args)
        return 0

    def __repr__(self) -> str:
        return "<spy>"


_SPY = _Spy()
_PLAIN = st.none() | st.booleans() | st.integers(-5, 5) | st.text(max_size=3)


def _a_dictconfig_keeps(value) -> bool:
    """Whether a DictConfig gives ``value`` back as itself: not the string
    "???", which OmegaConf holds as a missing value, nor one with "${",
    which it reads as an interpolation (reading either raises). Asked of
    OmegaConf, so a release that reads more strings so is followed."""
    try:
        return OmegaConf.create({"v": value})["v"] == value
    except OmegaConfBaseException:
        return False


@st.composite
def _array_named_mappings(draw):
    """A mapping whose keys include the names numpy's and torch's values
    answer to (``item``, ``ndim``, ``tolist``, ``size``), with any values,
    as a dict, a DictConfig or an attribute-access dict (the latter two
    answer attribute access with a key's value); a dict's values may be a
    callable that records its calls."""
    kind = draw(st.sampled_from(["dict", "DictConfig", "attribute dict"]))
    names = draw(st.lists(st.sampled_from(_ARRAY_NAMES), min_size=1, unique=True))
    # A DictConfig's values are those it holds as themselves: a plain dict
    # of them is what each reader is checked against. Regression: drew
    # {"item": "???"}, whose plain dict the test could not build (CI's
    # hydra-prerelease job on #610).
    values = (
        _PLAIN.filter(_a_dictconfig_keeps)
        if kind == "DictConfig"
        else _PLAIN | st.just(_SPY)
    )
    plain = {name: draw(values) for name in names}
    if draw(st.booleans()):
        plain["ndim"] = 0  # as a 0-d numpy value's
    if kind == "DictConfig":
        return OmegaConf.create(plain)
    return _AttrDict(plain) if kind == "attribute dict" else plain


@_SETTINGS
@given(m=_array_named_mappings())
@example(m=OmegaConf.create({"tolist": None}))
@example(m={"item": "???", "size": "${"})  # OmegaConf's marks, in a plain dict
@example(m=OmegaConf.create({"item": 1, "ndim": 0}))
@example(m=_AttrDict({"item": _SPY, "ndim": 0, "tolist": _SPY, "size": 1}))
def test_a_mapping_with_array_method_keys_is_read_as_a_mapping(tmp_path, m):
    """A mapping a task returns, or a swept value, whose keys are named as
    numpy's and torch's methods and attributes (`item`, `ndim`, `tolist`,
    `size`) is a mapping to every reader: the metrics writer, the reload's
    coordinate and value readers, the override and combo writers, a cell's
    record, and compare's metric reading take it as its keys and values, as
    they take a plain dict, and never call one of its values.

    Regression: unreleased: each recognised a numpy or torch value by an
    instance attribute (`hasattr(v, "tolist")`), which a DictConfig or an
    attribute-access dict answers with its key, so its value was called
    (TypeError: 'NoneType' object is not callable), or the mapping read as
    a 0-d scalar."""
    from mushin.benchmark._inference import _as_float
    from mushin.workflows import (
        _plain_value,
        _scalar_repr,
        _to_override_element,
        _unwrap_scalar,
    )

    _Spy.calls.clear()
    plain = dict(m)
    # The metrics writer and reader.
    d, e = _fresh(tmp_path), _fresh(tmp_path)
    write_metrics_sidecar(d, m)
    write_metrics_sidecar(e, plain)
    assert _same(read_metrics_sidecar(d), read_metrics_sidecar(e))
    # The reload's coordinate and value readers, and the override writer.
    assert _unwrap_scalar(m) is m
    # A dict keyed by its items in key order (`_in_key_order`), as a plain
    # dict of them is.
    assert _scalar_repr(m) == (type(m).__name__, _scalar_repr(plain)[1])
    assert _plain_value(m) == _plain_value(plain)
    assert _to_override_element(m) == _to_override_element(plain)
    # The combo and record writers.
    assert combo_key({"p": m}) == combo_key({"p": plain})
    write_cell_status(d, status="completed", combo={"p": m}, attempt=1)
    write_cell_status(e, status="completed", combo={"p": plain}, attempt=1)
    assert _same(read_cell_status(d)["combo"], read_cell_status(e)["combo"])
    # Compare's metric reading: no number, refused as one.
    with pytest.raises(TypeError, match="which is not a number"):
        _as_float(m)
    assert _Spy.calls == []


@_SETTINGS
@given(metrics=st.dictionaries(_keys, _plain_trees, max_size=4))
@example(metrics={"v": math.inf, "w": -math.inf, "u": math.nan})
def test_the_default_loader_reads_a_metrics_file_as_its_reader_does(tmp_path, metrics):
    """``metric_load_fn``, the loader ``load_from_dir`` uses by default, reads
    any metrics file mushin writes exactly as the sidecar reader does,
    non-finite values decoded.

    Regression: 0.10.0 (05f1d8c, #125): the default loader was torch.load and
    raised UnpicklingError on the JSON metrics file. Regression: 0.10.1
    (b0ae7e0, #145): it returned the +-Inf marker undecoded."""
    d = _fresh(tmp_path)
    write_metrics_sidecar(d, metrics)
    loaded = MultiRunMetricsWorkflow.metric_load_fn(d / METRICS_FILE)
    assert _same(dict(loaded), read_metrics_sidecar(d))


# --------------------------------------------------------------------------
# The Windows wait for a file another process holds (#357).


class _Held:
    """Make ``Path.replace`` onto, and ``Path.unlink`` of, one file raise
    PermissionError ``times`` times, as Windows does while another process
    has the file open, then behave as usual."""

    def __init__(self, target: Path, times: int):
        self.target, self.left = target, times

    def _guard(self, real, path, *args, **kwargs):
        if self.left > 0:
            self.left -= 1
            raise PermissionError(13, "Access is denied", str(path))
        return real(path, *args, **kwargs)

    def __enter__(self):
        real_replace, real_unlink = Path.replace, Path.unlink

        def replace(src, dst):
            if Path(dst) == self.target:
                return self._guard(real_replace, src, dst)
            return real_replace(src, dst)

        def unlink(path, missing_ok=False):
            if Path(path) == self.target:
                return self._guard(real_unlink, path, missing_ok=missing_ok)
            return real_unlink(path, missing_ok=missing_ok)

        self._patches = [
            mock.patch.object(Path, "replace", replace),
            mock.patch.object(Path, "unlink", unlink),
        ]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *exc):
        for p in reversed(self._patches):
            p.stop()


@_SETTINGS
@given(
    held=st.integers(0, len(_sweep_io._HELD_WAITS) + 2),
    old=st.dictionaries(_keys, _plain_trees, max_size=2),
    new=st.dictionaries(_keys, _plain_trees, max_size=2),
)
@example(held=1, old={"v": 1.0}, new={"v": 2.0})
@example(held=len(_sweep_io._HELD_WAITS), old={"v": 1.0}, new={"v": 2.0})
def test_a_sidecar_write_or_removal_outlasts_a_reader_on_windows(
    tmp_path, monkeypatch, held, old, new
):
    """On Windows, a write or removal of a sidecar a reader holds open waits
    while it is held, for about two seconds: held for fewer tries than the
    waits, the write lands and the removal takes the file; held longer, the
    write raises and leaves the earlier file whole, and the removal reports
    the file is still there.

    Regression: 0.20.0 (00156a3, #358): a reader such as `mushin.show`
    failed the cell whose record it read, and an earlier metrics file a
    failed or skipped cell should drop stayed beside the new record."""
    monkeypatch.setattr(_sweep_io, "_WINDOWS", True)
    # The waits themselves are not under test; a sleep would only slow it.
    monkeypatch.setattr(_sweep_io, "time", types.SimpleNamespace(sleep=lambda s: None))
    waits = len(_sweep_io._HELD_WAITS)
    d = _fresh(tmp_path)
    target = d / METRICS_FILE
    write_metrics_sidecar(d, old)

    with _Held(target, held):
        if held <= waits:
            write_metrics_sidecar(d, new)
        else:
            with pytest.raises(PermissionError):
                write_metrics_sidecar(d, new)
    expected = new if held <= waits else old
    assert _same(read_metrics_sidecar(d), _as_read_back(expected))
    assert [p.name for p in d.iterdir()] == [METRICS_FILE]  # no temp file left

    with _Held(target, held):
        gone = remove_sidecar(target)
    assert gone is (held <= waits)
    assert target.exists() is (held > waits)


# --------------------------------------------------------------------------
# Atomic writes and the sweep manifest (#109).


@_SETTINGS
@given(first=_plain_trees, second=_plain_trees)
@example(first={"cells": {"x=1": {"dir": "0"}}}, second={"cells": {}})
def test_two_writers_of_one_sidecar_never_clobber_each_other(
    tmp_path, monkeypatch, first, second
):
    """Two writers of the same sidecar, one running whole between the
    other's temp write and its replace (two resumes of one working_dir), both
    succeed, the file holds one of the two payloads whole, and no temp file
    is left behind.

    Regression: 0.9.0 (78e8386, #109): a fixed `<file>.tmp` name let one
    writer truncate the other's temp file and rename it away, so the other's
    replace raised or moved half-written JSON over the target."""
    d = _fresh(tmp_path)
    target = d / MANIFEST_FILE
    real = _sweep_io._while_held
    interleaved = []

    def held(operation):
        # The first writer's replace is about to run: the second writer
        # writes and replaces first, wholly.
        if not interleaved:
            interleaved.append(1)
            _sweep_io._atomic_write_json(target, second)
        real(operation)

    monkeypatch.setattr(_sweep_io, "_while_held", held)
    _sweep_io._atomic_write_json(target, first)
    monkeypatch.setattr(_sweep_io, "_while_held", real)
    assert interleaved
    assert json.loads(target.read_text(encoding="utf-8")) == _strict_json(
        json.dumps(_sweep_io._json_normalize(first), allow_nan=False)
    )
    assert [p.name for p in d.iterdir()] == [MANIFEST_FILE]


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
# A manifest as a mid-write kill leaves it (any prefix of a real one), any
# bytes, or JSON of another shape than mushin writes: a list, or cells that
# are not a mapping of mappings.
_real_manifest = json.dumps(
    {
        "schema": 1,
        "params": ["x"],
        "cells": {"x=1": {"dir": "0", "status": "completed"}},
    }
).encode()
_damaged_manifests = st.one_of(
    st.integers(0, len(_real_manifest) - 1).map(lambda n: _real_manifest[:n]),
    st.binary(max_size=40),
    _json_values.filter(lambda v: not isinstance(v, dict)).map(
        lambda v: json.dumps(v).encode()
    ),
    _json_values.filter(lambda c: not isinstance(c, dict) or c).map(
        lambda c: json.dumps({"schema": 1, "params": ["x"], "cells": c}).encode()
    ),
)


@_SETTINGS
@given(
    manifest=_damaged_manifests,
    statuses=st.lists(
        st.sampled_from(["completed", "failed", "skipped", "running"]),
        min_size=1,
        max_size=4,
    ),
)
@example(manifest=_real_manifest[:20], statuses=["completed", "failed"])
@example(manifest=b"[1, 2]", statuses=["completed"])
def test_a_damaged_manifest_never_costs_a_resume_its_completed_cells(
    tmp_path, manifest, statuses
):
    """Whatever a damaged manifest holds (a write cut short, bytes that are
    not JSON, JSON of the wrong shape), reading it does not raise, and a
    resume still finds every cell whose own record says it completed, in its
    own dir.

    Regression: 0.9.0 (78e8386, #109): a manifest truncated by a kill raised
    JSONDecodeError and made the sweep un-resumable. Regression: 0.10.1
    (b0ae7e0, #145): a valid-JSON manifest of the wrong shape crashed."""
    root = _fresh(tmp_path)
    for i, status in enumerate(statuses):
        write_cell_status(root / str(i), status=status, combo={"x": i}, attempt=1)
    (root / MANIFEST_FILE).write_bytes(manifest)

    loaded = Manifest.load_or_new(root, ["x"])
    assert isinstance(loaded.cells, dict)
    assert all(isinstance(v, dict) for v in loaded.cells.values())
    completed = _PriorCells.from_manifest(Manifest.from_cell_status(root, ["x"]))
    for i, status in enumerate(statuses):
        if status == "completed":
            assert completed.completed[combo_key({"x": i})] == str(i)


# Not `cells`: its shapes are the property above's.
_MANIFEST_FIELDS = ("params", "tags", "notes", "interpolated", "run_id")


@_SETTINGS
@given(
    fields=st.dictionaries(st.sampled_from(_MANIFEST_FIELDS), _json_values, min_size=1)
)
@example(fields={"params": None})
@example(fields={"tags": "ab"})
@example(fields={"params": [["x"]]})
@example(fields={"tags": 3, "notes": ["n"], "interpolated": [1]})
def test_a_manifest_with_a_field_of_another_type_degrades_like_a_damaged_one(
    tmp_path, fields
):
    """Any valid-JSON manifest reads without raising, as one of the wrong
    shape does (#145), whatever type each of its fields holds: a field of
    another type than mushin writes reads as absent, field by field (a
    string `tags` is not read as its characters), and the cells' own records
    still give the resume its completed cells.

    Regression: unreleased (found by the property above): a `params` or
    `tags` that is not a list made Manifest.load_or_new raise TypeError, so
    every resume of the sweep raised before it read the cells' records."""
    root = _fresh(tmp_path)
    write_cell_status(root / "0", status="completed", combo={"x": 0}, attempt=1)
    (root / MANIFEST_FILE).write_text(json.dumps({"schema": 1, **fields}))

    loaded = Manifest.load_or_new(root, ["x"])
    strings = lambda v: isinstance(v, list) and all(isinstance(s, str) for s in v)  # noqa: E731
    assert loaded.params == (
        fields["params"] if strings(fields.get("params")) else ["x"]
    )
    assert loaded.tags == (fields["tags"] if strings(fields.get("tags")) else [])
    notes = fields.get("notes")
    assert loaded.notes == (notes if isinstance(notes, str) else None)
    interpolated = fields.get("interpolated")
    assert loaded.interpolated == (
        interpolated if isinstance(interpolated, dict) else None
    )
    run_id = fields.get("run_id")
    assert loaded.run_id == (run_id if isinstance(run_id, str) else None)
    assert isinstance(loaded.cells, dict)

    completed = _PriorCells.from_manifest(Manifest.from_cell_status(root, ["x"]))
    assert completed.completed == {combo_key({"x": 0}): "0"}


class _Halves(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(v=x + 0.5)


@_SETTINGS
@given(
    entry=st.fixed_dictionaries(
        {"dir": _json_values, "status": _json_values},
        optional={"others": _json_values, "error": _json_values},
    )
)
@example(entry={"dir": 7, "status": "completed"})  # the reported case
@example(entry={"dir": "0", "status": "completed", "others": "01"})
@example(entry={"dir": "", "status": "completed"})
def test_a_manifest_cell_entry_of_another_type_degrades_like_a_damaged_one(
    tmp_path, entry
):
    """A manifest's cell entry whose fields hold any JSON (a hand edit,
    another tool's file) reads field by field as mushin writes them: each
    field of another type reads as absent alone; a resume of the sweep
    under ``on_error="nan"`` then never raises over it, and the other cells'
    entries stand.

    Regression: unreleased (R15): a cell entry whose ``dir`` was a number
    made the resume raise TypeError for the whole sweep, before any job
    ran."""
    root = _fresh(tmp_path)
    _Halves().run(x=multirun([1, 2]), working_dir=str(root))
    # A sweep from before records: its manifest alone says where each cell
    # completed. (A manifest that names its run was written by a mushin that
    # records every cell: a cell of it with no record lost it since.)
    as_before_records(root)
    manifest = json.loads((root / MANIFEST_FILE).read_text())
    manifest["cells"]["x=1"] = entry
    (root / MANIFEST_FILE).write_text(json.dumps(manifest))

    loaded = Manifest.load_or_new(root, ["x"]).cells
    for v in loaded.values():
        assert isinstance(v.get("dir", "-"), str) and v.get("dir", "-")
        assert isinstance(v.get("status", ""), str)
        assert isinstance(v.get("error", ""), str)
        others = v.get("others", [])
        assert isinstance(others, list) and all(isinstance(o, str) for o in others)
    for field, value in entry.items():  # what fits is read as written
        if field in loaded["x=1"]:
            assert loaded["x=1"][field] == value
    assert loaded["x=2"] == manifest["cells"]["x=2"]  # the others stand

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        wf = _Halves()
        wf.run(x=multirun([1, 2]), working_dir=str(root), resume=True, on_error="nan")
    assert wf.to_xarray()["v"].values.tolist() == [1.5, 2.5]


@_SETTINGS
@given(
    cells=st.dictionaries(
        st.text(min_size=1, max_size=4),
        st.fixed_dictionaries(
            {
                "dir": st.text(min_size=1, max_size=3),
                "status": st.sampled_from(
                    ["completed", "failed", "skipped", "running"]
                ),
            },
            optional={"error": st.text(max_size=20)},
        ),
        max_size=6,
    )
)
def test_a_resume_ships_its_workers_only_the_completed_cells(cells):
    """The view of the prior sweep a resuming runner carries to each worker
    holds the completed cells and their dirs, and nothing of the others.

    Regression: 0.9.0 (5cb4062, #111): the runner carried the whole
    manifest, failed cells and error texts included, to every worker of an
    out-of-process launcher: O(N^2) bytes over an N-cell sweep."""
    prior = _PriorCells.from_manifest(Manifest(Path("root"), ["x"], cells=cells))
    assert prior.completed == {
        k: v["dir"] for k, v in cells.items() if v["status"] == "completed"
    }
    # `others`: a cell's older completed records, when it has more than one
    # (none in a manifest, one record per cell); completed cells only.
    assert set(prior.__slots__) == {"root", "params", "completed", "others"}
    assert prior.others == {}


# --------------------------------------------------------------------------
# A cell's status record, as damaged as valid JSON allows (#118).

_records = st.one_of(
    _json_values,
    st.fixed_dictionaries(
        {},
        optional={
            "status": _json_values,
            "combo": st.just({"x": 1}) | _json_values,
            "attempt": _json_values,
            "foreign_ckpts": _json_values,
            "job_num": _json_values,
            "choices": _json_values,
        },
    ),
)


def _is_this_cell(record) -> bool:
    """Whether ``record`` is the record of cell x=1, an int: a stored 1.0 or
    true is another cell's, as `combo_key` tells them apart."""
    combo = record.get("combo") if isinstance(record, dict) else None
    return (
        isinstance(combo, dict)
        and combo.keys() == {"x"}
        and type(combo["x"]) is int
        and combo["x"] == 1
    )


def _expected_attempt(record) -> int:
    """The next attempt: one past the record's when it is this cell's and
    its attempt is a count as written (a non-negative int, not a bool), else
    a fresh one."""
    if not _is_this_cell(record):
        return 1
    attempt = record.get("attempt")
    if type(attempt) is int and attempt >= 0:
        return attempt + 1
    return 1


@_SETTINGS
@given(record=_records)
@example(record={"status": "failed", "combo": {"x": 1}, "attempt": None})
@example(record={"status": "failed", "combo": {"x": 1}, "attempt": "3"})
@example(record={"status": "failed", "combo": {"x": 1}, "attempt": True})
@example(record={"status": "failed", "combo": {"x": 1}, "attempt": 2.0})
@example(record={"status": "failed", "combo": {"x": 1}, "attempt": -4})
@example(record={"status": "failed", "combo": {"x": 1}})
@example(record=[1, 2])
@example(record={"status": "completed", "combo": "x=1"})
def test_a_status_record_of_any_shape_degrades_instead_of_crashing_a_resume(
    tmp_path, record
):
    """Any valid-JSON status record reads as a dict or as no record; the
    resume context built from it is a fresh attempt unless it is this cell's,
    whose attempt then follows the record's when that is a count as written
    (a non-negative int: not a bool, a float or a string of digits); and
    rebuilding the manifest from the records skips one it cannot key.

    Regression: 0.10.0 (313bed0, #118): a non-dict record crashed on `.get`,
    a null or "3" attempt raised inside the task wrapper, and a record whose
    combo is not a mapping crashed `Manifest.from_cell_status`."""
    root = _fresh(tmp_path)
    d = root / "0"
    d.mkdir()
    (d / STATUS_FILE).write_text(json.dumps(record))

    read = read_cell_status(d)
    assert read is None or isinstance(read, dict)
    rc = build_resume_context(d, {"x": 1})
    assert isinstance(rc, ResumeContext)
    assert rc.attempt == _expected_attempt(record)
    assert rc.is_resume is _is_this_cell(record)
    rebuilt = Manifest.from_cell_status(root, ["x"])
    if not (isinstance(record, dict) and isinstance(record.get("combo"), dict)):
        assert rebuilt.cells == {}
    sidecar_state(d)  # never raises either


@_SETTINGS
@given(exponent=st.integers(309, 5000), sign=st.sampled_from(["", "-"]))
@example(exponent=400, sign="")
def test_an_attempt_past_a_floats_range_degrades_too(tmp_path, exponent, sign):
    """A record's attempt that is a valid JSON number past a float's range
    degrades to a fresh attempt, as any other unusable attempt does.

    Regression: unreleased (found by the property above): 1e400 reads as
    inf, and `int(inf)` raised OverflowError, which failed the cell."""
    d = _fresh(tmp_path)
    attempt = f"{sign}1e{exponent}"
    (d / STATUS_FILE).write_text(
        f'{{"status": "failed", "combo": {{"x": 1}}, "attempt": {attempt}}}'
    )
    assert build_resume_context(d, {"x": 1}).attempt == 1


# --------------------------------------------------------------------------
# The checkpoint a cell is handed (#390, #399).

_COMBOS = ({"x": 1}, {"x": 2}, {"x": 3})
# A run's config, task code and the project code its task reaches.
_FINGERPRINTS = (("a", "c", "m"), ("b", "c", "m"), ("a", "d", "m"), ("a", "c", "n"))
_CKPTS = ("last.ckpt", "epoch=1.ckpt", "epoch=2.ckpt")

_attempts = st.tuples(
    st.integers(0, len(_COMBOS) - 1),  # the cell
    st.sampled_from([None, *_CKPTS]),  # the checkpoint it writes, if any
    st.sampled_from(["completed", "failed"]),
)
# Runs, each under one config and code (a fingerprint), each running a
# few attempts of cells that share one directory, as cells of sweeps over
# other grids in one working_dir do.
_runs = st.lists(
    st.tuples(st.integers(0, len(_FINGERPRINTS) - 1), st.lists(_attempts, max_size=3)),
    min_size=1,
    max_size=5,
)


class _Dir:
    """One cell directory, written as the task runner writes it, with a
    clock for the checkpoints' times so a newer one is always newer."""

    def __init__(self, path: Path):
        self.path = path
        self.owner: dict[str, tuple] = {}  # checkpoint name -> (cell, fingerprint)
        self.now = 1_600_000_000 * 10**9

    def writer(self, run: int, fingerprint: tuple):
        config_hash, code_hash, module = fingerprint
        return functools.partial(
            write_cell_status,
            config_hash=config_hash,
            code_hash=code_hash,
            code_deps={"code": {"module (file)": module}},
            run_id=f"run{run}",
        )

    def attempt(self, run, fingerprint, cell, ckpt, status):
        """The runner's steps: the resume context from the prior record,
        the 'running' record, the checkpoint it is handed (looked for after
        that record, as after `pre_task`), its own checkpoint, its end."""
        write = self.writer(run, fingerprint)
        combo = _COMBOS[cell]
        rc = build_resume_context(self.path, combo)
        write(self.path, status="running", combo=combo, attempt=rc.attempt)
        handed = discover_last_ckpt(self.path) if rc.is_resume else None
        if ckpt is not None:
            path = self.path / ckpt
            path.write_text(f"{cell}/{fingerprint}")
            self.now += 10**9
            os.utime(path, ns=(self.now, self.now))
            self.owner[ckpt] = (cell, fingerprint)
        write(self.path, status=status, combo=combo, attempt=rc.attempt)
        return handed

    def skip(self, run, fingerprint, cell):
        """A cell `sample=` leaves out, or past the budget: no attempt runs,
        and its record keeps its prior record's fingerprint."""
        combo = _COMBOS[cell]
        self.writer(run, fingerprint)(
            self.path,
            status="skipped",
            combo=combo,
            attempt=1,
            **_kept_fingerprint(self.path, combo),
        )


@_SETTINGS
@given(runs=_runs)
@example(  # another cell's checkpoint, on that cell's second attempt (#390)
    runs=[
        (0, [(0, "last.ckpt", "completed"), (1, None, "failed")]),
        (0, [(1, None, "failed")]),
    ]
)
@example(  # this cell's checkpoint, after a config change (#399)
    runs=[(0, [(0, "last.ckpt", "failed")]), (1, [(0, None, "failed")])]
)
@example(  # ... and after a task-code change (#399)
    runs=[(0, [(0, "epoch=1.ckpt", "failed")]), (2, [(0, None, "failed")])]
)
@example(  # ... and after an edit to a module the task imports
    runs=[(0, [(0, "last.ckpt", "completed")]), (3, [(0, None, "completed")])]
)
@example(runs=[(0, [(0, "last.ckpt", "failed")]), (3, [(0, None, "failed")])])
def test_a_cell_is_handed_only_its_own_checkpoint_under_its_fingerprint(tmp_path, runs):
    """Over any sequence of runs, each under one config, task code and project
    code, whose attempts of several cells share one directory, every
    checkpoint handed to an attempt was written by an attempt of the same
    cell under the same three.

    Regression: 0.20.0 (8bd7aa6, #390): a cell in a directory another cell
    used was handed that cell's checkpoint once its own record replaced the
    other's. Regression: 0.20.0 (3ebf6c7, #399): a re-run under a changed
    config or task code was handed the checkpoint of the old one. Regression:
    0.23.1: so was one after an edit to a module the task imports."""
    d = _Dir(_fresh(tmp_path))
    for run, (fp, attempts) in enumerate(runs):
        for cell, ckpt, status in attempts:
            fingerprint = _FINGERPRINTS[fp]
            handed = d.attempt(run, fingerprint, cell, ckpt, status)
            if handed is not None:
                assert d.owner[handed.name] == (cell, fingerprint), (handed, run)


@_SETTINGS
@given(
    fp=st.integers(0, len(_FINGERPRINTS) - 1),
    skipped_under=st.lists(st.integers(0, len(_FINGERPRINTS) - 1), max_size=3),
    ckpt=st.sampled_from(_CKPTS),
)
@example(fp=0, skipped_under=[1], ckpt="last.ckpt")
def test_a_skipped_run_keeps_a_cells_checkpoint_for_the_config_that_wrote_it(
    tmp_path, fp, skipped_under, ckpt
):
    """A cell whose attempt wrote a checkpoint and failed, then left out of
    any number of runs under any configs (sampled out, or past the budget:
    no attempt runs), is handed that checkpoint by the next attempt under the
    config and code that wrote it.

    Regression: 0.20.0 (3ebf6c7, #399): the record of a skipped cell took the
    skipping run's fingerprint, so it marked the checkpoint as another
    config's and a later run under the original config started over."""
    d = _Dir(_fresh(tmp_path))
    fingerprint = _FINGERPRINTS[fp]
    d.attempt(0, fingerprint, 0, ckpt, "failed")
    for run, other in enumerate(skipped_under, start=1):
        d.skip(run, _FINGERPRINTS[other], 0)
    handed = d.attempt(len(skipped_under) + 1, fingerprint, 0, None, "completed")
    assert handed is not None and handed.name == ckpt


# The record a cell's attempt left, as a later mushin reads it: as written
# (with a format), one from before mushin took fingerprints (no format, and
# no hash, or only the config's), or one of a run whose config had no
# fingerprint (a format, and no config hash).
_LEFT = ("format", "legacy", "legacy-config", "unfingerprinted")


@_SETTINGS
@given(
    left=st.sampled_from(_LEFT),
    fp=st.integers(0, len(_FINGERPRINTS) - 1),
    skipped_under=st.lists(
        st.integers(0, len(_FINGERPRINTS) - 1), min_size=1, max_size=3
    ),
    then=st.integers(0, len(_FINGERPRINTS) - 1),
)
@example(left="legacy", fp=0, skipped_under=[1], then=0)
@example(left="legacy-config", fp=0, skipped_under=[0], then=0)
@example(left="unfingerprinted", fp=0, skipped_under=[0], then=0)
def test_a_skipped_run_changes_no_checkpoint_handed_on(
    tmp_path, left, fp, skipped_under, then
):
    """A cell left out of any number of runs (sampled out, or past the
    budget: no attempt runs) hands the next attempt, under any config and
    task code, the checkpoint the record before those runs would have handed
    it, whatever that record is: a run that records no attempt changes
    nothing about where a checkpoint goes.

    Regression: unreleased (review of #600): the skipped record kept the
    fingerprints of a record from before mushin took them, but not its lack
    of a format, so it read as the record of a run whose config had none,
    and the next run trained from scratch where a resume over the record
    itself was handed its checkpoint."""
    config_hash, code_hash, module = _FINGERPRINTS[fp]
    if left == "unfingerprinted":
        config_hash = None

    def leave(d):
        d.attempt(0, (config_hash, code_hash, module), 0, "last.ckpt", "failed")
        if left.startswith("legacy"):
            status = d.path / STATUS_FILE
            record = json.loads(status.read_text())
            dropped = ("format", "code_hash", "code_deps")
            if left == "legacy":
                dropped += ("config_hash",)
            for key in dropped:
                record.pop(key, None)
            status.write_text(json.dumps(record))

    direct = _Dir(_fresh(tmp_path))
    leave(direct)
    expected = direct.attempt(1, _FINGERPRINTS[then], 0, None, "completed")
    skipped = _Dir(_fresh(tmp_path))
    leave(skipped)
    for run, other in enumerate(skipped_under, start=1):
        skipped.skip(run, _FINGERPRINTS[other], 0)
    handed = skipped.attempt(
        len(skipped_under) + 1, _FINGERPRINTS[then], 0, None, "completed"
    )
    assert (handed is None) == (expected is None), (handed, expected)
    if left == "legacy":  # unchecked, as its completed result is reused
        assert handed is not None
    if left == "unfingerprinted":  # its checkpoint goes to no config
        assert handed is None
