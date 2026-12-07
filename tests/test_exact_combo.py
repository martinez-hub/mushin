# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A status record's exact copy of its combo (``combo_exact``).

JSON keeps a dict's keys only as text, so a record's combo holds a value
keyed by numbers (``id2label: {0: 'cat'}``) as ``{'0': 'cat'}``. A reload
that reads a cell's value from its record (its snapshot lost, or a value
the driver cannot resolve, ``${hydra:...}``) read that. The record keeps
the value exactly too, where its JSON form does not (`exact_json`), and the
reload reads it from there (`_record_combo`); the sweep-level case is
``test_regressions_views.py::test_a_dict_merged_into_a_default_keyed_by_numbers_reloads_as_it_ran``.
"""

from __future__ import annotations

import json
import math

from hypothesis import given
from hypothesis import strategies as st

from mushin._resume import read_cell_status, write_cell_status
from mushin._sweep_io import _ITEMS_TAG, _NONFINITE_TAG, exact_json, restore_exact
from mushin.workflows import _record_combo

_KEYS = st.one_of(
    st.text(max_size=3),
    st.sampled_from([_ITEMS_TAG, _NONFINITE_TAG]),
    st.integers(-3, 3),
    st.booleans(),
    st.floats(allow_nan=False, allow_infinity=False),
)
_LEAVES = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(),
    st.text(max_size=3),
    st.sampled_from(["nan", "inf", _ITEMS_TAG, _NONFINITE_TAG]),
)
_VALUES = st.recursive(
    _LEAVES,
    lambda inner: st.one_of(
        st.lists(inner, max_size=3), st.dictionaries(_KEYS, inner, max_size=3)
    ),
    max_leaves=12,
)


def _same(a, b) -> bool:
    """Equal, type for type (a key or value ``1`` is not ``True`` or
    ``'1'``), a NaN equal to a NaN."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        return (math.isnan(a) and math.isnan(b)) or a == b
    if isinstance(a, dict):
        typed = {(type(k), k): v for k, v in b.items()}
        return len(a) == len(b) and all(
            (type(k), k) in typed and _same(v, typed[(type(k), k)])
            for k, v in a.items()
        )
    if isinstance(a, list):
        return len(a) == len(b) and all(map(_same, a, b))
    return a == b


@given(_VALUES)
def test_a_value_reads_back_from_json_as_itself(value):
    """Whatever its keys (numbers, booleans, a key that is one of mushin's
    tags) and values (NaN, infinities, a dict that looks like a tag)."""
    back = restore_exact(json.loads(json.dumps(exact_json(value))))
    assert _same(back, value), (value, back)


def test_a_record_keeps_a_combo_keyed_by_numbers_exactly(tmp_path):
    combo = {"trainer": {"max_epochs": 7, "id2label": {0: "cat", 1: "dog"}}}
    write_cell_status(tmp_path, status="completed", combo=combo, attempt=1)
    record = read_cell_status(tmp_path)
    # The combo, the key every reader matches the cell by, as before.
    assert record["combo"]["trainer"]["id2label"] == {"0": "cat", "1": "dog"}
    assert _same(_record_combo(record), combo)


def test_a_record_whose_combo_json_keeps_whole_has_no_exact_copy(tmp_path):
    combo = {"lr": 0.1, "opt": {"name": "adam"}, "w": float("nan")}
    write_cell_status(tmp_path, status="completed", combo=combo, attempt=1)
    record = read_cell_status(tmp_path)
    assert "combo_exact" not in record
    assert _same(_record_combo(record), combo)


def test_an_exact_copy_that_is_not_the_combos_is_not_taken(tmp_path):
    """A record edited by hand (or an exact copy some other writer left
    stale): the combo, which every reader keys the cell by, stands."""
    combo = {"d": {0: "cat"}}
    write_cell_status(tmp_path, status="completed", combo=combo, attempt=1)
    record = read_cell_status(tmp_path)
    record["combo_exact"] = {"d": {_ITEMS_TAG: [[0, "dog"]]}}
    assert _record_combo(record) == {"d": {"0": "cat"}}
    assert _record_combo({"combo_exact": record["combo_exact"]}) is None
