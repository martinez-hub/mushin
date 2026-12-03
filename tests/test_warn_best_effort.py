# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""`warn_best_effort`: a warning about work that goes on regardless reaches
the user under any warnings filter. Where a filter turns it into an error
(`-W error`, or `PYTHONWARNINGS=error`, which worker processes inherit) it is
logged on the `mushin` logger instead of being raised, or dropped as the
`except Warning: pass` it replaced dropped it. `pytest.warns` cannot see a
warning a filter raised, so these tests set the filter themselves and read
the log."""

from __future__ import annotations

import inspect
import logging
import warnings

import hypothesis.strategies as st
import pytest
from hypothesis import HealthCheck, given, settings

from _mutation_run import calls_are_trampolined
from mushin._console import warn_best_effort

_CATEGORIES = [UserWarning, DeprecationWarning, RuntimeWarning, FutureWarning]


def _notice(message, category=UserWarning, stacklevel=2):
    """A function that warns about its caller, as mushin's call sites do."""
    warn_best_effort(message, category, stacklevel=stacklevel)


@pytest.mark.parametrize("category", _CATEGORIES)
def test_under_default_filters_it_is_a_warning_naming_the_caller(category):
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        line = inspect.currentframe().f_lineno + 1
        _notice("the budget may not hold", category)
    [w] = seen
    assert w.category is category
    assert str(w.message) == "the budget may not hold"
    # stacklevel counts as `warnings.warn`'s would at the call site: 2 is the
    # caller of the function that warns, here this test's line. (A mutation
    # run calls warn_best_effort through one frame more.)
    if not calls_are_trampolined():
        assert (w.filename, w.lineno) == (__file__, line)


def test_stacklevel_1_names_the_line_that_calls_it():
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        _notice("here", stacklevel=1)
    [w] = seen
    source, start = inspect.getsourcelines(_notice)
    call = next(i for i, text in enumerate(source) if "warn_best_effort(" in text)
    if not calls_are_trampolined():  # a mutation run adds a frame
        assert (w.filename, w.lineno) == (__file__, start + call)


def test_under_warnings_as_errors_the_text_reaches_the_log(caplog):
    caplog.set_level(logging.WARNING, logger="mushin")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _notice("2 of 2 cells could not be settled")  # does not raise
    [record] = [r for r in caplog.records if r.name == "mushin"]
    assert record.levelno == logging.WARNING
    assert record.getMessage() == "2 of 2 cells could not be settled"


@settings(
    max_examples=10,
    deadline=None,
    suppress_health_check=[HealthCheck.function_scoped_fixture],
)
@given(
    message=st.text(max_size=40),
    category=st.sampled_from(_CATEGORIES),
    action=st.sampled_from(["error", "ignore", "default", "always", "once"]),
)
def test_it_never_raises_and_one_channel_carries_the_text(
    caplog, message, category, action
):
    """Whatever the filter does with the warning, the call returns; the text
    is logged exactly when the filter would have raised it, and verbatim
    (a `%` in it is not a format)."""
    caplog.clear()
    caplog.set_level(logging.WARNING, logger="mushin")
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter(action, category)
        _notice(message, category)
    logged = [r.getMessage() for r in caplog.records if r.name == "mushin"]
    assert logged == ([message] if action == "error" else [])
    if action in ("error", "ignore"):
        assert seen == []
