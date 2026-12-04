# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Whether the tests are running inside the weekly mutation run
(.github/workflows/mutation.yml). Importable as ``_mutation_run`` because
pytest puts ``tests/`` (the directory of ``conftest.py``) on ``sys.path``."""

from __future__ import annotations

import sys

# The module mutmut's mutated copies of mushin import their trampolines
# from, in the release CHECKED_WITH names. tests/test_mutation.py fails when
# the workflow pins another release, so a bump rechecks the name here.
TRAMPOLINE_MODULE = "mutmut.mutation.trampoline"
CHECKED_WITH = "mutmut==3.10.0"


def calls_are_trampolined() -> bool:
    """Whether mushin's functions are being called through mutmut's
    trampolines, which happens only inside a mutation run.

    mutmut calls every function of a mutated module through a trampoline that
    then calls the function, so the call has one stack frame more than it has
    in a plain test run. A warning's ``stacklevel`` then names mutmut's
    trampoline instead of the caller, and an assertion about which file a
    warning names fails on code that mutation has not changed. Such an
    assertion is checked outside a mutation run only, and the rest of its
    test still judges the mutants. mutmut is not in ``uv.lock``, so its
    trampoline module is imported only by mutmut itself.
    """
    return TRAMPOLINE_MODULE in sys.modules
