# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
import pytest

from mushin._extras import eval_available

# These tests need the optional `eval` extra (compare, the batteries, LLM
# evaluation, Study). Without it, each module here is reported as skipped,
# where it would fail at import, or (under the `collect_ignore_glob` this
# replaces) vanish from the run without a word. `eval_available()` probes
# every module of the extra: the old probe, torchmetrics alone, never fired,
# since pytorch-lightning, a core dependency, brings it.
if not eval_available():

    class _NeedsEval(pytest.File):
        """Stands in for a test module that cannot be imported without the extra."""

        def collect(self):
            pytest.skip("needs the eval extra: pip install mushin-py[eval]")

    def pytest_pycollect_makemodule(module_path, parent):
        # In place of each module, not by skipping this conftest's own import:
        # pytest loads a `test*` directory's conftest before collecting (for
        # `pytest tests` too), and a skip raised there aborts the whole run.
        return _NeedsEval.from_parent(parent, path=module_path)
