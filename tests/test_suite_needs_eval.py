# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The suite needs the `eval` and `lightning` extras: without either, pytest
stops at startup with exit code 4 and says so, before collecting a module
(tests/conftest.py)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


# scipy is the `eval` extra's own module; pytorch_lightning, the `lightning`
# extra's (a core dependency for this release only).
@pytest.mark.parametrize("hidden", ["scipy", "pytorch_lightning"])
def test_without_an_extra_the_suite_stops_and_says_so(tmp_path, hidden):
    plugin = tmp_path / "_without_extra.py"
    # A None entry in sys.modules makes the import raise ImportError, as on
    # an install without the extra.
    plugin.write_text(f"import sys\n\nsys.modules[{hidden!r}] = None\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-p", "_without_extra"]
        + ["-p", "no:cacheprovider", "-q"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    report = out.stdout + out.stderr
    assert out.returncode == 4, report
    assert (
        "the test suite needs the eval and lightning extras: "
        "uv sync --extra eval --extra lightning"
    ) in report
    # Stopped before collecting: no module was imported, so none failed to be.
    assert "ERROR collecting" not in report, report
