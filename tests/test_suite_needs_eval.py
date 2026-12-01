# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The suite needs the `eval` extra: without it, pytest stops at startup with
exit code 4 and says so, before collecting a module (tests/conftest.py)."""

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_without_the_eval_extra_the_suite_stops_and_says_so(tmp_path):
    plugin = tmp_path / "_without_scipy.py"
    # A None entry in sys.modules makes `import scipy` raise ImportError, as on
    # a core install, where scipy (the extra's own module) is absent.
    plugin.write_text("import sys\n\nsys.modules['scipy'] = None\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-p", "_without_scipy"]
        + ["-p", "no:cacheprovider", "-q"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    report = out.stdout + out.stderr
    assert out.returncode == 4, report
    assert "the test suite needs the eval extra: uv sync --extra eval" in report
    # Stopped before collecting: no module was imported, so none failed to be.
    assert "ERROR collecting" not in report, report
