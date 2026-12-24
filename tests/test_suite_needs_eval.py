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
# Under pytest-xdist, the controller must say so: a worker that stops at
# startup leaves a run of no tests, with exit code 5.
@pytest.mark.parametrize("workers", [[], ["-n", "1"]], ids=["serial", "xdist"])
@pytest.mark.parametrize("hidden", ["scipy", "pytorch_lightning"])
def test_without_an_extra_the_suite_stops_and_says_so(tmp_path, hidden, workers):
    plugin = tmp_path / "_without_extra.py"
    # A finder that refuses the package and its submodules, as an install
    # without the extra does: `import scipy.signal`, which importing
    # Lightning reaches first, then fails on `scipy`, named so. A None entry
    # in sys.modules fails it on `scipy.signal` instead, and Python 3.15's
    # traceback, formatting that error, imports `scipy` to look for an
    # extension built for another Python, which fails again: pytest crashed
    # while reporting the exit, with exit code 1.
    plugin.write_text(
        "import sys\n"
        "from importlib.abc import MetaPathFinder\n\n\n"
        "class _NotInstalled(MetaPathFinder):\n"
        "    def find_spec(self, fullname, path=None, target=None):\n"
        f"        if fullname.partition('.')[0] == {hidden!r}:\n"
        "            raise ModuleNotFoundError(\n"
        "                f'No module named {fullname!r}', name=fullname\n"
        "            )\n"
        "        return None\n\n\n"
        "sys.meta_path.insert(0, _NotInstalled())\n"
    )
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    refused = subprocess.run(
        [sys.executable, "-c", f"import _without_extra, {hidden}.submodule"],
        env=env,
        capture_output=True,
        text=True,
    )
    assert f"ModuleNotFoundError: No module named {hidden!r}" in refused.stderr
    out = subprocess.run(
        [sys.executable, "-m", "pytest", "tests", "-p", "_without_extra"]
        + ["-p", "no:cacheprovider", "-q", *workers],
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
