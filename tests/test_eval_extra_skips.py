# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Without the `eval` extra, its tests are reported as skipped and the core
tests still run.

A pytest run in a subprocess, with scipy made unimportable as on a core
install (pytorch-lightning, a core dependency, brings torchmetrics, the
extra's other module, so the extra's absence shows as scipy's). The old probe,
torchmetrics alone, never fired, and the `collect_ignore_glob` it guarded
would have dropped the tests without a word.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# The directories and the top-level modules that need the extra.
_EVAL_DIRS = ("tests/test_benchmark", "tests/test_llm", "tests/test_study")
_EVAL_MODULES = (
    "tests/test_batteries_examples.py",
    "tests/test_regressions_stats.py",
    "tests/test_regressions_stats_compare.py",
    "tests/test_regressions_stats_llm.py",
    "tests/test_regressions_stats_study.py",
)
_CORE_TEST = "tests/test_lazy_imports.py::test_unknown_attribute_raises_attribute_error"


def _run_without_scipy(tmp_path, *args):
    plugin = tmp_path / "_without_scipy.py"
    # A None entry in sys.modules makes `import scipy` raise ImportError and
    # importlib.util.find_spec("scipy") return None, as on a core install.
    plugin.write_text("import sys\n\nsys.modules['scipy'] = None\n")
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(tmp_path), str(ROOT)])}
    return subprocess.run(
        [sys.executable, "-m", "pytest", *args, "-p", "_without_scipy"]
        + ["-p", "no:cacheprovider", "-rs", "-q"],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )


def test_without_the_eval_extra_its_tests_skip_visibly_and_core_tests_run(tmp_path):
    """Each eval module is reported skipped, with the install hint, and the
    core test passes. The directories are passed as arguments, so pytest loads
    their conftests before collecting, as it loads every `test*` directory's
    for `pytest tests`: a skip raised by a conftest's own import there aborts
    the whole run, so the conftests skip module by module instead."""
    out = _run_without_scipy(tmp_path, *_EVAL_DIRS, *_EVAL_MODULES, _CORE_TEST)
    report = out.stdout + out.stderr
    assert out.returncode == 0, report
    for target in _EVAL_DIRS:
        n_modules = len(list((ROOT / target).glob("test_*.py")))
        assert re.search(
            rf"SKIPPED \[{n_modules}\] {target}/conftest\.py:\d+: needs the eval extra",
            report,
        ), report
    for target in _EVAL_MODULES:
        assert re.search(
            rf"SKIPPED \[1\] {target}:\d+: needs the eval extra", report
        ), report
    n_skipped = sum(len(list((ROOT / d).glob("test_*.py"))) for d in _EVAL_DIRS) + len(
        _EVAL_MODULES
    )
    assert f"1 passed, {n_skipped} skipped" in report, report


# `importorskip("torchmetrics")`, or `try: import torchmetrics` / `except
# ImportError`: a probe for the extra that a core install passes.
_TORCHMETRICS_PROBE = re.compile(
    r"importorskip\(\s*[\"']torchmetrics[\"']"
    r"|try:\s*\n\s*import torchmetrics\b[^\n]*\n\s*except ImportError"
)


def test_no_test_probes_the_eval_extra_by_torchmetrics():
    """torchmetrics comes with pytorch-lightning, a core dependency, so a skip
    keyed on it never fires on a core install, where the module then fails at
    import (the simulation above cannot show it: with scipy hidden, its
    torchmetrics fails to import too). Probe scipy or `eval_available()`."""
    offenders = [
        str(path.relative_to(ROOT))
        for path in sorted((ROOT / "tests").rglob("*.py"))
        if path.name != Path(__file__).name
        and _TORCHMETRICS_PROBE.search(path.read_text(encoding="utf-8"))
    ]
    assert offenders == []
