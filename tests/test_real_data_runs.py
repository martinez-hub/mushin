# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The tests addopts deselects as `real_data` still run somewhere: the
scheduled latest-deps workflow runs `pytest -m real_data`, with the extras
those tests need installed (before, no workflow ran them, so the detection
smoke test never ran at all)."""

import re
import tomllib
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def _steps():
    workflow = ROOT / ".github" / "workflows" / "latest-deps.yml"
    return yaml.safe_load(workflow.read_text())["jobs"]["latest"]["steps"]


def test_addopts_deselects_the_real_data_tests():
    """What makes the workflow step below the only place they run."""
    pytest_ini = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["pytest"][
        "ini_options"
    ]
    assert re.search(r"-m '[^']*not real_data", pytest_ini["addopts"])


def test_latest_deps_runs_the_real_data_tests_with_their_extras():
    steps = {step.get("id"): step for step in _steps()}
    real_data = steps["real_data"]["run"]
    assert re.search(r"pytest tests/ -m real_data\b", real_data)
    # The real_data tests are detection's: without its extra they would skip,
    # and the step would pass having run nothing.
    assert "--extra detection" in steps["sync"]["run"]
    assert "import torchvision, pycocotools" in real_data
    real_data_files = [
        path.relative_to(ROOT).as_posix()
        for path in sorted((ROOT / "tests").rglob("test_*.py"))
        if path.name != Path(__file__).name
        and "@pytest.mark.real_data" in path.read_text(encoding="utf-8")
    ]
    assert real_data_files == ["tests/test_benchmark/test_detection.py"]


def test_a_real_data_failure_is_named_in_the_issue():
    report = next(
        s for s in _steps() if s.get("name") == "Report a failure as an issue"
    )
    assert report["env"]["REAL_DATA"] == "${{ steps.real_data.outcome }}"
    assert '[ "$REAL_DATA" = failure ]' in report["run"]
