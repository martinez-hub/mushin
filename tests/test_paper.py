# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The paper quotes the numbers its experiments measured (paper/README.md)."""

import subprocess
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parent.parent / "paper"


def test_the_paper_quotes_its_results_and_cites_its_references():
    # Also run by .github/workflows/paper-pdf.yml, for a change to paper/ alone,
    # which the test jobs skip.
    done = subprocess.run(
        [sys.executable, str(PAPER / "experiments" / "report.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr


def test_the_listing_the_paper_prints_is_there_to_print():
    # listings prints nothing, without an error, when a marker is missing.
    source = (PAPER / "experiments" / "digits.py").read_text(encoding="utf-8")
    start, end = source.index("# [listing]\n"), source.index("    # [end]\n")
    assert "compare_methods(ds" in source[start:end]
    assert r"{\#\ [listing]-\#\ [end]}" in (PAPER / "mushin.tex").read_text("utf-8")
