# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""The report quotes what its scripts measured and printed (paper/README.md)."""

import json
import re
import shutil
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


def test_a_pinned_version_must_be_the_measured_one(tmp_path):
    # #650 moved one; `report.py --check` has to say so.
    paper = shutil.copytree(
        PAPER, tmp_path / "paper", ignore=shutil.ignore_patterns("build")
    )
    pins = paper / "comparison" / "tools" / "dvc" / "requirements.txt"
    old = pins.read_text(encoding="utf-8")
    pins.write_text(re.sub(r"^dvc==.*$", "dvc==0.1", old, flags=re.M), "utf-8")
    done = subprocess.run(
        [sys.executable, str(paper / "experiments" / "report.py"), "--check"],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 1
    assert re.fullmatch(r"dvc pins dvc 0\.1, measured with [\d.]+\n", done.stderr)


def test_every_listing_is_a_file_with_the_lines_it_asks_for():
    # listings prints nothing, without an error, when a marker is missing.
    tex = (PAPER / "mushin.tex").read_text(encoding="utf-8")
    listings = re.findall(r"\\lstinputlisting(?:\[(.*?)\])?\{([^}]*)\}", tex)
    assert len(listings) >= 5
    for options, file in listings:
        source = (PAPER / file).read_text(encoding="utf-8")
        for marker in re.findall(r"\\#\\ \[(\w+)\]", options):
            assert f"# [{marker}]\n" in source, (file, marker)


def test_another_run_of_the_comparison_must_have_found_the_same(tmp_path):
    # The README tells the reader to check a second run with this.
    def against(results):
        report = PAPER / "experiments" / "report.py"
        return subprocess.run(
            [sys.executable, str(report), "--against", str(results)],
            capture_output=True,
            text=True,
        )

    again = shutil.copytree(PAPER / "results" / "comparison", tmp_path / "again")
    assert against(again).returncode == 0

    # A fact that no column of the table shows.
    file = again / "xyzpy.json"
    results = json.loads(file.read_text(encoding="utf-8"))
    results["probes"]["edited_body"]["cells computed"] = 1
    file.write_text(json.dumps(results), encoding="utf-8")
    done = against(again)
    assert done.returncode == 1
    assert done.stderr == "xyzpy: edited_body: cells computed: 0, there: 1\n"


def test_the_scripts_of_the_comparison_are_laid_out_alike():
    # The report counts their lines: a trailing comma must not add any.
    done = subprocess.run(
        [
            *(sys.executable, "-m", "ruff", "format", "--isolated", "--diff"),
            *("--config", "format.skip-magic-trailing-comma=true"),
            *map(str, (PAPER / "comparison" / "tools").rglob("*.py")),
        ],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_the_archive_for_arxiv_holds_the_files_the_report_reads_and_no_other():
    tex = (PAPER / "mushin.tex").read_text(encoding="utf-8")
    read = re.findall(r"\\(?:input|lstinputlisting(?:\[.*?\])?)\{([^}]*)\}", tex)
    read += re.findall(r"\\includegraphics(?:\[.*?\])?\{([^}]*)\}", tex)
    script = (PAPER / "make_arxiv.sh").read_text(encoding="utf-8")
    packed = re.search(r"-cf - \\\n(.*?) \|\n", script, re.S).group(1)
    # Of the rest, latexmk makes the .bbl from paper.bib.
    rest = {"mushin.tex", "mushin.bbl", "paper.bib"}
    assert set(packed.replace("\\\n", " ").split()) - rest == set(read)
