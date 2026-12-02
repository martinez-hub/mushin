# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Write one failing leg's report for the nightly workflow's issue.

.github/workflows/nightly.yml runs this in a leg whose step failed. It reads
the leg's pytest output (``pytest.log``, written by the step through
``tee``) and writes ``nightly-report/<kind>--<leg>.md``: the commit, the
run, the command that reproduces the run, the failing tests from pytest's
summary, and every ``@reproduce_failure(...)`` line Hypothesis printed, with
the test it is for. A copy of the log goes beside it. The workflow's
``report`` job joins the legs' reports of one kind into one issue comment.

Python rather than shell, so that the same script runs on the Windows leg,
and tests/test_ci_workflows.py runs it on a made-up log. Only the standard
library: it runs where the leg's environment may not have been built.

Environment: ``KIND`` (``random-order`` or ``properties``), ``LEG`` (the
leg's name), ``RUN_URL``, ``REPRODUCE`` (the command), ``GITHUB_SHA`` (set
by Actions), and, for a leg that keeps a Hypothesis database, ``DATABASE``
(the name of the artifact holding it).

Usage: python scripts/nightly_report.py
"""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path

LOG = Path("pytest.log")
OUT = Path("nightly-report")

#: A line Hypothesis prints under ``print_blob``: the decorator that replays
#: the failing example. The blob is base64, which holds no quote.
REPRODUCE_FAILURE = re.compile(r"@reproduce_failure\('[^']*', b'[^']*'\)")
#: The header of a failure's section in pytest's report: ``____ test ____``.
SECTION = re.compile(r"^_{3,} (.+?) _{3,}$")
#: pytest's short summary of a failing test (``-rfE``, its default), with
#: the test's name.
SUMMARY = re.compile(r"^(?:FAILED|ERROR) \S*?::(\S+)")
#: The leak guard's section naming its stale allowances (--check-allowances).
STALE_SECTION = re.compile(r"^=+ stale leak-guard allowances =+$")
#: pytest's last line: ``==== 2 failed, 10 passed in 3.21s ====``.
FINISHED = re.compile(r"^=+ .* in [\d.]+s\b.*=+$")


def reproduce_failures(log: str) -> list[str]:
    """Each distinct ``@reproduce_failure(...)`` line in ``log``, after the
    name of the test it is for: the test whose failure section it is in,
    or whose short-summary line it follows. Under CI pytest does not cut
    the short summary to one line, so a decorator shows twice, and the
    first, in its section, names its test."""
    found: dict[str, str] = {}
    test = "(no test named)"
    for line in log.splitlines():
        named = SECTION.match(line.strip()) or SUMMARY.match(line)
        if named:
            test = named.group(1)
        for decorator in REPRODUCE_FAILURE.findall(line):
            found.setdefault(decorator, test)
    return [f"{test}: {decorator}" for decorator, test in found.items()]


def stale_allowances(log: str) -> list[str]:
    """The allowances the leak guard's section of the log names as stale."""
    lines = log.splitlines()
    for i, line in enumerate(lines):
        if STALE_SECTION.match(line):
            named = []
            for entry in lines[i + 1 :]:
                if entry.startswith("="):
                    break
                if entry.startswith("  "):
                    named.append(entry.strip())
            return named
    return []


def report(
    log: str | None,
    *,
    leg: str,
    commit: str,
    run_url: str,
    reproduce: str,
    database: str | None = None,
) -> str:
    """The Markdown report of one failing leg; ``log`` is its pytest output,
    None when the leg failed before running pytest."""
    lines = [f"### {leg}", "", f"- Commit: {commit}", f"- Run: {run_url}"]
    if log is None:
        lines.append(
            "- The leg failed before the tests ran (it left no pytest log): "
            "read the run log."
        )
    elif not any(FINISHED.match(line) for line in log.splitlines()[-5:]):
        lines.append(
            "- pytest did not finish: the step timed out or was killed. The "
            "end of the log, in the run's report artifact, shows the test "
            "that was running."
        )
    lines += ["", "Reproduce:", "", "```", reproduce, "```"]
    if database:
        lines += [
            "",
            f"The run's Hypothesis example database is the `{database}` "
            "artifact: unpacked into `.hypothesis/examples`, the command "
            "above (or the failing test alone) tries each failing example "
            "first.",
        ]
    if log is not None:
        failing = [line for line in log.splitlines() if SUMMARY.match(line)]
        lines += ["", "Failing tests:", "", "```", *(failing or ["(none)"]), "```"]
        stale = stale_allowances(log)
        if stale:
            lines += [
                "",
                "Stale leak-guard allowances: their module was imported, but "
                "their change never happened; remove them from "
                "tests/_global_state.py:",
                "",
                "```",
                *stale,
                "```",
            ]
        blobs = reproduce_failures(log)
        if blobs:
            lines += ["", "`@reproduce_failure` lines, by test:", "", "```"]
            lines += [*blobs, "```"]
    return "\n".join(lines) + "\n"


def main() -> None:
    env = os.environ
    kind, leg = env["KIND"], env["LEG"]
    log = LOG.read_text(encoding="utf-8", errors="replace") if LOG.exists() else None
    OUT.mkdir(exist_ok=True)
    stem = f"{kind}--" + re.sub(r"[^A-Za-z0-9.]+", "-", leg).strip("-")
    (OUT / f"{stem}.md").write_text(
        report(
            log,
            leg=leg,
            commit=env.get("GITHUB_SHA", "(unknown)"),
            run_url=env["RUN_URL"],
            reproduce=env["REPRODUCE"],
            database=env.get("DATABASE") or None,
        ),
        encoding="utf-8",
    )
    if LOG.exists():
        shutil.copyfile(LOG, OUT / f"{stem}.log")


if __name__ == "__main__":
    main()
