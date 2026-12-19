# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Drivers in other processes, for the tests of the driver lock
(`mushin._jobs.driving`): tests/test_driver_lock.py, and the tests in
tests/test_submitit_local.py of the points where a launch file does not
say that a driver runs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

_SAID = "second driver:"

_SECOND = f"""\
import sys

import mushin


@mushin.sweep
def t(x):
    return dict(v=float(x))


try:
    t.run(x=mushin.multirun([0, 1]), working_dir=sys.argv[1])
except ValueError as exc:
    print({_SAID!r}, "refused:", exc)
else:
    print({_SAID!r}, "ran")
"""

_HOLDER = """\
import sys

from mushin._jobs import driving

with driving(sys.argv[1], "run()"):
    print("held", flush=True)
    sys.stdin.read()
"""


def second_driver(wd, scratch) -> str:
    """Run a sweep into ``wd`` from another process, on the basic launcher,
    as a second driver of its sweep would; return what it said: ``ran``,
    or ``refused: <its error>``. ``scratch`` holds the script."""
    script = Path(scratch) / "second_driver.py"
    script.write_text(_SECOND, encoding="utf-8")
    done = subprocess.run(
        [sys.executable, str(script), str(wd)],
        cwd=scratch,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    (said,) = (
        line.removeprefix(_SAID).strip()
        for line in done.stdout.splitlines()
        if line.startswith(_SAID)
    )
    return said


def holder(wd, scratch) -> subprocess.Popen:
    """A process holding the driver lock of ``wd``, as a driver does, until
    its stdin closes or it is killed. ``scratch`` holds the script."""
    script = Path(scratch) / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script), str(wd)],
        cwd=scratch,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    assert proc.stdout.readline().strip() == "held"
    return proc
