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
import os
import sys
import time

from mushin._jobs import driving

fork = sys.argv[2] if len(sys.argv) > 2 else None
with driving(sys.argv[1], "run()"):
    child = os.fork() if fork else 0
    if child == 0 and fork == "stay":
        # A worker forked without exec, as multiprocessing's fork start
        # method makes one, that outlives its driver.
        time.sleep(120)
        os._exit(0)
    if child or fork != "leave":
        if fork == "leave":
            os.waitpid(child, 0)
        print("held", os.getpid(), child, flush=True)
        sys.stdin.read()
    # Else a child that leaves the `with` it was forked in.
if fork == "leave" and child == 0:
    os._exit(0)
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


def holder(wd, scratch, fork: str | None = None) -> subprocess.Popen:
    """A process holding the driver lock of ``wd``, as a driver does, until
    its stdin closes or it is killed. ``scratch`` holds the script. With
    ``fork``, it forks a child once it holds the lock: ``"stay"``, one that
    sleeps on, whose pid is the process's ``child`` attribute (else 0);
    ``"leave"``, one that leaves the driver's `with` and exits, before the
    process says it holds the lock. Its ``driver`` attribute is the pid of
    the process that holds the lock, which the lock's file names: on
    Windows a venv's python.exe is a launcher that runs the interpreter in
    a child process, so the `Popen`'s own pid is the launcher's."""
    script = Path(scratch) / "holder.py"
    script.write_text(_HOLDER, encoding="utf-8")
    proc = subprocess.Popen(
        [sys.executable, str(script), str(wd), *([fork] if fork else [])],
        cwd=scratch,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    said, driver, child = proc.stdout.readline().split()
    assert said == "held"
    proc.driver = int(driver)
    proc.child = int(child)
    return proc
