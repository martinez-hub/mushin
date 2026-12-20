# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Model-check mushin's launch protocol (specs/launch-protocol/) with TLC.

TLC explores every interleaving of two `run()` calls on one working_dir, the
jobs they send and the drivers' deaths, under each configuration in CONFIGS,
and this script checks what it finds against what the configuration expects:

- the design as mushin has it (every fix on) holds every property, launched
  in one go or in batches, with several cells per job, where `flock` is
  emulated, and on SLURM, which may requeue a job and run it again;
- each configuration that puts back a bug mushin fixed, or turns off one of
  the fixes the model led to, breaks each property listed for it. So a change
  to the model that stops it catching a known bug fails here, as one that
  lets the design break a property does.

Usage::

    python scripts/check_launch_model.py --jar tla2tools.jar [NAME ...]

It needs Java 11 or later on the PATH and TLC's jar (tla2tools.jar, the
version CI's `launch-model` job downloads). With names, it checks only those
configurations. It needs nothing but the standard library, and writes only
under a temporary directory.
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

SPEC = Path(__file__).resolve().parent.parent / "specs" / "launch-protocol"

#: The model's Fix constants: TRUE where mushin has the fix.
FIXES = (
    "Fix504",
    "Fix547",
    "Fix556",
    "Fix569",
    "FixDriverLock",
    "FixPendingLaunch",
    "Fix590",
    "Fix590Failed",
    "Fix591",
    "FixRunEnded",
)
#: The model's invariants, checked in every state TLC reaches.
INVARIANTS = (
    "TypeOK",
    "OneJobPerCell",
    "ShowListsWaitedCells",
    "DoneRunsRecorded",
    "NoJobRunsAfterItsWait",
    "RequeuedCellsRunAgain",
)
#: Its action properties, checked on every step.
ACTION_PROPERTIES = ("RecordsMoveForward", "CompletedCellsStay")
#: Every property but TypeOK, which only says the variables keep their types.
PROPERTIES = INVARIANTS[1:] + ACTION_PROPERTIES
#: Those about a job SLURM runs again, which only SLURM can break: a local job
#: runs once, and its driver waits for its process to end.
SLURM_PROPERTIES = (
    "NoJobRunsAfterItsWait",
    "RequeuedCellsRunAgain",
    "CompletedCellsStay",
)
#: Every other one: what two drivers that do not see each other break.
LAUNCH_PROPERTIES = tuple(p for p in PROPERTIES if p not in SLURM_PROPERTIES)


@dataclass(frozen=True)
class Config:
    """A configuration of the model: its constants, and what TLC must find."""

    name: str
    #: What it checks, for the output and README.md.
    what: str
    #: Each run's launches: one of the sequences MC.tla defines.
    batches: str = "OneLaunch"
    cells_per_job: int = 1
    #: flock emulated with per-process POSIX locks (NFS, CIFS).
    flock: bool = False
    #: The jobs are SLURM's, which SLURM may requeue once each.
    slurm: bool = False
    #: The fixes turned off.
    off: tuple[str, ...] = ()
    #: The properties TLC must find broken; none: every one must hold.
    breaks: tuple[str, ...] = ()


CONFIGS = (
    Config("design", "the design, one launch per run"),
    Config("design-packed", "the design, two cells per job", cells_per_job=2),
    Config("design-batches", "the design, a launch per cell", batches="TwoLaunches"),
    Config("design-nfs", "the design, flock emulated", flock=True),
    Config("design-slurm", "the design on SLURM, which may requeue a job", slurm=True),
    Config(
        "design-slurm-packed",
        "the design on SLURM, two cells per job",
        slurm=True,
        cells_per_job=2,
    ),
    Config(
        "bug-504",
        "#504: show dropped the cells of a launch whose driver still waited",
        off=("Fix504",),
        breaks=("ShowListsWaitedCells",),
    ),
    Config(
        "bug-547",
        "#547: a controller still starting read as ended",
        off=("Fix547",),
        breaks=("OneJobPerCell", "DoneRunsRecorded", "RecordsMoveForward"),
    ),
    Config(
        "bug-556",
        "#556: a job of several cells read as ended by its first cell's record",
        cells_per_job=2,
        off=("Fix556",),
        breaks=("OneJobPerCell", "DoneRunsRecorded", "RecordsMoveForward"),
    ),
    Config(
        "bug-569",
        "#569: a driver's own show let go of its marker where flock is emulated",
        flock=True,
        off=("Fix569",),
        breaks=("ShowListsWaitedCells",),
    ),
    Config(
        "bug-590",
        "#590: a job SLURM ran again ran the cells it had completed again",
        slurm=True,
        cells_per_job=2,
        off=("Fix590",),
        breaks=("CompletedCellsStay",),
    ),
    Config(
        "bug-590-failed",
        "#590 as first written: a cell a requeue's SIGTERM failed stayed failed",
        slurm=True,
        cells_per_job=2,
        off=("Fix590Failed",),
        breaks=("RequeuedCellsRunAgain",),
    ),
    Config(
        "bug-591",
        "#591: a result written after a requeue read as the job's end",
        slurm=True,
        off=("Fix591",),
        breaks=(
            "OneJobPerCell",
            "DoneRunsRecorded",
            "NoJobRunsAfterItsWait",
            "RecordsMoveForward",
        ),
    ),
    Config(
        "bug-594",
        "#594: a result read as the job's end while the run that wrote it went on",
        slurm=True,
        off=("FixRunEnded",),
        breaks=(
            "OneJobPerCell",
            "DoneRunsRecorded",
            "NoJobRunsAfterItsWait",
            "RecordsMoveForward",
        ),
    ),
    Config(
        "gap-driver-lock",
        "G1: a run started while another driver ran with no launch file",
        off=("FixDriverLock",),
        breaks=LAUNCH_PROPERTIES,
    ),
    Config(
        "gap-driver-lock-batches",
        "G2: a run started between another run's two launches",
        batches="TwoLaunches",
        off=("FixDriverLock",),
        breaks=LAUNCH_PROPERTIES,
    ),
    Config(
        "gap-sending",
        "G3: a driver killed between sending its jobs and naming them",
        off=("FixPendingLaunch",),
        breaks=LAUNCH_PROPERTIES,
    ),
)

# TLC's line for a broken property: "Invariant OneJobPerCell is violated."
# or "Action property RecordsMoveForward is violated."
_BROKEN = re.compile(r"(?:Invariant|Action property) (\w+) is violated")
_STATES = re.compile(r"(\d+) distinct states found")


def cfg_text(config: Config, checked: tuple[str, ...]) -> str:
    """The TLC .cfg of ``config``, checking the properties ``checked``."""
    unknown = set(config.off) - set(FIXES)
    if unknown:
        raise ValueError(f"{config.name}: no such fix {sorted(unknown)}")
    lines = [
        "SPECIFICATION Spec",
        "CONSTANTS",
        "    Runs = {1, 2}",
        "    Cells = {1, 2}",
        f"    Batches <- {config.batches}",
        f"    CellsPerJob = {config.cells_per_job}",
        f"    EmulatedFlock = {'TRUE' if config.flock else 'FALSE'}",
        f"    Slurm = {'TRUE' if config.slurm else 'FALSE'}",
        f"    Requeues = {1 if config.slurm else 0}",
    ]
    lines += [f"    {f} = {'FALSE' if f in config.off else 'TRUE'}" for f in FIXES]
    invariants = [p for p in checked if p in INVARIANTS]
    actions = [p for p in checked if p in ACTION_PROPERTIES]
    if invariants:
        lines += ["INVARIANTS"] + [f"    {p}" for p in invariants]
    if actions:
        lines += ["PROPERTIES"] + [f"    {p}" for p in actions]
    return "\n".join(lines) + "\n"


def tlc(java: str, jar: Path, work: Path, name: str, text: str) -> tuple[int, str]:
    """Run TLC on MC.tla in ``work`` with the configuration ``text``; its
    exit code and output. ``-deadlock`` turns the deadlock check off: every
    run ending is a state with no next step."""
    (work / f"{name}.cfg").write_text(text, encoding="utf-8")
    done = subprocess.run(
        [
            java,
            "-XX:+UseParallelGC",
            "-cp",
            str(jar),
            "tlc2.TLC",
            "-workers",
            "auto",
            "-deadlock",
            "-cleanup",
            "-metadir",
            str(work / "states" / name),
            "-config",
            f"{name}.cfg",
            "MC.tla",
        ],
        cwd=work,
        capture_output=True,
        text=True,
        check=False,
    )
    return done.returncode, done.stdout + done.stderr


def check(java: str, jar: Path, work: Path, config: Config) -> list[str]:
    """Check ``config``; the problems found, none when TLC found what it
    expects. A property expected broken is checked alone, as TLC stops at
    the first it finds broken."""
    problems = []
    runs = (
        [(config.name, INVARIANTS + ACTION_PROPERTIES, None)]
        if not config.breaks
        else [(f"{config.name}-{p}", (p,), p) for p in config.breaks]
    )
    for name, checked, expected in runs:
        start = time.monotonic()
        code, output = tlc(java, jar, work, name, cfg_text(config, checked))
        broken = _BROKEN.findall(output)
        states = _STATES.findall(output)
        found = f"{states[-1]} states" if states else "no state count"
        took = f"{time.monotonic() - start:.1f} s"
        if expected is None:
            ok = code == 0 and not broken
            said = "holds" if ok else f"exit {code}, broke {broken}"
        else:
            ok = broken == [expected]
            said = f"breaks {expected}" if ok else f"exit {code}, broke {broken}"
        print(f"{'ok ' if ok else 'BAD'} {name:44s} {said} ({found}, {took})")
        if not ok:
            problems.append(f"{name}: {said}\n{output[-3000:]}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--jar",
        type=Path,
        default=os.environ.get("TLA2TOOLS_JAR"),
        help="TLC's tla2tools.jar (default: $TLA2TOOLS_JAR)",
    )
    parser.add_argument("names", nargs="*", help="configurations to check")
    args = parser.parse_args(argv)
    if args.jar is None or not Path(args.jar).is_file():
        parser.error("give TLC's jar with --jar or TLA2TOOLS_JAR")
    java = shutil.which("java")
    if java is None:
        parser.error("java is not on the PATH")
    by_name = {c.name: c for c in CONFIGS}
    unknown = [n for n in args.names if n not in by_name]
    if unknown:
        parser.error(f"no configuration {unknown}; there are {sorted(by_name)}")
    chosen = [by_name[n] for n in args.names] or list(CONFIGS)
    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for spec in ("MushinLaunch.tla", "MC.tla"):
            shutil.copy(SPEC / spec, work / spec)
        for config in chosen:
            problems += check(java, Path(args.jar).resolve(), work, config)
    for problem in problems:
        print(f"\n{problem}", file=sys.stderr)
    if problems:
        print(
            f"\n{len(problems)} check(s) found what was not expected.", file=sys.stderr
        )
        return 1
    print(f"\nAll {len(chosen)} configurations found what they expect.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
