# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Kill a sweep up to four times at random moments, damaging its files in
between, and resume it until it completes. Then check three things:

- the dataset's values, dimensions and coordinates equal, to the bit, those of
  the same sweep run undisturbed;
- no cell that had a valid completed record at a kill ran again;
- every cell whose files were damaged did, or how many did not. The first check
  cannot see those: the function never changes, so an old result is right.

The driver is killed with SIGKILL, its worker processes with it, as a lost node
or an out-of-memory kill would. The moment is drawn over what is left of the
sweep: a random number of further cells, at least one, must have started, then
a delay of up to 0.1 s, about what one cell takes, passes, so a kill can land in
any part of a cell, the writing of its files included. In the `damage` arm, a
file of one or two of the cells recorded so far is also truncated or deleted
after each kill, as a full disk or an interrupted copy might, in every copy the
sweep directory holds of that cell's record.

    python crash.py [--trials 50] [--jobs 4] [--seed 0]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import save

DRIVER = """
import hashlib, json, os, sys, time
import mushin

LOG = os.environ["CELL_LOG"]

def log(event, a, b):
    fd = os.open(LOG, os.O_WRONLY | os.O_APPEND | os.O_CREAT)
    os.write(fd, f"{event} {a} {b}\\n".encode())
    os.close(fd)

@mushin.sweep
def experiment(a, b):
    log("start", a, b)
    time.sleep(0.02 + 0.03 * ((a * 7 + b) % 5) / 5)
    digest = hashlib.sha256(f"{a},{b}".encode()).digest()
    return dict(value=int.from_bytes(digest[:6], "big") / 2**48)

if __name__ == "__main__":
    kwargs = {}
    if sys.argv[2] == "joblib":
        kwargs = dict(launcher="joblib", launcher_config=dict(n_jobs=2))
    ds = experiment.run(
        a=mushin.multirun(list(range(5))), b=mushin.multirun(list(range(6))),
        working_dir=sys.argv[1], resume=True, **kwargs,
    )
    result = ds.to_dict()
    del result["attrs"]  # which run made it, when, from what code
    print("RESULT " + json.dumps(result))
"""
CELLS = 30
KILLS = 4


def records(sweep: Path) -> dict[tuple[int, int], list[Path]]:
    """The cells with a readable completed record and metrics file, and the
    directories that hold one: a resume sets earlier ones aside, so a cell can
    have several."""
    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    done = {}
    for status in sweep.rglob(STATUS_FILE):
        try:
            record = json.loads(status.read_text(encoding="utf-8"))
            json.loads((status.parent / METRICS_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if record.get("status") != "completed":
            continue
        cell = record["combo"]["a"], record["combo"]["b"]
        done.setdefault(cell, []).append(status.parent)
    return done


def starts(log: Path) -> list[tuple[int, int]]:
    if not log.exists():
        return []
    lines = [line.split() for line in log.read_text().splitlines()]
    return [(int(a), int(b)) for event, a, b in lines if event == "start"]


def damage(cells: dict, rng: random.Random) -> set[tuple[int, int]]:
    """Truncate or delete a file of one or two completed cells, in each
    directory that holds the cell's record, so none is left whole."""
    from mushin._resume import STATUS_FILE
    from mushin._sweep_io import METRICS_FILE

    hit = rng.sample(sorted(cells), min(len(cells), rng.choice([1, 2])))
    for cell in hit:
        for where in cells[cell]:
            path = where / rng.choice([STATUS_FILE, METRICS_FILE])
            if rng.random() < 0.5:
                path.unlink()
            else:  # by two bytes at least: more than a closing newline
                os.truncate(path, rng.randrange(path.stat().st_size - 1))
    return set(hit)


def launch(script: Path, sweep: Path, launcher: str, env: dict) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, str(script), str(sweep), launcher],
        cwd=script.parent,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        start_new_session=True,
    )


def result(out: str) -> dict | None:
    lines = [x for x in out.splitlines() if x.startswith("RESULT ")]
    return json.loads(lines[-1][7:]) if lines else None


def undisturbed(launcher: str) -> dict:
    """The sweep's dataset when nothing stops it."""
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "driver.py").write_text(DRIVER, encoding="utf-8")
        env = {**os.environ, "CELL_LOG": str(root / "log")}
        driver = launch(root / "driver.py", root / "sweep", launcher, env)
        dataset = result(driver.communicate()[0])
        assert dataset is not None and len(starts(root / "log")) == CELLS
    return dataset


def trial(seed: int, launcher: str, damaging: bool, reference: dict) -> dict:
    rng = random.Random(f"{seed} {launcher} {damaging}")
    kills = damaged = kept = rerun = interrupted = reused = 0
    owed = set()  # damaged cells that have not run since
    done_at_kill = []
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        script, sweep, log = root / "driver.py", root / "sweep", root / "log"
        script.write_text(DRIVER, encoding="utf-8")
        env = {**os.environ, "CELL_LOG": str(log)}
        while True:
            safe, before = {}, len(starts(log))
            if sweep.exists():
                safe = records(sweep)
                if damaging and kills:
                    hit = damage(safe, rng)
                    damaged += len(hit)
                    reused += len(hit & owed)  # completed again, and never ran
                    owed |= hit
                    safe = {c: d for c, d in safe.items() if c not in hit}
            driver = launch(script, sweep, launcher, env)
            killed = False
            if kills < KILLS:
                # With no cell left to run, the driver ends and so does the trial.
                wanted = before + rng.randint(1, max(1, CELLS - len(safe)))
                while driver.poll() is None and len(starts(log)) < wanted:
                    time.sleep(0.002)
                time.sleep(rng.uniform(0, 0.1))
                if driver.poll() is None:
                    os.killpg(driver.pid, signal.SIGKILL)
                    killed = True
            out, _ = driver.communicate()
            again = set(starts(log)[before:])
            owed -= again
            kept += len(safe)
            rerun += len(again & set(safe))
            if killed:
                kills += 1
                done = records(sweep) if sweep.exists() else {}
                done_at_kill.append(len(done))
                interrupted += len(again - set(done))
                continue
            return {
                "seed": seed,
                "launcher": launcher,
                "damaging": damaging,
                "kills": kills,
                "completed_at_each_kill": done_at_kill,
                "damaged_cells": damaged,
                "damaged_cells_reused": reused + len(owed),
                "exit": driver.returncode,
                "equal": result(out) == reference,
                "interrupted_cells": interrupted,
                "completed_records_kept": kept,
                "completed_cells_rerun": rerun,
                "starts": len(starts(log)),
            }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    reference = {launcher: undisturbed(launcher) for launcher in ("basic", "joblib")}
    assert reference["basic"] == reference["joblib"]
    todo = [
        (args.seed + i, launcher, damaging, reference[launcher])
        for launcher in ("basic", "joblib")
        for damaging in (False, True)
        for i in range(args.trials)
    ]
    with ThreadPoolExecutor(args.jobs) as pool:
        rows = list(pool.map(lambda job: trial(*job), todo))
    for launcher in ("basic", "joblib"):
        for damaging in (False, True):
            arm = [
                r
                for r in rows
                if (r["launcher"], r["damaging"]) == (launcher, damaging)
            ]
            print(
                launcher,
                "damage" if damaging else "kill",
                f"trials {len(arm)} kills {sum(r['kills'] for r in arm)}",
                f"interrupted {sum(r['interrupted_cells'] for r in arm)}",
                f"damaged {sum(r['damaged_cells'] for r in arm)}",
                f"of them reused {sum(r['damaged_cells_reused'] for r in arm)}",
                f"equal {sum(r['equal'] for r in arm)}",
                f"kept {sum(r['completed_records_kept'] for r in arm)}",
                f"rerun {sum(r['completed_cells_rerun'] for r in arm)}",
            )
    save("crash", {"cells": CELLS, "trials": rows})


if __name__ == "__main__":
    main()
