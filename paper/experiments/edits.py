# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Which changes make a resume compute finished cells again.

Runs a six-cell sweep to its end, makes one change, resumes, and counts the
cells that ran. A fresh sweep of the changed project then says what the resume
had to return, and so which cells had to run: those whose value is new or
differs. Every change starts from a fresh copy of a small project: a driver
script, a module it imports, and a module that one imports.

    python edits.py
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import save

DRIVER = """
import json
import os
import mushin
from model import score

SHIFT = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}
OPTIONS = {}
OPTIONS["gain"] = 1.0

@mushin.sweep
def experiment(lr, seed):
    with open(os.environ["CELL_LOG"], "a") as log:
        log.write("start\\n")
    return dict(score=score(lr, seed) * OPTIONS["gain"] + SHIFT[seed])

if __name__ == "__main__":
    ds = experiment.run(
        lr=mushin.multirun([0.1, 0.2]), seed=mushin.multirun([0, 1, 2]),
        working_dir=os.environ["SWEEP"], resume=True,
    )
    cells = ds["score"].stack(cell=["lr", "seed"])
    print("RESULT", json.dumps([[*c, v] for c, v in zip(cells.cell.values, cells.values)]))
    print("done")
"""
MODEL = '''
import importlib
from pathlib import Path

from scale import SCALE

def score(lr, seed):
    """Score one configuration."""
    data = float((Path(__file__).parent / "data.txt").read_text())
    plugin = importlib.import_module("plugin")
    return SCALE * lr + seed + data + plugin.BIAS

def unused():
    return 1
'''
FILES = {
    "driver.py": DRIVER,
    "model.py": MODEL,
    "scale.py": "SCALE = 2.0\n",
    "plugin.py": "BIAS = 4.0\n",
    "unused.py": "VALUE = 1\n",
    "data.txt": "0.5\n",
}

#: (what changes, file, old text, new text); old and new may be tuples,
#: replaced in turn.
CHANGES = [
    ("nothing", None, "", ""),
    (
        "a comment in an imported module",
        "model.py",
        "    data =",
        "    # x\n    data =",
    ),
    ("a docstring in an imported module", "model.py", "Score one", "Rate one"),
    (
        "the formatting of an imported module",
        "model.py",
        "(lr, seed)",
        "(\n  lr, seed)",
    ),
    ("a print call in the driver script", "driver.py", '"done"', '"finished"'),
    ("a module nothing imports", "unused.py", "1", "2"),
    (
        "a comment inside the task function",
        "driver.py",
        "    with open(",
        "    # x\n    with open(",
    ),
    (
        "a function of an imported module that the task never calls",
        "model.py",
        "return 1",
        "return 2",
    ),
    ("a seed added to the grid", "driver.py", "[0, 1, 2]", "[0, 1, 2, 3]"),
    (
        "a learning rate put first in the grid",
        "driver.py",
        "[0.1, 0.2]",
        "[0.3, 0.1, 0.2]",
    ),
    (
        "a seed added to the grid and to a table the task reads",
        "driver.py",
        ("[0, 1, 2]", "3: 0.0"),
        ("[0, 1, 2, 4]", "3: 0.0, 4: 0.0"),
    ),
    (
        "the task function",
        "driver.py",
        "score=score(lr, seed)",
        "score=-score(lr, seed)",
    ),
    ("a function in an imported module", "model.py", "SCALE * lr", "1 + SCALE * lr"),
    ("a constant two imports away", "scale.py", "2.0", "3.0"),
    ("a module loaded with \\code{importlib}", "plugin.py", "4.0", "5.0"),
    ("a data file the task reads", "data.txt", "0.5", "0.7"),
    (
        "a setting the driver script changes in place",
        "driver.py",
        '["gain"] = 1.0',
        '["gain"] = 3.0',
    ),
]


def run(project: Path, env: dict) -> tuple[int, dict]:
    """The cells that ran, and the value of every cell of the dataset."""
    log = Path(env["CELL_LOG"])
    before = len(log.read_text().splitlines()) if log.exists() else 0
    done = subprocess.run(
        [sys.executable, "driver.py"],
        cwd=project,
        env=env,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )
    (line,) = (x for x in done.stdout.splitlines() if x.startswith("RESULT "))
    values = {(lr, seed): v for lr, seed, v in json.loads(line[7:])}
    return len(log.read_text().splitlines()) - before, values


def main() -> None:
    rows = []
    for what, name, old, new in CHANGES:
        with tempfile.TemporaryDirectory() as tmp:
            project = Path(tmp) / "project"
            project.mkdir()
            for file, text in FILES.items():
                (project / file).write_text(text, encoding="utf-8")
            env = {
                **os.environ,
                "CELL_LOG": str(Path(tmp) / "log"),
                "SWEEP": str(Path(tmp) / "sweep"),
                "PYTHONDONTWRITEBYTECODE": "1",
            }
            ran, first = run(project, env)
            assert ran == len(first) == 6
            if name is not None:
                text = (project / name).read_text(encoding="utf-8")
                pairs = (
                    [(old, new)] if isinstance(old, str) else zip(old, new, strict=True)
                )
                for was, now in pairs:
                    assert text.count(was) == 1, (what, was, text.count(was))
                    text = text.replace(was, now)
                (project / name).write_text(text, encoding="utf-8")
            ran, resumed = run(project, env)
            _, right = run(project, {**env, "SWEEP": str(Path(tmp) / "fresh")})
        needed = sum(first.get(cell) != value for cell, value in right.items())
        rows.append(
            {"change": what, "ran": ran, "needed": needed, "right": resumed == right}
        )
        print(f"{what}: ran {ran}, needed {needed}, right {resumed == right}")
    save("edits", {"cells": 6, "changes": rows})


if __name__ == "__main__":
    main()
