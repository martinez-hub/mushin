# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Which changes make a resume compute finished cells again.

Runs a six-cell sweep to its end, makes one change, resumes, and counts the
cells that ran. Every change starts from a fresh copy of a small project: a
driver script, a module it imports, and a module that one imports.

    python edits.py
"""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

from common import save

DRIVER = """
import os
import mushin
from model import score

SHIFT = {0: 0.0, 1: 0.0, 2: 0.0, 3: 0.0}

@mushin.sweep
def experiment(lr, seed):
    with open(os.environ["CELL_LOG"], "a") as log:
        log.write("start\\n")
    return dict(score=score(lr, seed) + SHIFT[seed])

if __name__ == "__main__":
    ds = experiment.run(
        lr=mushin.multirun([0.1, 0.2]), seed=mushin.multirun([0, 1, 2]),
        working_dir=os.environ["SWEEP"], resume=True,
    )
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

#: (what changes, file, old text, new text, cells that must be computed for
#: the dataset to be right); old and new may be tuples, replaced in turn.
CHANGES = [
    ("nothing", None, "", "", 0),
    (
        "a comment in an imported module",
        "model.py",
        "    data =",
        "    # x\n    data =",
        0,
    ),
    ("a docstring in an imported module", "model.py", "Score one", "Rate one", 0),
    (
        "the formatting of an imported module",
        "model.py",
        "(lr, seed)",
        "(\n  lr, seed)",
        0,
    ),
    ("a print call in the driver script", "driver.py", '"done"', '"finished"', 0),
    ("a module nothing imports", "unused.py", "1", "2", 0),
    (
        "a comment inside the task function",
        "driver.py",
        "    with open(",
        "    # x\n    with open(",
        0,
    ),
    (
        "a function of an imported module that the task never calls",
        "model.py",
        "return 1",
        "return 2",
        0,
    ),
    ("a seed added to the grid", "driver.py", "[0, 1, 2]", "[0, 1, 2, 3]", 2),
    (
        "a learning rate put first in the grid",
        "driver.py",
        "[0.1, 0.2]",
        "[0.3, 0.1, 0.2]",
        3,
    ),
    (
        "a seed added to the grid and to a table the task reads",
        "driver.py",
        ("[0, 1, 2]", "3: 0.0"),
        ("[0, 1, 2, 4]", "3: 0.0, 4: 0.0"),
        2,
    ),
    (
        "the task function",
        "driver.py",
        "score=score(lr, seed)",
        "score=-score(lr, seed)",
        6,
    ),
    ("a function in an imported module", "model.py", "+ seed", "- seed", 6),
    ("a constant two imports away", "scale.py", "2.0", "3.0", 6),
    ("a module loaded with \\code{importlib}", "plugin.py", "4.0", "5.0", 6),
    ("a data file the task reads", "data.txt", "0.5", "0.7", 6),
]


def run(project: Path, env: dict) -> int:
    log = Path(env["CELL_LOG"])
    before = len(log.read_text().splitlines()) if log.exists() else 0
    subprocess.run(
        [sys.executable, "driver.py"],
        cwd=project,
        env=env,
        check=True,
        capture_output=True,
    )
    return len(log.read_text().splitlines()) - before


def main() -> None:
    rows = []
    for what, name, old, new, needed in CHANGES:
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
            assert run(project, env) == 6
            if name is not None:
                text = (project / name).read_text(encoding="utf-8")
                pairs = (
                    [(old, new)] if isinstance(old, str) else zip(old, new, strict=True)
                )
                for was, now in pairs:
                    assert text.count(was) == 1, (what, was, text.count(was))
                    text = text.replace(was, now)
                (project / name).write_text(text, encoding="utf-8")
            ran = run(project, env)
        rows.append({"change": what, "ran": ran, "needed": needed})
        print(f"{what}: ran {ran}, needed {needed}")
    save("edits", {"cells": 6, "changes": rows})


if __name__ == "__main__":
    main()
