# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Four more changes, for the tools that noticed both edits of `probes.py` with
no list of files from us: mushin, checkpointer, mandala and Krum.

    ENVS=folder python more_edits.py [FILE]   # the environments of run_all.sh

Each change is made after a complete run, in a fresh copy of the study; then the
script is run again. The result goes to FILE, results/more_edits.json unless
given; a second run gives the same file. Needs psutil.
"""

import json
import os
import sys
import tempfile
from pathlib import Path

from probes import CELLS, CONSTANT, HERE, Project

IMPORTS = "from probe import report  # probe\n"


def unused(p):
    """a function that nothing calls is added to the module"""
    p.run()
    path = p.dir / "model.py"
    path.write_text(path.read_text() + "\n\ndef unused():\n    return 1\n")
    return p.truth(CELLS)


def undone(p):
    """the edit of a constant is undone, after a run with it"""
    p.run()
    right = p.truth(CELLS)
    p.edit("model.py", *CONSTANT)
    p.run("rerun")
    assert len(p.cells("start")) == 12, "the edit was not seen"
    p.edit("model.py", *reversed(CONSTANT))
    return right


def setting(p):
    """the script sets the constant after importing the module, and the value is edited"""
    before, after = CONSTANT
    p.edit("sweep.py", IMPORTS, f"{IMPORTS}\nimport model\n\nmodel.{before}\n")
    p.run()
    p.edit("sweep.py", before, after)
    was = (p.dir / "model.py").read_text()
    p.edit("model.py", *CONSTANT)  # the same values, for as long as it takes
    right = p.truth(CELLS)
    (p.dir / "model.py").write_text(was)
    return right


def by_importlib(p):
    """the function loads the module with importlib, and the constant is edited"""
    if p.spec["name"] == "mandala":  # it follows what one marks for it
        probe = "from probe import computing\n"
        p.edit("model.py", probe, "from mandala.imports import track\n" + probe)
        p.edit("model.py", "\ndef train(", "\n@track\ndef train(")
    p.edit("sweep.py", "from model import train\n", "")
    p.edit(
        "sweep.py",
        IMPORTS,
        IMPORTS + "\n\ndef train(method, n_train, seed):\n    import importlib\n\n"
        "    return importlib.import_module('model').train(method, n_train, seed)\n\n",
    )
    p.run()
    p.edit("model.py", *CONSTANT)
    return p.truth(CELLS)


def main():
    found = {}
    for tool in ("mushin", "checkpointer", "mandala", "krum"):
        python = str(Path(os.environ["ENVS"]) / tool / "env" / "bin" / "python")
        for change in (unused, undone, setting, by_importlib):
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                p = Project(HERE / "tools" / tool, python, tmp)
                right = change(p)
                found.setdefault(tool, {})[change.__name__] = {
                    "exited 0": p.run("rerun"),
                    "cells computed": len(p.cells("start")),
                    "dataset right": p.dataset() == right,
                }
            print(tool, change.__name__, found[tool][change.__name__], flush=True)
    changes = {c.__name__: c.__doc__ for c in (unused, undone, setting, by_importlib)}
    file = Path((sys.argv[1:] or [HERE.parent / "results" / "more_edits.json"])[0])
    text = json.dumps({"changes": changes, "tools": found}, indent=2) + "\n"
    file.write_text(text)


if __name__ == "__main__":
    main()
