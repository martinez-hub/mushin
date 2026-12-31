# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Put one tool's script through the same probes as every other tool's.

    python probes.py tools/mushin --python /path/to/env/bin/python

`tools/<tool>/` holds the files a user of that tool writes to run one study: two
classifiers, two training-set sizes and three seeds (twelve cells) of
`model.train`. Each script has to do the same three things, with the tool's own
means where it has them and by hand where it has not:

1. run every cell, keeping each one's result where a later run finds it;
2. when it is run again, compute only the cells that have no result;
3. end with a labeled `xarray.Dataset` with the dimensions `method`, `n_train`
   and `seed`, given to `probe.report` (a line marked `# probe`, not counted).

`tool.json` beside them says how to run it:

    name        the tool's name in the paper
    packages    the distributions whose versions are recorded, the tool's first
    glue        the files a user writes, whose lines are counted
    run         the command; `python` stands for the interpreter given
    rerun       the command to run it again, if the tool wants another one
    parallel    {"run": [...]} or {"file", "old", "new"}: two cells at a time
    extend      {"file", "old", "new"}: the edit that adds seed 3 to the grid
    setup       optional commands run once in a fresh project, not counted

Each probe starts from a fresh copy in a git repository. Needs psutil.
"""

import argparse
import ast
import io
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import tokenize
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psutil

HERE = Path(__file__).resolve().parent
METHODS, SIZES, SEEDS = ["logistic", "forest"], [100, 400], [0, 1, 2]
CELLS = [[m, n, s] for m in METHODS for n in SIZES for s in SEEDS]
FAILS = ["forest", 100, 1]
EDIT = ("SPLIT = 0", "SPLIT = 100")
TIMEOUT = 300


class Project:
    """A fresh copy of the study in one tool, committed to a git repository."""

    def __init__(self, tool: Path, python: str, tmp: str):
        self.spec = json.loads((tool / "tool.json").read_text())
        self.python, self.dir = python, Path(tmp) / "project"
        self.log, self.result = Path(tmp) / "log", Path(tmp) / "result.json"
        self.mark = uuid.uuid4().hex
        shutil.copytree(tool, self.dir)
        for shared in ("model.py", "probe.py"):
            shutil.copy(HERE / shared, self.dir)
        (self.dir / "tool.json").unlink()
        self.env = {
            **os.environ,
            "PATH": f"{Path(python).parent}{os.pathsep}{os.environ['PATH']}",
            "PROBE_LOG": str(self.log),
            "PROBE_RESULT": str(self.result),
            "PROBE_MARK": self.mark,
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        self.env.pop("PYTHONPATH", None)
        git = ["git", "-c", "user.name=probe", "-c", "user.email=probe@localhost"]
        for command in (
            [*git, "init", "-q"],
            *([self._python(c) for c in self.spec.get("setup", [])]),
            [*git, "add", "-A"],
            [*git, "commit", "-q", "-m", "the study"],
        ):
            subprocess.run(command, cwd=self.dir, env=self.env, check=True)
        self.commit = subprocess.run(
            [*git, "rev-parse", "HEAD"], cwd=self.dir, check=True, capture_output=True
        ).stdout.decode()[:-1]

    def _python(self, command):
        return [self.python if word == "python" else word for word in command]

    def edit(self, file, old, new):
        text = (self.dir / file).read_text()
        assert text.count(old) == 1, (file, old, text.count(old))
        (self.dir / file).write_text(text.replace(old, new))

    def cells(self, event):
        """The cells that logged this event since the last `run`, in order."""
        if not self.log.exists():
            return []
        lines = [json.loads(x) for x in self.log.read_text().splitlines()]
        return [x["cell"] for x in lines if x["event"] == event]

    def overlap(self):
        """The most cells that were computing at one time."""
        now = most = 0
        for line in sorted(
            map(json.loads, self.log.read_text().splitlines()), key=lambda x: x["time"]
        ):
            now += {"start": 1, "end": -1}[line["event"]]
            most = max(most, now)
        return most

    def run(self, command="run", kill_after=None, **env):
        """Run the script; None if it was killed, else whether it exited with 0.
        `kill_after`: SIGKILL everything it started once that many cells ended."""
        self.log.unlink(missing_ok=True)
        self.result.unlink(missing_ok=True)
        words = self.spec.get(command) or self.spec["run"]
        out = open(self.dir.parent / "output.txt", "a")
        print(f"$ {' '.join(words)}  {env}", file=out, flush=True)
        process = subprocess.Popen(
            self._python(words),
            cwd=self.dir,
            env={**self.env, **env},
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.time() + TIMEOUT
        killed = False
        while process.poll() is None:
            if time.time() > deadline:
                self.kill()
                raise TimeoutError(f"{words}: no end after {TIMEOUT} s")
            if kill_after is not None and len(self.cells("end")) >= kill_after:
                self.kill()
                killed = True
            time.sleep(0.05)
        self.kill()  # what it left behind, a daemon say
        out.close()
        return None if killed else process.returncode == 0

    def kill(self):
        """SIGKILL every process this project started, detached ones too: they
        inherit its mark. As a machine that goes down would."""
        while True:
            ours = []
            for process in psutil.process_iter():
                try:
                    if process.environ().get("PROBE_MARK") == self.mark:
                        ours.append(process)
                except (psutil.Error, OSError):
                    pass
            ours = [p for p in ours if p.status() != psutil.STATUS_ZOMBIE]
            if not ours:
                return
            for process in ours:
                try:
                    process.send_signal(signal.SIGKILL)
                except psutil.Error:
                    pass
            time.sleep(0.05)

    def dataset(self):
        """The dataset the script ended with: `{cell: accuracy}`, or None."""
        if not self.result.exists():
            return None
        return {tuple(c): v for c, v in json.loads(self.result.read_text())}

    def truth(self, cells):
        """What the cells' values are, by calling `model.train` for each."""
        code = (
            "import json, sys, model; print(json.dumps("
            "[model.train(*c) for c in json.loads(sys.argv[1])]))"
        )
        done = subprocess.run(
            [self.python, "-c", code, json.dumps(cells)],
            cwd=self.dir,
            env={**self.env, "PROBE_LOG": os.devnull},
            check=True,
            capture_output=True,
        )
        return dict(zip(map(tuple, cells), json.loads(done.stdout), strict=True))

    def files_with(self, *needles):
        """For each string, whether a file the tool wrote holds it. The files it
        was given, and git's own, are left out."""
        given = subprocess.run(
            ["git", "ls-files"], cwd=self.dir, check=True, capture_output=True
        )
        given = set(given.stdout.decode().splitlines())
        found = dict.fromkeys(needles)
        for path in sorted(self.dir.rglob("*")):
            name = path.relative_to(self.dir).as_posix()
            if name in given or name.startswith(".git/") or not path.is_file():
                continue
            data = path.read_bytes()
            for needle in needles:
                if found[needle] is None and needle.encode() in data:
                    found[needle] = name
        return found


def lines(path: Path) -> int:
    """The lines of code in a file: no blank lines, comments or docstrings, nor
    those marked `# probe`."""
    text = path.read_text()
    kept = {
        i
        for i, line in enumerate(text.splitlines(), 1)
        if line.strip() and not line.strip().startswith("#") and "# probe" not in line
    }
    if path.suffix == ".py":
        for node in ast.walk(ast.parse(text)):
            if (
                isinstance(node, ast.Expr)
                and isinstance(node.value, ast.Constant)
                and isinstance(node.value.value, str)
            ):
                kept -= set(range(node.lineno, node.end_lineno + 1))
        code = {
            i
            for token in tokenize.generate_tokens(io.StringIO(text).readline)
            if token.type
            not in (tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT)
            for i in range(token.start[0], token.end[0] + 1)
        }
        kept &= code
    return len(kept)


def fresh(p):
    """All twelve cells run once and the dataset is right."""
    ok = p.run()
    return {
        "exited 0": ok,
        "cells computed": len(p.cells("start")),
        "dataset right": p.dataset() == p.truth(CELLS),
        "recorded": {
            "git commit": p.files_with(p.commit)[p.commit],
            "scikit-learn version": p.files_with(p.sklearn)[p.sklearn],
        },
    }


def again(p):
    """Run again with nothing changed."""
    p.run()
    ok = p.run("rerun")
    return {
        "exited 0": ok,
        "cells computed": len(p.cells("start")),
        "dataset right": p.dataset() == p.truth(CELLS),
    }


def killed(p):
    """Everything is killed once five cells have ended; then it is run again."""
    assert p.run(kill_after=5, PROBE_SLEEP="0.7") is None, "it ended before the kill"
    finished = p.cells("end")
    ok = p.run("rerun")
    computed = p.cells("start")
    return {
        "exited 0": ok,
        "cells finished before the kill": len(finished),
        "finished cells computed again": sum(c in computed for c in finished),
        "dataset right": p.dataset() == p.truth(CELLS),
    }


def failing(p):
    """One cell raises; then it is run again with the failure gone."""
    ok = p.run(PROBE_FAIL=json.dumps(FAILS))
    others = len([c for c in p.cells("end") if c != FAILS])
    p.run("rerun")
    return {
        "exited 0 with a failed cell": ok,
        "other cells that finished": others,
        "cells computed by the next run": len(p.cells("start")),
        "dataset right after it": p.dataset() == p.truth(CELLS),
    }


def extended(p):
    """A seed is added to the grid: four new cells."""
    p.run()
    p.edit(**p.spec["extend"])
    ok = p.run("rerun")
    computed = p.cells("start")
    return {
        "exited 0": ok,
        "new cells computed": sum(c[2] == 3 for c in computed),
        "old cells computed again": sum(c[2] != 3 for c in computed),
        "dataset right": p.dataset()
        == p.truth([[m, n, s] for m in METHODS for n in SIZES for s in [*SEEDS, 3]]),
    }


def edited(p):
    """The module the study imports is edited, which changes the scores."""
    p.run()
    old = p.truth(CELLS)
    p.edit("model.py", *EDIT)
    ok = p.run("rerun")
    new = p.truth(CELLS)
    got = p.dataset()
    return {
        "exited 0": ok,
        "cells whose score changed": sum(old[c] != new[c] for c in new),
        "cells computed": len(p.cells("start")),
        "dataset right": got == new,
        "dataset is the old one": got == old,
    }


def parallel(p):
    """Two cells at a time."""
    how = p.spec["parallel"]
    if "run" in how:
        ok = p.run("parallel run", PROBE_SLEEP="0.7")
    else:
        p.edit(**how)
        ok = p.run(PROBE_SLEEP="0.7")
    return {
        "exited 0": ok,
        "cells at one time": p.overlap(),
        "dataset right": p.dataset() == p.truth(CELLS),
    }


PROBES = [fresh, again, killed, failing, extended, edited, parallel]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--probe", help="only this one, printing its output too")
    parser.add_argument("--jobs", type=int, default=3, help="probes at one time")
    parser.add_argument("--save", type=Path, help="write the results to this file")
    args = parser.parse_args()
    spec = json.loads((args.tool / "tool.json").read_text())
    python = os.path.abspath(args.python)  # not resolved: a venv's is a link
    versions = subprocess.run(
        [
            python,
            "-c",
            "import json, sys, platform, importlib.metadata as m; print(json.dumps("
            "{'python': platform.python_version(), "
            "**{p: m.version(p) for p in sys.argv[1:]}}))",
            *spec["packages"],
            "scikit-learn",
        ],
        check=True,
        capture_output=True,
    )
    versions = json.loads(versions.stdout)
    results = {
        "name": spec["name"],
        "versions": versions,
        "lines": {f: lines(args.tool / f) for f in spec["glue"]},
        "probes": {},
    }

    def one(probe):
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            p = Project(args.tool, python, tmp)
            p.sklearn = versions["scikit-learn"]
            if "run" in spec["parallel"]:
                p.spec["parallel run"] = spec["parallel"]["run"]
            try:
                return probe(p)
            finally:
                p.kill()
                if args.probe:
                    print((Path(tmp) / "output.txt").read_text())

    wanted = [p for p in PROBES if args.probe in (None, p.__name__)]
    with ThreadPoolExecutor(args.jobs) as pool:
        for probe, result in zip(wanted, pool.map(one, wanted), strict=True):
            results["probes"][probe.__name__] = result
            print(probe.__name__, json.dumps(result), flush=True)
    print("lines", results["lines"], versions)
    if args.save:
        assert args.probe is None, "--save wants every probe"
        args.save.write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
