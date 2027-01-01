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
    uncounted   optional {file: why it is not in "glue"}
    run         the command; `python` stands for the interpreter given
    rerun       the command to run it again, if the tool wants another one
    parallel    {"run": [...]} or {"file", "old", "new"}: two cells at a time
    extend      {"file", "old", "new"}: the edit that adds seed 3 to the grid
    setup       optional commands run once in a fresh project, not counted
    by_hand     what the script does itself for want of the tool doing it:
                "reuse" (skip finished cells), "new cells" (find those added to
                a grid that the tool itself resumes), "failures" (go on after
                one), "loop" (go through the cells, which stops at a failure
                where the tool runs one cell at a time), "listed" (name the
                file that the cells depend on), "answer" (say yes when asked
                whether to compute again), "dataset" (gather the results into
                labeled axes)
    records_commit  whether the tool notes the git commit: true, false, or
                "option" if it can and does not unless told; "commit note" says
                how it is turned on. report.py holds it to what `fresh` found
    compares    optional: the table's word for what it compares, where it saw
                neither edit and yet looks at some of the code
    slurm       "yes", "plugin" or "no", from the page "slurm source"

Each probe starts from a fresh copy in a git repository, with a home directory
and an environment of its own, so that no tool finds what another probe left or
what its user has set. Needs psutil.
"""

import argparse
import ast
import io
import json
import os
import re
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
MARKED = r"from probe import report|(probe\.)?report\(\w+\)|import probe"
# Two edits of model.py with the same effect on the scores: one in the body of
# the function that is swept, one of a constant that it uses.
BODY = ("random_state=SPLIT + seed", "random_state=SPLIT + seed + 100")
CONSTANT = ("SPLIT = 0", "SPLIT = 100")
TIMEOUT = 300
# All that a tool gets to see of the environment of whoever runs this: no
# settings of theirs, and no credentials.
PASSED_ON = ("LANG", "LC_ALL", "LC_CTYPE", "TMPDIR", "TZ", "USER", "LOGNAME")
SETTLED = 0.4  # seconds since the last cell ended, at least, when the kill comes


class Project:
    """A fresh copy of the study in one tool, committed to a git repository."""

    def __init__(self, tool: Path, python: str, tmp: str):
        self.spec = json.loads((tool / "tool.json").read_text())
        self.python, self.dir = python, Path(tmp) / "project"
        self.log, self.result = Path(tmp) / "log", Path(tmp) / "result.json"
        self.mark = uuid.uuid4().hex
        shutil.copytree(tool, self.dir)
        shutil.copy(HERE / "model.py", self.dir)
        library = Path(tmp) / "library"
        library.mkdir()
        shutil.copy(HERE / "probe.py", library)
        (self.dir / "tool.json").unlink()
        home = Path(tmp) / "home"
        home.mkdir()
        self.env = {
            **{k: os.environ[k] for k in PASSED_ON if k in os.environ},
            "HOME": str(home),
            "PYTHONPATH": str(library),
            "PATH": f"{Path(python).parent}{os.pathsep}{os.environ['PATH']}",
            "PROBE_LOG": str(self.log),
            "PROBE_RESULT": str(self.result),
            "PROBE_MARK": self.mark,
            "PYTHONDONTWRITEBYTECODE": "1",
            "DVC_SITE_CACHE_DIR": str(Path(tmp) / "dvc"),  # /var/tmp/dvc if unset
            # No tool tells its makers about these runs.
            "DO_NOT_TRACK": "1",
            "DVC_NO_ANALYTICS": "1",
            "MLFLOW_DISABLE_TELEMETRY": "true",
            "RAY_USAGE_STATS_ENABLED": "0",
        }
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

    def between_saves(self):
        """Whether a cell is computing and none ended in the last SETTLED seconds.
        A tool that runs one cell at a time has then gone on to the next, having
        saved the one before; one that starts them all has had SETTLED seconds."""
        events = [json.loads(x) for x in self.log.read_text().splitlines()]
        ends = [e["time"] for e in events if e["event"] == "end"]
        return len(events) > 2 * len(ends) and time.time() - max(ends) > SETTLED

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
        `kill_after`: SIGKILL everything it started once that many cells ended
        and another is computing. (A kill in the moment in which a tool saves a
        cell can cost that cell, which tells more about the moment.)"""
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
            if kill_after is not None and (
                len(self.cells("end")) >= kill_after and self.between_saves()
            ):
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
                    mine = process.environ().get("PROBE_MARK") == self.mark
                    if mine and process.status() != psutil.STATUS_ZOMBIE:
                        ours.append(process)
                except (psutil.Error, OSError):  # ended while we looked at it
                    pass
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
        """For each string, a file the tool wrote that holds it, in the project or
        the home directory, and the files that are not text, where a string may
        hide (compressed, say). Files it was given, and git's own, are left out."""
        given = subprocess.run(
            ["git", "ls-files"], cwd=self.dir, check=True, capture_output=True
        )
        given = set(given.stdout.decode().splitlines())
        found, binary = dict.fromkeys(needles), []
        home = self.dir.parent / "home"
        for path in [*sorted(self.dir.rglob("*")), *sorted(home.rglob("*"))]:
            name = path.relative_to(self.dir.parent).as_posix()
            name = name.removeprefix("project/")
            if name in given or name.startswith(".git/") or not path.is_file():
                continue
            data = path.read_bytes()
            if b"\0" in data:
                binary.append(name)
            for needle in needles:
                if found[needle] is None and needle.encode() in data:
                    found[needle] = name
        return found, binary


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


def check(tool: Path, spec: dict) -> None:
    """The count of lines must hold for all a user writes, and only for that."""
    files = {
        f.relative_to(tool).as_posix()
        for f in tool.rglob("*")
        if f.is_file() and "__pycache__" not in f.parts
    }
    notes = {"tool.json", "notes.md", "requirements.txt", ".python-version"}
    named = {*spec["glue"], *spec.get("uncounted", {})}
    assert files - notes == named, (files - notes, named)
    marked = [
        line.split("# probe")[0].strip()
        for f in spec["glue"]
        for line in (tool / f).read_text().splitlines()
        if "# probe" in line
    ]
    assert all(re.fullmatch(MARKED, line) for line in marked), marked
    known = {"reuse", "new cells", "failures", "loop"}
    known |= {"listed", "answer", "dataset"}
    assert set(spec["by_hand"]) <= known, spec["by_hand"]


def fresh(p):
    """All twelve cells run once and the dataset is right."""
    ok = p.run()
    found, binary = p.files_with(p.commit, p.sklearn)
    return {
        "exited 0": ok,
        "cells computed": len(p.cells("start")),
        "dataset right": p.dataset() == p.truth(CELLS),
        "recorded": {
            "git commit": found[p.commit],
            "scikit-learn version": found[p.sklearn],
            # TensorBoard ends its files with the name of the computer.
            "files that are not text": sorted(
                {
                    ".tfevents" if ".tfevents." in b else Path(b).suffix or b
                    for b in binary
                }
            ),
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
    """Everything is killed while a cell computes, five or more having ended;
    then it is run again."""
    assert p.run(kill_after=5, PROBE_SLEEP="1") is None, "it ended before the kill"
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


def after_edit(p, edit):
    p.run()
    old = p.truth(CELLS)
    p.edit("model.py", *edit)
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


def edited_body(p):
    """The function that the study imports and sweeps is edited."""
    return after_edit(p, BODY)


def edited_constant(p):
    """A constant that this function uses is edited, not the function."""
    return after_edit(p, CONSTANT)


def parallel(p):
    """Two cells at a time."""
    how = p.spec["parallel"]
    if "run" in how:
        ok = p.run("parallel run", PROBE_SLEEP="2")
    else:
        p.edit(**how)
        ok = p.run(PROBE_SLEEP="2")
    return {
        "exited 0": ok,
        "cells at one time": p.overlap(),
        "dataset right": p.dataset() == p.truth(CELLS),
    }


PROBES = [
    fresh,
    again,
    killed,
    failing,
    extended,
    edited_body,
    edited_constant,
    parallel,
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("tool", type=Path)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--probe", help="only this one, printing its output too")
    parser.add_argument("--jobs", type=int, default=3, help="probes at one time")
    parser.add_argument("--save", type=Path, help="write the results to this file")
    args = parser.parse_args()
    spec = json.loads((args.tool / "tool.json").read_text())
    check(args.tool, spec)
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
