# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Check what Sections 3 and 4 of the report say of `mushin` beyond what session.py
runs: each function below is one claim, its docstring, and fails if it is false.

    python claims.py            # about three minutes; needs a SLURM, as session.py

Writes `../results/claims.json`, the claims that held; `report.py --check` wants
all of them there.
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "experiments"))
from common import save  # noqa: E402

STUDY = """
import importlib, os, sys
import mushin
from helper import double

def own_helper(x):
    return x

@mushin.sweep
def study(x, seed, scale=1, note=0):
    open(os.environ["CELLS"], "a").write("cell\\n")
    if x == 2 and "FAIL" in os.environ:
        raise RuntimeError("this cell fails")
    data = float((mushin.original_cwd() / "data.txt").read_text())
    data += float(os.environ.get("OFFSET", 0)) + importlib.import_module("plug" + "in").V
    return dict(score=double(own_helper(x)) * scale + seed + data, curve=[x, seed])

if __name__ == "__main__":
    grid = dict(x=mushin.multirun([1, 2]), seed=mushin.multirun([0, 1, 2]))
    grid |= eval(sys.argv[1]) if len(sys.argv) > 1 else {}
    ds = study.run(**{"working_dir": "out", "resume": True, **grid})
    print(ds)
"""
HELPER = '''
"""A module."""

def double(x):
    return 2 * x

def never_called():
    return 1
'''


class Project:
    def __init__(self, tmp, study=STUDY):
        self.dir = Path(tmp)
        for file, text in (
            ("study.py", study),
            ("helper.py", HELPER),
            ("plugin.py", "V = 0\n"),
            ("data.txt", "0"),
        ):
            (self.dir / file).write_text(text)

    def python(self, *args, **env):
        """Run Python there: its exit code, what it printed, and how many cells
        of `study` it computed."""
        cells = self.dir / "cells"
        cells.unlink(missing_ok=True)
        done = subprocess.run(
            [sys.executable, *args],
            cwd=self.dir,
            env={**os.environ, "CELLS": str(cells), **env},
            text=True,
            capture_output=True,
        )
        count = len(cells.read_text().splitlines()) if cells.exists() else 0
        return done.returncode, done.stdout, done.stderr, count

    def cells(self, arguments="{}", file="study.py", **env):
        """How many cells a run that must succeed computes."""
        code, _, err, count = self.python(file, arguments, **env)
        assert code == 0, err
        return count

    def edit(self, file, old, new):
        text = (self.dir / file).read_text()
        assert text.count(old) == 1, (file, old)
        (self.dir / file).write_text(text.replace(old, new))

    def jobs_end(self):
        """Wait until no SLURM job of this project's is left."""
        names = ["squeue", "--noheader", "-o", "%Z"]
        for _ in range(600):
            done = subprocess.run(names, capture_output=True, text=True, check=True)
            if str(self.dir) not in done.stdout:
                return
            time.sleep(0.2)
        raise AssertionError("a job is still there after two minutes")

    def commit(self, *first):
        """Commit everything, after the git command `first` if there is one,
        and return the commit."""
        git = ["git", "-c", "user.name=x", "-c", "user.email=x@localhost"]
        for command in (first, ["add", "-A"], ["commit", "-qm", "x"]):
            if command:
                subprocess.run([*git, *command], cwd=self.dir, check=True)
        head = [*git, "rev-parse", "HEAD"]
        done = subprocess.run(
            head, cwd=self.dir, check=True, text=True, capture_output=True
        )
        return done.stdout.strip()


def dry_run(p):
    """dry_run=True prints the grid, returns it as a dict and runs nothing"""
    code, out, err, count = p.python("study.py", "dict(dry_run=True)")
    assert code == 0 and count == 0 and "6" in out + err, out + err
    assert "{'x': [1, 2], 'seed': [0, 1, 2]}" in out, out
    assert not (p.dir / "out").exists()


def without_resume(p):
    """without resume=True every cell is computed again"""
    assert (p.cells(), p.cells()) == (6, 0)
    assert p.cells("dict(resume=False)") == 6


def new_values(p):
    """new values are computed alone, in any order and along any axis"""
    assert p.cells() == 6
    assert p.cells("dict(seed=mushin.multirun([5, 2, 0, 1]))") == 2
    assert p.cells("dict(x=mushin.multirun([7, 2, 1]))") == 3


def same_code(p):
    """comments, docstrings and formatting of an imported file do not count"""
    assert p.cells() == 6
    p.edit("helper.py", '"""A module."""', '"""Another text."""  # and a comment\n\n')
    assert p.cells() == 0


def unused_code(p):
    """any other edit of an imported file counts, even to a function never called"""
    assert p.cells() == 6
    p.edit("helper.py", "return 1", "return 3")
    assert p.cells() == 6


def own_code(p):
    """an edit to a helper in the function's own file counts, and undoing it counts again"""
    assert p.cells() == 6
    p.edit("study.py", "    return x\n", "    return x + 1\n")
    assert p.cells() == 6
    p.edit("study.py", "    return x + 1\n", "    return x\n")
    assert p.cells() == 6


def own_comment(p):
    """a comment counts inside the swept function, and not elsewhere in its file"""
    assert p.cells() == 6
    p.edit("study.py", "def own_helper(x):\n", "def own_helper(x):\n    # a comment\n")
    assert p.cells() == 0
    p.edit("study.py", "note=0):\n", "note=0):\n    # a comment\n")
    assert p.cells() == 6


def fixed_values(p):
    """an argument that is not swept is a number, a string, a boolean or a list in hydra_list, and run refuses a bare list, a dict, an array, None, and swept classes or functions"""
    for value in ("2", "0.5", "True", "'text'", "mushin.hydra_list([1, 2])"):
        assert p.cells(f"dict(note={value}, working_dir='new')") == 6, value
    for value in ("[1, 2]", "{'a': 1}", "__import__('numpy').arange(2)", "None"):
        code, _, err, count = p.python("study.py", f"dict(note={value})")
        assert code == 1 and count == 0 and "TypeError" in err, (value, err)
    for value in ("[int, float]", "[len, max]"):
        code, _, err, count = p.python(
            "study.py", f"dict(note=mushin.multirun({value}))"
        )
        assert code == 1 and count == 0 and "TypeError" in err, (value, err)


def settings(p):
    """a changed setting counts"""
    assert p.cells() == 6
    assert p.cells("dict(scale=3)") == 6


def blind_spots(p):
    """a data file, a module loaded by a computed name or from a folder that the function adds to sys.path, an environment variable, a command-line option, a program that is started and a line that changes a setting, a state or a parser's default are not seen, an edit where the setting is defined is"""
    p.edit(
        "study.py",
        "@mushin.sweep\n",
        'CONFIG = {}\nCONFIG["lr"] = 1\nrandom.seed(0)\nOPTION = len(sys.argv)\n'
        "PARSER = argparse.ArgumentParser()\n"
        "PARSER.add_argument('--wd', default=1)\n"
        "ARGS = PARSER.parse_args([])\n\n@mushin.sweep\n",
    )
    p.edit(
        "study.py",
        "+ seed + data",
        '+ seed + data + CONFIG["lr"] + ARGS.wd + OPTION + int(subprocess.check_output([sys.executable, mushin.original_cwd() / "program.py"]))',
    )
    p.edit(
        "study.py",
        "import importlib, os, sys",
        "import argparse, importlib, os, random, subprocess, sys",
    )
    p.edit(
        "study.py",
        "    return dict(",
        "    sys.path.insert(0, str(mushin.original_cwd() / 'more'))\n"
        "    from late import V\n"
        "    data += V + random.random()\n"
        "    return dict(",
    )
    (p.dir / "more").mkdir()
    (p.dir / "more" / "late.py").write_text("V = 0\n")
    (p.dir / "program.py").write_text("print(1)")
    assert p.cells() == 6
    (p.dir / "data.txt").write_text("100")
    (p.dir / "plugin.py").write_text("V = 10\n")
    (p.dir / "program.py").write_text("print(5)")
    (p.dir / "more" / "late.py").write_text("V = 7\n")
    p.edit("study.py", '["lr"] = 1', '["lr"] = 3')
    p.edit("study.py", "seed(0)", "seed(1)")
    p.edit("study.py", "default=1", "default=2")
    assert p.cells(OFFSET="1") == 0
    assert p.python("study.py", "{}", "an option", OFFSET="1")[3] == 0
    p.edit("study.py", "CONFIG = {}", 'CONFIG = {"wd": 1}')
    assert p.cells(OFFSET="1") == 6


def notebook(p):
    """in a notebook the values of variables and a line run only for its effect are not seen, and a function's code is"""
    cells = (
        """
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance()
def run(cell): shell.run_cell(cell).raise_error()
STUDY = """
        + repr("@mushin.sweep\ndef study(x):\n    return dict(y=x * scale)")
        + """
RUN = "ys = study.run(x=mushin.multirun([1, 2]), working_dir='nb', resume=True)['y'].values.tolist()"
run("import mushin"); run("scale = 1"); run(STUDY); run(RUN)
assert shell.user_ns["ys"] == [1, 2]
run("scale = 5"); run(STUDY); run(RUN)
assert shell.user_ns["ys"] == [1, 2], "the variable was seen"
run(STUDY.replace("x * scale", "scale * x + 1")); run(RUN)
assert shell.user_ns["ys"] == [6, 11], "the function was not"
run("import random"); run("random.seed(0)")
run(STUDY.replace("x * scale", "random.random()")); run(RUN)
first = shell.user_ns["ys"]
run("random.seed(1)"); run(RUN)
assert shell.user_ns["ys"] == first, "the seed was seen"
"""
    )
    code, out, err, _ = p.python("-c", cells)
    assert code == 0, out + err


def corrected(p):
    """every cell is computed again if the function had to be corrected after a failure"""
    assert p.python("study.py", FAIL="1")[3] == 6
    p.edit("study.py", "if x == 2 and", "if x == 3 and")
    assert p.cells(FAIL="1") == 6


def own_folder(p):
    """a cell runs in a numbered folder of its own, original_cwd is where the program was started, and best can look for the lowest"""
    code, out, err, _ = p.python("-c", FOLDERS)
    assert code == 0, out + err


FOLDERS = """
import os
from pathlib import Path
import mushin

@mushin.sweep
def study(x):
    assert mushin.original_cwd() == Path(START)
    assert Path.cwd() == Path(START) / "out" / str(x)
    return dict(error=[3.0, 1.0, 2.0][x])

START = os.getcwd()
study.run(x=mushin.multirun([0, 1, 2]), working_dir="out")
assert mushin.best("out", "error").combo == {"x": 0}
assert mushin.best("out", "error", mode="min").combo == {"x": 1}
try:
    study(0)
except TypeError:
    pass
else:
    raise SystemExit("the decorated function can still be called")
"""


def records(p):
    """a cell's record says whether files were not committed, the sweep's folder among them unless ignored, that there is no repository, and lists seven packages, or all of them once per sweep"""
    (p.dir / ".gitignore").write_text("out*\ncells\n__pycache__\n")
    p.commit("init", "-q")

    def record(name, *more):
        p.cells(f"dict(working_dir='{name}'{''.join(more)})")
        return json.loads((p.dir / name / "0" / "mushin_provenance.json").read_text())

    clean = record("out1")
    assert clean["git"]["dirty"] is False
    assert sorted(clean["packages"]) == sorted(
        [
            "mushin-py",
            "torch",
            "numpy",
            "pytorch-lightning",
            "hydra-core",
            "hydra-zen",
            "omegaconf",
        ]
    )
    # Its own folder makes the next run dirty, unless it is ignored.
    assert record("sweep")["git"]["dirty"] is False
    assert record("out3")["git"]["dirty"] is True
    p.commit()
    assert record("out4")["git"]["dirty"] is False
    (p.dir / "new.txt").write_text("")
    assert record("out2", ", capture_env=True")["git"]["dirty"] is True
    shutil.rmtree(p.dir / ".git")
    git = record("out5")["git"]
    assert (git["sha"], git["dirty"]) == (None, None)
    named = [
        f
        for f in (p.dir / "out2").rglob("*")
        if f.is_file() and "scikit-learn" in f.read_text()
    ]
    assert len(named) == 1, named


def installed_package(p):
    """a new version of an installed package is not seen"""
    p.edit("study.py", "import mushin\n", "import mushin\nimport installed\n")
    p.edit("study.py", "+ seed + data", "+ seed + data + installed.V")
    package = p.dir / "lib" / "site-packages" / "installed"
    package.mkdir(parents=True)
    # What makes it installed, and not a folder of the project's: its metadata.
    about = package.parent / "installed-1.0.dist-info"
    about.mkdir()
    (about / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: installed\nVersion: 1.0\n"
    )
    (about / "top_level.txt").write_text("installed\n")
    path = {"PYTHONPATH": str(package.parent)}
    (package / "__init__.py").write_text("V = 0\n")
    assert p.cells(**path) == 6
    (package / "__init__.py").write_text("V = 5\n")
    assert p.cells(**path) == 0


def failure(p):
    """after a cell that raises an exception the others finish, run raises, and the next run computes what is missing"""
    code, _, err, count = p.python("study.py", FAIL="1")
    assert (code, count) == (1, 6) and "this cell fails" in err, err
    assert p.cells() == 3


def failure_nan(p):
    """on_error="nan" returns the dataset with NaN in the failed cells"""
    code, out, err, _ = p.python("study.py", "dict(on_error='nan')", FAIL="1")
    assert code == 0 and out.count("nan") >= 3, out + err


CHECKPOINT = """
import os, sys, time
from pathlib import Path
import mushin
from helper import double

@mushin.sweep
def study(x, lr, mushin_resume):
    found = mushin_resume.last_ckpt
    print("FOUND", found and Path(found).name)
    Path("epoch1.ckpt").write_text("")
    time.sleep(0.05)
    Path("epoch2.ckpt").write_text("")
    if "FAIL" in os.environ:
        raise RuntimeError("this cell fails")
    return dict(score=double(x))

if __name__ == "__main__":
    study.run(x=mushin.multirun([1]), lr=float(sys.argv[1]), working_dir="out", resume=True)
"""


def checkpoint(p):
    """mushin_resume.last_ckpt is the cell's last.ckpt or else its newest .ckpt file, not one in a subfolder and also without resume=True, unless the grid, its settings or its code changed"""
    (p.dir / "study.py").write_text(CHECKPOINT)

    def found(lr="1", **env):
        _, out, err, _ = p.python("study.py", lr, **env)
        lines = [x for x in out.splitlines() if x.startswith("FOUND")]
        assert len(lines) == 1, out + err
        return lines[0].split()[1]

    assert found(FAIL="1") == "None"
    assert found(FAIL="1") == "epoch2.ckpt"
    assert found("2", FAIL="1") == "None"  # another learning rate
    assert found("2", FAIL="1") == "epoch2.ckpt"
    p.edit("helper.py", "return 2 * x", "return 3 * x")
    assert found("2", FAIL="1") == "None"
    (p.dir / "out" / "0" / "last.ckpt").write_text("")
    assert found("2", FAIL="1") == "last.ckpt"  # though epoch2.ckpt is newer
    assert found("2") == "last.ckpt"
    # Without resume=True too, and never from a subfolder.
    p.edit("study.py", "resume=True", "resume=False")
    assert found("2") == "last.ckpt"
    p.edit("study.py", "resume=False", "resume=True")
    (p.dir / "out" / "0" / "checkpoints").mkdir()
    for file in (p.dir / "out" / "0").glob("*.ckpt"):
        file.rename(file.parent / "checkpoints" / file.name)
    p.edit("study.py", "resume=True", "resume=False")
    assert found("2") == "None"
    p.edit("study.py", "resume=False", "resume=True")
    # In a grid that has grown the cell has another folder.
    p.edit("study.py", "multirun([1])", "multirun([0, 1])")
    _, out, err, _ = p.python("study.py", "3", FAIL="1")
    p.edit("study.py", "multirun([0, 1])", "multirun([5, 0, 1])")
    _, out, err, _ = p.python("study.py", "3", FAIL="1")
    assert out.count("FOUND None") == 3, out + err


READ = """
import mushin
ds = mushin.collect("out")
assert ds["curve"].sizes["x"] == 2 and ds["curve"].size == 12
shown = mushin.show("out")
best = mushin.best("out", "score")
assert best.combo == {"x": 2, "seed": 2}, best
mean = mushin.best("out", "score", over="seed")
assert mean.combo == {"x": 2} and mean.value == ds["score"].mean("seed").max(), mean
difference = mushin.diff("out", "other")
"""


def readers(p):
    """show, best (over seeds too), diff and collect read a folder without the code that made it, arrays too"""
    p.cells()
    p.cells("dict(working_dir='other', scale=3)")
    for file in ("study.py", "helper.py", "plugin.py"):
        (p.dir / file).unlink()
    code, out, err, _ = p.python("-c", READ)
    assert code == 0 and out.count("score(b-a)") == 1, out + err


COMPARE = """
import warnings
import mushin
import numpy as np
import scipy.stats
import xarray as xr
DATA = np.random.default_rng(0).normal(size=(3, 10)) + [[0], [0.5], [2]]
from mushin.benchmark import IncompleteSweepError, compare_methods

@mushin.sweep
def study(method, seed):
    if method == "b" and seed == 100:
        raise RuntimeError("this cell fails")
    return dict(score=seed * seed / 1000 + ord(method) + seed * ord(method) / 1e4)

def warned(methods, seeds, **options):
    ds = study.run(method=mushin.multirun(list("abcd"[:methods])),
                   seed=mushin.multirun(range(seeds)), working_dir=f"out{methods}{seeds}")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        table = compare_methods(ds, **options)
    return any("cannot reach" in str(w.message) for w in caught), table

def check_columns():
    # Holm's correction, the difference and the effect size, computed here.
    ds = xr.Dataset({"score": (("method", "seed"), DATA)},
                    coords={"method": list("abc"), "seed": range(10)})
    pairs = [(0, 1), (0, 2), (1, 2)]
    raw = [scipy.stats.wilcoxon(DATA[i], DATA[j]).pvalue for i, j in pairs]
    holm, low = [0] * 3, 0
    for rank, k in enumerate(np.argsort(raw)):
        low = holm[k] = max(low, min(1, raw[k] * (3 - rank)))
    diffs = [DATA[i] - DATA[j] for i, j in pairs]
    table = compare_methods(ds)
    assert np.allclose(table["p_value"], raw) and np.allclose(table["p_corrected"], holm), table
    assert np.allclose(table["mean_diff"], [d.mean() for d in diffs]), table
    assert np.allclose(table["effect_size"], [d.mean() / d.std(ddof=1) for d in diffs]), table
    paired = compare_methods(ds, test="ttest_rel")
    assert np.allclose(paired["effect_size"], [d.mean() / d.std(ddof=1) for d in diffs]), paired

if __name__ == "__main__":
    for methods, enough in ((2, 6), (3, 7), (4, 8)):
        assert warned(methods, enough - 1)[0] and not warned(methods, enough)[0]
    assert abs(warned(2, 5)[1]["p_value"][0] - 0.0625) < 1e-12
    check_columns()
    assert not warned(2, 4, test="welch")[0]
    ds = study.run(method=mushin.multirun(["a", "b"]), seed=mushin.multirun([1, 2, 3, 4, 5, 6, 7, 100]),
                   working_dir="failed", on_error="nan")
    try:
        compare_methods(ds)
    except IncompleteSweepError as error:
        print("refused:", error)
    else:
        raise SystemExit("a sweep with a failed cell was not refused")
    compare_methods(ds, allow_incomplete=True)
    done = ds.sel({"seed": [1, 2, 3]})
    for more in (done.expand_dims(n=[1, 2]), done.assign(curve=done.score.expand_dims(step=[1, 2]))):
        try:
            compare_methods(more)
        except ValueError as error:
            assert "exactly the dims ('method', 'seed')" in str(error), error
        else:
            raise SystemExit("a metric with a third dimension was not refused")
    assert dict(ds.sel({"method": "b"}).sizes) == {"seed": 8}
    assert dict(ds.sel(method="b").sizes) == dict(ds.sel(method="no such").sizes) == dict(ds.sizes)
"""


def compare(p):
    """compare_methods warns below 6, 7 and 8 seeds for 2, 3 and 4 methods, refuses failed cells and a third dimension, and ds.sel(method=...) picks no method"""
    (p.dir / "study.py").write_text(COMPARE)
    code, out, err, _ = p.python("study.py")
    assert code == 0, out + err


@contextmanager
def under_way(p, *args):
    """A run of the study that is computing a cell, killed at the end."""
    env = {**os.environ, "CELLS": str(p.dir / "first"), "SLEEP": "1"}
    first = subprocess.Popen(
        [sys.executable, "study.py", *args],
        cwd=p.dir,
        env=env,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    try:
        while not (p.dir / "first").exists():
            assert first.poll() is None
            time.sleep(0.05)
        yield
    finally:
        os.killpg(first.pid, signal.SIGKILL)
        first.wait()


SLEEPS = (
    "study.py",
    '    if x == 2 and "FAIL"',
    '    if "SLEEP" in os.environ: __import__("time").sleep(60)\n    if x == 2 and "FAIL"',
)


def one_run(p):
    """a second run in the same folder stops at once with an error"""
    p.edit(*SLEEPS)
    with under_way(p):
        code, _, err, count = p.python("study.py")
        assert (code, count) == (1, 0) and "another driver is running" in err, err


def for_its_effect(p):
    """a module imported only for its effect is seen, whether the program defines the function or imports it, but not if the program also reads a name of that module, nor in a notebook that imports the function; a function looked up by its name is not seen in the program's own file"""
    study = """
import mushin
import models
from registry import MODELS

def train_b(x):
    return x

@mushin.sweep
def study(x):
    open(__import__("os").environ["CELLS"], "a").write("cell\\n")
    return dict(a=MODELS["a"](x), b=globals()["train_" + "b"](x))
"""
    run = """
if __name__ == "__main__":
    study.run(x=mushin.multirun([1, 2]), working_dir="out", resume=True)
"""
    (p.dir / "registry.py").write_text("MODELS = {}\n")
    models = "from registry import MODELS\n\nMODELS['a'] = lambda x: 1 * x\n"
    (p.dir / "models.py").write_text(models)
    (p.dir / "study.py").write_text(study + run)
    assert p.cells() == 2
    p.edit("study.py", "    return x\n", "    return x + 1\n")
    assert p.cells() == 0
    p.edit("models.py", "1 * x", "2 * x")
    assert p.cells() == 2
    # The program also reads a name of the module, for its grid.
    named = (study + run).replace("import models\n", "from models import XS\n")
    named = named.replace("multirun([1, 2])", "multirun(XS)").replace("out", "named")
    (p.dir / "study.py").write_text(named)
    (p.dir / "models.py").write_text(models + "XS = [1, 2]\n")
    assert p.cells() == 2
    p.edit("models.py", "1 * x", "2 * x")
    assert p.cells() == 0
    # The program imports both the module and the function.
    (p.dir / "task.py").write_text(study.replace("import models\n", ""))
    driver = "import mushin\nimport models\nfrom task import study\n" + run
    (p.dir / "study.py").write_text(driver.replace("out", "imported"))
    assert p.cells() == 2
    p.edit("models.py", "2 * x", "3 * x")
    assert p.cells() == 2
    for factor, computed in ((3, 2), (4, 0)):
        p.edit("models.py", "3 * x", f"{factor} * x")
        code, _, err, cells = p.python("-c", IMPORTED_IN_A_NOTEBOOK)
        assert (code, cells) == (0, computed), err


IMPORTED_IN_A_NOTEBOOK = """
from IPython.core.interactiveshell import InteractiveShell
shell = InteractiveShell.instance()
def run(cell): shell.run_cell(cell).raise_error()
run("import mushin, models")
run("from task import study")
run("study.run(x=mushin.multirun([1, 2]), working_dir='notebook', resume=True)")
"""


def moved(p):
    """once the program has a new name, or the function has moved from it to another file, its cells are computed once more; in the file it moved to, an edit to any line is seen; a copy of the project in another folder reuses them"""
    seed = "\nimport random\nrandom.seed(0)\n"
    study = """
import mushin

def helper(x):
    return 1 * x

@mushin.sweep
def study(x):
    open(__import__("os").environ["CELLS"], "a").write("cell\\n")
    return dict(y=helper(x))
"""
    run = """
if __name__ == "__main__":
    study.run(x=mushin.multirun([1, 2]), working_dir="out", resume=True)
"""
    (p.dir / "study.py").write_text(study + run)
    assert p.cells() == 2
    p.edit("study.py", "1 * x", "2 * x")
    assert p.cells() == 2
    (p.dir / "study.py").rename(p.dir / "renamed.py")
    assert (p.cells(file="renamed.py"), p.cells(file="renamed.py")) == (2, 0)
    p.edit("renamed.py", "2 * x", "3 * x")
    assert p.cells(file="renamed.py") == 2
    copy = Project(shutil.copytree(p.dir, p.dir / "copy"))
    assert copy.cells(file="renamed.py") == 0
    (p.dir / "renamed.py").unlink()
    # The function moves alone, then with a line run only for its effect.
    (p.dir / "lib").mkdir()
    for file, text in (
        ("alone", study),
        ("seeded", study + seed),
        ("lib/study", study + seed),
    ):
        module = file.replace("/", ".")
        in_folder = run.replace('"out"', f'"out_{module}"')
        (p.dir / "study.py").write_text(text + in_folder)
        assert p.cells() == 2
        (p.dir / f"{file}.py").write_text(text)
        driver = f"import mushin\nfrom {module} import study\n"
        (p.dir / "study.py").write_text(driver + in_folder)
        assert (p.cells(), p.cells()) == (2, 0), file
        if text == study:
            (p.dir / f"{file}.py").write_text(text + seed)
        else:
            p.edit(f"{file}.py", "seed(0)", "seed(1)")
        assert p.cells() == 2, file
        p.edit(f"{file}.py", "1 * x", "2 * x")
        assert p.cells() == 2


MEAN = """
import warnings
import mushin
with warnings.catch_warnings():
    warnings.simplefilter("error")
    ds = mushin.collect("out")
    mean = ds["score"].mean("x")
assert ds["score"].isnull().sum() == 3, ds
assert (mean == ds["score"].sel(x=1)).all(), mean
"""


def run_or_imported(p):
    """once a file that was run is imported, one that was imported is run, or python pkg/study.py becomes python -m pkg.study, the cells are computed once more; either way an edit to code that the function names is seen"""
    study = """
import mushin

BIAS = 0

@mushin.sweep
def study(x):
    open(__import__("os").environ["CELLS"], "a").write("cell\\n")
    return dict(y=x + BIAS)

def go(folder):
    study.run(x=mushin.multirun([1, 2]), working_dir=folder, resume=True)

if __name__ == "__main__":
    go("run")
"""
    (p.dir / "study.py").write_text(study)
    (p.dir / "pkg").mkdir()
    (p.dir / "pkg" / "__init__.py").write_text("")
    imports = ("-c", "import study; study.go('{}')")
    for file, first, then, folder in (
        ("study.py", ("study.py",), (imports[0], imports[1].format("run")), "run"),
        ("study.py", (imports[0], imports[1].format("other")), ("study.py",), "other"),
        ("pkg/study.py", ("pkg/study.py",), ("-m", "pkg.study"), "package"),
    ):
        text = study.replace('go("run")', f'go("{folder}")')
        for run, bias, computed in (
            (first, 0, 2),
            (then, 0, 2),
            (then, 0, 0),
            (then, 1, 2),
        ):
            (p.dir / file).write_text(text.replace("BIAS = 0", f"BIAS = {bias}"))
            code, _, err, cells = p.python(*run)
            assert (code, cells) == (0, computed), (folder, bias, cells, err)


OPTION = """
import argparse
import mushin

PARSER = argparse.ArgumentParser()
PARSER.add_argument("--lr", type=float, default=0.1)
ARGS = PARSER.parse_args()

@mushin.sweep
def study(x, lr=None):
    open(__import__("os").environ["CELLS"], "a").write("cell\\n")
    return dict(y=x * ARGS.lr)

if __name__ == "__main__":
    study.run(x=mushin.multirun([1, 2]), working_dir="out", resume=True)
"""


def option(p):
    """a run under another command-line option that the function reads through a global reuses the cells, and warns; with the option passed to run they are computed, without a warning"""
    (p.dir / "study.py").write_text(OPTION)
    warning = "the task reads the command line"
    for lr, computed in (("0.1", 2), ("0.5", 0)):
        code, _, err, cells = p.python("study.py", "--lr", lr)
        assert (code, cells) == (0, computed) and warning in err, err
    p.edit("study.py", "ARGS.lr)\n", "lr)\n")
    p.edit("study.py", 'working_dir="out"', 'lr=ARGS.lr, working_dir="new"')
    for lr in ("0.1", "0.5"):
        code, _, err, cells = p.python("study.py", "--lr", lr)
        assert (code, cells) == (0, 2) and warning not in err, err


def guide(p):
    """python -m mushin guide prints, for the installed version, a guide for coding agents with the rules that Section 3 lists"""
    code, out, err, _ = p.python("-m", "mushin", "guide")
    assert code == 0, err
    assert out.startswith(f"<!-- mushin {version('mushin-py')} -->\n"), out[:80]
    out = " ".join(out.split())
    for rule in (
        "# Using mushin: a guide for AI coding agents",
        "## A template experiment",
        "Do not put `@mushin.sweep` on their function.",
        "Check `num_cells` before every expensive run.",
        "use at least 6 seeds for 2 methods, 7 for 3 and 8 for 4",
        "**Choose on some seeds, test on others.**",
        "**Commit before the final runs.**",
        "start it in the background",
        "then rerun with `resume=True`",
        "Every cell of the grid completed",
        "The report gives corrected p-values (`p_corrected`) and effect sizes",
        "The report names the sweep's directory",
    ):
        assert rule in out, rule


def killed_mean(p):
    """in a sweep that was killed the missing cells are NaN, which xarray's mean skips, and nothing warns"""
    p.edit(
        "study.py", 'raise RuntimeError("this cell fails")', "os.kill(os.getpid(), 9)"
    )
    assert p.python("study.py", FAIL="1")[0] == -signal.SIGKILL
    code, out, err, _ = p.python("-c", MEAN)
    assert code == 0, out + err


JOIN = """
import mushin
import xarray as xr
from mushin.benchmark import compare_methods
ds = xr.concat([mushin.collect("old"), mushin.collect("new")], "method")
assert dict(ds.sizes) == {"method": 3, "seed": 8}, ds
assert not ds["score"].isnull().any(), ds
assert len(compare_methods(ds)) == 3
"""

JOIN_UNFINISHED = """
import mushin
import xarray as xr
from mushin.benchmark import compare_methods
old, new = mushin.collect("old"), mushin.collect("new")
assert int(new["score"].isnull().sum()) == 1, new
try:
    compare_methods(xr.concat([new, old], "method"))
except Exception as refused:
    assert type(refused).__name__ == "IncompleteSweepError", refused
else:
    raise AssertionError("compared, though a cell is missing")
assert len(compare_methods(xr.concat([old, new], "method"))) == 3
"""


def joined(p):
    """a method swept in a folder of its own joins the others with xarray.concat, and compare_methods takes the result, even if the joined sweep is not complete"""
    study = """
import sys
import mushin

@mushin.sweep
def study(method, seed):
    if (method, seed) == ("d", 7):
        raise RuntimeError("this cell fails")
    return dict(score=ord(method) + seed * ord(method) / 1000)

study.run(
    method=mushin.multirun(list(sys.argv[1])), seed=mushin.multirun(range(8)),
    working_dir=sys.argv[2], on_error="nan",
)
"""
    (p.dir / "study.py").write_text(study)
    for command in (
        *(("study.py", "ab", "old"), ("study.py", "c", "new"), ("-c", JOIN)),
        *(("study.py", "d", "new"), ("-c", JOIN_UNFINISHED)),
    ):
        code, out, err, _ = p.python(*command)
        assert code == 0, out + err


def open_program(p):
    """a program that imported a file before it was edited runs the old code, and its results are recorded as the new code's"""
    p.edit(
        "study.py",
        "    ds = study.run(",
        "    if 'EDIT' in os.environ:\n"
        "        open('helper.py', 'w').write('def double(x): return 5 * x')\n"
        "    ds = study.run(",
    )
    assert p.cells(EDIT="1") == 6
    result = json.loads((p.dir / "out" / "0" / "mushin_metrics.json").read_text())
    assert result["score"] == 2, result
    assert p.cells() == 0


def waiting_job(p):
    """a SLURM job runs the code as it is when the job starts, and records the commit of when run was called"""
    (p.dir / ".gitignore").write_text("out*\ncells\n__pycache__\n")
    old = p.commit("init", "-q")
    slurm = "launcher='submitit_slurm', launcher_config=mushin.slurm(cpus=1, mem_gb=1, timeout_min=5, cells_per_job=6, additional_parameters=dict(begin='now+15')), wait=False"
    code, _, err, _ = p.python("study.py", f"dict({slurm})")
    assert code == 0, err
    p.edit("helper.py", "2 * x", "5 * x")
    new = p.commit()
    folder = p.dir / "out" / "0"
    for _ in range(600):
        if (folder / "mushin_metrics.json").exists():
            break
        time.sleep(0.2)
    assert json.loads((folder / "mushin_metrics.json").read_text())["score"] == 5
    sha = json.loads((folder / "mushin_provenance.json").read_text())["git"]["sha"]
    assert sha == old != new
    p.jobs_end()


def record_lost(p):
    """a cell that lost its record runs again, also if a killed resume had copied it and the copy lost its record too"""

    def lose():
        """Delete each record of the cell x=2, seed=0, and say how many."""
        files = [
            file
            for file in (p.dir / "out").rglob("mushin_cell_status.json")
            if json.loads(file.read_text())["combo"] == {"x": 2, "seed": 0}
        ]
        for file in files:
            file.unlink()
        return len(files)

    p.edit(*SLEEPS)
    assert p.cells() == 6
    assert lose() == 1
    assert p.cells() == 1
    with under_way(p, "dict(x=mushin.multirun([1, 2, 3]))"):
        pass
    assert lose() == 2
    assert p.cells() == 1


def collect_first(p):
    """after wait=False, the first collect needs the code, and a later one does not"""
    slurm = "launcher='submitit_slurm', launcher_config=mushin.slurm(cpus=1, mem_gb=1, timeout_min=5, cells_per_job=6), wait=False"
    code, _, err, _ = p.python("study.py", f"dict({slurm})")
    assert code == 0, err
    elsewhere = Path(tempfile.mkdtemp(dir=p.dir))
    collect = f"import mushin; print(mushin.collect({str(p.dir / 'out')!r}).score.size)"
    p.jobs_end()
    was, p.dir = p.dir, elsewhere
    code, out, err, _ = p.python("-c", collect)
    assert code == 1 and "importable" in err, out + err
    p.dir = was
    code, out, err, _ = p.python("-c", collect)
    assert code == 0 and out.strip().endswith("6"), out + err
    p.dir = elsewhere
    code, out, err, _ = p.python("-c", collect)
    assert code == 0 and out.strip().endswith("6"), out + err


def job_left(p):
    """a run refuses to start while a SLURM job of an earlier one may still run"""
    p.edit(*SLEEPS)
    slurm = "launcher='submitit_slurm', launcher_config=mushin.slurm(cpus=1, mem_gb=1, timeout_min=5, cells_per_job=6), wait=False"
    code, _, err, _ = p.python("study.py", f"dict({slurm})", SLEEP="1")
    assert code == 0, err
    names = ["squeue", "--noheader", "-o", "%A %Z"]
    queue = subprocess.run(names, capture_output=True, text=True, check=True).stdout
    ours = [x.split()[0] for x in queue.splitlines() if str(p.dir) in x]
    try:
        assert ours, queue
        code, _, err, _ = p.python("study.py", f"dict({slurm})")
        assert code == 1 and "jobs an earlier run submitted" in err, err
    finally:
        subprocess.run(["scancel", *ours], check=True)


CLAIMS = [
    *(dry_run, without_resume, new_values, same_code, unused_code, own_code),
    *(settings, blind_spots, notebook, installed_package, failure, failure_nan),
    *(corrected, own_folder, records, checkpoint, readers, compare, one_run, job_left),
    collect_first,
    *(record_lost, own_comment, fixed_values, killed_mean, joined),
    for_its_effect,
    *(moved, run_or_imported, option, guide, open_program, waiting_job),
]


def held(claim):
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        try:
            claim(Project(Path(tmp).resolve()))
        except AssertionError as error:
            return f"{claim.__name__}: {str(error)[-1500:]!r} {traceback.format_exc()[-600:]}"
    return None


if __name__ == "__main__":
    wanted = [c for c in CLAIMS if c.__name__ in sys.argv[1:]] or CLAIMS
    with ThreadPoolExecutor(3) as pool:
        wrong = [x for x in pool.map(held, wanted) if x]
    if wrong:
        sys.exit("\n\n".join(wrong))
    print("held:", *(c.__doc__ for c in wanted), sep="\n  ")
    if wanted == CLAIMS:
        save("claims", {"held": [c.__doc__ for c in CLAIMS]})
