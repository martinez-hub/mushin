# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A task that reads a command-line option through a global: the cell's config and
code are the same whatever the option was, so a resume gives the results of other
options. It is warned about, and a script that passes its options to `run()` is
not."""

import ast
import functools
import importlib
import importlib.util
import os
import runpy
import subprocess
import sys
import warnings

import pytest

import mushin
from mushin import multirun
from mushin._options import _MENTIONS, _reads, command_line_reads
from mushin.workflows import MultiRunMetricsWorkflow

PARSER = "import argparse\n\nparser = argparse.ArgumentParser()\n"
PARSER += "parser.add_argument('--lr', type=float, default=0.1)\n"
PARSE = PARSER + "ARGS = parser.parse_args()\n"
TASK = "\n\ndef task(a):\n    return dict(v={})\n"
READS = "ARGS = parser.parse_args()"


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Writes a project's files, and reads the task of its `study.py` as the
    script that is run, or of a module of it as a program imports it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setattr(sys, "argv", ["study.py"])
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    before = set(sys.modules)

    def task(files, module=None, package=None, name="task"):
        for file, text in files.items():
            path = tmp_path / file
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
        importlib.invalidate_caches()
        if module:
            return getattr(importlib.import_module(module), name)
        (path,) = (tmp_path / f for f in files if f.endswith("study.py"))
        ns = {"__name__": "__main__", "__file__": str(path), "__package__": package}
        exec(compile(path.read_bytes(), str(path), "exec"), ns)
        return ns[name]

    yield task
    for name in set(sys.modules) - before:
        file = getattr(sys.modules[name], "__file__", None)
        if file and str(tmp_path) in file:
            del sys.modules[name]


def read(*roots):
    return [f"{path.name}: {text}" for path, _, text in command_line_reads(roots)]


CONFIG = {"mushin_o_config.py": PARSE + "OTHER = 1\n"}


@pytest.mark.parametrize(
    "script, line",
    [
        (PARSE + TASK.format("ARGS.lr"), READS),
        (
            TASK.format("ARGS.lr")
            + PARSER
            + "\nif __name__ == '__main__':\n    ARGS = parser.parse_args()\n",
            READS,
        ),
        # A value taken out of them, through a function too.
        (PARSE + "LR = ARGS.lr\n" + TASK.format("LR"), READS),
        (PARSE + "\n\ndef lr():\n    return ARGS.lr\n" + TASK.format("lr()"), READS),
        (
            PARSER + "ARGS, _ = parser.parse_known_args()\n" + TASK.format("ARGS.lr"),
            "ARGS, _ = parser.parse_known_args()",
        ),
        (
            PARSER
            + "\n\ndef parse_args(argv=None):\n    return parser.parse_args(argv)\n"
            + "\n\nARGS = parse_args()\n"
            + TASK.format("ARGS.lr"),
            "return parser.parse_args(argv)",
        ),
        (
            PARSER + TASK.format("parser.parse_args().lr"),
            "return dict(v=parser.parse_args().lr)",
        ),
        (
            PARSER
            + "\n\nclass Config:\n    def __init__(self, lr):\n        self.lr = lr\n"
            + "\n    @classmethod\n    def read(cls):\n"
            + "        return cls(parser.parse_args().lr)\n"
            + "\n\nCONFIG = Config.read()\n"
            + TASK.format("CONFIG.lr"),
            "return cls(parser.parse_args().lr)",
        ),
        (
            "import sys\n\nFAST = '--fast' in sys.argv\n" + TASK.format("FAST"),
            "FAST = '--fast' in sys.argv",
        ),
        (
            "import sys\n\ntask = lambda a: dict(v=len(sys.argv))\n",
            "task = lambda a: dict(v=len(sys.argv))",
        ),
        # A function that the task takes from a registry.
        (
            PARSE
            + "KNOWN = {}\n\n\ndef named(name):\n    def put(f):\n"
            + "        KNOWN[name] = f\n        return f\n\n    return put\n"
            + "\n\n@named('scaled')\ndef scaled(a):\n    return a * ARGS.lr\n"
            + TASK.format("KNOWN['scaled'](a)"),
            READS,
        ),
        # A method that a library calls, as Lightning does a module's: no code of
        # the project names it, so what it reads counts where its class is used.
        (
            PARSE
            + "\n\nclass Net(argparse.Namespace):\n"
            + "    def configure_optimizers(self):\n        return ARGS.lr\n"
            + TASK.format("vars(Net())"),
            READS,
        ),
        (
            "import sys as system\n\nREST = system.argv[1:]\n"
            + TASK.format("len(REST)"),
            "REST = system.argv[1:]",
        ),
        (
            "from sys import argv\n\nREST = argv[1:]\n" + TASK.format("len(REST)"),
            "REST = argv[1:]",
        ),
        (
            "from omegaconf import OmegaConf\n\nCFG = OmegaConf.from_cli()\n"
            + TASK.format("CFG.get('lr')"),
            "CFG = OmegaConf.from_cli()",
        ),
        (
            "import omegaconf as oc\n\nCFG = oc.OmegaConf.from_cli(None)\n"
            + TASK.format("CFG.get('lr')"),
            "CFG = oc.OmegaConf.from_cli(None)",
        ),
    ],
)
def test_a_script_whose_task_reads_an_option(project, script, line):
    assert read(project({"study.py": script})) == [f"study.py: {line}"]


CFG = "CFG = {}\n" + TASK.format("CFG['lr']")
IN_MAIN = "\n\ndef main():\n    args = parser.parse_args()\n"


@pytest.mark.parametrize(
    "script",
    [
        # A global that a function binds.
        PARSER
        + "ARGS = None\n"
        + TASK.format("ARGS.lr")
        + "\n\ndef main():\n    global ARGS\n    ARGS = parser.parse_args()\n",
        PARSER
        + "ARGS = None\n"
        + TASK.format("ARGS.lr")
        + "\n\ndef read():\n    return parser.parse_args()\n"
        + "\n\ndef main():\n    global ARGS\n    got = read()\n    ARGS = got\n",
        # One whose object a statement changes, at the top level or in a function.
        PARSER + CFG + "\n\nARGS = parser.parse_args()\nCFG['lr'] = ARGS.lr\n",
        PARSER + CFG + "\n\nCFG.update(vars(parser.parse_args()))\n",
        PARSER
        + CFG
        + "\n\nmatch parser.parse_args():\n    case ARGS:\n"
        + "        CFG['lr'] = ARGS.lr\n",
        PARSER
        + CFG
        + "\n\nfor k, v in vars(parser.parse_args()).items():\n    CFG[k] = v\n",
        PARSER + CFG + IN_MAIN + "    CFG['lr'] = args.lr\n",
        PARSER + CFG + IN_MAIN + "    CFG.setdefault('lr', args.lr)\n",
        "RATES = []\n"
        + PARSER
        + TASK.format("RATES[0]")
        + IN_MAIN
        + "    RATES.append(args.lr)\n",
        # A function that is given it.
        PARSER
        + CFG
        + "\n\ndef put(values):\n    CFG.update(values)\n"
        + "\n\ndef setup(args, seed=0):\n    put(vars(args))\n"
        + IN_MAIN
        + "    setup(args)\n",
        # An option that decides whether a statement runs.
        PARSER + CFG + "\n\nif parser.parse_args().lr:\n    CFG['lr'] = 1\n",
        PARSER
        + CFG
        + IN_MAIN
        + "    for _ in range(3):\n        if args.lr:\n            pass\n"
        + "        else:\n            CFG['lr'] = 1\n",
        PARSER
        + CFG
        + IN_MAIN
        + "    lr = 1\n    if args.lr:\n        lr = 2\n    CFG['lr'] = lr\n",
        PARSER
        + "\n\nclass C:\n    lr = 1\n"
        + TASK.format("C.lr")
        + IN_MAIN
        + "    for k, v in vars(args).items():\n        setattr(C, k, v)\n",
        "import mushin_o_plain as c\n"
        + PARSER
        + TASK.format("c.LR")
        + IN_MAIN
        + "    with open(__file__):\n        c.LR = args.lr\n",
    ],
)
def test_an_option_put_into_what_the_task_reads(project, script):
    (found,) = read(project({"mushin_o_plain.py": "LR = 1\n", "study.py": script}))
    assert "parser.parse_args()" in found


@pytest.mark.parametrize(
    "imports, reads",
    [
        ("from mushin_o_config import ARGS", "ARGS.lr"),
        ("from mushin_o_config import ARGS as options", "options.lr"),
        ("from mushin_o_config import *", "ARGS.lr"),
        ("import mushin_o_config", "mushin_o_config.ARGS.lr"),
        ("import mushin_o_config as c\n\nLR = c.ARGS.lr", "LR"),
        ("import mushin_o_pkg", "mushin_o_pkg.ARGS.lr"),
        ("import mushin_o_pkg.options", "mushin_o_pkg.options.ARGS.lr"),
        ("from mushin_o_pkg import options", "options.ARGS.lr"),
        ("from mushin_o_pkg.options import get", "get().lr"),
    ],
)
def test_an_option_that_a_module_of_the_project_reads(project, imports, reads):
    files = {
        **CONFIG,
        "mushin_o_pkg/__init__.py": "from .options import ARGS\n",
        "mushin_o_pkg/options.py": PARSE + "\n\ndef get():\n    return ARGS\n",
    }
    study = imports + "\n" + TASK.format(reads)
    (found,) = read(project({**files, "study.py": study}))
    assert found.endswith(f".py: {READS}")
    # A task that the script imports, and one in a package run with `-m`.
    task = project({"mushin_o_tasks.py": study}, module="mushin_o_tasks")
    assert read(task) == [found]


def test_an_option_of_the_script_s_own_package(project):
    files = {
        "mushin_o_pkg/__init__.py": "",
        "mushin_o_pkg/options.py": PARSE,
        "mushin_o_pkg/study.py": "from .options import ARGS\n" + TASK.format("ARGS.lr"),
    }
    assert read(project(files, package="mushin_o_pkg")) == [f"options.py: {READS}"]


def test_each_function_that_a_cell_runs_is_followed(project):
    text = PARSE + TASK.format("a") + "\n\ndef seed(a):\n    print(ARGS)\n"
    text += "\n\ndef loss(a):\n    return ARGS.lr\n"
    text += (
        "\n\nclass W:\n    @staticmethod\n    def task(a):\n        return ARGS.lr\n"
    )
    files = {"study.py": text}
    task, seed, loss, holder = (
        project(files, name=name) for name in ("task", "seed", "loss", "W")
    )
    said = [f"study.py: {READS}"]
    assert read(task) == read(None) == []
    assert read(task, seed) == said  # a pre_task
    assert read(functools.partial(task, loss=loss)) == said
    assert read(holder.task) == said


@pytest.mark.parametrize(
    "script",
    [
        # Passed to run(), or read by the program's own steps.
        PARSE + TASK.format("a") + "\n\nprint(task(ARGS.lr))\n",
        PARSE.replace("ARGS", "args") + "\n\ndef task(args):\n    return args\n",
        PARSE.replace("ARGS", "args")
        + "\n\ndef task(a):\n    args = a\n    return [args for args in [args]]\n",
        # Another name of the module that reads them.
        "from mushin_o_config import ARGS, OTHER\n"
        + TASK.format("OTHER")
        + "\n\nprint(ARGS)\n",
        "import mushin_o_config as c\n"
        + TASK.format("c.OTHER")
        + "\n\nprint(c.ARGS)\n",
        # A list of its own, and the program's name.
        PARSER + "ARGS = parser.parse_args([])\n" + TASK.format("ARGS.lr"),
        PARSER
        + "ARGS = parser.parse_args(args=['--lr', '1'])\n"
        + TASK.format("ARGS.lr"),
        PARSER
        + "ARGS = parser.parse_args('--lr 1'.split())\n"
        + TASK.format("ARGS.lr"),
        "from omegaconf import OmegaConf\n\nCFG = OmegaConf.from_cli(['lr=1'])\n"
        + TASK.format("CFG.lr"),
        "import sys\n\nNAME = sys.argv[0]\n" + TASK.format("NAME"),
        # A method that nothing the task reaches names.
        PARSER
        + "\n\nclass Config:\n    @classmethod\n    def read(cls):\n"
        + "        return parser.parse_args()\n"
        + TASK.format("isinstance(a, Config)")
        + "\n\nprint(Config.read())\n",
        # The function around the task is the program's.
        PARSER
        + "\n\ndef main():\n    args = parser.parse_args()\n"
        + "\n    def task(a):\n        return a.args\n"
        + "\n    print(args)\n    return task\n"
        + "\n\ntask = main()\n",
        # A function that is given something else.
        PARSER
        + CFG
        + "\n\ndef setup(lr):\n    CFG['lr'] = lr\n"
        + IN_MAIN
        + "    setup(1)\n    print(args)\n",
        # A block that runs whatever the option is.
        PARSER
        + CFG
        + IN_MAIN
        + "    with open(args.file):\n        CFG['lr'] = 1\n"
        + "    if args.lr:\n        print(1)\n    CFG['b'] = 1\n",
        # Changes to something that the task does not read.
        PARSER + CFG + IN_MAIN + "    CFG = {}\n    CFG['lr'] = args.lr\n",
        PARSER
        + CFG
        + IN_MAIN
        + "    task.lr = args.lr\n    out = {}\n    out.update(args)\n",
        PARSER
        + "LOG = None\n"
        + TASK.format("LOG")
        + IN_MAIN
        + "    print(args)\n    global LOG\n    LOG = open(__file__)\n",
        "import os\n"
        + PARSER
        + TASK.format("os.getpid()")
        + IN_MAIN
        + "    os.environ['LR'] = str(args.lr)\n",
        # A list that the code makes, and a method that reads none.
        PARSER + TASK.format("parser.parse_args([str(a)])"),
        # Another object's attribute of the name.
        "class sys:\n    argv = []\n" + TASK.format("sys.argv"),
    ],
)
def test_a_task_that_reads_no_option(project, script):
    assert read(project({**CONFIG, "study.py": script})) == []


@pytest.mark.parametrize(
    "made, line",
    [
        ("    def task(a):\n        return len(sys.argv)\n", "return len(sys.argv)"),
        ("    task = lambda a: len(sys.argv)\n", "task = lambda a: len(sys.argv)"),
        (
            "    @functools.cache\n    def task(a):\n        return parser.parse_args()\n",
            "return parser.parse_args()",
        ),
        # Functions that it closes over: one made beside it, and one it is given.
        (
            "    def lr():\n        return parser.parse_args().lr\n\n"
            "    def task(a):\n        return lr() if a else task(1)\n",
            "return parser.parse_args().lr",
        ),
        ("    def task(a):\n        return given(a)\n", READS),
        # What is beside it and not used.
        (
            "    def other():\n        return sys.argv\n\n"
            "    def task(a):\n        return a\n\n    other()\n",
            None,
        ),
        (
            "    other, rest = lambda: sys.argv, sys.argv\n"
            "    task = lambda a: a\n    other()\n",
            None,
        ),
    ],
)
def test_a_task_made_in_a_function(project, made, line):
    script = "import functools, sys\n" + PARSE
    script += "\n\ndef fit(a):\n    return ARGS.lr\n"
    script += (
        "\n\ndef make(given):\n" + made + "    return task\n\n\ntask = make(fit)\n"
    )
    assert read(project({"study.py": script})) == [f"study.py: {line}"] * bool(line)


@pytest.mark.parametrize(
    "task, line",
    [
        ("Clean().fit", None),
        ("Clean()", None),
        ("Clean.make", None),
        ("Reads().fit", "return parser.parse_args().lr"),
        ("Reads()", "return parser.parse_args().lr"),
        # Through a base class, which is a top-level one.
        ("Mine().fit", READS),
    ],
)
def test_a_task_of_a_class_made_in_a_function(project, task, line):
    script = PARSE + "\n\nclass Base:\n    def fit(self, a):\n        return ARGS.lr\n"
    script += f"""

def main():
    args = parser.parse_args()

    class Clean:
        def fit(self, a):
            return a

        __call__ = fit

        @classmethod
        def make(cls, a):
            return a

    class Reads:
        @property
        def lr(self):
            return parser.parse_args().lr

        def fit(self, a):
            return self.lr

        __call__ = fit

    class Mine(Base):
        pass

    print(args)
    return {task}


task = main()
"""
    # Imported: a class says only its module's name, and `__main__` is pytest's.
    made = project({"mushin_o_tasks.py": script}, module="mushin_o_tasks")
    assert read(made) == [f"mushin_o_tasks.py: {line}"] * bool(line)


@pytest.mark.parametrize(
    "code, reads",
    [
        ("import tyro\nA = tyro.cli(C)", True),
        ("import tyro\nA = tyro.cli(C, args=['--lr', '1'])", False),
        ("from simple_parsing import parse\nA = parse(C)", True),
        ("from simple_parsing import parse\nA = parse(C, args='--lr 1')", False),
        ("from other import parse\nA = parse(C)", False),
        ("from docopt import docopt\nA = docopt('Usage: study')", True),
        ("from docopt import docopt\nA = docopt('Usage: study', ['x'])", False),
        ("A, = HfArgumentParser(C).parse_args_into_dataclasses()", True),
    ],
)
def test_the_readers_of_other_libraries(code, reads):
    """By their text: the libraries are not installed here."""
    assert _MENTIONS.search(code.encode()) or not reads
    assert (
        list(_reads(list(ast.walk(ast.parse(code))))) == [code.count("\n") + 1] * reads
    )


def _from_path(path):
    """As a program loads a file under a name that no import has for it."""
    spec = importlib.util.spec_from_file_location("mushin_o_other_name", path)
    spec.loader.exec_module(module := importlib.util.module_from_spec(spec))
    return vars(module)


@pytest.mark.parametrize(
    "file, load",
    [
        ("mushin_o_study.py", runpy.run_path),
        ("mushin_o_study", runpy.run_path),
        ("mushin_o_study", functools.partial(runpy.run_path, run_name="__main__")),
        ("mushin_o_study.py", _from_path),
    ],
)
def test_a_program_is_read_under_any_name(project, tmp_path, file, load):
    (tmp_path / file).write_text(PARSE + TASK.format("ARGS.lr"))
    assert read(load(str(tmp_path / file))["task"]) == [f"{file}: {READS}"]
    (tmp_path / file).write_text(PARSE + TASK.format("a"))
    assert read(load(str(tmp_path / file))["task"]) == []


def test_the_main_block_of_an_imported_file_does_not_run(project):
    task = TASK.format("ARGS")
    main = "\nif __name__ == '__main__':\n    ARGS = parser.parse_args()\n"
    study = "ARGS = None\n" + PARSER + task + main
    assert read(project({"mushin_o_tasks.py": study}, module="mushin_o_tasks")) == []
    assert read(project({"study.py": study})) == [f"study.py: {READS}"]


@pytest.mark.parametrize(
    "load, runs",
    [
        (runpy.run_path, False),
        (functools.partial(runpy.run_path, run_name="__main__"), True),
        (_from_path, False),
    ],
)
def test_the_main_block_counts_only_where_it_runs(project, tmp_path, load, runs):
    main = "\nif __name__ == '__main__':\n    ARGS = parser.parse_args()\n"
    file = tmp_path / "mushin_o_study.py"
    other = "import sys\n\n\ndef other():\n    return sys.argv\n\n\nARGS = None\n"
    file.write_text(other + PARSER + TASK.format("ARGS") + main)
    found = [f"{file.name}: {READS}"] if runs else []
    assert read(load(str(file))["task"]) == found


def test_as_many_files_are_read_as_a_record_holds(project, monkeypatch):
    chain = {
        f"mushin_o_m{i}.py": f"from mushin_o_m{i + 1} import V\n" for i in range(3)
    }
    chain["mushin_o_m3.py"] = PARSE + "V = ARGS.lr\n"
    study = "from mushin_o_m0 import V\n" + TASK.format("V")
    task = project({**chain, "study.py": study})
    assert read(task) == [f"mushin_o_m3.py: {READS}"]
    monkeypatch.setattr("mushin._resume._FILES_MAX", 4)
    assert read(task) == []


def test_a_line_is_counted_as_python_counts_it(project):
    text = "A = 1\n\x0cB = 2\n" + PARSE + TASK.format("ARGS.lr")
    assert read(project({"study.py": text})) == [f"study.py: {READS}"]


def test_a_long_line_is_cut_and_a_library_is_not_read(project):
    long = f"ARGS = parser.parse_args()  # {'x' * 80}"
    ((_, _, text),) = command_line_reads(
        [project({"study.py": PARSER + long + "\n" + TASK.format("ARGS")})]
    )
    assert len(text) == 80 and text.endswith("...")
    assert read(pytest.main) == read(os.path.join) == read(len) == []


SWEEP = """
import argparse

import mushin

parser = argparse.ArgumentParser()
parser.add_argument("--lr", type=float, default=0.1)
ARGS = parser.parse_args()


@mushin.sweep
def study(a, lr=0.0):
    return dict(v=a * {reads})


if __name__ == "__main__":
    ds = study.run(a=mushin.multirun([1, 2]), lr=ARGS.lr, **{options!r})
    print("VALUES", *ds.v.values)
"""
SAYS = "the task reads the command line by itself (study.py, line 8: `ARGS = "


@pytest.mark.parametrize("reads", ["lr", "ARGS.lr"])
def test_a_resume_under_other_options(tmp_path, reads):
    """Passed to run(), the option is compared. Read by the task too, it is the
    config's `lr` that is compared here, and the warning says what may not be."""

    def run(*argv, **options):
        options = {"working_dir": str(tmp_path / "wd"), **options}
        script = tmp_path / "study.py"
        script.write_text(SWEEP.format(reads=reads, options=options))
        done = subprocess.run(
            [sys.executable, str(script), *argv],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.rpartition("VALUES ")[2].split(), done.stderr

    warned = reads != "lr"
    values, said = run()
    assert values == ["0.1", "0.2"] and SAYS not in said  # no resume: nothing to say
    values, said = run("--lr", "0.5", resume=True)
    assert values == ["0.5", "1.0"]
    assert said.count(SAYS) == warned
    assert ("a resume reuses a cell" in said) == warned


def test_what_the_warning_says(project, tmp_path, recwarn):
    task = project({"study.py": PARSE + TASK.format("a * ARGS.lr")})

    class W(MultiRunMetricsWorkflow):
        pass

    W.task = staticmethod(task)

    def said(**options):
        recwarn.clear()
        W().run(a=multirun([1, 2]), working_dir=str(tmp_path / "wd"), **options)
        found = [str(w.message) for w in recwarn if "command line" in str(w.message)]
        assert all(
            w.filename == __file__ for w in recwarn if "command" in str(w.message)
        )
        return found

    cache = {"cache_dir": str(tmp_path / "cache")}
    assert said() == []
    (resumed,) = said(resume=True)
    assert "a resume reuses a cell that was computed under other options" in resumed
    (cached,) = said(**cache)
    assert "cache_dir reuses a cell" in cached and "a resume" not in cached
    (both,) = said(resume=True, **cache)
    assert "a resume, and cache_dir, reuses a cell" in both


def test_source_that_cannot_be_followed_stops_nothing(project, tmp_path, monkeypatch):
    task = project({"study.py": PARSE + TASK.format("a")})

    class W(MultiRunMetricsWorkflow):
        pass

    W.task = staticmethod(task)

    def boom(*args, **kwargs):
        raise RuntimeError("an exotic file")

    monkeypatch.setattr("mushin._options.command_line_reads", boom)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        W().run(a=multirun([1]), working_dir=str(tmp_path / "wd"), resume=True)


def test_a_sweep_function_is_followed(project):
    study = PARSE + "import mushin\n\n\n@mushin.sweep\ndef study(a):\n"
    study += "    return dict(v=ARGS.lr)\n"
    made = project({"study.py": study}, name="study")
    assert isinstance(made, type(mushin.sweep(lambda a: dict(v=a))))
    assert read(made.workflow_cls.task) == [f"study.py: {READS}"]
