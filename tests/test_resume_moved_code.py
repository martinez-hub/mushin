# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A resume after the task's file got a new name, or the task moved to another
file. A cell's record names each file it compared, so under a new name nothing
of the old record was compared any more: neither what changed with the move nor
any later edit. And a project module that a script imports only for what the
import does (it registers the models) was compared by nothing."""

import importlib
import json
import os
import random
import subprocess
import sys
import types
from pathlib import Path

import pytest

from mushin._resume import (
    changed_project_code,
    driver_script_entries,
    joined_project_records,
    project_fingerprints,
    read_cell_status,
    write_cell_status,
)
from test_resume_notebook import Kernel

TASK = "BIAS = {bias}\n\n\ndef helper(a):\n    return a + BIAS\n\n\n"
TASK += "def task(a):\n    return dict(v=helper(a))\n"


@pytest.fixture
def code(tmp_path, monkeypatch):
    """Records of a task defined in a file of `tmp_path`, as each way of
    running that file takes them."""
    monkeypatch.syspath_prepend(str(tmp_path))
    before = set(sys.modules)
    drawn = random.getstate()

    class Code:
        root = tmp_path

        @staticmethod
        def write(file, text):
            path = tmp_path / file
            path.parent.mkdir(exist_ok=True)
            path.write_text(text)
            # The import system remembers a folder's files for a clock tick.
            importlib.invalidate_caches()

        @staticmethod
        def forget():
            for name in set(sys.modules) - before:
                file = getattr(sys.modules[name], "__file__", None)
                if file and tmp_path in Path(file).parents:
                    del sys.modules[name]

        @classmethod
        def script(cls, file, package=None):
            """As `python file` takes it, or `python -m package.stem`."""
            cls.forget()
            path = tmp_path / file
            ns = {"__name__": "__main__", "__file__": str(path)}
            if package:
                ns["__package__"] = package
            exec(compile(path.read_bytes(), str(path), "exec"), ns)
            given = driver_script_entries([ns["task"]])
            return project_fingerprints(ns["task"], scripts=given)

        @classmethod
        def driver(cls, file, package=None):
            """As a script that imports the task takes it."""
            cls.forget()
            path = tmp_path / file
            main = types.ModuleType("__main__")
            main.__file__, main.__package__ = str(path), package
            with monkeypatch.context() as patch:
                patch.setitem(sys.modules, "__main__", main)
                exec(compile(path.read_bytes(), str(path), "exec"), vars(main))
                given = driver_script_entries([main.task])
            return project_fingerprints(main.task, scripts=given)

        @classmethod
        def module(cls, name):
            """As a program that imports the task takes it."""
            cls.forget()
            return project_fingerprints(importlib.import_module(name).task)

    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    yield Code
    Code.forget()
    random.setstate(drawn)  # a file that the test ran may seed it


def stored(record):
    """A record as a cell's JSON file gives it back: the code only."""
    return json.loads(json.dumps({k: record[k] for k in ("python", "code")}))


def take(code, how, file):
    return code.script(file) if how == "script" else code.module(Path(file).stem)


@pytest.mark.parametrize("first", ["script", "module"])
@pytest.mark.parametrize("then", ["script", "module"])
def test_a_renamed_file_is_compared_by_what_it_holds(code, first, then):
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = stored(take(code, first, "mushin_t_old.py"))
    (code.root / "mushin_t_old.py").unlink()

    code.write("mushin_t_new.py", TASK.format(bias=0))
    same = take(code, then, "mushin_t_new.py")
    assert changed_project_code(prior, same) == []

    code.write("mushin_t_new.py", TASK.format(bias=1))
    (changed,) = changed_project_code(prior, take(code, then, "mushin_t_new.py"))
    assert changed.startswith("mushin_t_new (")


@pytest.mark.parametrize("first, then", [("script", "module"), ("module", "script")])
def test_the_same_file_run_and_imported_is_one_file(code, first, then):
    """`python study.py`, then a program that imports it, or the reverse. What
    only the other way reads (the run block's import) is no edit."""
    code.write("mushin_t_plots.py", "COLOR = 1\n")
    block = (
        "\n\nif __name__ == '__main__':\n    import mushin_t_plots as p\n    p.COLOR\n"
    )
    code.write("mushin_t_study.py", TASK.format(bias=0) + block)
    prior = stored(take(code, first, "mushin_t_study.py"))
    assert changed_project_code(prior, take(code, then, "mushin_t_study.py")) == []

    code.write("mushin_t_study.py", TASK.format(bias=1) + block)
    (changed,) = changed_project_code(prior, take(code, then, "mushin_t_study.py"))
    assert changed.startswith("mushin_t_study (")


def test_a_script_run_with_dash_m_is_its_module(code):
    code.write("mushin_t_pkg/__init__.py", "")
    code.write("mushin_t_pkg/run.py", TASK.format(bias=0))
    prior = stored(code.module("mushin_t_pkg.run"))
    ran = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    assert changed_project_code(prior, ran) == []
    code.write("mushin_t_pkg/run.py", TASK.format(bias=1))
    ran = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    assert changed_project_code(prior, ran) == ["run (script)"]


def test_a_task_moved_to_another_file_is_an_edit(code):
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = stored(code.script("mushin_t_old.py"))
    code.write("mushin_t_tasks.py", "OTHER = 1\n\n\n" + TASK.format(bias=1))
    (changed,) = changed_project_code(prior, code.module("mushin_t_tasks"))
    assert changed.startswith("mushin_t_tasks (file)")


def test_a_task_moved_alone_out_of_its_script_is_no_edit(code):
    """The run block and what only it reads stay behind: they never counted, so
    the module holds what the script's record has."""
    rest = "import json\n\n\n" + TASK.format(bias=0)
    block = "\n\nif __name__ == '__main__':\n    print(json.dumps(task(1)))\n"
    code.write("mushin_t_old.py", rest + block)
    prior = stored(code.script("mushin_t_old.py"))
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    assert changed_project_code(prior, code.module("mushin_t_tasks")) == []


@pytest.mark.parametrize("first", ["script", "module"])
@pytest.mark.parametrize(
    "more",
    [
        "def other():\n    return 1\n",
        "globals()['helper'] = lambda a: 7 * a\n",
        "import random\n\nrandom.seed(1)\n",
    ],
)
def test_a_task_moved_into_a_file_that_holds_more_is_an_edit(code, first, more):
    """An import runs the whole file, so what the task does not name counts
    there, and the record says nothing of it."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = stored(take(code, first, "mushin_t_old.py"))
    code.write("mushin_t_tasks.py", TASK.format(bias=0) + "\n\n" + more)
    changed = changed_project_code(prior, code.module("mushin_t_tasks"))
    assert changed == ["mushin_t_tasks (file), which the cell's record does not name"]


SEEDED = "import random\n\nrandom.seed({seed})\n\n\n" + TASK.format(bias=0)
RUN = "\n\nif __name__ == '__main__':\n    print(task(1))\n"


@pytest.mark.parametrize(
    "module",
    [
        "mushin_t_old",  # a program imports the script
        "mushin_t_new",
        "mushin_t_lib.tasks",
        "mushin_t_lib.mushin_t_old",  # study.py's task moved to lib/study.py
    ],
)
def test_what_did_not_count_in_a_script_counts_once_it_is_imported(code, module):
    """The cells run again once, whatever the module's name: their old record
    could not tell a later edit to it."""
    code.write("mushin_t_old.py", SEEDED.format(seed=0) + RUN)
    prior = stored(code.script("mushin_t_old.py"))
    (code.root / "mushin_t_old.py").unlink()
    file = f"{module.replace('.', '/')}.py"
    code.write(file, SEEDED.format(seed=0))
    moved = code.module(module)
    (changed,) = changed_project_code(prior, moved)
    assert changed.startswith(f"{module} (file)")
    assert changed_project_code(stored(moved), code.module(module)) == []
    code.write(file, SEEDED.format(seed=1))
    assert changed_project_code(stored(moved), code.module(module)) == [
        f"{module} (file)"
    ]


NET = "from mushin_t_registry import MODELS, register\n{more}\n\n"
NET += "def task(a):\n    return dict(v=MODELS['svm'](a){read})\n"


@pytest.mark.parametrize("module", ["mushin_t_old", "mushin_t_tasks"])
@pytest.mark.parametrize(
    "more, read",
    [
        ("import mushin_t_models", ""),
        ("from mushin_t_models import *", ""),
        ("from mushin_t_models import svm", ", w=svm"),
        ("\n\n@register\ndef svm(a):\n    return a\n", ""),
    ],
)
def test_a_script_and_a_module_that_reach_project_code_differ(code, module, more, read):
    """The same code: but what it does to another module, a script does in the
    driver alone, and a module in each worker process. So the cells run again
    once, whichever they ran as."""
    code.write("mushin_t_registry.py", REGISTRY)
    code.write("mushin_t_models.py", MODELS.format(scale=2))
    study = NET.format(more=more, read=read)
    code.write("mushin_t_old.py", study)
    code.write(f"{module}.py", study)
    script, imported = code.script("mushin_t_old.py"), code.module(module)
    (changed,) = changed_project_code(stored(script), imported)
    assert changed.startswith(f"{module} (file)")
    (changed,) = changed_project_code(stored(imported), script)
    assert changed.startswith("mushin_t_old (script)")
    # From one module to another, or one script, each ran as the other does.
    code.write("mushin_t_last.py", study)
    last = code.module("mushin_t_last")
    assert changed_project_code(stored(imported), last) == []
    last = code.script("mushin_t_last.py")
    assert changed_project_code(stored(script), last) == []


def test_what_an_imported_file_gains_as_it_becomes_the_script_is_an_edit(code):
    """Also a line that would not count had the file been a script before."""
    task = "CFG = {'scale': 1}\n\n\ndef task(a):\n    return dict(v=CFG['scale'])\n"
    code.write("mushin_t_study.py", task)
    prior = stored(code.module("mushin_t_study"))
    assert changed_project_code(prior, code.script("mushin_t_study.py")) == []
    code.write("mushin_t_study.py", task + "\n\nCFG['scale'] = 10\n")
    (changed,) = changed_project_code(prior, code.script("mushin_t_study.py"))
    assert changed == "mushin_t_study (script)"


def test_a_script_whose_helper_file_becomes_the_task_s_file_is_an_edit(code):
    """The record holds the digest of the file that now defines the task. But
    the script did, with another `BIAS`, and it is gone."""
    code.write("mushin_t_tasks.py", TASK.format(bias=1))
    script = "from mushin_t_tasks import helper\n\n\n" + TASK.format(bias=0)
    script = script.replace("def helper", "def other")
    code.write("mushin_t_study.py", script)
    prior = stored(code.script("mushin_t_study.py"))
    assert "mushin_t_tasks (file)" in prior["code"]
    code.write("mushin_t_lib/mushin_t_study.py", TASK.format(bias=1))
    now = code.module("mushin_t_lib.mushin_t_study")
    assert changed_project_code(prior, now) == [
        "mushin_t_study (script), which is gone"
    ]


def test_a_main_block_that_counts_is_seen_in_a_renamed_script(code):
    """Without that block the new script holds what the old one did."""
    code.write("mushin_t_old.py", TASK.format(bias=0) + RUN)
    prior = stored(code.script("mushin_t_old.py"))
    block = "\n\nif __name__ == '__main__':\n    BIAS = 10\n"
    code.write("mushin_t_new.py", TASK.format(bias=0) + block)
    (changed,) = changed_project_code(prior, code.script("mushin_t_new.py"))
    assert changed.startswith("mushin_t_new (script)")


@pytest.mark.parametrize(
    "init, changes", [("", 0), ('"""Tasks."""\n', 0), ("import random\n", 1)]
)
def test_a_file_the_task_reaches_only_once_moved_is_compared(code, init, changes):
    """Importing `pkg.tasks` runs `pkg/__init__.py` too, which is in no record
    of the task's old file: no later edit to it would be seen."""
    code.write("mushin_t_old.py", TASK.format(bias=0) + RUN)
    prior = stored(code.script("mushin_t_old.py"))
    code.write("mushin_t_pkg/__init__.py", init)
    code.write("mushin_t_pkg/tasks.py", TASK.format(bias=0))
    changed = changed_project_code(prior, code.module("mushin_t_pkg.tasks"))
    assert ("mushin_t_pkg (file)" in changed) == bool(changed) == bool(changes)


def test_a_task_moved_into_a_script_is_compared_as_a_script_is(code):
    """What the task does not name there never counts (the run block)."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = stored(code.module("mushin_t_old"))
    block = "\n\nif __name__ == '__main__':\n    print(task(1))\n"
    for bias, changes in ((0, 0), (1, 1)):
        code.write("mushin_t_new.py", TASK.format(bias=bias) + block)
        now = code.script("mushin_t_new.py")
        assert len(changed_project_code(prior, now)) == changes


def test_a_renamed_package_is_compared_file_by_file(code):
    """Its files import each other by relative names, so none of them changes
    with the package's name."""
    task = "from .model import f\n\n\ndef task(a):\n    return dict(v=f(a))\n"

    def package(name, scale):
        code.write(f"{name}/__init__.py", "")
        code.write(f"{name}/tasks.py", task)
        code.write(f"{name}/model.py", f"def f(a):\n    return {scale} * a\n")
        return code.module(f"{name}.tasks")

    prior = stored(package("mushin_t_one", 2))
    assert changed_project_code(prior, package("mushin_t_two", 2)) == []
    assert changed_project_code(prior, package("mushin_t_two", 3)) == [
        "mushin_t_two.model (file)"
    ]


@pytest.mark.parametrize("how", ["module", "script"])
def test_a_renamed_package_whose_files_lost_their_code_is_an_edit(code, how):
    """Each file is matched with one that is gone, both ways: a file that was
    emptied, or is not there, ran for the old cells. So it is where the script
    has one name in both (`python -m one.run`, then `python -m two.run`)."""
    setup = "import mushin_t_cfg\n\nmushin_t_cfg.SCALE = 10\n"
    code.write("mushin_t_cfg.py", "SCALE = 1\n")
    full = {
        "__init__.py": setup,
        "setup.py": setup,
        "model.py": "def f(a):\n    return 2 * a\n",
        "run.py": "from . import setup as _setup\nfrom .model import f\n\n\n"
        "def task(a):\n    return dict(v=f(a))\n",
    }

    def package(name, **files):
        for file, text in {**full, **files}.items():
            code.write(f"{name}/{file}", text)
        if how == "module":
            return code.module(f"{name}.run")
        return code.script(f"{name}/run.py", package=name)

    prior = stored(package("mushin_t_one"))
    assert changed_project_code(prior, package("mushin_t_two")) == []
    for file in ("__init__.py", "setup.py"):
        changed = changed_project_code(prior, package("mushin_t_two", **{file: ""}))
        assert changed, file
    edited = package("mushin_t_two", **{"model.py": "def f(a):\n    return 3 * a\n"})
    assert changed_project_code(prior, edited)

    # The one edit: a file whose code another file of its folder does not hold.
    del full["setup.py"]
    full["run.py"] = full["run.py"].replace("from . import setup as _setup\n", "")
    for was, now in ((setup, ""), ("", setup)):
        prior = stored(package("mushin_t_three", **{"__init__.py": was}))
        same = package("mushin_t_four", **{"__init__.py": was})
        assert changed_project_code(prior, same) == []
        changed = changed_project_code(
            prior, package("mushin_t_four", **{"__init__.py": now})
        )
        assert (
            "mushin_t_four (file)" if now else "mushin_t_three (file), which is gone"
        ) in changed


@pytest.mark.parametrize("how", ["module", "script"])
def test_a_second_rename_hands_on_what_the_first_did(code, how):
    """A cell that failed twice, under two names of its file, records both
    (`joined_project_records`): two old files for each one there is now."""

    def package(name):
        code.write(f"{name}/__init__.py", "")
        code.write(f"{name}/model.py", "def f(a):\n    return 2 * a\n")
        task = "from .model import f\n\n\ndef task(a):\n    return dict(v=f(a))\n"
        code.write(f"{name}/run.py", task)
        if how == "module":
            return code.module(f"{name}.run")
        return code.script(f"{name}/run.py", package=name)

    first, second = stored(package("mushin_t_one")), package("mushin_t_two")
    assert changed_project_code(first, second) == []
    both = stored(joined_project_records(first, second))
    assert changed_project_code(both, package("mushin_t_three")) == []


def test_a_script_run_by_its_path_or_as_a_module_is_one_file(code, monkeypatch):
    """`python pkg/run.py`, then `python -m pkg.run`, by turns: nothing moved,
    and a package's `__init__.py` that only the second runs is no edit, as no
    file is that only one of two runs imports."""
    code.write("mushin_t_pkg/__init__.py", "__version__ = '1'\n")
    code.write("mushin_t_pkg/mushin_t_model.py", "def f(a):\n    return 2 * a\n")
    code.write(
        "mushin_t_pkg/run.py",
        "try:\n    from .mushin_t_model import f\nexcept ImportError:\n"
        "    from mushin_t_model import f\n\n\n"
        "def task(a):\n    return dict(v=f(a))\n",
    )
    with monkeypatch.context() as patch:  # as `python pkg/run.py` has it
        patch.syspath_prepend(str(code.root / "mushin_t_pkg"))
        path = code.script("mushin_t_pkg/run.py")
    importlib.invalidate_caches()
    dashed = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    assert "mushin_t_pkg (file)" in dashed["code"]
    assert "mushin_t_model (file)" not in dashed["code"]
    assert changed_project_code(stored(path), dashed) == []
    assert changed_project_code(stored(dashed), path) == []


@pytest.mark.parametrize("more", ["", "import mushin_t_twin\n\n"])
def test_a_task_moved_out_of_a_package_that_ran_code_is_an_edit(code, more):
    """Also where a file that is still there holds the same code."""
    seed = "import random\n\nrandom.seed(0)\n"
    code.write("mushin_t_twin.py", seed)
    code.write("mushin_t_one/__init__.py", seed)
    code.write("mushin_t_one/tasks.py", more + TASK.format(bias=0))
    prior = stored(code.module("mushin_t_one.tasks"))
    code.write("mushin_t_tasks.py", more + TASK.format(bias=0))
    assert changed_project_code(prior, code.module("mushin_t_tasks")) == [
        "mushin_t_one (file), which is gone"
    ]


def test_a_damaged_record_is_no_reason_to_stop(code, tmp_path):
    """What it holds in place of a digest names nothing, so the cell runs; and
    a record that is no record is written back as it is."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    now = code.module("mushin_t_tasks")
    for value in (["x"], {"x": 1}, None, 3):
        changed = changed_project_code({"code": {"old (file)": value}}, now)
        assert changed == [
            "mushin_t_tasks (file), which the cell's record does not name"
        ]
        same = changed_project_code({"code": {"mushin_t_tasks (file)": value}}, now)
        assert "mushin_t_tasks (file)" in same
    for deps in ("garbled", ["x"], 3):
        write_cell_status(
            tmp_path, status="completed", combo={}, attempt=1, code_deps=deps
        )
        assert read_cell_status(tmp_path)["code_deps"] == deps


def test_a_module_only_one_run_imported_is_no_edit(code):
    """The files of a task that did not move are compared as before (#345)."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    record = code.module("mushin_t_old")
    more = {**record["code"], "mushin_t_lazy (file)": "0"}
    assert changed_project_code(stored(record), {**record, "code": more}) == []
    assert changed_project_code({"code": more}, record) == []


def test_a_target_in_a_renamed_script_is_compared(code):
    prior = {"code": {"tasks (file)": "1", "run:Net (script)": "2"}}
    for digest, changed in (("2", []), ("3", ["run2:Net (script)"])):
        now = {"code": {"tasks (file)": "1", "run2:Net (script)": digest}}
        assert changed_project_code(prior, now) == changed
    # Another class of the script is no counterpart, and nor is none: a job
    # cannot read the driver's script.
    now = {"code": {"tasks (file)": "1", "run2:Head (script)": "3"}}
    assert changed_project_code(prior, now) == []
    assert changed_project_code({"code": {"tasks (file)": "1"}}, now) == []


REGISTRY = (
    "MODELS = {}\n\n\ndef register(f):\n    MODELS[f.__name__] = f\n    return f\n"
)
MODELS = "from mushin_t_registry import register\n\n\n@register\ndef svm(a):\n"
MODELS += "    return {scale} * a\n"
STUDY = "from mushin_t_registry import MODELS\n{more}\n\n"
STUDY += "def task(a):\n    return dict(v=MODELS['svm'](a))\n"


@pytest.mark.parametrize(
    "more",
    [
        "import mushin_t_models",
        "import mushin_t_models as _models",
        "from mushin_t_models import svm",
        "try:\n    import mushin_t_models\nexcept ImportError:\n    raise",
        "def main():\n    import mushin_t_models\n",
        "if __name__ == '__main__':\n    import mushin_t_models",
    ],
)
def test_a_module_a_script_imports_for_its_effect_is_compared(code, more):
    code.write("mushin_t_registry.py", REGISTRY)
    code.write("mushin_t_models.py", MODELS.format(scale=2))
    code.write("mushin_t_study.py", STUDY.format(more=more))
    prior = stored(code.script("mushin_t_study.py"))
    assert changed_project_code(prior, code.script("mushin_t_study.py")) == []

    code.write("mushin_t_models.py", MODELS.format(scale=3))
    now = code.script("mushin_t_study.py")
    assert changed_project_code(prior, now) == ["mushin_t_models (file)"]

    code.write("mushin_t_models.py", MODELS.format(scale=2))
    code.write("mushin_t_study.py", STUDY.format(more=""))
    now = code.script("mushin_t_study.py")
    assert changed_project_code(prior, now) == ["mushin_t_study (script)"]


@pytest.mark.parametrize(
    "more",
    [
        # What only the script's own steps read, as before.
        "import mushin_t_models\n\nprint(mushin_t_models.svm(1))",
        "from mushin_t_models import register, svm\n\nprint(svm(1))",
        "from typing import TYPE_CHECKING\n\nif TYPE_CHECKING:\n    import mushin_t_models",
        "import typing\n\nif typing.TYPE_CHECKING:\n    import mushin_t_models",
        # An installed module: a dependency, not project code.
        "import json",
    ],
)
def test_an_import_the_script_reads_or_never_runs_is_not_compared(code, more):
    code.write("mushin_t_registry.py", REGISTRY)
    code.write("mushin_t_models.py", MODELS.format(scale=2))
    code.write("mushin_t_study.py", STUDY.format(more=more))
    record = code.script("mushin_t_study.py")
    assert sorted(record["code"]) == [
        "mushin_t_registry (file)",
        "mushin_t_study (script)",
    ]


@pytest.mark.parametrize("package", [None, "mushin_t_pkg"])
def test_a_module_the_driver_imports_for_its_effect_is_compared(code, package):
    """The script that runs the sweep imports the task, and the models too."""
    folder, name = "", "mushin_t_models"
    if package:  # python -m mushin_t_pkg.go
        folder, name = "mushin_t_pkg/", "mushin_t_pkg.mushin_t_models"
        code.write("mushin_t_pkg/__init__.py", "")
    code.write("mushin_t_registry.py", REGISTRY)
    code.write("mushin_t_tasks.py", STUDY.format(more=""))
    code.write(f"{folder}mushin_t_models.py", MODELS.format(scale=2))
    code.write("mushin_t_plots.py", "def draw(ds):\n    pass\n")
    imports = "from . import mushin_t_models\n" if package else f"import {name}\n"
    go = imports + "import mushin_t_plots\nfrom mushin_t_tasks import task\n\n"
    code.write(f"{folder}go.py", go + "mushin_t_plots.draw(task(1))\n")
    prior = code.driver(f"{folder}go.py", package)
    assert f"{name} (file)" in prior["code"]
    # Read by the script's own steps, which no cell runs.
    assert "mushin_t_plots (file)" not in prior["code"]
    assert changed_project_code(prior, code.driver(f"{folder}go.py", package)) == []

    code.write(f"{folder}mushin_t_models.py", MODELS.format(scale=3))
    now = code.driver(f"{folder}go.py", package)
    assert changed_project_code(prior, now) == [f"{name} (file)"]
    # A cell from before mushin looked, or from another script.
    older = {"python": prior["python"], "code": dict(prior["code"])}
    del older["code"][f"{name} (file)"]
    assert changed_project_code(older, now) == []


def test_a_submodule_imported_beside_one_that_is_read_is_compared(code):
    """`import pkg.models` binds `pkg`, which `pkg.data` reads."""
    code.write("mushin_t_pkg/__init__.py", "")
    code.write("mushin_t_pkg/data.py", "N = 1\n")
    code.write("mushin_t_pkg/models.py", MODELS.format(scale=2))
    code.write("mushin_t_registry.py", REGISTRY)
    more = "import mushin_t_pkg.data\nimport mushin_t_pkg.models\n\n"
    more += "print(mushin_t_pkg.data.N)"
    code.write("mushin_t_study.py", STUDY.format(more=more))
    record = code.script("mushin_t_study.py")["code"]
    assert "mushin_t_pkg.models (file)" in record
    assert "mushin_t_pkg.data (file)" not in record


def test_a_task_moved_from_a_notebook_to_a_module_is_an_edit(code):
    source = TASK.format(bias=0)
    kernel = Kernel()
    try:
        kernel.run(source)
        prior = stored(project_fingerprints(kernel.ns["task"]))
        now = project_fingerprints(kernel.ns["task"])
    finally:
        kernel.close()
    assert sorted(prior["code"]) == ["helper (notebook)", "task (notebook)"]
    assert changed_project_code(prior, now) == []
    code.write("mushin_t_tasks.py", source)
    changed = changed_project_code(prior, code.module("mushin_t_tasks"))
    assert changed == ["mushin_t_tasks (file), which the cell's record does not name"]


SWEEP = """
import os
import sys
from pathlib import Path

import mushin

BIAS = {bias}


@mushin.sweep
def study(a, mushin_resume):
    found = mushin_resume.last_ckpt
    with open({calls!r}, "a") as f:
        f.write(f"{{found.read_text() if found else '-'}} ")
    Path("last.ckpt").write_text(str(BIAS))
    if "FAIL" in os.environ:
        raise RuntimeError("this cell fails")
    return dict(v=a + BIAS)


if __name__ == "__main__":
    ds = study.run(a=mushin.multirun([1, 2]), resume=True, **{options!r})
    print("VALUES", *ds.v.values)
"""


@pytest.fixture
def sweep(tmp_path):
    """Runs the sweep above from a script of a given name: its values, which
    checkpoint each cell that it computed was handed, and what it said."""

    def run(name, bias, fails=False, **options):
        calls = tmp_path / "calls.txt"
        calls.write_text("")
        options = {"working_dir": str(tmp_path / "wd"), **options}
        path = tmp_path / name
        path.write_text(SWEEP.format(bias=bias, calls=str(calls), options=options))
        done = subprocess.run(
            [sys.executable, str(path)],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            | ({"FAIL": "1"} if fails else {}),
        )
        assert (done.returncode != 0) == fails, done.stderr
        path.unlink()
        values = done.stdout.rpartition("VALUES ")[2].split()
        return values, calls.read_text().split(), done.stderr

    return run


def test_a_sweep_whose_script_got_a_new_name(tmp_path, sweep):
    """Renamed, it goes on where it was; edited after that, it computes again,
    where it returned the old values."""
    assert sweep("first.py", 0)[:2] == (["1", "2"], ["-", "-"])
    assert sweep("second.py", 0)[:2] == (["1", "2"], [])
    values, computed, said = sweep("second.py", 10)
    assert (values, computed) == (["11", "12"], ["-", "-"])
    assert "code the task reaches (second (script)" in said


def test_a_checkpoint_after_the_script_got_a_new_name(sweep):
    """It is handed on while the script is the same, and not once edited."""
    sweep("first.py", 0, fails=True)
    assert sweep("second.py", 0, fails=True)[1] == ["0", "0"]
    values, handed, said = sweep("third.py", 10)
    assert (values, handed) == (["11", "12"], ["-", "-"])
    assert "third (script)" in said


def test_cache_dir_after_the_script_got_a_new_name(tmp_path, sweep):
    """An entry's key holds the names of the files, so under a new name the
    cells are computed again. And no file keeps where the task is defined,
    which is another path on another machine."""
    cache = {"cache_dir": str(tmp_path / "cache")}
    assert sweep("first.py", 0, **cache)[1] == ["-", "-"]
    assert sweep("first.py", 0, **cache, working_dir=str(tmp_path / "2"))[1] == []
    again = sweep("second.py", 0, **cache, working_dir=str(tmp_path / "3"))
    assert again[:2] == (["1", "2"], ["-", "-"])
    written = [p for p in tmp_path.rglob("*.json") if p.is_file()]
    assert any("cache" in p.parts for p in written)
    for path in written:
        assert '"roots"' not in path.read_text(), path
        status = json.loads(path.read_text())
        if path.name == "mushin_cell_status.json":
            assert set(status["code_deps"]) == {"python", "code"}


def test_a_moved_task_resumes_to_what_a_fresh_run_computes(tmp_path):
    """In worker processes, where the models that the script registers are not
    registered, and those that the module registers are."""
    (tmp_path / "registry.py").write_text("MODELS = {}\n")
    (tmp_path / "models.py").write_text("import registry\n\nregistry.MODELS['a'] = 1\n")
    task = "import mushin\nimport registry\nimport models\n\n\n@mushin.sweep\n"
    task += "def study(x):\n    return dict(score=x * len(registry.MODELS))\n"
    run = "\n\nif __name__ == '__main__':\n    import sys\n\n    ds = study.run(\n"
    run += "        x=mushin.multirun([1, 2]), working_dir=sys.argv[1], resume=True,\n"
    run += "        launcher='joblib', launcher_config={'n_jobs': 2},\n    )\n"
    run += "    print('SCORES', *ds.score.values)\n"
    script = tmp_path / "study.py"

    def scores(folder):
        done = subprocess.run(
            [sys.executable, str(script), folder],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
            | {"PYTHONPATH": os.pathsep.join([str(tmp_path), *filter(None, sys.path)])},
        )
        assert done.returncode == 0, done.stderr
        return done.stdout.rpartition("SCORES ")[2].split()

    script.write_text(task + run)
    assert scores("out") == scores("fresh script") == ["0", "0"]
    (tmp_path / "mushin_t_lib").mkdir()
    (tmp_path / "mushin_t_lib" / "study.py").write_text(task)
    script.write_text("import mushin\nfrom mushin_t_lib.study import study\n" + run)
    assert scores("out") == scores("fresh module") == ["1", "2"]
    script.write_text(task + run)
    assert scores("out") == ["0", "0"]
