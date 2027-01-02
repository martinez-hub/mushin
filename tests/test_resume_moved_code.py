# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""A resume after the task's file got a new name, or the task moved to another
file. A cell's record names each file it compared, so under a new name nothing
of the old record was compared any more: neither what changed with the move nor
any later edit. mushin 0.23.3 and 0.23.4 then told by what the files hold
whether the code was the same, and reused a cell that it had not computed in
case after case; now a cell runs once more wherever its code has moved. And a
project module that a script imports only for what the import does (it registers
the models) was compared by nothing."""

import copy
import functools
import hashlib
import importlib
import json
import os
import pickle
import random
import shutil
import subprocess
import sys
import textwrap
import types
from pathlib import Path

import pytest

from mushin._resume import (
    _definition_kind,
    cell_project_record,
    changed_project_code,
    driver_script_entries,
    joined_project_records,
    merge_project_records,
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
            def inside(name):
                # A package that is a folder alone has no file, but a path,
                # which is read from its parent: judged before any is removed.
                module = sys.modules[name]
                file = getattr(module, "__file__", None)
                paths = [file] if file else list(getattr(module, "__path__", []))
                return any(tmp_path in Path(path).parents for path in paths)

            for name in [n for n in set(sys.modules) - before if inside(n)]:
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


def stored(record, older=False):
    """A record as a cell's JSON file gives it back; ``older``, as mushin 0.23.4
    and earlier wrote it, which did not say where the task is defined."""
    record = json.loads(json.dumps(record))
    return {k: record[k] for k in ("python", "code")} if older else record


def changed(before, now):
    """What a resume with the record ``now`` says has changed since the record
    ``before``: something, or nothing, of an older mushin's record too. Where it
    says nothing, nor does the next resume of the record that this one kept."""
    found = changed_project_code(stored(before), now)
    older = stored(before, older=True)
    assert bool(changed_project_code(older, now)) == bool(found)
    for each in [] if found else [stored(before), older]:
        assert changed_project_code(merge_project_records(each, now), now) == []
    return found


def take(code, how, file):
    return code.script(file) if how == "script" else code.module(Path(file).stem)


KIND = {"script": "script", "module": "file"}


@pytest.mark.parametrize("first", ["script", "module"])
@pytest.mark.parametrize("then", ["script", "module"])
def test_a_renamed_file_is_an_edit_once(code, first, then):
    """Whatever it holds: its cells run again, and are then compared under the
    new name."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = take(code, first, "mushin_t_old.py")
    (code.root / "mushin_t_old.py").unlink()

    code.write("mushin_t_new.py", TASK.format(bias=0))
    now = take(code, then, "mushin_t_new.py")
    new = f"mushin_t_new ({KIND[then]})"
    assert changed(prior, now) == [f"mushin_t_old ({KIND[first]}), now {new}"]
    assert changed(now, take(code, then, "mushin_t_new.py")) == []

    code.write("mushin_t_new.py", TASK.format(bias=1))
    assert changed(now, take(code, then, "mushin_t_new.py")) == [new]


@pytest.mark.parametrize("first, then", [("script", "module"), ("module", "script")])
def test_the_same_file_run_and_imported_are_two_places(code, first, then):
    """`python study.py`, then a program that imports it, or the reverse: an
    import runs the whole file, in each worker process, and a script's own lines
    run in the driver alone."""
    code.write("mushin_t_plots.py", "COLOR = 1\n")
    block = (
        "\n\nif __name__ == '__main__':\n    import mushin_t_plots as p\n    p.COLOR\n"
    )
    code.write("mushin_t_study.py", TASK.format(bias=0) + block)
    prior = take(code, first, "mushin_t_study.py")
    was, now = (f"mushin_t_study ({KIND[how]})" for how in (first, then))
    assert changed(prior, take(code, then, "mushin_t_study.py")) == [
        f"{was}, now {now}"
    ]
    assert changed(prior, take(code, first, "mushin_t_study.py")) == []


def test_a_script_run_with_dash_m_is_not_its_module(code):
    code.write("mushin_t_pkg/__init__.py", "")
    code.write("mushin_t_pkg/run.py", TASK.format(bias=0))
    prior = code.module("mushin_t_pkg.run")
    ran = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    places = ["mushin_t_pkg.run (file)", "mushin_t_pkg.run (script)"]
    assert changed(prior, ran) == [", now ".join(places)]
    assert changed(ran, prior) == [", now ".join(reversed(places))]
    code.write("mushin_t_pkg/run.py", TASK.format(bias=1))
    now = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    assert changed(ran, now) == ["run (script)"]


@pytest.mark.parametrize("bias", [0, 1])
def test_a_task_moved_to_another_file_is_an_edit(code, bias):
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = code.script("mushin_t_old.py")
    code.write("mushin_t_tasks.py", "OTHER = 1\n\n\n" + TASK.format(bias=bias))
    assert changed(prior, code.module("mushin_t_tasks")) == [
        "mushin_t_old (script), now mushin_t_tasks (file)"
    ]


def test_a_task_moved_to_a_file_that_its_cells_used_is_an_edit(code):
    """The record holds the file's digest, under its name, as it is now. So
    what an older mushin recorded does not tell, until the cell is reused."""
    code.write("mushin_t_tasks.py", TASK.format(bias=1))
    user = "from mushin_t_tasks import helper\n\n\ndef task(a):\n"
    code.write("mushin_t_old.py", user + "    return dict(v=helper(a))\n")
    prior, now = code.module("mushin_t_old"), code.module("mushin_t_tasks")
    says = ["mushin_t_old (file), now mushin_t_tasks (file)"]
    assert changed_project_code(stored(prior), now) == says
    older = stored(prior, older=True)
    assert changed_project_code(older, now) == []
    reused = merge_project_records(older, code.module("mushin_t_old"))
    assert reused["code"] is older["code"]
    assert changed_project_code(stored(reused), now) == says


def test_a_task_moved_alone_out_of_its_script_is_an_edit(code):
    """The run block and what only it reads stay behind, so the module holds
    what the script's record has. But an import runs it, in each worker."""
    rest = "import json\n\n\n" + TASK.format(bias=0)
    block = "\n\nif __name__ == '__main__':\n    print(json.dumps(task(1)))\n"
    code.write("mushin_t_old.py", rest + block)
    prior = code.script("mushin_t_old.py")
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    assert changed(prior, code.module("mushin_t_tasks"))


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
    prior = take(code, first, "mushin_t_old.py")
    code.write("mushin_t_tasks.py", TASK.format(bias=0) + "\n\n" + more)
    assert changed(prior, code.module("mushin_t_tasks"))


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
    prior = code.script("mushin_t_old.py")
    (code.root / "mushin_t_old.py").unlink()
    file = f"{module.replace('.', '/')}.py"
    code.write(file, SEEDED.format(seed=0))
    moved = code.module(module)
    assert changed(prior, moved) == [f"mushin_t_old (script), now {module} (file)"]
    assert changed(moved, code.module(module)) == []
    code.write(file, SEEDED.format(seed=1))
    assert changed(moved, code.module(module)) == [f"{module} (file)"]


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
    places = ["mushin_t_old (script)", f"{module} (file)"]
    assert changed(script, imported) == [", now ".join(places)]
    assert changed(imported, script) == [", now ".join(reversed(places))]
    code.write("mushin_t_last.py", study)
    assert changed(imported, code.module("mushin_t_last"))
    assert changed(script, code.script("mushin_t_last.py"))


def test_what_an_imported_file_gains_as_it_becomes_the_script_is_an_edit(code):
    """Also a line that would not count had the file been a script before."""
    task = "CFG = {'scale': 1}\n\n\ndef task(a):\n    return dict(v=CFG['scale'])\n"
    code.write("mushin_t_study.py", task)
    prior = code.module("mushin_t_study")
    for more in ("", "\n\nCFG['scale'] = 10\n"):
        code.write("mushin_t_study.py", task + more)
        assert changed(prior, code.script("mushin_t_study.py"))


def test_a_script_whose_helper_file_becomes_the_task_s_file_is_an_edit(code):
    """The record holds the digest of the file that now defines the task. But
    the script did, with another `BIAS`, and it is gone."""
    code.write("mushin_t_tasks.py", TASK.format(bias=1))
    script = "from mushin_t_tasks import helper\n\n\n" + TASK.format(bias=0)
    script = script.replace("def helper", "def other")
    code.write("mushin_t_study.py", script)
    prior = code.script("mushin_t_study.py")
    assert "mushin_t_tasks (file)" in prior["code"]
    code.write("mushin_t_lib/mushin_t_study.py", TASK.format(bias=1))
    for now in ("mushin_t_lib.mushin_t_study", "mushin_t_tasks"):
        says = f"mushin_t_study (script), now {now} (file)"
        assert changed_project_code(stored(prior), code.module(now)) == [says]
        assert changed(prior, code.module(now))


def test_a_main_block_that_counts_is_seen_in_a_renamed_script(code):
    """Without that block the new script holds what the old one did."""
    code.write("mushin_t_old.py", TASK.format(bias=0) + RUN)
    prior = code.script("mushin_t_old.py")
    block = "\n\nif __name__ == '__main__':\n    BIAS = 10\n"
    code.write("mushin_t_new.py", TASK.format(bias=0) + block)
    assert changed(prior, code.script("mushin_t_new.py"))


@pytest.mark.parametrize("init", ["", '"""Tasks."""\n', "import random\n"])
def test_a_file_the_task_reaches_only_once_moved_is_compared(code, init):
    """Importing `pkg.tasks` runs `pkg/__init__.py` too, which is in no record
    of the task's old file: no later edit to it would be seen."""
    code.write("mushin_t_old.py", TASK.format(bias=0) + RUN)
    prior = code.script("mushin_t_old.py")
    code.write("mushin_t_pkg/__init__.py", init)
    code.write("mushin_t_pkg/tasks.py", TASK.format(bias=0))
    now = code.module("mushin_t_pkg.tasks")
    assert changed(prior, now)
    code.write("mushin_t_pkg/__init__.py", init + "LATER = 1\n")
    assert changed(now, code.module("mushin_t_pkg.tasks")) == ["mushin_t_pkg (file)"]


def test_a_task_moved_into_a_script_is_an_edit(code):
    """What the task does not name there never counts (the run block)."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    prior = code.module("mushin_t_old")
    for bias in (0, 1):
        code.write("mushin_t_new.py", TASK.format(bias=bias) + RUN)
        now = code.script("mushin_t_new.py")
        assert changed(prior, now)
        code.write("mushin_t_new.py", TASK.format(bias=bias) + RUN + "    print(1)\n")
        assert changed(now, code.script("mushin_t_new.py")) == []


def test_a_renamed_package_is_an_edit(code):
    """Its files import each other by relative names, so none of them changes
    with the package's name."""
    task = "from .model import f\n\n\ndef task(a):\n    return dict(v=f(a))\n"

    def package(name, scale):
        code.write(f"{name}/__init__.py", "")
        code.write(f"{name}/tasks.py", task)
        code.write(f"{name}/model.py", f"def f(a):\n    return {scale} * a\n")
        return code.module(f"{name}.tasks")

    prior = package("mushin_t_one", 2)
    says = ["mushin_t_one.tasks (file), now mushin_t_two.tasks (file)"]
    now = package("mushin_t_two", 2)
    assert changed(prior, now) == changed(prior, package("mushin_t_two", 3)) == says
    assert changed(now, package("mushin_t_two", 2)) == []
    assert changed(now, package("mushin_t_two", 3)) == ["mushin_t_two.model (file)"]


@pytest.mark.parametrize("how", ["module", "script"])
def test_a_renamed_package_whose_files_lost_their_code_is_an_edit(code, how):
    """A file that was emptied, or is not there, ran for the old cells. So it is
    where the script has one name in both (`python -m one.run`, then
    `python -m two.run`)."""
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

    prior = package("mushin_t_one")
    now = package("mushin_t_two")
    kind = "file" if how == "module" else "script"
    assert changed(prior, now) == [
        f"mushin_t_one.run ({kind}), now mushin_t_two.run ({kind})"
    ]
    assert changed(now, package("mushin_t_two")) == []
    for file in ("__init__.py", "setup.py"):
        emptied = package("mushin_t_two", **{file: ""})
        assert changed(prior, emptied) and changed(now, emptied), file
    edited = package("mushin_t_two", **{"model.py": "def f(a):\n    return 3 * a\n"})
    assert changed(prior, edited) and changed(now, edited)

    # The one edit: a file whose code another file of its folder does not hold.
    del full["setup.py"]
    full["run.py"] = full["run.py"].replace("from . import setup as _setup\n", "")
    for was, now in ((setup, ""), ("", setup)):
        prior = package("mushin_t_three", **{"__init__.py": was})
        for init in (was, now):
            assert changed(prior, package("mushin_t_four", **{"__init__.py": init}))


@pytest.mark.parametrize("how", ["module", "script"])
def test_a_cell_that_failed_under_two_names_goes_on_under_the_last(code, how):
    """mushin 0.23.4 took a renamed file for the same one and recorded both of
    its names (`joined_project_records`), for a cell that failed under each: the
    checkpoint is of the code that is there now. Under a third name it is not."""

    def package(name):
        code.write(f"{name}/__init__.py", "")
        code.write(f"{name}/model.py", "def f(a):\n    return 2 * a\n")
        task = "from .model import f\n\n\ndef task(a):\n    return dict(v=f(a))\n"
        code.write(f"{name}/run.py", task)
        if how == "module":
            return code.module(f"{name}.run")
        return code.script(f"{name}/run.py", package=name)

    first, second = (
        stored(package(name), older=True) for name in ("mushin_t_one", "mushin_t_two")
    )
    both = joined_project_records(first, second)
    assert both["code"].keys() == first["code"].keys() | second["code"].keys()
    now = package("mushin_t_two")
    assert changed_project_code(both, now) == []
    assert changed_project_code(stored(joined_project_records(both, now)), now) == []
    assert changed_project_code(both, package("mushin_t_three"))


def test_a_script_that_failed_under_two_names_goes_on_under_the_last(code):
    records = {}
    for name in ("mushin_t_one", "mushin_t_two", "mushin_t_three"):
        code.write(f"{name}.py", TASK.format(bias=0))
        records[name] = code.script(f"{name}.py")
    first, second, third = records.values()
    both = joined_project_records(stored(first, older=True), stored(second, older=True))
    assert changed_project_code(both, second) == []
    assert changed_project_code(both, third)


@pytest.mark.parametrize("model", [True, False])
def test_a_script_run_by_its_path_or_as_a_module_is_in_two_places(
    code, monkeypatch, model
):
    """`python pkg/run.py`, then `python -m pkg.run`: the second runs the
    package's `__init__.py`, and its files have other names, so a cell reused
    from one under the other would not be compared with any of them again."""
    code.write("mushin_t_pkg/__init__.py", "__version__ = '1'\n")
    code.write("mushin_t_pkg/mushin_t_model.py", "def f(a):\n    return 2 * a\n")
    either = "try:\n    from .mushin_t_model import f\nexcept ImportError:\n"
    either += "    from mushin_t_model import f\n\n\n"
    task = either if model else "f = int\n\n\n"
    code.write("mushin_t_pkg/run.py", task + "def task(a):\n    return dict(v=f(a))\n")
    with monkeypatch.context() as patch:  # as `python pkg/run.py` has it
        patch.syspath_prepend(str(code.root / "mushin_t_pkg"))
        path = code.script("mushin_t_pkg/run.py")
    importlib.invalidate_caches()
    dashed = code.script("mushin_t_pkg/run.py", package="mushin_t_pkg")
    assert "mushin_t_pkg (file)" in dashed["code"]
    assert "mushin_t_model (file)" not in dashed["code"]
    places = ["run (script)", "mushin_t_pkg.run (script)"]
    assert changed(path, dashed) == [", now ".join(places)]
    back = [", now ".join(reversed(places))]
    assert changed_project_code(stored(dashed), path) == back
    # An older record names the package's files, and the script alone as it is
    # run by its path: nothing to miss there.
    assert bool(changed_project_code(stored(dashed, older=True), path)) == model


@pytest.mark.parametrize("more", ["", "import mushin_t_twin\n\n"])
def test_a_task_moved_out_of_a_package_that_ran_code_is_an_edit(code, more):
    """Also where a file that is still there holds the same code."""
    seed = "import random\n\nrandom.seed(0)\n"
    code.write("mushin_t_twin.py", seed)
    code.write("mushin_t_one/__init__.py", seed)
    code.write("mushin_t_one/tasks.py", more + TASK.format(bias=0))
    prior = code.module("mushin_t_one.tasks")
    code.write("mushin_t_tasks.py", more + TASK.format(bias=0))
    assert changed(prior, code.module("mushin_t_tasks")) == [
        "mushin_t_one.tasks (file), now mushin_t_tasks (file)"
    ]


def test_a_root_that_comes_or_goes_is_an_edit(code):
    """A `pre_task` from another file, and what a partial binds."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    code.write("mushin_t_prep.py", "def seed(a):\n    pass\n")
    task = code.module("mushin_t_tasks")
    with_pre = project_fingerprints(
        importlib.import_module("mushin_t_tasks").task,
        importlib.import_module("mushin_t_prep").seed,
    )
    assert changed(with_pre, with_pre) == []
    name = "mushin_t_prep (file)"
    unnamed = f"{name}, which the cell's record does not name"
    assert changed_project_code(stored(task), with_pre) == [f"pre_task: {unnamed}"]
    assert changed_project_code(stored(task, older=True), with_pre) == [unnamed]
    assert changed_project_code(stored(with_pre), task) == [
        f"pre_task: {name}, no longer where the run's functions are"
    ]


def record_of(task, pre_task=None):
    """As a run takes it in its driver."""
    return project_fingerprints(
        task, pre_task, scripts=driver_script_entries((task, pre_task))
    )


def test_a_pre_task_replaced_by_one_of_the_same_file_is_an_edit(code):
    """Both are in the file's digest, so the entries are the same."""
    code.write(
        "mushin_t_tasks.py",
        TASK.format(bias=0)
        + "\n\ndef two(a):\n    pass\n\n\ndef three(a):\n    pass\n",
    )
    code.forget()
    tasks = importlib.import_module("mushin_t_tasks")
    two, three = record_of(tasks.task, tasks.two), record_of(tasks.task, tasks.three)
    none = record_of(tasks.task)
    assert changed_project_code(stored(two), record_of(tasks.task, tasks.two)) == []
    where = "in mushin_t_tasks (file)"
    assert changed_project_code(stored(two), three) == [
        f"pre_task: two {where}, now three {where}"
    ]
    assert changed_project_code(stored(two), none) == [
        "pre_task: mushin_t_tasks (file), no longer where the run's functions are"
    ]


def test_functions_that_traded_files_are_an_edit(code):
    """Two files with one text but for a constant: each entry is still there."""
    both = TASK + "\n\ndef seed(a):\n    pass\n"
    code.write("mushin_t_one.py", both.format(bias=0))
    code.write("mushin_t_two.py", both.format(bias=1))
    code.forget()
    one, two = (importlib.import_module(f"mushin_t_{n}") for n in ("one", "two"))
    prior = stored(record_of(one.task, two.seed))
    assert changed_project_code(prior, record_of(one.task, two.seed)) == []
    now = record_of(two.task, one.seed)
    assert now["code"] == prior["code"]
    assert changed_project_code(prior, now) == [
        "mushin_t_one (file), now mushin_t_two (file)",
        "pre_task: mushin_t_two (file), now mushin_t_one (file)",
    ]


def test_the_order_that_a_partial_s_arguments_are_written_in_is_no_move(code):
    """What a partial binds is compared with the task's code, argument by
    argument; its places are those of the same functions in any order."""
    code.write("mushin_t_one.py", TASK.format(bias=0))
    code.write("mushin_t_two.py", TASK.format(bias=1))
    code.write("mushin_t_tasks.py", "def task(a, f, g, h):\n    return dict(v=f(a))\n")
    code.forget()
    one, two, tasks = (
        importlib.import_module(f"mushin_t_{n}") for n in ("one", "two", "tasks")
    )
    kinds = ({two.helper, one.helper}, {one.helper, two.helper})
    prior, now = (
        record_of(functools.partial(tasks.task, **dict(items)))
        for items in (
            [("f", one.task), ("g", two.task), ("h", kinds[0])],
            [("h", kinds[1]), ("g", two.task), ("f", one.task)],
        )
    )
    assert [entry for entry, *_ in prior["places"]["task"]] == [
        "mushin_t_tasks (file)",
        *["mushin_t_one (file)"] * 2,
        *["mushin_t_two (file)"] * 2,
    ]
    assert changed_project_code(stored(prior), now) == []


CLASSES = """import functools
{head}

WIDTH = {width}


class Net:
    @classmethod
    def build(cls, a):
        return dict(v=a * WIDTH)

    def train(self, a):
        return dict(v=a * WIDTH)

    def __call__(self, a):
        return dict(v=a * WIDTH)


def helped(a, net):
    return dict(v=net.build(a))


task = {task}
"""
#: Each way for a class to be a part of the swept function.
PARTS = {
    "bound by a partial": "functools.partial(helped, net=Net)",
    "held by a partial": "functools.partial(helped, net=[Net])",
    "bound beside an imported task": "functools.partial(imported, net=Net)",
    "an instance bound": "functools.partial(helped, net=Net().train)",
    "called": "Net()",
    "a method": "Net().train",
    "a class method": "Net.build",
}


def in_a_worker(task, given, monkeypatch, pre_task=None):
    """The record a worker takes of the driver's ``task``: its `__main__` is
    the launcher's, and what the driver took came with the runner, pickled."""
    given = pickle.loads(pickle.dumps(given))
    with monkeypatch.context() as patch:
        launcher = types.ModuleType("__main__")
        launcher.__file__ = pickle.__file__
        patch.setitem(sys.modules, "__main__", launcher)
        return project_fingerprints(task, pre_task, scripts=given)


@pytest.mark.parametrize("task", PARTS.values(), ids=PARTS)
def test_a_class_of_the_script_is_recorded_alike_in_every_process(
    code, monkeypatch, task
):
    """A class says only the name of its module, `__main__`, which in a worker
    is the launcher's: its entry was missing from the cells that a worker ran."""
    code.write("mushin_t_tasks.py", "def imported(a, net):\n    return net.build(a)\n")
    head = "from mushin_t_tasks import imported" if "imported" in task else ""

    def taken(name, width):
        """The record of the script's cells, and that of a worker's."""
        code.write(f"{name}.py", CLASSES.format(width=width, task=task, head=head))
        code.forget()
        main = types.ModuleType("__main__")
        path = code.root / f"{name}.py"
        main.__file__, main.__package__ = str(path), None
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "__main__", main)
            exec(compile(path.read_bytes(), str(path), "exec"), vars(main))
            given = driver_script_entries((main.task, None))
            here = project_fingerprints(main.task, scripts=given)
        return here, in_a_worker(main.task, given, monkeypatch)

    here, there = taken("mushin_t_study", 1)
    assert here == there
    assert "mushin_t_study (script)" in there["code"]
    now = taken("mushin_t_study", 1)
    assert here == now[0] == now[1]
    for edited in taken("mushin_t_study", 2):
        assert changed_project_code(stored(there), edited) == [
            "mushin_t_study (script)"
        ]
    for moved in taken("mushin_t_moved", 1):
        assert changed_project_code(stored(there), moved) == [
            "mushin_t_study (script), now mushin_t_moved (script)"
        ]


MISSED = {
    "bound beside an imported task": "functools.partial(imported, net=Net)",
    "called": "Net()",
    "a method that it inherits": "Heir().train",
    "a class method that it inherits": "Heir.build",
}


@pytest.mark.parametrize("role", ["task", "pre_task"])
@pytest.mark.parametrize("missed", MISSED.values(), ids=MISSED)
def test_a_class_that_an_older_worker_did_not_record_runs_again_once(
    code, monkeypatch, missed, role
):
    """Until mushin 0.23.4 a worker recorded no entry for these, so an edit to
    the class went unnoticed there. The cells that the driver ran have it."""
    code.write(
        "mushin_t_tasks.py",
        "def imported(a, net=None):\n    return net.build(a)\n\n\nclass Base:\n"
        "    def train(self, a):\n        return dict(v=a)\n\n"
        "    @classmethod\n    def build(cls, a):\n        return dict(v=a)\n",
    )
    head = "from mushin_t_tasks import Base, imported\n\n\nclass Heir(Base):\n    pass"
    text = CLASSES.format(width=1, task=missed, head=head)
    code.write("mushin_t_study.py", text)
    path = code.root / "mushin_t_study.py"
    main = types.ModuleType("__main__")
    main.__file__, main.__package__ = str(path), None
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "__main__", main)
        exec(compile(path.read_bytes(), str(path), "exec"), vars(main))
        roots = (main.task, None) if role == "task" else (main.imported, main.task)
        given = driver_script_entries(roots)
    now = in_a_worker(roots[0], given, monkeypatch, roots[1])
    key = "mushin_t_study (script)"
    older = {"python": now["python"], "code": dict(now["code"])}
    assert changed_project_code(older, now) == []
    del older["code"][key]
    assert changed_project_code(older, now) == [
        f"{key}, which the cell's record does not name"
    ]
    assert changed_project_code(stored(now), now) == []


@pytest.mark.parametrize("task", PARTS.values(), ids=PARTS)
def test_a_class_of_a_notebook_is_recorded_alike_in_every_process(
    code, monkeypatch, task
):
    code.write("mushin_t_tasks.py", "def imported(a, net):\n    return net.build(a)\n")
    head = "from mushin_t_tasks import imported"
    records = {}
    for width in (1, 2):
        kernel = Kernel()
        try:
            kernel.run(CLASSES.format(width=width, task=task, head=head))
            root = kernel.ns["task"]
            given = driver_script_entries((root, None))
            here = project_fingerprints(root, scripts=given)
        finally:
            kernel.close()
        assert in_a_worker(root, given, monkeypatch) == here
        records[width] = here
    assert "Net (notebook)" in records[1]["code"]
    assert changed_project_code(stored(records[1]), records[1]) == []


def test_a_record_leaves_what_the_driver_took_as_it_was(code):
    """Every cell of a worker process reads the one copy it got."""
    code.write("mushin_t_lib/tasks.py", TASK.format(bias=0))
    kernel = Kernel()
    try:
        kernel.run("from mushin_t_lib.tasks import helper\n")
        kernel.run("def task(a):\n    return helper(a)\n")
        root = kernel.ns["task"]
        given = driver_script_entries((root, None))
        kept = copy.deepcopy(given)
        records = [project_fingerprints(root, scripts=given) for _ in range(3)]
    finally:
        kernel.close()
    assert given == kept
    assert records[0] == records[1] == records[2]
    assert records[0]["places"]["folders"] == ["mushin_t_lib"]


def as_program(code, monkeypatch, file, package=None):
    """The task of the program ``file``, and what its driver takes of it."""
    code.forget()
    path = code.root / file
    main = types.ModuleType("__main__")
    main.__file__, main.__package__ = str(path), package
    with monkeypatch.context() as patch:
        patch.setitem(sys.modules, "__main__", main)
        exec(compile(path.read_bytes(), str(path), "exec"), vars(main))
        given = driver_script_entries((main.task, None))
        here = project_fingerprints(main.task, scripts=given)
    return main.task, given, here


#: How a program runs under another name than an import has for its file:
#: ``(file, __name__, what its globals hold of an import)``.
PROGRAMS = {
    "no ending": ("mushin_t_study", "__main__", {}),
    "run_path": ("mushin_t_study.py", "<run_path>", {"__spec__": None}),
    "run_path, named": ("mushin_t_study.py", "prog", {"__spec__": None}),
    "from a path": ("mushin_t_study.py", "prog", {"__spec__": "a spec"}),
}


@pytest.mark.parametrize("file, name, held", PROGRAMS.values(), ids=PROGRAMS)
def test_a_program_is_a_script_under_any_name(code, monkeypatch, file, name, held):
    """A program that `runpy.run_path` runs had no entry in the record, and one
    whose file does not end in `.py` had none in a worker, nor what either
    imports: an edit to a helper returned the old results."""
    helped = "from mushin_t_help import K\n\n" + TASK.format(bias=0)

    def taken(file, k):
        """The record of the program's cells, and that of a worker's."""
        code.write("mushin_t_help.py", f"K = {k}\n")
        code.write(file, helped)
        code.forget()
        program = types.ModuleType(name)
        vars(program).update(held, __file__=str(code.root / file))
        with monkeypatch.context() as patch:
            if held != {"__spec__": "a spec"}:  # nothing registers that one
                patch.setitem(sys.modules, name, program)
            exec(compile(helped, program.__file__, "exec"), vars(program))
            given = driver_script_entries((program.task, None))
            here = project_fingerprints(program.task, scripts=given)
        # What cloudpickle sends of a function's globals has no spec.
        vars(program).pop("__spec__", None)
        return here, in_a_worker(program.task, given, monkeypatch)

    here, there = taken(file, 1)
    assert here == there
    assert set(here["code"]) == {"mushin_t_study (script)", "mushin_t_help (file)"}
    edited = taken(file, 2)
    assert edited[0] == edited[1]
    assert changed_project_code(stored(here), edited[0]) == ["mushin_t_help (file)"]
    (code.root / file).unlink()
    renamed = taken(file.replace("study", "exp"), 1)
    says = "mushin_t_study (script), now mushin_t_exp (script)"
    assert changed_project_code(stored(here), renamed[1]) == [says]


@pytest.mark.parametrize("registered", [True, False])
def test_an_imported_module_is_no_script(code, registered):
    """Also once it is out of `sys.modules`, where its file is still found."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    code.forget()
    task = importlib.import_module("mushin_t_tasks").task
    if not registered:
        code.forget()
    assert _definition_kind(task.__globals__) == "file"


@pytest.mark.parametrize(
    "file, text",
    [
        ("study.pyc", b"\xcb\r\r\n\x00\x00"),
        ("study.ipynb", b'{"cells": [], "metadata": {}}'),
        ("study.ipy", b"%matplotlib inline\n"),
        ("gone", None),
    ],
)
def test_a_file_that_is_no_python_source_is_no_script(tmp_path, file, text):
    if text is not None:
        (tmp_path / file).write_bytes(text)
    space = {"__name__": "__main__", "__file__": str(tmp_path / file)}
    assert _definition_kind(space) != "script"


def test_code_that_a_worker_could_not_read_runs_again_where_it_is_read(code):
    """Its place is the same, which said that nothing had changed: an edit
    returned the old results at every later resume."""
    records = []
    for bias in (0, 5):
        code.write("mushin_t_tasks.py", TASK.format(bias=bias))
        code.forget()
        records.append(record_of(importlib.import_module("mushin_t_tasks").task))
    old, new = records
    unread = stored(old)
    del unread["code"]["mushin_t_tasks (file)"]
    says = ["mushin_t_tasks (file), which the cell's record does not name"]
    assert changed_project_code(unread, new) == says
    assert changed_project_code(unread, old) == says  # it cannot tell
    assert changed_project_code(stored(old), unread) == []


def test_a_pre_task_that_its_record_has_no_entry_of_is_an_edit(code):
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    code.write("mushin_t_prep.py", "def prepare(a):\n    pass\n")
    code.forget()
    tasks, prep = map(importlib.import_module, ("mushin_t_tasks", "mushin_t_prep"))
    now = record_of(tasks.task, prep.prepare)
    prior = stored(now)
    del prior["code"]["mushin_t_prep (file)"]
    assert changed_project_code(prior, now) == [
        "mushin_t_prep (file), which the cell's record does not name"
    ]


@pytest.mark.parametrize("init", ["A = 1\n", None])
def test_a_package_that_a_worker_cannot_find_is_no_folder(code, monkeypatch, init):
    """`python -m pkg.run` that changes directory: a worker that starts there does
    not find `pkg`, which is not to say that it has no ``__init__.py``."""
    code.write("mushin_t_out/__init__.py", init or "")
    if init is None:
        (code.root / "mushin_t_out/__init__.py").unlink()
    code.write("mushin_t_out/run.py", TASK.format(bias=0))
    package = "mushin_t_out"
    importlib.import_module(package)
    task, given, here = as_program(code, monkeypatch, "mushin_t_out/run.py", package)
    code.forget()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "path", [p for p in sys.path if p != str(code.root)])
        there = in_a_worker(task, given, monkeypatch)
    assert list(there["code"]) == ["run (script)"]
    assert here["places"] == there["places"]
    assert ("folders" in there["places"]) == (init is None)
    for prior, now in ((here, there), (there, here)):
        assert changed_project_code(stored(prior), now) == []
    # An older record says only that it lacks the package's file, as it would
    # had the script been run alone.
    older = changed_project_code(stored(there, older=True), here)
    missed = ["mushin_t_out (file), which the cell's record does not name"]
    assert older == (missed if init else [])


def test_a_worker_keeps_the_folders_that_its_driver_found(code, monkeypatch):
    """Also where it finds other ones itself."""
    for file in ("mushin_t_out/run.py", "elsewhere/mushin_t_lib/help.py"):
        (code.root / file).parent.mkdir(parents=True)
    text = (
        "from mushin_t_lib.help import K\n\n\ndef task(a):\n    return dict(v=a * K)\n"
    )
    code.write("mushin_t_out/run.py", text)
    (code.root / "elsewhere/mushin_t_lib/help.py").write_text("K = 1\n")
    monkeypatch.syspath_prepend(str(code.root / "elsewhere"))
    importlib.invalidate_caches()
    package = "mushin_t_out"
    task, given, here = as_program(code, monkeypatch, "mushin_t_out/run.py", package)
    code.forget()
    with monkeypatch.context() as patch:
        patch.setattr(sys, "path", [p for p in sys.path if p != str(code.root)])
        there = in_a_worker(task, given, monkeypatch)
    assert here["places"]["folders"] == ["mushin_t_lib", "mushin_t_out"]
    assert there == here


INSTALLED = {
    "mushin_t_app/__init__.py": "",
    "mushin_t_app/wraps.py": "import functools\n\n\ndef twice(f):\n"
    "    @functools.wraps(f)\n    def g(a):\n        return f(a)\n\n    return g\n",
    "mushin_t_app/tasks.py": "from contextlib import contextmanager\n\n"
    "from mushin_t_app.wraps import twice\n\n\n@contextmanager\ndef quiet():\n"
    "    yield\n\n\n@twice\n@quiet()\ndef task(a):\n    return dict(v=a)\n\n\n"
    "def five(a):\n    pass\n\n\ndef seven(a):\n    pass\n",
}


@pytest.fixture
def places_of_app(code, tmp_path, monkeypatch):
    """The module `mushin_t_app.tasks`, installed or from its checkout."""
    import mushin._resume as r

    site, src = tmp_path / "site-packages", tmp_path / "src"
    monkeypatch.setattr(r, "_installed_roots", lambda: {"mushin_t_app": (site,)})
    r._foreign_by_path.cache_clear()
    for root in (site, src):
        for file, text in INSTALLED.items():
            (root / file).parent.mkdir(parents=True, exist_ok=True)
            (root / file).write_text(text)
    clean = list(sys.path)

    def load(where):
        code.forget()
        monkeypatch.setattr(sys, "path", [str(tmp_path / where), *clean])
        importlib.invalidate_caches()
        return importlib.import_module("mushin_t_app.tasks")

    yield load
    r._foreign_by_path.cache_clear()


def test_an_installed_project_is_where_its_checkout_is(places_of_app):
    """Installed code has no entry, so an edit to it goes unnoticed; but the task
    has not moved: the cells of both ran again at every turn."""
    records = [record_of(places_of_app(w).task) for w in ("src", "site-packages")]
    checkout, installed = records
    assert checkout["code"] and not installed["code"]
    assert checkout["places"] == installed["places"]
    # Without the library's decorator, which another version of it can move.
    entries = ["mushin_t_app.wraps (file)", "mushin_t_app.tasks (file)"]
    assert [e for e, _, _ in checkout["places"]["task"]] == entries
    assert changed_project_code(stored(checkout), installed) == []
    # What ran installed cannot be compared with the checkout's files.
    assert changed_project_code(stored(installed), checkout)


def test_an_installed_pre_task_that_is_replaced_is_an_edit(code, places_of_app):
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    app = places_of_app("site-packages")
    sys.path.append(str(code.root))
    importlib.invalidate_caches()
    task = importlib.import_module("mushin_t_tasks").task
    five, seven, none = (record_of(task, p) for p in (app.five, app.seven, None))
    where = "in mushin_t_app.tasks (file)"
    assert changed_project_code(stored(five), seven) == [
        f"pre_task: five {where}, now seven {where}"
    ]
    for prior, now in ((five, none), (none, five)):
        (says,) = changed_project_code(stored(prior), now)
        assert says.startswith("pre_task: mushin_t_app.tasks (file), ")
    # The one that a run without any has is mushin's own.
    from mushin.workflows import MultiRunMetricsWorkflow

    assert record_of(task, MultiRunMetricsWorkflow.pre_task) == none


#: What a `try: import` finds once `mushin_t_slow.py` (K = 1) is gone: a file with
#: code, one without, and a package whose ``__init__.py`` has none.
SWAPS = {
    "a file": ("mushin_t_fast.py", "N = 1\n"),
    "an empty file": ("mushin_t_fast.py", ""),
    "a package": ("mushin_t_fast/__init__.py", ""),
}


@pytest.mark.parametrize("file, holds", SWAPS.values(), ids=SWAPS)
@pytest.mark.parametrize("older", [False, True])
def test_a_file_that_takes_another_s_place_under_a_script_is_an_edit(
    code, file, holds, older
):
    """The script reads the same. A record that says no places is judged alike: it
    took on this run's, and the resume after that said what this one had not."""
    text = "try:\n    import mushin_t_fast\n\n    K = 5\nexcept ImportError:\n"
    text += "    from mushin_t_slow import K\n\n\n"
    code.write("mushin_t_study.py", text + "def task(a):\n    return dict(v=a * K)\n")
    code.write("mushin_t_slow.py", "K = 1\n")
    prior = code.script("mushin_t_study.py")
    (code.root / "mushin_t_slow.py").unlink()
    code.write(file, holds)
    now = code.script("mushin_t_study.py")
    says = ["mushin_t_slow (file), now mushin_t_fast (file)"]
    assert changed_project_code(stored(prior, older), now) == says
    both = stored(prior, older)
    both["code"].update(now["code"])
    assert changed_project_code(both, now) == []
    assert changed_project_code(stored(now, older), prior | both) == []


def test_a_target_in_the_script_has_its_swapped_files_compared(code):
    """Where the task is in a module, as mushin 0.23.4 did."""
    prior = {
        "python": "3.13",
        "code": {
            "mushin_t_tasks (file)": "0",
            "mushin_t_slow (file)": "1",
            "mushin_t_study:Net (script)": "2",
        },
    }
    now = copy.deepcopy(prior)
    now["code"]["mushin_t_fast (file)"] = now["code"].pop("mushin_t_slow (file)")
    now["places"] = {
        "task": [["mushin_t_tasks (file)", "task", None]],
        "_target_": [["mushin_t_study:Net (script)", "Net", None]],
    }
    says = ["mushin_t_slow (file), now mushin_t_fast (file)"]
    for each in (prior, prior | {"places": now["places"]}):
        assert changed_project_code(each, now) == says


@pytest.mark.parametrize("older", [False, True])
def test_two_programs_of_one_task_module_reuse_each_other_s_cells(code, older):
    """Each imports a file of its own for what it does (sets up its logs, or its
    figures), which their records have: the cells ran again at every switch."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    records = []
    for name in ("logs", "figures"):
        code.write(f"mushin_t_{name}.py", "A = 1\n")
        program = f"from mushin_t_tasks import task\nimport mushin_t_{name}\n"
        code.write(f"mushin_t_by_{name}.py", program)
        records.append(code.driver(f"mushin_t_by_{name}.py"))
        assert f"mushin_t_{name} (file)" in records[-1]["code"]
    for prior, now in (records, records[::-1]):
        kept = stored(prior, older)
        for _ in range(2):  # and once the older record has taken places on
            assert changed_project_code(kept, now) == []
            kept = stored(merge_project_records(kept, now))


def test_no_entry_of_cache_dir_is_written_under_an_older_mushins_key():
    """A record of no place at all (an installed task without a `pre_task`) had
    it, so a run that then gained a `pre_task` took the results from before."""
    from mushin.workflows import _TaskRunner

    runner = types.SimpleNamespace(
        cache_dir="cache", cache_ok=True, code_hash="h", code_roots=(1,)
    )
    place = [["mushin_t_prep (file)", "prepare", None]]
    for entries in ({}, {"mushin_t_prep (file)": "0"}):
        plain = {"python": "3.13", "code": entries}
        records = [
            plain,
            {**plain, "places": {}},
            {**plain, "places": {"task": place}},
            {**plain, "places": {"pre_task": place}},
        ]
        written = {_TaskRunner._cache_key(runner, "c", r) for r in records}
        read = {_TaskRunner._cache_key(runner, "c", r, placed=False) for r in records}
        assert len(written) == len(records) and len(read) == 1
        assert written.isdisjoint(read)


@pytest.mark.parametrize("given", [{}, {"<driver modules>": []}])
def test_a_worker_whose_driver_took_no_places_records_none(code, given):
    """Its record failed, or an earlier mushin pickled the runner: a worker's own
    guess would lack the classes of the script, and every cell would run again."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    prior = code.module("mushin_t_tasks")
    task = importlib.import_module("mushin_t_tasks").task
    now = project_fingerprints(task, scripts=given)
    assert "places" not in now
    assert changed_project_code(stored(prior), now) == []
    assert changed_project_code(stored(now), prior) == []
    assert merge_project_records(stored(prior), now)["places"] == prior["places"]
    assert joined_project_records(stored(prior), now)["places"] == prior["places"]
    target = {"net": {"_target_": "mushin_t_tasks.task"}}
    cell = cell_project_record(f"mushin_t_{id(given)}", (task,), (), target, given)
    assert cell["code"] == now["code"] and "places" not in cell


def a_package(code, how, init):
    """The record of a task in `mushin_t_out.mushin_t_in`, whose two folders hold
    the ``__init__.py`` texts ``init`` (None: no such file)."""
    for folder, text in zip(("mushin_t_out", "mushin_t_out/mushin_t_in"), init):
        code.write(f"{folder}/__init__.py", text or "")
        if text is None:
            (code.root / folder / "__init__.py").unlink()
    code.write("mushin_t_out/mushin_t_in/run.py", TASK.format(bias=0))
    package = "mushin_t_out.mushin_t_in"
    if how == "script":
        return code.script("mushin_t_out/mushin_t_in/run.py", package=package)
    if how == "module":
        return code.module(f"{package}.run")
    code.write(
        "mushin_t_tasks.py",
        f"def task(a):\n    from {package}.run import helper\n\n    return helper(a)\n",
    )
    return code.module("mushin_t_tasks")


@pytest.mark.parametrize("folder", [0, 1])
@pytest.mark.parametrize("how", ["script", "module", "a module it imports"])
def test_a_package_that_gains_or_loses_its_init_file_is_an_edit(code, how, folder):
    """An import of what is in the package runs the file."""
    seeds = "import random\n\nrandom.seed(0)\n"
    with_init: list = [None, None]
    with_init[folder] = seeds
    without, now = (a_package(code, how, init) for init in ((None, None), with_init))
    name = ["mushin_t_out (file)", "mushin_t_out.mushin_t_in (file)"][folder]
    assert name in now["code"] and name not in without["code"]
    assert changed_project_code(stored(without), now) == [
        f"{name}, which the cell's record does not name"
    ]
    for older in (False, True):
        assert changed_project_code(stored(now, older=older), without) == [
            f"{name}, which is no longer there"
        ]
    # Which an older record did not say of a folder, until its cell is reused.
    older = stored(without, older=True)
    assert changed_project_code(merge_project_records(older, without), now)


@pytest.mark.parametrize("how", ["script", "module", "a module it imports"])
def test_an_init_file_without_code_is_as_good_as_none(code, how):
    records = [
        a_package(code, how, (text, text)) for text in (None, "", '"""Tasks."""\n')
    ]
    for prior in records:
        for now in records:
            assert changed_project_code(stored(prior), now) == []


def test_a_package_that_a_record_had_no_room_for_did_not_lose_its_file(
    code, monkeypatch
):
    prior = a_package(code, "module", ("A = 1\n", "B = 1\n"))
    monkeypatch.setattr("mushin._resume._FILES_MAX", 1)
    monkeypatch.setattr("mushin._resume._TRUNCATION_WARNED", [True])
    cut = a_package(code, "module", ("A = 1\n", "B = 1\n"))
    assert list(cut["code"]) == ["mushin_t_out.mushin_t_in.run (file)"]
    assert cut["places"].keys() == {"task"}
    assert changed_project_code(stored(prior), cut) == []
    assert changed_project_code(stored(cut), prior) == []


def test_a_folder_that_holds_a_target_gains_an_init_file(code):
    """What a cell's config names is recorded for the cell, with its folders."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    code.write("mushin_t_nets/small.py", "class Net:\n    pass\n")
    config = {"net": {"_target_": "mushin_t_nets.small.Net"}}

    def record(run):
        code.forget()
        task = importlib.import_module("mushin_t_tasks").task
        given = driver_script_entries((task, None))
        return cell_project_record(run, (task,), (None,), config, given)

    prior = record("mushin_t_before")
    assert prior["places"]["folders"] == ["mushin_t_nets"]
    assert changed_project_code(stored(prior), record("mushin_t_again")) == []
    code.write("mushin_t_nets/__init__.py", "import random\n\nrandom.seed(0)\n")
    now = record("mushin_t_after")
    assert "folders" not in now["places"]
    assert changed_project_code(stored(prior), now) == [
        "mushin_t_nets (file), which the cell's record does not name"
    ]
    assert changed_project_code(stored(now), prior) == [
        "mushin_t_nets (file), which is no longer there"
    ]


def test_the_same_file_under_its_name_in_another_folder_is_no_move(code):
    """A place is a name: a project can be somewhere else (another checkout, a
    cluster's copy), and all of it is compared under the names it had."""
    code.write("mushin_t_study.py", TASK.format(bias=0))
    prior = code.script("mushin_t_study.py")
    code.write("mushin_t_lib/mushin_t_study.py", TASK.format(bias=0))
    assert changed(prior, code.script("mushin_t_lib/mushin_t_study.py")) == []
    code.write("mushin_t_lib/mushin_t_study.py", TASK.format(bias=1))
    assert changed(prior, code.script("mushin_t_lib/mushin_t_study.py")) == [
        "mushin_t_study (script)"
    ]


def test_a_damaged_record_is_no_reason_to_stop(code, tmp_path):
    """What it holds in place of a digest names nothing, so the cell runs; and
    a record that is no record is written back as it is."""
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    now = code.module("mushin_t_tasks")
    for value in (["x"], {"x": 1}, None, 3):
        found = changed_project_code({"code": {"old (file)": value}}, now)
        assert found == ["mushin_t_tasks (file), which the cell's record does not name"]
        same = changed_project_code({"code": {"mushin_t_tasks (file)": value}}, now)
        assert "mushin_t_tasks (file)" in same
        # Places that are none are an older record's; a place that is none is
        # another one.
        damaged = {**stored(now), "places": value}
        assert bool(changed_project_code(damaged, now)) == isinstance(value, dict)
        for held in (value, [value], [[value] * 3], [["mushin_t_tasks (file)"]]):
            damaged["places"] = {"task": held, "_target_": held}
            assert changed_project_code(damaged, now)
    for deps in ("garbled", ["x"], 3):
        write_cell_status(
            tmp_path, status="completed", combo={}, attempt=1, code_deps=deps
        )
        assert read_cell_status(tmp_path)["code_deps"] == deps


def test_a_module_only_one_run_imported_is_no_edit(code):
    """The files of a task that did not move are compared as before (#345)."""
    code.write("mushin_t_old.py", TASK.format(bias=0))
    for how in ("module", "script"):
        record = take(code, how, "mushin_t_old.py")
        more = {**record, "code": {**record["code"], "mushin_t_lazy (file)": "0"}}
        assert changed(record, more) == changed(more, record) == []


def test_a_target_in_a_renamed_script_is_an_edit(code, monkeypatch):
    code.write("mushin_t_tasks.py", TASK.format(bias=0))
    code.forget()
    task = importlib.import_module("mushin_t_tasks").task
    runs = iter(range(99))

    def record(script, target="Net", package=None, scale=1):
        """A cell's, whose config names a class of the driver script."""
        main = types.ModuleType("__main__")
        path = code.root / f"{script}.py"
        path.write_text(f"class {target}:\n    scale = {scale}\n")
        main.__file__, main.__package__ = str(path), package
        exec(compile(path.read_bytes(), str(path), "exec"), vars(main))
        with monkeypatch.context() as patch:
            patch.setitem(sys.modules, "__main__", main)
            return cell_project_record(
                f"mushin_t_{next(runs)}",
                (task,),
                (),
                {"net": {"_target_": f"__main__.{target}"}},
            )

    prior = record("mushin_t_run")
    assert "mushin_t_run:Net (script)" in prior["code"]
    assert changed(prior, record("mushin_t_run")) == []
    assert changed(prior, record("mushin_t_run", scale=2)) == [
        "mushin_t_run:Net (script)"
    ]
    for scale in (1, 2):
        assert changed(prior, record("mushin_t_run2", scale=scale)) == [
            "mushin_t_run:Net (script), now mushin_t_run2:Net (script)"
        ]
    dashed = record("mushin_t_run", package="mushin_t_pkg")
    assert changed_project_code(stored(prior), dashed) == [
        "mushin_t_run:Net (script), now mushin_t_pkg.mushin_t_run:Net (script)"
    ]
    # Which an older record did not say of a script, so it is not asked.
    assert changed_project_code(stored(prior, older=True), dashed) == []
    # Another class of the script is no counterpart, and nor is none: a job
    # cannot read the driver's script.
    assert changed(prior, record("mushin_t_run2", target="Head")) == []
    assert changed(prior, code.module("mushin_t_tasks")) == []
    assert changed(code.module("mushin_t_tasks"), prior) == []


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
    prior = code.script("mushin_t_study.py")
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
        prior = project_fingerprints(kernel.ns["task"])
        now = project_fingerprints(kernel.ns["task"])
    finally:
        kernel.close()
    assert sorted(prior["code"]) == ["helper (notebook)", "task (notebook)"]
    assert changed(prior, now) == []
    code.write("mushin_t_tasks.py", source)
    module = code.module("mushin_t_tasks")
    places = ["task (notebook)", "mushin_t_tasks (file)"]
    assert changed(prior, module) == [", now ".join(places)]
    assert changed(module, prior) == [", now ".join(reversed(places))]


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
    """Its cells run again once, and are then reused, until an edit."""
    assert sweep("first.py", 0)[:2] == (["1", "2"], ["-", "-"])
    values, computed, said = sweep("second.py", 0)
    assert (values, computed) == (["1", "2"], ["-", "-"])
    assert "code the task reaches (first (script), now second (script))" in said
    assert sweep("second.py", 0)[:2] == (["1", "2"], [])
    values, computed, said = sweep("second.py", 10)
    assert (values, computed) == (["11", "12"], ["-", "-"])
    assert "code the task reaches (second (script))" in said


def test_a_sweep_that_an_older_mushin_recorded(tmp_path, sweep):
    """Its cells are reused without a word, and then seen to move. So is where
    they are defined, which the older record does not say."""
    assert sweep("first.py", 0)[1] == ["-", "-"]
    records = list((tmp_path / "wd").rglob("mushin_cell_status.json"))
    assert len(records) == 2
    for path in records:
        status = json.loads(path.read_text())
        places = {"task": [["first (script)", "study", None]]}
        assert status["code_deps"].pop("places") == places
        path.write_text(json.dumps(status))
    values, computed, said = sweep("first.py", 0)
    assert (values, computed) == (["1", "2"], [])
    assert "resume:" not in said
    for path in records:
        status = json.loads(path.read_text())
        assert status["code_deps"]["places"] == places
    assert sweep("second.py", 0)[1] == ["-", "-"]


def test_a_checkpoint_after_the_script_got_a_new_name(sweep):
    """It is handed on while the script has its name and code."""
    sweep("first.py", 0, fails=True)
    _, handed, said = sweep("second.py", 0, fails=True)
    assert handed == ["-", "-"]
    assert "(first (script), now second (script)) changed since an earlier run" in said
    assert sweep("second.py", 0, fails=True)[1] == ["0", "0"]
    values, handed, said = sweep("second.py", 10)
    assert (values, handed) == (["11", "12"], ["-", "-"])
    assert "second (script)" in said


def test_a_launcher_change_moves_no_class_of_the_script(tmp_path):
    """Cells of a task from another file that holds one, resumed in the driver
    and in worker processes: each is handed the checkpoint that the other left,
    and a finished one is reused."""
    steps = """
        import sys
        from pathlib import Path


        def study(a, net, mushin_resume):
            found = mushin_resume.last_ckpt
            with open("calls.txt", "a") as f:
                f.write(f"{found.read_text() if found else '-'} ")
            Path("last.ckpt").write_text(sys.argv[1])
            if sys.argv[1] != "last":
                raise RuntimeError("this cell fails")
            return dict(v=a * net.width)
        """
    study = """
        import functools
        import sys

        import mushin
        from mushin.workflows import MultiRunMetricsWorkflow
        from steps import study


        class Net:
            width = 3


        class Study(MultiRunMetricsWorkflow):
            task = staticmethod(functools.partial(study, net=Net))


        if __name__ == "__main__":
            run = Study()
            run.run(
                a=mushin.multirun([1, 2]),
                working_dir="wd",
                resume=True,
                on_error="nan",
                launcher=sys.argv[2] if len(sys.argv) > 2 else None,
            )
            found = run.to_xarray()
            print("VALUES", *(found.v.values if "v" in found else []))
        """
    (tmp_path / "steps.py").write_text(textwrap.dedent(steps))
    (tmp_path / "study.py").write_text(textwrap.dedent(study))
    path = os.pathsep.join([str(tmp_path), *filter(None, sys.path)])

    def sweep(*args):
        for calls in tmp_path.rglob("calls.txt"):
            calls.unlink()
        done = subprocess.run(
            [sys.executable, "study.py", *args],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert done.returncode == 0, done.stderr
        handed = [c.read_text().split() for c in tmp_path.rglob("calls.txt")]
        return done.stdout.rpartition("VALUES")[2].split(), sum(handed, [])

    assert sweep("one") == ([], ["-", "-"])
    assert sweep("two", "joblib") == ([], ["one", "one"])
    assert sweep("three") == ([], ["two", "two"])
    assert sweep("last", "joblib") == (["3", "6"], ["three", "three"])
    for launcher in ([], ["joblib"]):
        assert sweep("last", *launcher) == (["3", "6"], [])


def test_cache_dir_after_the_script_got_a_new_name(tmp_path, sweep):
    """An entry's key holds the names of the files, so under a new name the
    cells are computed again. And what a file keeps of where the task is
    defined is a name, not a path, which another machine has elsewhere."""
    cache = {"cache_dir": str(tmp_path / "cache")}
    assert sweep("first.py", 0, **cache)[1] == ["-", "-"]
    assert sweep("first.py", 0, **cache, working_dir=str(tmp_path / "2"))[1] == []
    again = sweep("second.py", 0, **cache, working_dir=str(tmp_path / "3"))
    assert again[:2] == (["1", "2"], ["-", "-"])
    written = [p for p in tmp_path.rglob("*.json") if p.is_file()]
    assert any("cache" in p.parts for p in written)
    places = []
    for path in written:
        status = json.loads(path.read_text())
        if path.name == "mushin_cell_status.json":
            assert set(status["code_deps"]) == {"python", "code", "places"}
            places += status["code_deps"]["places"].values()
    first, second = ([[f"{n} (script)", "study", None]] for n in ("first", "second"))
    assert len(places) == 6 and all(p in (first, second) for p in places)


def test_cache_dir_tells_which_file_the_task_is_from(tmp_path):
    """Two files that import each other are in the record of a task from either,
    so the files' digests are the same. An entry from before the places were in its
    key is found again, but not by a resume that has just seen the task move."""
    for name, other, scale in (("one", "two", 1), ("two", "one", 5)):
        text = f"import {other}\n\nSCALE = {scale}\n\n\ndef task(x):\n"
        text += "    with open('ran.txt', 'w'):\n        return dict(score=x * SCALE)\n"
        (tmp_path / f"{name}.py").write_text(text)
    study = """
        import importlib
        import sys

        import mushin
        from mushin.workflows import MultiRunMetricsWorkflow


        class Study(MultiRunMetricsWorkflow):
            task = staticmethod(importlib.import_module(sys.argv[1]).task)


        if __name__ == "__main__":
            run = Study()
            run.run(
                x=mushin.multirun([1, 2]),
                working_dir=sys.argv[2],
                resume=True,
                cache_dir="cache",
            )
            print("VALUES", *run.to_xarray().score.values)
        """
    (tmp_path / "study.py").write_text(textwrap.dedent(study))
    path = os.pathsep.join([str(tmp_path), *filter(None, sys.path)])

    def sweep(name, folder):
        for ran in tmp_path.rglob("ran.txt"):
            ran.unlink()
        done = subprocess.run(
            [sys.executable, "study.py", name, folder],
            cwd=tmp_path,
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONPATH": path, "PYTHONDONTWRITEBYTECODE": "1"},
        )
        assert done.returncode == 0, done.stderr
        values = done.stdout.rpartition("VALUES")[2].split()
        return values, len(list(tmp_path.rglob("ran.txt")))

    def entries():
        return {p.name for p in (tmp_path / "cache").iterdir()}

    assert sweep("one", "first") == (["1", "2"], 2)
    statuses = [
        json.loads(p.read_text())
        for p in (tmp_path / "first").rglob("mushin_cell_status.json")
    ]
    ones = entries()
    assert len(statuses) == len(ones) == 2
    assert sweep("two", "first") == (["5", "10"], 2)
    assert len(entries()) == 4
    assert sweep("one", "second") == (["1", "2"], 0)
    assert sweep("two", "second") == (["5", "10"], 0)

    # As mushin 0.23.4 left the directory: the entries of `one` alone, by the
    # fingerprints without the places.
    for name in entries() - ones:
        shutil.rmtree(tmp_path / "cache" / name)
    renamed = set()
    for status in statuses:
        key = f"{status['config_hash']}:{status['code_hash']}:"
        key += json.dumps(status["code_deps"]["code"], sort_keys=True)
        places = json.dumps(status["code_deps"]["places"], sort_keys=True)
        was, older = (
            hashlib.sha256(k.encode()).hexdigest()[:32]
            for k in (f"{key}:places:{places}", key)
        )
        (tmp_path / "cache" / was).rename(tmp_path / "cache" / older)
        renamed.add(older)
    assert sweep("one", "third") == (["1", "2"], 0)
    assert entries() == renamed
    assert sweep("two", "third") == (["5", "10"], 2)
    assert entries() > renamed and len(entries()) == 4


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
