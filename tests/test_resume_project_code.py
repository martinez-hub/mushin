# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""resume=True and cache_dir= notice edits to the project code a task can run.

The task's own source was fingerprinted before; a helper it calls, or a
constant in its module, was not, so a resume after editing one returned the
stale result. Each cell now records the project files its task's module
imports, directly or through other project files, by their syntax trees (a
driver script by the code that is not its run block), and a resume re-runs a
cell whose files changed.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import json
import os
import pathlib
import subprocess
import sys
import textwrap
import types
import warnings

import pytest

from _modules_written import _new_modules_are_found  # noqa: F401 - autouse fixture
from mushin import multirun
from mushin._resume import (
    STATUS_FILE,
    changed_project_code,
    code_fingerprint,
    project_fingerprints,
)

HELPERS = "mushin_t_helpers"
EXP = "mushin_t_exp"
PY = f"{sys.version_info[0]}.{sys.version_info[1]}"


def _write(root, scale: int = 10, offset: int = 0, comment: str = ""):
    (root / f"{HELPERS}.py").write_text(
        textwrap.dedent(f"""
            SCALE = {scale}
            {comment}

            def scale(x):
                return float(x) * SCALE
            """)
    )
    (root / f"{EXP}.py").write_text(
        textwrap.dedent(f"""
            import {HELPERS} as helpers
            from mushin.workflows import MultiRunMetricsWorkflow

            OFFSET = {offset}


            class W(MultiRunMetricsWorkflow):
                @staticmethod
                def task(a):
                    return dict(v=helpers.scale(a) + OFFSET)
            """)
    )


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A two-module project on sys.path: a task module and the helper it calls.
    Yields the project root and the imported task module; ``_reload()`` picks
    up an edit the way a fresh process would."""
    root = tmp_path / "proj"
    root.mkdir()
    _write(root)
    # No .pyc: an edit that keeps a file's size within the same second would
    # otherwise pass Python's staleness check and reload the old bytecode.
    monkeypatch.setattr(sys, "dont_write_bytecode", True)
    monkeypatch.syspath_prepend(str(root))
    for name in (EXP, HELPERS):
        sys.modules.pop(name, None)
    exp = importlib.import_module(EXP)
    yield root, exp
    for name in (EXP, HELPERS):
        sys.modules.pop(name, None)


def _reload(exp):
    importlib.reload(sys.modules[HELPERS])
    return importlib.reload(exp)


def _code(fn, *more):
    record = project_fingerprints(fn, *more)
    assert record is not None and record["python"] == PY
    return record["code"]


def _resume(exp, wd, **kwargs):
    wf = exp.W()
    wf.run(a=multirun([1, 2]), working_dir=wd, resume=True, **kwargs)
    return wf.to_xarray()


def _module(root, name, src):
    (root / f"{name}.py").write_text(textwrap.dedent(src))
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def _changed(before, fn, **kwargs):
    return changed_project_code(before, project_fingerprints(fn, **kwargs))


# --- what the record covers -----------------------------------------------


def test_the_record_has_the_task_module_and_the_project_files_it_imports(project):
    _, exp = project
    code = _code(exp.W.task)
    assert set(code) == {f"{EXP} (file)", f"{HELPERS} (file)"}


#: Edits the reviews found an object walk missing, each a common pattern: the
#: record must change. ``{v}`` is replaced by the before and after values.
EDITS = {
    "a module-level instance of a project class": (
        "import dataclasses\n\n\n@dataclasses.dataclass(frozen=True)\nclass S:\n    k: int = {v}\n\n\nSETTINGS = S()\n\n\ndef task(a):\n    return a * SETTINGS.k\n",
        2,
        20,
    ),
    "a constant computed from another": (
        "BASE = {v}\nSCALE = BASE * 10\n\n\ndef task(a):\n    return a * SCALE\n",
        2,
        20,
    ),
    "a call moved across a try": (
        "{v}\n\n\ndef task(a):\n    return f()\n",
        "def f():\n    try:\n        a()\n        b()\n    except ValueError:\n        return 2\n    return 3",
        "def f():\n    a()\n    try:\n        b()\n    except ValueError:\n        return 2\n    return 3",
    ),
    "a positional-only signature": (
        "{v}\n    return x\n\n\ndef task(a):\n    return helper(a)\n",
        "def helper(x):",
        "def helper(x, /):",
    ),
    "a cached method": (
        "import functools\n\n\nclass Sc:\n    @functools.cache\n    def scale(self, x):\n        return x * {v}\n\n\ndef task(a):\n    return Sc().scale(a)\n",
        2,
        20,
    ),
    "a method behind an installed decorator": (
        "import contextlib\n\n\n@contextlib.contextmanager\ndef quiet():\n    yield\n\n\nclass Sc:\n    @quiet()\n    def score(self, x):\n        return x * {v}\n\n\ndef task(a):\n    return Sc().score(a)\n",
        2,
        3,
    ),
    "a metaclass": (
        "class Meta(type):\n    def __call__(cls, x):\n        return x * {v}\n\n\nclass Model(metaclass=Meta):\n    pass\n\n\ndef task(a):\n    return Model(a)\n",
        2,
        20,
    ),
    "a callback bound in a partial": (
        "import functools\n\n\ndef transform(x):\n    return x * {v}\n\n\ndef apply(x, transform):\n    return transform(x)\n\n\nscale = functools.partial(apply, transform=transform)\n\n\ndef task(a):\n    return scale(a)\n",
        2,
        20,
    ),
    "a cached function in a registry": (
        "import functools\n\n\ndef transform(x):\n    return x * {v}\n\n\nCALLBACKS = [functools.cache(transform)]\n\n\ndef task(a):\n    return CALLBACKS[0](a)\n",
        2,
        20,
    ),
    "a registry filled by a decorator": (
        "REGISTRY = {{}}\n\n\ndef register(name):\n    def deco(cls):\n        REGISTRY[name] = cls\n        return cls\n\n    return deco\n\n\n@register('cnn')\nclass CNN:\n    def forward(self, x):\n        return x * {v}\n\n\ndef task(a):\n    return REGISTRY['cnn']().forward(a)\n",
        2,
        3,
    ),
    "a singleton's method": (
        "class Scorer:\n    def score(self, x):\n        return x * {v}\n\n\nSCORER = Scorer()\n\n\ndef task(a):\n    return SCORER.score(a)\n",
        2,
        3,
    ),
    "a class defined inside a try": (
        "try:\n\n    class Settings:\n        LR = {v}\nexcept Exception:\n    pass\n\n\ndef task(a):\n    return a * Settings.LR\n",
        0.1,
        0.9,
    ),
    "a list literal": (
        "LAYERS = [{v}, 128]\n\n\ndef task(a):\n    return a * LAYERS[0]\n",
        64,
        256,
    ),
    "a default argument": (
        "def helper(x, k={v}):\n    return x * k\n\n\ndef task(a):\n    return helper(a)\n",
        2,
        3,
    ),
    # Docstrings are stripped in these bodies too; the code in them is not.
    "code in an except block": (
        "try:\n    import mushin_no_such_module\nexcept ImportError:\n\n"
        "    def helper(x):\n        return x * {v}\n\n\ndef task(a):\n    return helper(a)\n",
        2,
        3,
    ),
    "code in a match case": (
        "match 1:\n    case 1:\n\n        def helper(x):\n            return x * {v}\n\n\n"
        "def task(a):\n    return helper(a)\n",
        2,
        3,
    ),
    # A project file is hashed as it is, strings included: `EOS_TOKEN = "</s>"`
    # is a tokenizer setting, not a secret to leave out.
    "a setting named like a secret": (
        "EOS_TOKEN = {v!r}\n\n\ndef task(a):\n    return a\n",
        "</s>",
        "<|endoftext|>",
    ),
    # A value that starts like a token (`hf_`) is a setting all the same.
    "a setting shaped like a token prefix": (
        "MODEL = {v!r}\n\n\ndef task(a):\n    return a\n",
        "hf_tiny_random_gpt2_model",
        "hf_tiny_random_llama_model",
    ),
}

#: Not edits: the record must stay as it was.
NOT_EDITS = {
    "a comment": (
        "def helper(x):\n    return x{v}\n\n\ndef task(a):\n    return helper(a)\n",
        "",
        "  # a note",
    ),
    "a docstring": (
        "def helper(x):\n    {v}\n    return x\n\n\ndef task(a):\n    return helper(a)\n",
        '"""Old."""',
        '"""New."""',
    ),
    # Docstrings at any depth: inside an except block (an optional
    # dependency's fallback) and a match case too.
    "a docstring in an except block": (
        "try:\n    import mushin_no_such_module\nexcept ImportError:\n\n"
        "    def helper(x):\n        {v}\n        return x\n\n\n"
        "def task(a):\n    return helper(a)\n",
        '"""Old."""',
        '"""New."""',
    ),
    "a docstring in a match case": (
        "match 1:\n    case 1:\n\n        def helper(x):\n            {v}\n"
        "            return x\n\n\ndef task(a):\n    return helper(a)\n",
        '"""Old."""',
        '"""New."""',
    ),
    "formatting": (
        "def helper(x, y):\n    return {v}\n\n\ndef task(a):\n    return helper(a, a)\n",
        "max(x, y)",
        "max(\n        x,\n        y,\n    )",
    ),
    "a value computed on import": (
        "import os\nimport time\n\nSTAMP = time.time_ns()\nDEVICE = 'cuda' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu'\n\n\ndef helper(x, stamp=time.time_ns()):\n    return x\n\n\ndef task(a):\n    return helper(a)\n# {v}\n",
        "",
        "",
    ),
    "the main block": (
        "def task(a):\n    return a\n\n\nif __name__ == '__main__':\n    print({v})\n",
        1,
        2,
    ),
}


def _train_for_partials(a, layers=None, fn=None):
    """A module-level task for the partial-task tests: its name identifies
    it, as a real task's does."""
    return a


def _edited(root, name, src, before, after):
    """The record of ``src`` with ``{v}`` as ``before``, then as ``after``,
    each loaded as a fresh process would."""
    records = []
    for v in (before, after):
        mod = _module(root, name, src.format(v=v))
        records.append(project_fingerprints(mod.task))
    sys.modules.pop(name, None)
    return changed_project_code(*records)


@pytest.mark.parametrize("case", sorted(EDITS))
def test_an_edit_to_project_code_is_seen(project, case):
    root, _ = project
    assert _edited(root, "mushin_t_edit", *EDITS[case]) == ["mushin_t_edit (file)"]


@pytest.mark.parametrize("case", sorted(NOT_EDITS))
def test_what_is_not_code_is_not_an_edit(project, case):
    root, _ = project
    assert _edited(root, "mushin_t_noedit", *NOT_EDITS[case]) == []


def test_imports_inside_functions_are_followed_at_any_depth(project):
    """A helper imported inside the task, and the constant it imports from a
    third file: both files are in the record, whether or not they are loaded."""
    root, _ = project
    (root / "mushin_t_deep2.py").write_text("SCALE = 2\n")
    (root / "mushin_t_deep1.py").write_text(
        "from mushin_t_deep2 import SCALE\n\n\ndef scale(x):\n    return x * SCALE\n"
    )
    mod = _module(
        root,
        "mushin_t_deep0",
        "def task(a):\n    from mushin_t_deep1 import scale\n\n    return scale(a)\n",
    )
    try:
        code = project_fingerprints(mod.task)["code"]
        assert {"mushin_t_deep1 (file)", "mushin_t_deep2 (file)"} <= set(code)
        assert "mushin_t_deep1" not in sys.modules  # nothing was imported
    finally:
        for n in ("mushin_t_deep0", "mushin_t_deep1", "mushin_t_deep2"):
            sys.modules.pop(n, None)


def test_a_module_imported_only_by_a_main_block_is_not_followed(project):
    root, _ = project
    (root / "mushin_t_plot.py").write_text("def plot():\n    pass\n")
    mod = _module(
        root,
        "mushin_t_mainonly",
        "def task(a):\n    return a\n\n\nif __name__ == '__main__':\n    import mushin_t_plot\n",
    )
    try:
        assert "mushin_t_plot (file)" not in project_fingerprints(mod.task)["code"]
    finally:
        sys.modules.pop("mushin_t_mainonly", None)


def test_the_record_is_the_same_in_every_process(tmp_path):
    """Nothing in the record depends on the process: string hashing, the
    clock, the environment."""
    (tmp_path / "mushin_t_seeded.py").write_text(
        textwrap.dedent("""
            import time

            NAMES = frozenset({"alpha", "beta", "gamma", "delta"})
            STAMP = time.time_ns()


            def task(a):
                return dict(v=float(a in {"x", "y", "z", "w", "q"} or a in NAMES))
            """)
    )
    probe = (
        "import json, sys; sys.path.insert(0, sys.argv[1]); "
        "import mushin_t_seeded as m; from mushin._resume import project_fingerprints; "
        "print(json.dumps(project_fingerprints(m.task)))"
    )
    outs = {
        subprocess.run(
            [sys.executable, "-c", probe, str(tmp_path)],
            capture_output=True,
            text=True,
            check=True,
            env={
                **os.environ,
                "PYTHONHASHSEED": seed,
                "PYTHONDONTWRITEBYTECODE": "1",
                "CUDA_VISIBLE_DEVICES": seed,
            },
        ).stdout
        for seed in ("0", "1", "2", "3")
    }
    assert len(outs) == 1, outs


def test_a_notebook_task_records_the_project_modules_it_uses(project):
    """A task defined where there is no file: the project modules its
    namespace uses are in the record; its own cells are not compared."""
    nb = types.ModuleType("mushin_t_notebook")  # a kernel's __main__ has no file
    sys.modules[nb.__name__] = nb
    try:
        exec(
            f"import {HELPERS} as helpers\n\n\ndef task(a):\n    return helpers.scale(a)\n",
            nb.__dict__,
        )
        assert f"{HELPERS} (file)" in project_fingerprints(nb.task)["code"]
    finally:
        sys.modules.pop(nb.__name__, None)


# --- what is foreign ----------------------------------------------------------


def test_the_standard_library_mushin_and_installed_packages_are_foreign():
    from mushin._resume import _foreign_roots, _is_foreign_module

    assert _is_foreign_module("json")
    assert _is_foreign_module("numpy")
    assert _is_foreign_module("mushin.workflows")
    # The bare prefix is never a root: on Windows site.getsitepackages() lists
    # it, and a project kept under it would otherwise go unguarded.
    assert pathlib.Path(sys.prefix).resolve() not in _foreign_roots()


def test_an_installed_but_editable_distribution_is_the_project(monkeypatch):
    """A non-editable distribution on PYTHONPATH (a cluster's module load) is
    an installed package; an editable install is the project itself."""
    import mushin._resume as r

    monkeypatch.setattr(
        r, "_installed_roots", lambda: {"clusterlib": (pathlib.Path("/x"),)}
    )
    r._foreign_by_path.cache_clear()
    try:
        assert r._is_foreign_module("clusterlib.ops")
        assert not r._is_foreign_module("mylab_project.models")
    finally:
        r._foreign_by_path.cache_clear()


def test_a_legacy_develop_install_is_the_project(tmp_path, monkeypatch):
    """`setup.py develop` leaves an .egg-info in the project's own tree; its
    package must not be taken for an installed one."""
    import importlib.metadata as md

    import mushin._resume as r

    tree = tmp_path / "checkout"
    (tree / "devpkg").mkdir(parents=True)
    (tree / "devpkg" / "__init__.py").write_text("")
    egg = tree / "devpkg.egg-info"
    egg.mkdir()
    (egg / "PKG-INFO").write_text(
        "Metadata-Version: 2.1\nName: devpkg\nVersion: 0.0.1\n"
    )
    (egg / "top_level.txt").write_text("devpkg\n")
    site = tmp_path / "site-packages"
    (site / "wheelpkg").mkdir(parents=True)
    dist_info = site / "wheelpkg-1.0.dist-info"
    dist_info.mkdir()
    (dist_info / "METADATA").write_text(
        "Metadata-Version: 2.1\nName: wheelpkg\nVersion: 1.0\n"
    )
    (dist_info / "top_level.txt").write_text("wheelpkg\n")
    dists = [md.PathDistribution(egg), md.PathDistribution(dist_info)]
    monkeypatch.setattr(md, "distributions", lambda: iter(dists))
    r._installed_roots.cache_clear()
    try:
        roots = r._installed_roots()
        assert "devpkg" not in roots
        assert roots["wheelpkg"] == (site.resolve(),)
    finally:
        r._installed_roots.cache_clear()
        r._foreign_by_path.cache_clear()


def test_a_project_file_is_the_project_even_if_an_installed_name_matches(
    project, monkeypatch
):
    """A checkout's `utils` next to an installed wheel that ships a top-level
    `utils`: the loaded module's file decides."""
    import mushin._resume as r

    root, exp = project
    elsewhere = root.parent / "site"
    elsewhere.mkdir()
    monkeypatch.setattr(
        r, "_installed_roots", lambda: {EXP: (elsewhere.resolve(),), "numpy": ()}
    )
    r._foreign_by_path.cache_clear()
    try:
        assert not r._is_foreign_module(EXP)  # its file is in the project
        monkeypatch.setattr(r, "_installed_roots", lambda: {EXP: (root.resolve(),)})
        r._foreign_by_path.cache_clear()
        assert r._is_foreign_module(EXP)  # its file is inside the install dir
    finally:
        r._foreign_by_path.cache_clear()


def test_a_project_module_seen_before_import_is_judged_again_after(
    project, monkeypatch
):
    """A module not yet imported is decided by name each time; once imported,
    its file decides, so a checkout's `utils` next to an installed `utils` is
    seen as the project's after it loads."""
    import mushin._resume as r

    root, exp = project
    monkeypatch.setattr(
        r,
        "_installed_roots",
        lambda: {"mushin_t_late": ((root.parent / "elsewhere").resolve(),)},
    )
    r._foreign_by_path.cache_clear()
    try:
        assert r._is_foreign_module("mushin_t_late")  # not imported: by name
        (root / "mushin_t_late.py").write_text("X = 1\n")
        importlib.import_module("mushin_t_late")
        assert not r._is_foreign_module("mushin_t_late")  # now by its file
    finally:
        sys.modules.pop("mushin_t_late", None)
        r._foreign_by_path.cache_clear()


def test_a_lazily_imported_module_named_like_an_installed_one_is_found(
    project, monkeypatch
):
    """A body import of the checkout's module while an installed distribution
    also provides that name: the file decides, before and after the import."""
    import mushin._resume as r

    root, _ = project
    (root / "mushin_t_utils2.py").write_text("def helper(x):\n    return x\n")
    monkeypatch.setattr(
        r,
        "_installed_roots",
        lambda: {"mushin_t_utils2": ((root.parent / "elsewhere").resolve(),)},
    )
    r._foreign_by_path.cache_clear()
    mod = _module(
        root,
        "mushin_t_lazyutil",
        "def task(a):\n    from mushin_t_utils2 import helper\n\n    return dict(v=helper(a))\n",
    )
    try:
        assert "mushin_t_utils2 (file)" in project_fingerprints(mod.task)["code"]
    finally:
        for n in ("mushin_t_utils2", "mushin_t_lazyutil"):
            sys.modules.pop(n, None)
        r._foreign_by_path.cache_clear()


def test_changed_project_code_compares_the_keys_both_records_have():
    a = {"python": "3.11", "code": {"m:f": "1", "only_a": "1"}}
    assert changed_project_code(a, {"python": "3.11", "code": {"m:f": "2"}}) == ["m:f"]
    assert changed_project_code(a, {"python": "3.11", "code": {"other": "2"}}) == []
    # File digests read alike on every supported Python, so an edit made
    # around an interpreter upgrade is still seen.
    f = {"python": "3.11", "code": {"m (file)": "1"}}
    assert changed_project_code(f, {"python": "3.12", "code": {"m (file)": "2"}}) == [
        "m (file)"
    ]
    assert changed_project_code(None, a) is None  # a sidecar from before the field
    assert changed_project_code(a, None) is None  # not fingerprinted this run


# --- resume -----------------------------------------------------------------


def test_resume_reruns_when_a_helper_changes_and_names_it(project):
    root, exp = project
    wd = str(root / "sweep")
    exp.W().run(a=multirun([1, 2]), working_dir=wd)
    _write(root, scale=100)
    exp = _reload(exp)
    with pytest.warns(
        UserWarning, match=rf"code the task reaches \({HELPERS} \(file\)\)"
    ) as rec:
        ds = _resume(exp, wd)
    assert float(ds["v"].sel(a=2)) == 200.0  # the edited helper ran
    msgs = [str(w.message) for w in rec if "fingerprint mismatch" in str(w.message)]
    assert msgs and all("task code" not in m for m in msgs)  # only the helper moved


def test_resume_reruns_when_a_constant_in_the_task_module_changes(project):
    root, exp = project
    wd = str(root / "sweep")
    exp.W().run(a=multirun([1, 2]), working_dir=wd)
    _write(root, offset=1)  # the task body is unchanged, its module is not
    exp = _reload(exp)
    with pytest.warns(UserWarning, match=rf"code the task reaches \({EXP} \(file\)\)"):
        ds = _resume(exp, wd)
    assert float(ds["v"].sel(a=2)) == 21.0


def test_resume_reuses_when_project_code_is_unchanged(project):
    root, exp = project
    wd = str(root / "sweep")
    exp.W().run(a=multirun([1, 2]), working_dir=wd)
    _write(root, comment="# only a comment")
    exp = _reload(exp)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any resume warning fails
        ds = _resume(exp, wd)
    assert float(ds["v"].sel(a=2)) == 20.0


def test_an_edit_this_process_has_not_loaded_warns(project):
    """The file was edited but the process still runs the old code. The record
    is the file as it is (under %autoreload, the new code does run), and a
    warning says to reload or restart: this process cannot tell which code
    runs."""
    from mushin._resume import _file_entry

    root, exp = project
    wd = root / "sweep"
    exp.W().run(a=multirun([1, 2]), working_dir=str(wd))
    _write(root, scale=100)  # on disk only
    on_disk = _file_entry(HELPERS)[1]
    with pytest.warns(UserWarning, match="changed on disk after this process"):
        _resume(exp, str(wd))
    for status in wd.rglob(STATUS_FILE):
        code = json.loads(status.read_text())["code_deps"]["code"]
        assert code[f"{HELPERS} (file)"] == on_disk


def test_a_script_edited_while_it_runs_warns(tmp_path):
    """The driver keeps running the script it loaded: a later record after the
    file changed warns. A script run again (new functions, as IPython's %run
    makes) is a new load and does not."""
    from mushin._resume import _script_entry

    path = tmp_path / "mushin_t_live.py"
    src = "OFFSET = {v}\n\n\ndef task(a):\n    return a + OFFSET\n"
    ns = _script_ns(path, src.format(v=0))
    _script_entry(str(path), ns, {"task"}, (ns["task"],))
    path.write_text(src.format(v=5))  # edited while the sweep runs
    with pytest.warns(UserWarning, match="changed on disk after this process"):
        _script_entry(str(path), ns, {"task"}, (ns["task"],))
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), ns)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _script_entry(str(path), ns, {"task"}, (ns["task"],))


def test_a_stale_script_under_warnings_as_errors_is_logged(tmp_path, caplog):
    """Under a filter that turns the notice into an error (PYTHONWARNINGS=error,
    which workers inherit) the record is still taken, and the notice reaches
    the `mushin` log: the user who asked for the strictest handling still
    hears that an edit may go unnoticed."""
    import logging

    from mushin._resume import _script_entry

    path = tmp_path / "mushin_t_live_strict.py"
    src = "OFFSET = {v}\n\n\ndef task(a):\n    return a + OFFSET\n"
    ns = _script_ns(path, src.format(v=0))
    _script_entry(str(path), ns, {"task"}, (ns["task"],))
    path.write_text(src.format(v=5))  # edited while the sweep runs
    caplog.set_level(logging.WARNING, logger="mushin")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _script_entry(str(path), ns, {"task"}, (ns["task"],))
    logged = [r.getMessage() for r in caplog.records if r.name == "mushin"]
    assert any("changed on disk after this process" in m for m in logged)


def test_a_comment_or_docstring_edited_after_import_is_not_stale(project):
    """Only an edit to code makes a loaded module stale: a comment line added
    above its functions, or a docstring reworded, leaves its digest as it was."""
    root, exp = project
    before = _code(exp.W.task)[f"{HELPERS} (file)"]
    helpers = root / f"{HELPERS}.py"
    helpers.write_text("# a new first line\n" + helpers.read_text())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        after = _code(exp.W.task)[f"{HELPERS} (file)"]
    assert after == before


def test_resume_reuses_legacy_sidecars_without_project_code(project):
    """A sweep recorded before the field cannot be checked, which is not a
    reason to re-run: it resumes like one whose code did not change."""
    root, exp = project
    wd = root / "sweep"
    exp.W().run(a=multirun([1, 2]), working_dir=str(wd))
    for status in wd.rglob(STATUS_FILE):
        d = json.loads(status.read_text())
        d.pop("code_deps")
        status.write_text(json.dumps(d))
    _write(root, scale=100)
    exp = _reload(exp)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        ds = _resume(exp, str(wd))
    assert float(ds["v"].sel(a=2)) == 20.0  # reused, as before the field


def test_a_reused_cell_keeps_its_record_when_this_run_has_none(project, monkeypatch):
    """When the project code cannot be fingerprinted this run, a reused cell's
    sidecar keeps the record it had, so the next resume still compares."""
    import mushin._resume as r

    root, exp = project
    wd = root / "sweep"
    exp.W().run(a=multirun([1, 2]), working_dir=str(wd))
    recorded = project_fingerprints(exp.W.task)
    monkeypatch.setattr(r, "project_fingerprints", lambda *a, **k: None)
    _resume(exp, str(wd))
    for status in wd.rglob(STATUS_FILE):
        assert json.loads(status.read_text())["code_deps"] == recorded


def test_the_task_body_hash_is_the_text_hash_main_recorded(project):
    """code_fingerprint is unchanged, so sweeps and cache entries recorded
    before this change keep their keys."""
    import inspect

    _, exp = project
    src = inspect.getsource(exp.W.task)
    assert code_fingerprint(exp.W.task) == hashlib.sha256(src.encode()).hexdigest()[:16]


def test_a_record_that_cannot_be_taken_warns_once(project, monkeypatch):
    import mushin._resume as r

    _, exp = project

    def boom(*a, **k):
        raise RuntimeError("an exotic object")

    monkeypatch.setattr(r, "_root_entries", boom)
    monkeypatch.setattr(r, "_FAILURE_WARNED", [])
    with pytest.warns(UserWarning, match="could not be fingerprinted"):
        assert project_fingerprints(exp.W.task) is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert project_fingerprints(exp.W.task) is None  # once per process


def test_too_many_project_files_warn_once(project, monkeypatch):
    import mushin._resume as r

    _, exp = project
    monkeypatch.setattr(r, "_FILES_MAX", 1)
    monkeypatch.setattr(r, "_TRUNCATION_WARNED", [])
    with pytest.warns(UserWarning, match="more project files than"):
        project_fingerprints(exp.W.task)


# --- cache_dir --------------------------------------------------------------


def _counting_project(root):
    """A task that appends to a file each time it computes, so a cache hit is
    observable without changing any code."""
    calls = root / "calls.txt"
    (root / f"{EXP}.py").write_text(
        textwrap.dedent(f"""
            import {HELPERS} as helpers
            from mushin.workflows import MultiRunMetricsWorkflow


            class W(MultiRunMetricsWorkflow):
                @staticmethod
                def task(a):
                    with open({str(calls)!r}, "a") as f:
                        f.write("x")
                    return dict(v=helpers.scale(a))
            """)
    )
    return calls


def test_cache_dir_misses_after_a_helper_edit_and_hits_when_it_is_undone(project):
    root, exp = project
    calls = _counting_project(root)
    exp = importlib.reload(exp)
    cache = str(root / "cache")

    def run(wd):
        wf = exp.W()
        wf.run(a=multirun([1, 2]), working_dir=str(root / wd), cache_dir=cache)
        return float(wf.to_xarray()["v"].sel(a=2))

    assert run("s1") == 20.0 and calls.read_text() == "xx"
    (root / f"{HELPERS}.py").write_text(
        "SCALE = 100\n\n\ndef scale(x):\n    return float(x) * SCALE\n"
    )
    importlib.reload(sys.modules[HELPERS])
    assert run("s2") == 200.0 and calls.read_text() == "xxxx"  # a miss
    _write(root)  # back to SCALE = 10 (rewrites the task module too)
    calls = _counting_project(root)
    importlib.reload(sys.modules[HELPERS])
    exp = importlib.reload(exp)
    assert run("s3") == 20.0 and calls.read_text() == "xxxx"  # the s1 entry: no compute


def test_cache_key_keeps_main_two_part_form_without_project_code():
    """A cell that reaches no project code keeps main's key, so its entries from
    before this change are still found; one that does gets another; one whose
    project code could not be fingerprinted does not use the cache."""
    from mushin.workflows import _TaskRunner

    runner = _TaskRunner(
        task=None,
        pre_task=None,
        swept_names=(),
        base_provenance=None,
        on_error="raise",
        inject_resume=False,
        prior_manifest=None,
        code_hash="c0de",
        cache_dir="cache",
        code_roots=(len,),  # a run always walks from its task
    )
    two_part = hashlib.sha256(b"h:c0de").hexdigest()[:32]
    assert runner._cache_key("h", {"python": PY, "code": {}}) == two_part
    assert runner._cache_key("h", {"python": PY, "code": {"m:f": "1"}}) != two_part
    assert runner._cache_key("h", None) is None
    # The key does not depend on the Python version the record names.
    code = {"m (file)": "1"}
    assert runner._cache_key(
        "h", {"python": "3.11", "code": code}
    ) == runner._cache_key("h", {"python": "3.13", "code": code})


def test_a_runner_with_no_code_roots_keys_the_cache_as_before(tmp_path):
    """A runner pickled by an earlier mushin walks nothing (no roots): it
    keeps the two-part cache key that version used, rather than no cache."""
    import hashlib

    from hydra_zen import zen

    from mushin.workflows import _TaskRunner

    runner = _TaskRunner(
        task=zen(lambda a: dict(v=a)),
        pre_task=zen(lambda: None),
        swept_names=(),
        base_provenance={},
        on_error="raise",
        inject_resume=False,
        prior_manifest=None,
        cache_dir=str(tmp_path),
        code_hash="c0de",
    )
    assert (
        runner._cache_key("cfg", None) == (hashlib.sha256(b"cfg:c0de").hexdigest()[:32])
    )
    runner.code_roots = (object(),)
    assert runner._cache_key("cfg", None) is None  # a walk that failed


def test_a_partial_task_is_never_cached():
    """As on main: a cache key cannot tell one partial's bound data from
    another's, so a partial task never uses the cache. A plain function does."""
    from mushin._resume import partial_task_cacheable

    train = _train_for_partials
    assert partial_task_cacheable(train)
    assert not partial_task_cacheable(functools.partial(train, layers=[64, 128]))
    assert not partial_task_cacheable(functools.partial(train, fn=len))

    # Whatever the partial wraps: a closure, a bound method, a lambda.
    def make(w):
        return lambda a: a * w

    class T:
        def fit(self, a):
            return a

    assert not partial_task_cacheable(functools.partial(make(2.0)))
    assert not partial_task_cacheable(functools.partial(T().fit))
    assert not partial_task_cacheable(functools.partial(lambda a: a))


# --- a task defined in the script that runs it --------------------------------

SCRIPT = """
import sys

import mushin_t_helpers as helpers
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

OFFSET = {offset}


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=helpers.scale(a) + OFFSET + bonus(a))


if __name__ == "__main__":

    def bonus(a):
        return {bonus}

    W().run(a=multirun([1, 2]), working_dir={wd!r}, resume="resume" in sys.argv)
    {tail}
"""


def _script_runner(root, script):
    def run(*args):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return subprocess.run(
            [sys.executable, str(script), *args],
            cwd=root,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stderr

    return run


def test_a_task_in_the_driver_script_survives_edits_to_the_run_block(tmp_path):
    """The resilience loop edits the script that defines the task (a flag, a
    print, a comment) and resumes: that reuses the cells. A constant the task
    reads, or a helper defined in the main block, is an edit."""
    root = tmp_path / "script"
    root.mkdir()
    _write(root)
    calls = root / "calls.txt"
    script = root / "exp_script.py"

    def write_script(offset=0, bonus=0, tail="pass"):
        script.write_text(
            SCRIPT.format(
                offset=offset,
                bonus=bonus,
                calls=str(calls),
                wd=str(root / "wd"),
                tail=tail,
            )
        )

    run = _script_runner(root, script)
    write_script()
    run()
    assert calls.read_text() == "xx"
    write_script(tail='print("done")  # an edit to the run block')
    script.write_text(script.read_text() + "\n# and a comment\n")
    err = run("resume")
    assert "fingerprint mismatch" not in err, err
    assert calls.read_text() == "xx"  # both cells reused
    write_script(offset=1)
    err = run("resume")
    assert "code the task reaches (exp_script (script))" in err, err
    assert calls.read_text() == "xxxx"
    write_script(offset=1, bonus=5)
    err = run("resume")
    assert "code the task reaches (exp_script (script))" in err, err
    assert calls.read_text() == "xxxxxx"


UNGUARDED = """
import mushin_t_helpers as helpers
from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

SCALE = {scale}
GRID = multirun({grid})


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=helpers.scale(a) * SCALE)


wf = W()
wf.run(a=GRID, working_dir={wd!r}, resume={resume})
print("done", {tail!r})
"""


def test_an_unguarded_script_can_extend_its_grid(tmp_path):
    """A script with no main block: its run call, its grid and its prints are
    not code the task runs, so extending the grid reuses the completed
    cells; an edit to a constant the task reads is an edit."""
    root = tmp_path / "ug"
    root.mkdir()
    _write(root)
    calls = root / "calls.txt"
    script = root / "ug_script.py"

    def write(scale=1, grid="[1, 2]", resume=False, tail=""):
        script.write_text(
            UNGUARDED.format(
                scale=scale,
                grid=grid,
                calls=str(calls),
                wd=str(root / "wd"),
                resume=resume,
                tail=tail,
            )
        )

    run = _script_runner(root, script)
    write()
    run()
    assert calls.read_text() == "xx"
    write(grid="[1, 2, 3]", resume=True, tail="more")
    err = run()
    assert "fingerprint mismatch" not in err, err
    assert calls.read_text() == "xxx"  # only the new cell ran
    write(scale=2, grid="[1, 2, 3]", resume=True)
    err = run()
    assert "code the task reaches (ug_script (script))" in err, err
    assert calls.read_text() == "xxxxxx"


# --- Study ------------------------------------------------------------------


def _train_module(root, name):
    (root / f"{name}.py").write_text(
        textwrap.dedent(f"""
            from pathlib import Path

            import {HELPERS} as helpers


            def train(seed):
                p = Path(f"ckpt_{{seed}}.bin")
                p.write_text(str(helpers.scale(seed + 1)))
                return str(p.resolve())
            """)
    )
    sys.modules.pop(name, None)
    return importlib.import_module(name)


@pytest.fixture
def in_cwd(tmp_path):
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    old = os.getcwd()
    os.chdir(cwd)
    yield cwd
    os.chdir(old)


def test_study_reruns_when_a_method_helper_changes(project, in_cwd):
    from mushin.study._sweep import run_training_sweep

    root, _ = project
    train_mod = _train_module(root, "mushin_t_train")
    try:
        wd = str(root / "study")
        run_training_sweep(
            {"m": train_mod.train}, seeds=[0], ckpt_dir=root / "ck", working_dir=wd
        )
        _write(root, scale=100)
        importlib.reload(sys.modules[HELPERS])
        with pytest.warns(
            UserWarning, match=rf"code the task reaches \({HELPERS} \(file\)\)"
        ):
            ckpts = run_training_sweep(
                {"m": train_mod.train},
                seeds=[0],
                ckpt_dir=root / "ck",
                working_dir=wd,
                resume=True,
            )
        assert pathlib.Path(ckpts["m"][0]).read_text() == "100.0"
    finally:
        sys.modules.pop("mushin_t_train", None)


def test_study_methods_fingerprint_is_the_one_main_recorded(project, in_cwd):
    """The methods fingerprint is a config value: if it moved, every Study sweep
    recorded before this change would re-train. Pin main's formula. Study's
    own code (mushin) is not in the record, so a checkpoint path is not."""
    import inspect

    import yaml

    from mushin.study._sweep import run_training_sweep

    root, _ = project
    train_mod = _train_module(root, "mushin_t_train2")
    try:
        wd = root / "study2"
        run_training_sweep(
            {"m": train_mod.train},
            seeds=[0],
            ckpt_dir=root / "ck2",
            working_dir=str(wd),
        )
        text_hash = hashlib.sha256(
            inspect.getsource(train_mod.train).encode()
        ).hexdigest()[:16]
        expected = hashlib.sha256(f"m:{text_hash}".encode()).hexdigest()[:16]
        (config,) = wd.rglob(".hydra/config.yaml")
        assert yaml.safe_load(config.read_text())["methods_fingerprint"] == expected
        (status,) = wd.rglob(STATUS_FILE)
        code = json.loads(status.read_text())["code_deps"]["code"]
        assert f"{HELPERS} (file)" in code  # the training function's helper
        assert not any(k.startswith("mushin") and "study" in k for k in code)
    finally:
        sys.modules.pop("mushin_t_train2", None)


# --- pre_task and the config's targets -----------------------------------------


def test_pre_task_and_config_targets_are_roots(project):
    """pre_task's module, and the modules of the classes the config names as
    `_target_` (hydra-zen's builds), are code a cell runs."""
    from mushin._resume import cell_project_record

    root, exp = project
    (root / "mushin_t_models.py").write_text(
        "class Model:\n    def forward(self, a):\n        return a * 2\n"
    )
    pre = _module(
        root, "mushin_t_pre", "OFFSET = 0\n\n\ndef pre_task(seed):\n    return seed\n"
    )
    cfg = {"model": {"_target_": "mushin_t_models.Model"}, "a": 1}
    try:
        record = cell_project_record("tok-a", (exp.W.task,), (pre.pre_task,), cfg)
        assert {"mushin_t_pre (file)", "mushin_t_models (file)"} <= set(record["code"])
        assert "mushin_t_models" not in sys.modules  # found without importing
    finally:
        sys.modules.pop("mushin_t_pre", None)


def test_hydra_zen_routes_classes_through_its_own_functions():
    """just(Cls) names Cls under `path` of hydra_zen.funcs.get_obj, and
    builds(..., zen_meta=...) under `_zen_target` of zen_processing."""
    from mushin._resume import _config_targets

    cfg = {
        "m": {"_target_": "hydra_zen.funcs.get_obj", "path": "pkg.models.Net"},
        "n": {
            "_target_": "hydra_zen.funcs.zen_processing",
            "_zen_target": "pkg.models.Head",
        },
    }
    assert {"pkg.models.Net", "pkg.models.Head"} <= set(_config_targets(cfg))


def test_a_driver_script_target_is_recorded_as_the_script(project, monkeypatch):
    """builds(Net) in a script names __main__.Net: the script is recorded the
    way a task defined in it is, not followed as a whole file."""
    import importlib.util

    from mushin._resume import _target_entries

    root, _ = project
    script = root / "mushin_t_driver.py"
    script.write_text("class Net:\n    pass\n")
    spec = importlib.util.spec_from_file_location("__main__", script)
    main = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(main)
    monkeypatch.setitem(sys.modules, "__main__", main)
    seeds, scripts = [], {}
    _target_entries("__main__.Net", seeds, scripts)
    assert seeds == []
    assert scripts[str(script)][1] == {"Net"}


# --- parallel launchers -------------------------------------------------------

JOBLIB_SCRIPT = """
import sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

OFFSET = {offset}


def _mark(calls):
    # One file per call: two worker processes appending to one file can
    # lose a write on Windows.
    import os, uuid

    os.makedirs(calls, exist_ok=True)
    open(os.path.join(calls, uuid.uuid4().hex), "w").close()


def helper(a):
    return a + OFFSET


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        _mark({calls!r})
        return dict(v=float(helper(a)))


if __name__ == "__main__":
    launcher = sys.argv[1]
    W().run(
        a=multirun([1, 2]),
        working_dir={wd!r},
        resume="resume" in sys.argv,
        **({{"launcher": "joblib", "launcher_config": {{"n_jobs": 2}}}} if launcher == "joblib" else {{}}),
    )
"""


def _count(calls):
    """How many task calls left a marker in ``calls``."""
    return len(list(calls.iterdir())) if calls.exists() else 0


@pytest.mark.parametrize("second", ["joblib", "basic"])
def test_a_script_task_under_joblib_records_the_code_its_workers_run(tmp_path, second):
    """In a loky worker, sys.modules['__main__'] is loky's own module, while the
    task's functions carry their script's globals: the record names the
    script the same way there, so a joblib resume (or a sequential one after a
    joblib run) sees an edit."""
    import hydra_plugins.hydra_joblib_launcher  # noqa: F401 - declared: must import, not skip

    root = tmp_path / "jl"
    root.mkdir()
    calls = root / "calls"
    script = root / "jl_script.py"

    def write(offset):
        script.write_text(
            JOBLIB_SCRIPT.format(offset=offset, calls=str(calls), wd=str(root / "wd"))
        )

    run = _script_runner(root, script)
    write(0)
    run("joblib")
    assert _count(calls) == 2
    err = run(second, "resume")
    assert "fingerprint mismatch" not in err, err
    assert _count(calls) == 2  # unchanged: reused
    write(100)
    err = run(second, "resume")
    assert "code the task reaches (jl_script (script))" in err, err
    assert _count(calls) == 4


# --- a stability matrix over the record's invariants ---------------------------
#
# The same code must give the same record in the driver and in a parallel
# worker, in two fresh processes with a different environment and clock, and
# in one process before and after its cells ran; and an edit to each covered
# name must still be caught. One project holds the cases reviews found
# breaking one of those: a class with no methods and an Enum in the driver
# script, a module global only an uncalled function rebinds, a dataclass field
# default and a function default computed on import, and a warn-once decorator
# that rebinds its closure with `nonlocal`.

MX_LIB = """
import dataclasses
import os
import time


@dataclasses.dataclass
class TrainConfig:
    lr: float = 0.5
    stamp: int = time.time_ns()
    device: str = "cuda" if os.environ.get("CUDA_VISIBLE_DEVICES") else "cpu"


def log_name(name, stamp=time.time_ns(), device=os.environ.get("CUDA_VISIBLE_DEVICES", "")):
    return name


def once(fn):
    warned = False

    def wrapper(*a):
        nonlocal warned
        if not warned:
            warned = True
        return fn(*a)

    return wrapper


SCALE = {scale}


@once
def scale(x):
    return x * SCALE
"""


MX_SCRIPT = """
import enum
import sys

import mx_lib

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

DEVICE = "cpu"


def _mark(calls):
    # One file per call: two worker processes appending to one file can
    # lose a write on Windows.
    import os, uuid

    os.makedirs(calls, exist_ok=True)
    open(os.path.join(calls, uuid.uuid4().hex), "w").close()


def configure(dev):
    global DEVICE
    DEVICE = dev


class HP:
    LR = {lr}


class Mode(enum.Enum):
    TRAIN = {mode}


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        _mark({calls!r})
        cfg = mx_lib.TrainConfig()
        mx_lib.log_name("run")
        v = mx_lib.scale(a) * HP.LR + Mode.TRAIN.value + len(DEVICE) + cfg.lr
        return dict(v=float(v))


def run(launcher, resume):
    extra = {{}}
    if launcher == "joblib":
        extra = {{"launcher": "joblib", "launcher_config": {{"n_jobs": 2}}}}
    W().run(a=multirun([1, 2]), working_dir={wd!r}, resume=resume, **extra)


if __name__ == "__main__":
    launcher = sys.argv[1]
    if launcher == "twice":  # one process: a run, then a resume
        run("basic", False)
        run("basic", True)
    else:
        run(launcher, "resume" in sys.argv)
"""


class _Matrix:
    """The matrix project in ``root``: write it, run it in a fresh process."""

    def __init__(self, root):
        self.root = root
        self.calls = root / "calls"
        self.write()

    def write(self, lr=0.1, mode=1, scale=2):
        (self.root / "mx_lib.py").write_text(MX_LIB.format(scale=scale))
        (self.root / "mx_script.py").write_text(
            MX_SCRIPT.format(
                lr=lr, mode=mode, calls=str(self.calls), wd=str(self.root / "wd")
            )
        )

    def run(self, *args, cuda=None):
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        env.pop("CUDA_VISIBLE_DEVICES", None)
        if cuda is not None:
            env["CUDA_VISIBLE_DEVICES"] = cuda
        return subprocess.run(
            [sys.executable, str(self.root / "mx_script.py"), *args],
            cwd=self.root,
            capture_output=True,
            text=True,
            check=True,
            env=env,
        ).stderr


def _needs_joblib(*launchers):
    if "joblib" in launchers:
        import hydra_plugins.hydra_joblib_launcher  # noqa: F401 - declared: must import, not skip


@pytest.mark.parametrize(
    "first, second",
    [("joblib", "basic"), ("basic", "joblib"), ("joblib", "joblib")],
)
def test_matrix_unchanged_code_is_reused_across_launchers_and_processes(
    tmp_path, first, second
):
    """Each run is a fresh process with another clock, and the resume has
    another CUDA_VISIBLE_DEVICES: unchanged code reuses every cell."""
    _needs_joblib(first, second)
    mx = _Matrix(tmp_path)
    mx.run(first)
    assert _count(mx.calls) == 2
    err = mx.run(second, "resume", cuda="0")
    assert "fingerprint mismatch" not in err, err
    assert _count(mx.calls) == 2


def test_matrix_unchanged_code_is_reused_in_the_same_process(tmp_path):
    """A run then a resume in one process (a notebook extending its grid)."""
    mx = _Matrix(tmp_path)
    err = mx.run("twice")
    assert "fingerprint mismatch" not in err, err
    assert _count(mx.calls) == 2


@pytest.mark.parametrize(
    "edit, key",
    [
        ({"lr": 0.2}, "mx_script (script)"),
        ({"mode": 2}, "mx_script (script)"),
        ({"scale": 3}, "mx_lib (file)"),
    ],
)
@pytest.mark.parametrize("launcher", ["joblib", "basic"])
def test_matrix_an_edit_is_caught_under_every_launcher(tmp_path, launcher, edit, key):
    _needs_joblib(launcher)
    mx = _Matrix(tmp_path)
    mx.run(launcher)
    mx.write(**edit)
    err = mx.run(launcher, "resume")
    assert f"code the task reaches ({key})" in err, err
    assert _count(mx.calls) == 4


# --- the redesign's review: each case in the context it breaks in ---------------

REGISTRY_SCRIPT = """
import sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

MODELS = {{}}


def register(cls):
    MODELS[cls.__name__] = cls
    return cls


@register
class Lin:
    SCALE = {scale}


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=a * MODELS["Lin"].SCALE)


if __name__ == "__main__":
    W().run(
        a=multirun([1, 2]),
        working_dir=sys.argv[1],
        resume="resume" in sys.argv,
        cache_dir={cache!r} if "cache" in sys.argv else None,
    )
"""


def _registry_project(tmp_path):
    calls = tmp_path / "calls.txt"
    script = tmp_path / "reg_script.py"

    def write(scale):
        script.write_text(
            REGISTRY_SCRIPT.format(
                scale=scale, calls=str(calls), cache=str(tmp_path / "cache")
            )
        )

    return calls, write, _script_runner(tmp_path, script)


def test_a_registry_a_decorator_fills_does_not_make_the_script_stale(tmp_path):
    """`MODELS = {}` filled at import is not a constant edited on disk: edits
    to the script after it are still caught, resume after resume."""
    calls, write, run = _registry_project(tmp_path)
    wd = str(tmp_path / "wd")
    write(1.0)
    err = run(wd)
    assert "changed on disk" not in err, err
    write(5.0)
    err = run(wd, "resume")
    assert "code the task reaches (reg_script (script))" in err, err
    write(7.0)
    err = run(wd, "resume")
    assert "code the task reaches (reg_script (script))" in err, err
    assert calls.read_text() == "xxxxxx"


def test_a_fresh_working_dir_with_a_shared_cache_misses_after_an_edit(tmp_path):
    calls, write, run = _registry_project(tmp_path)
    write(1.0)
    run(str(tmp_path / "wd1"), "cache")
    write(5.0)
    run(str(tmp_path / "wd2"), "cache")
    assert calls.read_text() == "xxxx"  # the edited code was computed


MAIN_BLOCK_TASK = """
import sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

if __name__ == "__main__":
    SCALE = {scale}

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(a):
            with open({calls!r}, "a") as f:
                f.write("x")
            return dict(v=a * SCALE)

    W().run(a=multirun([1, 2]), working_dir={wd!r}, resume="resume" in sys.argv)
"""

MAIN_FUNCTION = """
import sys

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow

SCALE = {scale}


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=a * SCALE)


def main():
    W().run(a=multirun({grid}), working_dir={wd!r}, resume="resume" in sys.argv)


if __name__ == "__main__":
    main()
"""


@pytest.mark.parametrize("layout", ["main block task", "main function"])
def test_the_script_counts_what_the_task_reads_wherever_it_is(tmp_path, layout):
    """A task defined in the main block reads a main-block constant; a task
    run from `def main()` has its grid there: the constant is code the task
    runs, the grid is not."""
    calls = tmp_path / "calls.txt"
    script = tmp_path / "lay_script.py"
    template = MAIN_BLOCK_TASK if layout == "main block task" else MAIN_FUNCTION

    def write(scale=1.0, grid="[1, 2]"):
        script.write_text(
            template.format(
                scale=scale, grid=grid, calls=str(calls), wd=str(tmp_path / "wd")
            )
        )

    run = _script_runner(tmp_path, script)
    write()
    run()
    if layout == "main function":
        write(grid="[1, 2, 3]")
        err = run("resume")
        assert "fingerprint mismatch" not in err, err
        assert calls.read_text() == "xxx"  # only the new cell ran
    before = len(calls.read_text())
    write(scale=5.0, grid="[1, 2, 3]" if layout == "main function" else "[1, 2]")
    err = run("resume")
    assert "code the task reaches (lay_script (script))" in err, err
    assert len(calls.read_text()) > before


TARGET_SCRIPT = """
import sys

from hydra_zen import builds, make_config

import tgt_mod
from mushin import multirun


class Net:
    def f(self, x):
        return x * {scale}


if __name__ == "__main__":
    tgt_mod.W(eval_task_cfg=make_config(net=builds(Net))).run(
        a=multirun([1, 2]), working_dir={wd!r}, resume="resume" in sys.argv
    )
"""

TARGET_MODULE = """
from mushin.workflows import MultiRunMetricsWorkflow


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(net, a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=net.f(a))
"""


def test_a_target_class_in_the_driver_script_is_covered(tmp_path):
    calls = tmp_path / "calls.txt"
    (tmp_path / "tgt_mod.py").write_text(TARGET_MODULE.format(calls=str(calls)))
    script = tmp_path / "tgt_script.py"

    def write(scale):
        script.write_text(TARGET_SCRIPT.format(scale=scale, wd=str(tmp_path / "wd")))

    run = _script_runner(tmp_path, script)
    write(1.0)
    run()
    write(5.0)
    err = run("resume")
    assert "code the task reaches (tgt_script:Net (script))" in err, err
    assert calls.read_text() == "xxxx"


LAZY_PROXY = """
RESOLVED = []


class Proxy:
    \"\"\"Resolves its target (a large dataset) the first time any attribute
    is read: it notes each read here.\"\"\"

    def __getattr__(self, name):
        RESOLVED.append(name)
        raise AttributeError(name)

    @property
    def __class__(self):
        RESOLVED.append("__class__")
        return Proxy

    @property
    def __wrapped__(self):
        RESOLVED.append("__wrapped__")
        return None


DATA = Proxy()


def task(a):
    return a
"""


def test_the_record_never_resolves_a_lazy_object():
    """Taking the record runs in every cell's process, resume or not: it must
    not read attributes of the objects a notebook's namespace holds."""
    nb = types.ModuleType("mushin_t_lazynb")  # a notebook: no file
    exec(LAZY_PROXY, nb.__dict__)
    assert project_fingerprints(nb.task) is not None
    assert nb.RESOLVED == []


def test_a_project_module_named_like_the_standard_library_is_the_project(project):
    """A checkout's `code/` package: its file, not its name, decides."""
    root, _ = project
    pkg = root / "code"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "train.py").write_text("def task(a):\n    return a\n")
    saved = {
        n: sys.modules.pop(n) for n in list(sys.modules) if n.split(".")[0] == "code"
    }
    try:
        mod = importlib.import_module("code.train")
        assert mod.__file__.startswith(str(root))  # the checkout's, not the stdlib's
        assert "code.train (file)" in project_fingerprints(mod.task)["code"]
    finally:
        for n in [n for n in sys.modules if n.split(".")[0] == "code"]:
            sys.modules.pop(n, None)
        sys.modules.update(saved)


def _digest_of_script(tmp_path, name, text, roots):
    from mushin._resume import _script_digest

    path = tmp_path / f"{name}.py"
    path.write_text(text)
    return _script_digest(path, frozenset(roots))[0]


def test_a_script_counts_what_the_task_reads_not_its_parameters(tmp_path):
    """`a = [1, 2]` feeds the run call; the task's parameter `a` is a local
    name, not a read of it. A run result and what uses it do not count."""
    text = (
        "SCALE = 2\na = {grid}\n\n\ndef task(a):\n    return a * SCALE\n\n\n"
        "ds = run(a=a)\nsummary = ds.mean()\nprint(summary)\n"
    )
    one = _digest_of_script(tmp_path, "par1", text.format(grid="[1, 2]"), {"task"})
    two = _digest_of_script(tmp_path, "par2", text.format(grid="[1, 2, 3]"), {"task"})
    assert one == two
    three = _digest_of_script(
        tmp_path,
        "par3",
        text.replace("SCALE = 2", "SCALE = 3").format(grid="[1]"),
        {"task"},
    )
    assert three != one


def test_a_name_both_assigned_and_imported_is_never_stale(tmp_path):
    """`np = None` then `try: import numpy as np`: no check compares a loaded
    value with the file, so a name the script rebinds never reads as stale."""
    from mushin._resume import _script_entry

    path = tmp_path / "mushin_t_np.py"
    ns = _script_ns(
        path,
        "np = None\ntry:\n    import json as np\nexcept ImportError:\n    pass\n\n\n"
        "def task(a):\n    return a if np is None else a + 1\n",
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        first = _script_entry(str(path), ns, {"task"}, (ns["task"],))[0]
        assert _script_entry(str(path), ns, {"task"}, (ns["task"],))[0] == first


def test_a_cell_uses_the_drivers_script_entry(project, tmp_path):
    """A worker runs the driver's pickled script functions: the entry the
    driver took when the run started is the one recorded, even if the file
    changed since."""
    from mushin._resume import cell_project_record, driver_script_entries

    path = tmp_path / "mushin_t_drv.py"
    path.write_text("OFFSET = 0\n\n\ndef task(a):\n    return a + OFFSET\n")
    ns = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(path.read_bytes(), str(path), "exec"), ns)
    given = driver_script_entries([ns["task"]])
    path.write_text("OFFSET = 5\n\n\ndef task(a):\n    return a + OFFSET\n")
    record = cell_project_record("tok-drv", (ns["task"],), (), None, scripts=given)
    assert record["code"]["mushin_t_drv (script)"] == given[str(path)][0]


def test_a_partials_bound_function_records_its_module(project):
    """`partial(train, fn=helpers.scale)`: the module of the bound function is
    code the task runs, though the task's module does not import it."""
    root, _ = project
    mod = _module(root, "mushin_t_ptrain", "def train(a, fn):\n    return fn(a)\n")
    helpers = importlib.import_module(HELPERS)
    try:
        record = project_fingerprints(functools.partial(mod.train, fn=helpers.scale))
        assert f"{HELPERS} (file)" in record["code"]
    finally:
        sys.modules.pop("mushin_t_ptrain", None)


def test_a_bound_method_root_records_its_module(project):
    """Study can be given a bound method (`trainer.fit`)."""
    root, _ = project
    mod = _module(
        root,
        "mushin_t_trainer",
        f"import {HELPERS} as helpers\n\n\nclass Trainer:\n    def fit(self, seed):\n        return helpers.scale(seed)\n",
    )
    try:
        code = project_fingerprints(mod.Trainer().fit)["code"]
        assert {"mushin_t_trainer (file)", f"{HELPERS} (file)"} <= set(code)
    finally:
        sys.modules.pop("mushin_t_trainer", None)


def test_a_notebook_records_the_modules_of_the_objects_it_holds(project):
    """A notebook holding an instance of a project class (a model made from
    an imported module, the module itself not kept under a name)."""
    root, _ = project
    mod = _module(
        root,
        "mushin_t_nbmodel",
        "class Model:\n    def f(self, x):\n        return x\n",
    )
    nb = types.ModuleType("mushin_t_nbinst")
    nb.__dict__["MODEL"] = mod.Model()
    exec("def task(a):\n    return MODEL.f(a)\n", nb.__dict__)
    try:
        assert "mushin_t_nbmodel (file)" in project_fingerprints(nb.task)["code"]
    finally:
        sys.modules.pop("mushin_t_nbmodel", None)


# --- the final review: each case where it breaks --------------------------------


def _script_ns(path, text):
    path.write_text(text)
    ns = {"__name__": "__main__", "__file__": str(path)}
    exec(compile(path.read_bytes(), str(path), "exec", dont_inherit=True), ns)
    return ns


def test_two_records_of_one_script_with_other_roots_are_not_stale(tmp_path):
    """A task and a `_target_` class in one script are two records of it, with
    two sets of roots: neither is taken for an edit."""
    from mushin._resume import _script_digest, _script_entry

    path = tmp_path / "mushin_t_two.py"
    ns = _script_ns(path, "class Net:\n    K = 1\n\n\ndef task(a):\n    return a\n")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for _ in range(2):
            a = _script_entry(str(path), ns, {"task"}, (ns["task"],))[0]
            b = _script_entry(str(path), ns, {"Net"}, (ns["Net"],))[0]
    assert not [w for w in caught if "changed on disk" in str(w.message)]
    assert a == _script_digest(path, frozenset({"task"}))[0]
    assert b == _script_digest(path, frozenset({"Net"}))[0]


def test_a_star_import_in_a_script_is_followed(tmp_path):
    from mushin._resume import _resolved, _script_digest

    path = tmp_path / "mushin_t_star.py"
    path.write_text("from starhelp import *\n\n\ndef task(a):\n    return scale(a)\n")
    _, imports = _script_digest(path, frozenset({"task"}))
    assert "starhelp" in _resolved(imports, "__main__", False)


def test_a_script_saved_with_a_byte_order_mark_is_read(tmp_path):
    from mushin._resume import _script_digest

    path = tmp_path / "mushin_t_bom.py"
    path.write_bytes(b"\xef\xbb\xbfSCALE = 2\n\n\ndef task(a):\n    return a * SCALE\n")
    assert _script_digest(path, frozenset({"task"}))[0]


def test_a_foreign_decorator_on_main_does_not_count_a_project_one_does(tmp_path):
    """`@click.command()` on a `main()` that runs the sweep is not code the
    task runs; a registry decorator defined in the script is."""
    text = (
        "import functools\n\nREGISTRY = {{}}\nGRID = {grid}\n\n\n"
        "def register(cls):\n    REGISTRY[cls.__name__] = cls\n    return cls\n\n\n"
        "@register\nclass Lin:\n    K = {k}\n\n\n"
        "def task(a):\n    return a * REGISTRY['Lin'].K\n\n\n"
        "@functools.lru_cache\ndef main():\n    run(a=GRID)\n"
    )
    base = _digest_of_script(
        tmp_path, "dec1", text.format(grid="[1, 2]", k=1), {"task"}
    )
    grid = _digest_of_script(
        tmp_path, "dec2", text.format(grid="[1, 2, 3]", k=1), {"task"}
    )
    lin = _digest_of_script(tmp_path, "dec3", text.format(grid="[1, 2]", k=2), {"task"})
    assert base == grid
    assert lin != base


def test_a_target_module_not_imported_yet_is_judged_by_its_file(project, monkeypatch):
    """`_target_: mushin_t_tgtpkg.models.Net` while an installed distribution
    also ships that top-level name: before Hydra imports it, its file decides,
    so a worker that has not imported it records it as the driver does."""
    import mushin._resume as r

    root, _ = project
    pkg = root / "mushin_t_tgtpkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    (pkg / "models.py").write_text("class Net:\n    pass\n")
    monkeypatch.setattr(
        r,
        "_installed_roots",
        lambda: {"mushin_t_tgtpkg": ((root.parent / "x").resolve(),)},
    )
    r._foreign_by_path.cache_clear()
    try:
        seeds, scripts = [], {}
        r._target_entries("mushin_t_tgtpkg.models.Net", seeds, scripts)
        assert seeds == ["mushin_t_tgtpkg.models"]
        assert "mushin_t_tgtpkg" not in sys.modules
    finally:
        r._foreign_by_path.cache_clear()


def test_a_partials_bound_arguments_are_not_hashed():
    """A partial's bound arguments are not compared (as on main), so nothing
    of them, a credential included, reaches a sidecar."""

    def task(a, db_password):
        return a

    one = project_fingerprints(functools.partial(task, db_password="hunter2"))
    two = project_fingerprints(functools.partial(task, db_password="correct-horse"))
    assert one == two


def test_a_nested_namespace_package_does_not_drop_the_record(project):
    """`import nspkg.sub.mod` inside the task, no `__init__.py` anywhere, the
    parent not imported: one name that cannot be resolved costs its entry,
    never the whole record."""
    root, _ = project
    (root / "mushin_t_nspkg" / "sub").mkdir(parents=True)
    (root / "mushin_t_nspkg" / "sub" / "mod.py").write_text("X = 1\n")
    mod = _module(
        root,
        "mushin_t_nsuser",
        "def task(a):\n    import mushin_t_nspkg.sub.mod as m\n\n    return a + m.X\n",
    )
    try:
        record = project_fingerprints(mod.task)
        assert record is not None and "mushin_t_nsuser (file)" in record["code"]
        assert "mushin_t_nspkg.sub.mod (file)" in record["code"]
        assert "mushin_t_nspkg" not in sys.modules  # nothing was imported
    finally:
        sys.modules.pop("mushin_t_nsuser", None)


def test_a_lambda_root_in_a_script_counts_what_it_reads(tmp_path):
    """Study methods given as lambdas in the script: `{"a": lambda s: train(s,
    LR)}` reads `train` and `LR`."""
    from mushin._resume import driver_script_entries

    path = tmp_path / "mushin_t_lam.py"
    src = "LR = {v}\n\n\ndef train(s, lr):\n    return s * lr\n\n\nFN = lambda s: train(s, LR)\n"
    ns = _script_ns(path, src.format(v=0.1))
    first = driver_script_entries([ns["FN"]])[str(path)][0]
    path2 = tmp_path / "mushin_t_lam2.py"
    ns2 = _script_ns(path2, src.format(v=0.2))
    second = driver_script_entries([ns2["FN"]])[str(path2)][0]
    assert first != second


def test_an_old_pickled_runner_keys_the_cache(tmp_path):
    """A runner pickled before `cache_ok` and `script_entries` existed still
    computes a cache key and a record."""
    from hydra_zen import zen

    from mushin.workflows import _TaskRunner

    runner = _TaskRunner(
        task=zen(lambda a: dict(v=a)),
        pre_task=zen(lambda: None),
        swept_names=(),
        base_provenance={},
        on_error="raise",
        inject_resume=False,
        prior_manifest=None,
        cache_dir=str(tmp_path),
        code_hash="c0de",
        code_roots=(len,),
    )
    state = {
        k: v for k, v in vars(runner).items() if k not in {"cache_ok", "script_entries"}
    }
    old = _TaskRunner.__new__(_TaskRunner)
    old.__setstate__(state)
    assert old.script_entries == {} and old.cache_ok is True
    assert old._cache_key("cfg", {"python": PY, "code": {"m (file)": "1"}})


def test_a_relative_project_decorator_registers(tmp_path):
    """`python -m pkg.train` with `from .registry import MODELS, register`: a
    relative import is the script's own package's, so `@register` registers a
    definition the task reaches through `MODELS`."""
    text = (
        "from .registry import MODELS, register\n\n\n"
        "@register\nclass Lin:\n    K = {k}\n\n\n"
        "def task(a):\n    return a * MODELS['Lin'].K\n"
    )
    one = _digest_of_script(tmp_path, "rel1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "rel2", text.format(k=2), {"task"})
    assert one != two


def test_a_star_imported_project_decorator_registers(project, tmp_path):
    root, _ = project
    (root / "mushin_t_starreg.py").write_text(
        "MODELS = {}\n\n\ndef register(cls):\n    MODELS[cls.__name__] = cls\n    return cls\n"
    )
    text = (
        "from mushin_t_starreg import *\n\n\n"
        "@register\nclass Lin:\n    K = {k}\n\n\n"
        "def task(a):\n    return a * MODELS['Lin'].K\n"
    )
    one = _digest_of_script(tmp_path, "sr1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "sr2", text.format(k=2), {"task"})
    assert one != two


def test_a_generic_helper_in_a_script_counts_what_it_reads(tmp_path):
    """`def helper[T](x)` (3.12+): the symbol table wraps it in a type
    parameter scope of the same name."""
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax")
    text = (
        "SCALE = {v}\n\n\ndef helper[T](x: T) -> T:\n    return x * SCALE\n\n\n"
        "def task(a):\n    return helper(a)\n"
    )
    one = _digest_of_script(tmp_path, "gen1", text.format(v=2), {"task"})
    two = _digest_of_script(tmp_path, "gen2", text.format(v=3), {"task"})
    assert one != two


@pytest.mark.parametrize(
    "text",
    [
        "T = {v}\n\n\ndef task[T](x: T) -> T:\n    return x\n",
        "T = {v}\n\n\nclass Base[T]:\n    pass\n\n\nclass task[T](Base[T]):\n    pass\n",
        "T = {v}\n\n\ntype Vec[T] = list[T]\n\n\ndef task(x: Vec) -> Vec:\n    return x\n",
        "T = {v}\n\n\nclass M(type):\n    def __new__(m, n, b, ns, **k):\n"
        "        return super().__new__(m, n, b, ns)\n\n\n"
        "class task[T](metaclass=M, flag=T):\n    pass\n",
        "P = {v}\n\n\ndef task[**P](*a: P.args, **k: P.kwargs):\n    return a\n",
        "Ts = {v}\n\n\ndef task[*Ts](*a: *Ts) -> tuple[*Ts]:\n    return a\n",
    ],
    ids=["def", "class", "type-alias", "class-keyword", "paramspec", "typevartuple"],
)
def test_a_generic_definitions_type_parameter_is_not_a_module_read(tmp_path, text):
    """In a generic function's annotations, a generic class's bases and a
    `type` alias's value (3.12+), `T` is the definition's type parameter, so
    editing a module-level `T` is not an edit of the task (#315)."""
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax")
    one = _digest_of_script(tmp_path, "tp1", text.format(v=1), {"task"})
    two = _digest_of_script(tmp_path, "tp2", text.format(v=2), {"task"})
    assert one == two


@pytest.mark.parametrize(
    "text, a, b",
    [
        (
            "T = {v}\n\n\ndef deco(f):\n    return f\n\n\n"
            "@deco if T else deco\ndef task[T](x: T) -> T:\n    return x\n",
            "0",
            "1",
        ),
        ("T = {v}\n\n\ndef task[T](x=T):\n    return x\n", "1", "2"),
        ("T = {v}\n\n\ndef task[T](*, x=T):\n    return x\n", "1", "2"),
        (
            "T = {v}\n\n\ndef d(c):\n    return c\n\n\n"
            "@d if T else d\nclass task[T]:\n    pass\n",
            "0",
            "1",
        ),
        (
            "Alias = {v}\n\n\ndef task[T](x: Alias[T]) -> T:\n    return x\n",
            "list",
            "tuple",
        ),
        (
            # Under string annotations the symbol table sees no annotation
            # reads, so only the syntax walk counts `Alias`.
            "from __future__ import annotations\n\nAlias = {v}\n\n\n"
            "def task[T](x: Alias[T]) -> T:\n    return x\n",
            "list",
            "tuple",
        ),
        ("Base = {v}\n\n\ndef task[T: Base](x: T) -> T:\n    return x\n", "int", "str"),
        (
            "E = {v}\n\n\ntype Vec[T] = list[T] | E\n\n\ndef task(x: Vec):\n    return x\n",
            "int",
            "str",
        ),
    ],
    ids=[
        "decorator",
        "default",
        "kw-only-default",
        "class-decorator",
        "annotation",
        "annotation-future",
        "bound",
        "type-alias",
    ],
)
def test_what_a_generic_definition_reads_outside_its_type_parameters_counts(
    tmp_path, text, a, b
):
    """A generic definition's decorators and parameter defaults run outside its
    type-parameter scope, so `T` there is the module's; other names in its
    annotations, bounds and `type` aliases are module reads too (#315)."""
    if sys.version_info < (3, 12):
        pytest.skip("PEP 695 syntax")
    one = _digest_of_script(tmp_path, "tq1", text.format(v=a), {"task"})
    two = _digest_of_script(tmp_path, "tq2", text.format(v=b), {"task"})
    assert one != two


_FUTURE = "from __future__ import annotations\n\n"
_PEP695 = pytest.mark.skipif(sys.version_info < (3, 12), reason="PEP 695 syntax")
# 3.12.0 to 3.12.4 resolve a text annotation's `T` to the module's `T`, not
# the definition's type parameter, so there it counts.
_OWN_RESOLVES = pytest.mark.skipif(
    sys.version_info < (3, 12, 5), reason="type parameters in text annotations"
)


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n"
            "    def __init__(self, x: T):\n        self.x = x\n",
            id="future-method",
        ),
        pytest.param(
            _FUTURE
            + "T = {v}\n\n\nclass task:\n    def run(self) -> T:\n        return 1\n",
            id="future-method-return",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n"
            "    async def run(self, x: T):\n        return x\n",
            id="future-async-method",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    def run(self, x, /, *a: T):\n"
            "        return a\n",
            id="future-varargs",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    def run(self, **k: T):\n"
            "        return k\n",
            id="future-kwargs",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    def run(self, *, k: T):\n"
            "        return k\n",
            id="future-kw-only",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    def run(self, k: T, /):\n"
            "        return k\n",
            id="future-positional-only",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\ndef task():\n    def inner(x: T):\n"
            "        return x\n\n    return inner\n",
            id="future-nested-function",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    x: T = 1\n",
            id="future-class-body",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    if True:\n        x: T = 1\n",
            id="future-class-body-block",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\ndef task():\n    class Cfg:\n        lr: T = 1\n\n"
            "    return Cfg\n",
            id="future-class-in-function",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass Cfg:\n    lr: T = 1\n\n\n"
            "def task():\n    return Cfg()\n",
            id="future-helper-class-body",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task[T]:\n"
            "    def __init__(self, x: T):\n        self.x = x\n",
            id="future-generic-class-method",
            marks=_PEP695,
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\ndef task[T]():\n    def inner(x: T):\n"
            "        return x\n\n    return inner\n",
            id="future-in-generic-function",
            marks=_PEP695,
        ),
        pytest.param("T = {v}\n\n\ndef task(x: 'T'):\n    return x\n", id="string"),
        pytest.param(
            "T = {v}\n\n\ndef task(x: list['T']):\n    return x\n",
            id="string-in-subscript",
        ),
        pytest.param(
            "T = {v}\n\n\ndef task(x: \"list['T']\"):\n    return x\n",
            id="string-in-string",
        ),
        pytest.param(
            "class Holder:\n    T = {v}\n\n\ndef task(x: 'Holder.T'):\n    return x\n",
            id="string-dotted",
        ),
        pytest.param(
            _FUTURE + "class Holder:\n    T = {v}\n\n\nclass task:\n"
            "    def run(self, x: Holder.T):\n        return x\n",
            id="future-dotted",
        ),
        pytest.param(
            "T = {v}\n\n\nclass task:\n    def __init__(self, x: 'T'):\n"
            "        self.x = x\n",
            id="string-method",
        ),
        pytest.param(
            "T = {v}\n\n\nclass task:\n    x: 'T' = 1\n", id="string-class-body"
        ),
        pytest.param(
            "T = {v}\n\n\ntry:\n    def task(x: 'T'):\n        return x\n"
            "except ImportError:\n    pass\n",
            id="string-in-block",
        ),
        pytest.param(
            "T = {v}\n\n\ntry:\n    import mushin_t_no_such_module\n"
            "except ImportError:\n    def task(x: 'T'):\n        return x\n",
            id="string-in-except-handler",
        ),
        pytest.param(
            "import sys\n\nT = {v}\n\nmatch sys.platform:\n    case _:\n"
            "        def task(x: 'T'):\n            return x\n",
            id="string-in-match-case",
        ),
        pytest.param(
            "T = {v}\ncfg: 'T' = 1\n\n\ndef task():\n    return cfg\n",
            id="string-module-annotation",
        ),
        pytest.param(
            # PEP 646: `ForwardRef` reads `'*Ts'` as `(*Ts,)`.
            "Ts = {v}\n\n\ndef task(*a: '*Ts'):\n    return a\n",
            id="string-starred",
        ),
        pytest.param(
            "from typing import Annotated\n\nT = {v}\n\n\n"
            "def task(x: Annotated['T', 'note']):\n    return x\n",
            id="string-annotated-type",
        ),
        pytest.param(
            # A name in a `Literal` is evaluated (`Literal[Color.RED]`).
            _FUTURE + "from typing import Literal\n\nT = {v}\n\n\nclass task:\n"
            "    def run(self, m: Literal[T]):\n        return m\n",
            id="future-literal-name",
        ),
        pytest.param(
            _FUTURE + "from typing import Annotated\n\nT = {v}\n\n\nclass task:\n"
            "    def run(self, m: Annotated[int, T]):\n        return m\n",
            id="future-annotated-metadata-name",
        ),
    ],
)
def test_a_name_an_annotation_reads_as_text_counts(tmp_path, text):
    """A string annotation, or any annotation under future annotations, is
    evaluated later against the module (`typing.get_type_hints`, hydra-zen's
    `builds`, a dataclass's fields), so a module name it reads is the
    task's code, in a method, a nested function or a class body too (#324)."""
    one = _digest_of_script(tmp_path, "an1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "an2", text.format(v="str"), {"task"})
    assert one != two


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            _FUTURE + "T = {v}\n\n\ndef task():\n    y: T = 1\n    return y\n",
            id="future-local",
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task:\n    def run(self):\n"
            "        y: T = 1\n        return y\n",
            id="future-method-local",
        ),
        pytest.param(
            "T = {v}\n\n\nclass task:\n    T = int\n\n"
            "    def __init__(self, x: T):\n        self.x = x\n",
            id="class-scope",
            # 3.14+'s symbol table counts the module's `T` here (main too).
            marks=pytest.mark.skipif(
                sys.version_info >= (3, 14), reason="annotation scopes"
            ),
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\ndef task[T](x: T) -> T:\n    return x\n",
            id="future-generic-function",
            marks=_OWN_RESOLVES,
        ),
        pytest.param(
            _FUTURE + "U = {v}\n\n\nclass task:\n"
            "    def run[U](self, x: U) -> U:\n        return x\n",
            id="future-generic-method",
            marks=_OWN_RESOLVES,
        ),
        pytest.param(
            _FUTURE + "T = {v}\n\n\nclass task[T]:\n    x: T\n",
            id="future-generic-class-body",
            marks=_OWN_RESOLVES,
        ),
        pytest.param(
            "T = {v}\n\n\ndef task[T](x: 'T'):\n    return x\n",
            id="string-generic-function",
            marks=_OWN_RESOLVES,
        ),
        pytest.param(
            "T = {v}\ntype Alias[T] = list['T']\n\n\ndef task(x: Alias[int]):\n"
            "    return x\n",
            id="type-statement-own-parameter",
            marks=_OWN_RESOLVES,
        ),
        pytest.param(
            "T = {v}\n\n\ndef task(x: 'not python'):\n    return x\n",
            id="string-not-python",
        ),
        pytest.param(
            # A lone surrogate: parsing it raises UnicodeEncodeError, a
            # ValueError, not a SyntaxError.
            "T = {v}\n\n\ndef task(x: 'T\\ud800'):\n    return x\n",
            id="string-surrogate",
        ),
    ],
)
def test_a_name_no_annotation_reads_as_text_does_not_count(tmp_path, text):
    """A function's local annotation is never evaluated; a definition's own
    type parameter is what its annotations name (as `typing.get_type_hints`
    resolves it); without future annotations a bare annotation is evaluated
    where it stands, here the class body's `T`; and a string that is not
    Python names nothing, and does not fail the record."""
    one = _digest_of_script(tmp_path, "nn1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "nn2", text.format(v="str"), {"task"})
    assert one == two


@_PEP695
@pytest.mark.parametrize(
    "text",
    [
        _FUTURE + "T = {v}\n\n\ndef task[T](x: T) -> T:\n    return x\n",
        _FUTURE + "U = {v}\n\n\nclass task:\n"
        "    def run[U](self, x: U) -> U:\n        return x\n",
        _FUTURE + "T = {v}\n\n\nclass task[T]:\n    x: T\n",
        "T = {v}\n\n\ndef task[T](x: 'T'):\n    return x\n",
    ],
    ids=[
        "future-generic-function",
        "future-generic-method",
        "future-generic-class-body",
        "string-generic-function",
    ],
)
def test_before_3_12_5_a_text_annotations_type_parameter_is_the_modules(
    tmp_path, monkeypatch, text
):
    """3.12.0 to 3.12.4 resolve a text annotation's `T` to the module's `T`,
    so the record counts it there (#328 review). CI runs a later 3.12, so the
    gate is set as those versions set it."""
    import mushin._resume

    monkeypatch.setattr(mushin._resume, "_OWN_TYPE_PARAMS_RESOLVE", False)
    one = _digest_of_script(tmp_path, "op1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "op2", text.format(v="str"), {"task"})
    assert one != two


def test_reading_an_annotations_text_does_not_warn(tmp_path):
    """The record parses a string annotation's text for its names; an escape
    in a literal inside that text (`'\\d'`) must not warn, from no file the
    user can find (#328 review). The names still count."""
    text = "T = {v}\n\n\ndef task(x: \"dict[T, '\\\\d']\"):\n    return x\n"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        one = _digest_of_script(tmp_path, "w1", text.format(v="int"), {"task"})
        two = _digest_of_script(tmp_path, "w2", text.format(v="str"), {"task"})
    assert not [
        w for w in caught if issubclass(w.category, (SyntaxWarning, DeprecationWarning))
    ]
    assert one != two


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "T = {v}\nAlias = list['T']\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-subscript",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nAlias = typing.Optional['T']\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-optional",
        ),
        pytest.param(
            # A class body binding `Optional` is that class's own name only.
            "from typing import Optional\n\nT = {v}\nAlias = Optional['T']\n\n\n"
            "class Other:\n    Optional = None\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-beside-a-class-rebinding-its-head",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nAlias = list['T']\n\n\n"
            "def task(x: typing.Annotated[Alias, 'meta']):\n    return x\n",
            id="alias-in-annotated",
        ),
        pytest.param(
            "T = {v}\nAlias = list['T'] | None\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-union",
        ),
        pytest.param(
            # A string beside `|` is a type: `List[int] | 'T'` is a Union.
            "import typing\n\nT = {v}\nAlias = typing.List[int] | 'T'\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-union-string",
        ),
        pytest.param(
            "T = {v}\n\n\nclass Box[V]:\n    pass\n\n\nAlias = Box['T']\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-pep695-generic",
            marks=_PEP695,
        ),
        pytest.param(
            # A method's annotation reads its class body's alias against the
            # module: the class's `T` is not the alias's (#334 review).
            "T = {v}\n\n\nclass task[T]:\n    Alias = list['T']\n\n"
            "    def run(self, x: Alias):\n        return x\n",
            id="alias-of-a-generic-class-in-a-method",
            marks=_PEP695,
        ),
        pytest.param(
            "T = {v}\nFAST = True\nAlias = dict[str, list['T'] if FAST else int]\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-conditional-type-argument",
        ),
        pytest.param(
            "import typing as t\n\nT = {v}\nAlias = t.Optional['T']\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-of-a-renamed-typing-module",
        ),
        pytest.param(
            "from collections.abc import Callable\n\nT = {v}\n"
            "Alias = Callable[['T'], int]\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-of-collections-abc",
        ),
        pytest.param(
            "import typing_extensions\n\nT = {v}\n"
            "Alias = typing_extensions.Optional['T']\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-of-typing-extensions",
        ),
        pytest.param(
            "T = {v}\ntype Alias = 'list[T]'\n\n\ndef task(x: Alias):\n    return x\n",
            id="type-statement-string",
            marks=_PEP695,
        ),
        pytest.param(
            "from typing import TypeAlias\n\nT = {v}\nAlias: TypeAlias = 'T'\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="type-alias-declared",
        ),
        pytest.param(
            # Declared an alias: counted though only code reaches it.
            "from typing import TypeAlias\n\nT = {v}\nAlias: TypeAlias = 'list[T]'\n\n\n"
            "def task(x):\n    return Alias\n",
            id="type-alias-declared-read-by-code",
        ),
        pytest.param(
            # Not declared `TypeAlias` (a string here): followed by its name.
            "T = {v}\nAlias: 'TypeAlias' = list['T']\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-annotated-not-declared",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\nclass task:\n"
            "    Alias: typing.ClassVar = list['T']\n    x: Alias = None\n",
            id="alias-annotated-class-var",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nB = typing.Optional['T']\nA = list[B]\n\n\n"
            "def task(x: A):\n    return x\n",
            id="alias-chain",
        ),
        pytest.param(
            "T = {v}\ntry:\n    Alias = list['T']\nexcept TypeError:\n"
            "    Alias = list\n\n\ndef task(x: Alias):\n    return x\n",
            id="alias-in-block",
        ),
        pytest.param(
            _FUTURE + "T = {v}\nAlias = list['T']\n\n\ndef task(x: Alias):\n"
            "    return x\n",
            id="alias-future",
        ),
        pytest.param(
            "T = {v}\nAlias = list['T']\n\n\nclass task:\n    x: Alias = None\n",
            id="alias-class-field",
        ),
        pytest.param(
            "T = {v}\nAlias = list['T']\n\n\nclass task:\n"
            "    def run(self, x: Alias):\n        return x\n",
            id="alias-method",
        ),
        pytest.param(
            # `get_type_hints(task)` reads the class's own namespace first.
            "T = {v}\n\n\nclass task:\n    Alias = list['T']\n    x: Alias = None\n",
            id="alias-in-class-body",
        ),
        pytest.param(
            # `Inner` is named only once `Alias`'s value is read.
            "import typing\n\nT = {v}\n\n\nclass task:\n"
            "    Inner = typing.Optional['T']\n    Alias = list[Inner]\n"
            "    x: Alias = None\n",
            id="alias-chain-in-class-body",
        ),
        pytest.param(
            # `Inner` is named, as a string, by an alias stated above it.
            "T = {v}\n\n\nclass task:\n"
            "    Alias = list['Inner']\n    Inner = list['T']\n    x: Alias = None\n",
            id="alias-forward-chain-in-class-body",
        ),
        pytest.param(
            "T = {v}\nAlias, Other = list['T'], int\n\n\ndef task(x: Alias):\n"
            "    return x\n",
            id="alias-tuple-target",
        ),
        pytest.param(
            # The call's result carries the alias's `'T'` to the reader.
            "import typing\n\nT = {v}\nAlias = list['T']\n\n\ndef opt(t):\n"
            "    return typing.Optional[t]\n\n\ndef task(x: opt(Alias)):\n    return x\n",
            id="alias-through-a-call",
        ),
        pytest.param(
            # `Optional['T']` comes back: main counted it (#329 review).
            "import typing\n\nT = {v}\n\n\ndef opt(t):\n"
            "    return typing.Optional[t]\n\n\ndef task(x: opt('T')):\n    return x\n",
            id="string-given-to-a-call",
        ),
        pytest.param(
            # The script's own `NewType` is a plain call: main read its string.
            "import typing\n\nT = {v}\n\n\ndef NewType(t):\n    return typing.Optional[t]\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="function-named-like-a-form",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef opt(t):\n    return typing.Optional[t]\n\n\n"
            "NewType = opt\n\n\ndef task(x: NewType('T')):\n    return x\n",
            id="form-name-bound-by-assignment",
        ),
        pytest.param(
            # Imported from typing, then rebound: no longer the typing form.
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\n"
            "def opt(t):\n    return typing.Optional[t]\n\n\nNewType = opt\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-rebound-after-import",
        ),
        pytest.param(
            "from typing import NamedTuple\n\nT = {v}\nRow = NamedTuple('Row', [('x', 'T')])\n\n\n"
            "def task(a) -> Row:\n    return a\n",
            id="form-imported-by-name",
        ),
        pytest.param(
            "from mushin_t_helpers import NewType\n\nT = {v}\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-imported-from-elsewhere",
        ),
        pytest.param(
            "from mushin_t_helpers import *\n\nT = {v}\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-star-imported-from-elsewhere",
        ),
        pytest.param(
            "from typing import NewType\nfrom mushin_t_helpers import *\n\nT = {v}\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-star-imported-over-typing",
        ),
        pytest.param(
            # The star import may rebind `typing` itself.
            "import typing\nfrom mushin_t_helpers import *\n\nT = {v}\n\n\n"
            "def task(x: typing.NewType('T')):\n    return x\n",
            id="form-root-star-imported-over-typing",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\n"
            "def NewType(t):\n    return typing.Optional[t]\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-redefined-after-import",
        ),
        pytest.param(
            # A class of the form's name: its call's string comes back a reference.
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\n"
            "class NewType:\n    def __new__(cls, t):\n        return typing.Optional[t]\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-redefined-as-a-class-after-import",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\n"
            "typing.NewType = opt\n\n\ndef task(x: typing.NewType('T', int)):\n    return x\n",
            id="form-replaced-on-its-module",
        ),
        pytest.param(
            "from typing import NewType, Optional\n\nT = {v}\n\n\n"
            "def opt(name, tp):\n    return Optional[name]\n\n\nglobals()['NewType'] = opt\n\n\n"
            "def task(x: NewType('T', int)):\n    return x\n",
            id="form-name-set-in-globals",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\ntyping.NewType = opt\nfrom typing import NewType  # noqa: E402\n\n\ndef task(x: NewType('T', int)):\n    return x\n",
            id="form-imported-after-its-module-is-patched",
        ),
        pytest.param(
            "import typing\nimport typing as t\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\nt.NewType = opt\n\n\ndef task(x: typing.NewType('T', int)):\n    return x\n",
            id="form-on-a-module-patched-through-another-name",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\nvars(typing)['NewType'] = opt\n\n\ndef task(x: typing.NewType('T', int)):\n    return x\n",
            id="form-set-in-its-modules-vars",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\ntyping.__dict__['NewType'] = opt\n\n\ndef task(x: typing.NewType('T', int)):\n    return x\n",
            id="form-set-in-its-modules-dict",
        ),
        pytest.param(
            "from typing import NewType, Optional\n\nT = {v}\n\n\ndef opt(name, tp):\n    return Optional[name]\n\n\nlocals()['NewType'] = opt\n\n\ndef task(x: NewType('T', int)):\n    return x\n",
            id="form-name-set-in-locals",
        ),
        pytest.param(
            "from typing import NewType, Optional\n\nT = {v}\n\n\ndef opt(name, tp):\n    return Optional[name]\n\n\nKEY = 'NewType'\nglobals()[KEY] = opt\n\n\ndef task(x: NewType('T', int)):\n    return x\n",
            id="form-name-set-in-globals-by-a-computed-key",
        ),
        pytest.param(
            "from typing import NewType\nfrom mushin_t_helpers import NewType\n\nT = {v}\n\n\n"
            "def task(x: NewType('T')):\n    return x\n",
            id="form-name-reimported-from-elsewhere",
        ),
        pytest.param(
            "import typing\nimport mushin_t_helpers as typing\n\nT = {v}\n\n\n"
            "def task(x: typing.NewType('T')):\n    return x\n",
            id="form-root-reimported-from-elsewhere",
        ),
        pytest.param(
            "import mushin_t_helpers as helpers\n\nT = {v}\n\n\n"
            "def task(x: helpers.NewType('T')):\n    return x\n",
            id="form-name-on-another-module",
        ),
        pytest.param(
            # A parameter named like the typing module is something else.
            "import typing\n\nT = {v}\n\n\nclass Factory:\n    @staticmethod\n"
            "    def NewType(t):\n        return typing.Optional[t]\n\n\n"
            "def task(typing=Factory):\n    def helper(x: typing.NewType('T')):\n"
            "        return x\n\n    return helper\n",
            id="form-on-a-shadowed-typing-name",
        ),
        pytest.param(
            # A match capture rebinds `NewType`: a plain call, as main read it.
            "from typing import NewType, Optional\n\nT = {v}\n\n\ndef opt(name):\n"
            "    return Optional[name]\n\n\nmatch opt:\n    case NewType:\n        pass\n\n\n"
            "def task(m: NewType('T')):\n    return m\n",
            id="form-name-bound-by-a-match-capture",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\n"
            "class Opt(Exception):\n    def __call__(self, t):\n"
            "        return typing.Optional[t]\n\n\ntry:\n    raise Opt()\nexcept Opt as NewType:\n\n"
            "    def task(m: NewType('T')):\n        return m\n",
            id="form-name-bound-by-an-except-name",
        ),
        pytest.param(
            "from typing import NamedTuple\n\nT = {v}\n\n\n"
            "def task(x: NamedTuple('Row', [(*['a', 'T'],)])):\n    return x\n",
            id="field-with-an-unpacked-item",
        ),
        pytest.param(
            "import dataclasses\n\nT = {v}\n\n\n"
            "def task(\n    x: dataclasses.make_dataclass(\n        'Row', [],\n"
            "        namespace={{'__annotations__': {{'x': 'T'}}}},\n    ),\n):\n"
            "    return x\n",
            id="make-dataclass-namespace-annotations",
        ),
        pytest.param(
            "T = {v}\n\n\ndef make(t):\n    return t\n\n\n"
            "def task(x: make('T').Inner):\n    return x\n",
            id="string-under-a-dotted-base",
        ),
        pytest.param(
            # What the item set stores is what `REG['a']` reads.
            "T = {v}\n\n\nclass task:\n    REG = {{}}\n    REG['a'] = list['T']\n"
            "    x: REG['a'] = None\n",
            id="alias-an-item-set-stores",
        ),
        pytest.param(
            "import typing\n\nV = typing.TypeVar('V')\nT = {v}\n\n\n"
            "class Box(typing.Generic[V]):\n    pass\n\n\nAlias = Box['T']\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-user-generic",
        ),
        pytest.param(
            "T = {v}\nAlias = list['T']\ncfg: Alias = []\n\n\ndef task():\n"
            "    return cfg\n",
            id="alias-module-annotation",
        ),
        pytest.param(
            "T = {v}\ntype Alias = list['T']\n\n\ndef task(x: Alias):\n    return x\n",
            id="type-statement",
            marks=_PEP695,
        ),
        pytest.param(
            "import typing\n\nT = {v}\nRow = typing.NamedTuple('Row', [('x', 'T')])\n\n\n"
            "def task(a) -> Row:\n    return a\n",
            id="named-tuple",
        ),
        pytest.param(
            # Keyword fields: deprecated in 3.13, still read where they run.
            "import typing\n\nT = {v}\nRow = typing.NamedTuple('Row', x='T')\n\n\n"
            "def task(a) -> Row:\n    return a\n",
            id="named-tuple-keyword-field",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nRow = typing.NamedTuple('Row', [['x', 'T']])\n\n\n"
            "def task(a) -> Row:\n    return a\n",
            id="named-tuple-list-field",
        ),
        pytest.param(
            # The name is read in the string; what it holds is not followed.
            "import typing\n\nFIELDS = [('x', {v})]\n\n\n"
            "def task(a: \"typing.NamedTuple('R', FIELDS)\"):\n    return a\n",
            id="spec-name-in-a-string-annotation",
        ),
        pytest.param(
            "import dataclasses\n\nT = {v}\n"
            "Cfg = dataclasses.make_dataclass('Cfg', fields=[('x', 'T')])\n\n\n"
            "def task(a: Cfg):\n    return a\n",
            id="make-dataclass-fields-keyword",
        ),
        pytest.param(
            # A generated base's field types are read through `bases=`.
            "import dataclasses\n\nT = {v}\n\n\n"
            "def task(\n    x: dataclasses.make_dataclass(\n        'Child', [],\n"
            "        bases=(dataclasses.make_dataclass('Base', [('x', 'T')]),),\n    ),\n):\n"
            "    return x\n",
            id="make-dataclass-generated-base",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\n"
            "def task(x: typing.ForwardRef(arg='T')):\n    return x\n",
            id="forward-ref-keyword",
        ),
        pytest.param(
            # An unpacked argument has no place to read it by.
            "import typing\n\nT = {v}\n\n\n"
            "def task(x: typing.ForwardRef(**{{'arg': 'T'}})):\n    return x\n",
            id="forward-ref-unpacked",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nREF = typing.ForwardRef(arg='T')\n\n\n"
            "def task(a: REF):\n    return a\n",
            id="alias-forward-ref-keyword",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nNT = typing.NewType(*('N', 'T'))\n\n\n"
            "def task(x: NT):\n    return x\n",
            id="alias-new-type-unpacked",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nTD = typing.TypedDict('TD', {{**{{'a': 'T'}}}})\n\n\n"
            "def task(x: TD):\n    return x\n",
            id="alias-typed-dict-spread",
        ),
        pytest.param(
            "import dataclasses\n\nT = {v}\nCfg = dataclasses.make_dataclass(\n"
            "    'Cfg', [], bases=(dataclasses.make_dataclass('Base', [('x', 'T')]),)\n)\n\n\n"
            "def task(a: Cfg):\n    return a\n",
            id="alias-make-dataclass-generated-base",
        ),
        pytest.param(
            # A spec computed in an annotation: its strings are read, as main
            # read every string in an annotation (#334 review).
            "import typing\n\nEXTRA = []\nT = {v}\n\n\n"
            "def task(x: typing.NamedTuple('Row', [('a', 'T')] + EXTRA)):\n    return x\n",
            id="computed-spec-in-an-annotation",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\n"
            "def task(x: typing.TypedDict('TD', dict(a='T'))):\n    return x\n",
            id="computed-dict-spec-in-an-annotation",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\n"
            "def task(x: typing.TypedDict('TD', {{**{{'a': 'T'}}}})):\n    return x\n",
            id="spread-dict-spec-in-an-annotation",
        ),
        pytest.param(
            "import sys\n\nT = {v}\nAlias = list['T'] if sys.argv else dict\n\n\n"
            "def task(x: Alias):\n    return x\n",
            id="alias-conditional",
        ),
        pytest.param(
            "T = {v}\nif True:\n\n    class Holder:\n        Alias = list['T']\n"
            "        x: Alias = None\n\n\ndef task():\n    return Holder\n",
            id="alias-in-a-class-in-a-block",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\n"
            "def task(x: typing.NewType(*('N', 'T'))):\n    return x\n",
            id="new-type-unpacked",
        ),
        pytest.param(
            # The edit is to the function a string annotation calls.
            "import typing\n\n\ndef make(t):\n    return typing.Optional[{v}]\n\n\n"
            "def task(x: 'make(int)'):\n    return x\n",
            id="call-in-a-string-annotation",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nRow = typing.TypedDict('Row', {{'x': 'T'}})\n\n\n"
            "def task(a: Row):\n    return a\n",
            id="typed-dict",
        ),
        pytest.param(
            "import dataclasses\n\nT = {v}\n"
            "Cfg = dataclasses.make_dataclass('Cfg', [('x', 'T')])\n\n\n"
            "def task(a: Cfg):\n    return a\n",
            id="make-dataclass",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nV = typing.TypeVar('V', bound='T')\n\n\n"
            "def task(x: V):\n    return x\n",
            id="type-var-bound",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nV = typing.TypeVar('V', 'T', bytes)\n\n\n"
            "def task(x: V):\n    return x\n",
            id="type-var-constraint",
        ),
        pytest.param(
            # `default=` runs from 3.13; the record only parses the script.
            "import typing\n\nT = {v}\nV = typing.TypeVar('V', default='T')\n\n\n"
            "def task(x: V):\n    return x\n",
            id="type-var-default",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nREF = typing.ForwardRef('T')\n\n\n"
            "def task(a: REF):\n    return a\n",
            id="forward-ref",
        ),
        pytest.param(
            # pydantic resolves a supertype given as a string.
            "import typing\n\nT = {v}\nNT = typing.NewType('NT', 'T')\n\n\n"
            "def task(x: NT):\n    return x\n",
            id="new-type-supertype",
        ),
        pytest.param(
            "import typing\n\nT = {v}\nNT = typing.NewType('NT', tp='T')\n\n\n"
            "def task(x: NT):\n    return x\n",
            id="new-type-supertype-keyword",
        ),
    ],
)
def test_a_string_a_type_hint_reader_resolves_counts(tmp_path, text):
    """A string outside an annotation is a reference where a hint reader
    resolves it against the module (`typing.get_type_hints`, pydantic): in a
    type alias an annotation names, transitively, a declared `TypeAlias`, the
    field types of a functional `NamedTuple`, `TypedDict` or `make_dataclass`,
    a `TypeVar`'s bound and constraints, `ForwardRef`'s argument, a
    `NewType`'s supertype (#329); and, in an annotation, one given to a call
    whose result carries it (`opt('T')`)."""
    one = _digest_of_script(tmp_path, "tr1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "tr2", text.format(v="str"), {"task"})
    assert one != two


def test_a_string_nested_past_the_parsers_depth_names_nothing(tmp_path):
    """A string nested past the parser's depth guard (MemoryError, 3.11 to
    3.15) names nothing, in a declared alias's value as in an annotation:
    the record is taken, not failed (#334 review)."""
    deep = "-" * 7000 + "1"
    text = (
        "from typing import TypeAlias\n\nT = {v}\nAlias = list['T']\n"
        f"Deep: TypeAlias = '{deep}'\n\n\ndef task(x: Alias, y: Deep):\n    return x\n"
    )
    one = _digest_of_script(tmp_path, "deep1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "deep2", text.format(v="str"), {"task"})
    assert one != two


@pytest.mark.parametrize(
    "text",
    [
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\ndef opt(name, tp):\n    return typing.Optional[name]\n\n\nNewType = opt\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-assignment",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\ndef NewType(name, tp):\n    return typing.Optional[name]\n\n\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-def",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\n\n\nclass NewType:\n    def __init__(self, name, tp):\n        self.name = name\n\n\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-class",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\nfrom mushin_t_helpers import NewType\n\nT = {v}\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-another-import",
        ),
        pytest.param(
            "import typing\nimport mushin_t_helpers as typing\n\nT = {v}\nAlias = typing.NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="module-rebound-by-another-import",
        ),
        pytest.param(
            "import typing\n\nT = {v}\n\n\ndef helper(typing=None):\n    return typing\n\n\nAlias = typing.NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="module-shadowed-by-a-parameter",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\ntry:\n    pass\nexcept Exception as NewType:\n    pass\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-an-except-name",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\nmatch 1:\n    case NewType:\n        pass\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="rebound-by-a-match-capture",
        ),
        pytest.param(
            "import typing\nfrom mushin_t_helpers import *\n\nT = {v}\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="star-imported-from-elsewhere",
        ),
        pytest.param(
            "import typing\nfrom mushin_t_helpers import *\n\nT = {v}\nAlias = typing.NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="module-under-a-star-import",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\nglobals()['X'] = 1\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="after-a-globals-store",
        ),
        pytest.param(
            "import typing\n\nT = {v}\ntyping.X = 1\nAlias = typing.NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="after-a-store-into-typing",
        ),
        pytest.param(
            "import typing\nfrom typing import NewType\n\nT = {v}\ntyping.X = 1\nAlias = NewType('N', 'T')\n\n\ndef task(x: Alias):\n    return x\n",
            id="bare-after-a-store-into-typing",
        ),
    ],
)
def test_a_plain_call_named_like_a_typing_form_in_an_alias_reads_nothing(
    tmp_path, text
):
    """In an alias's value, a call of a typing form's name that the script
    binds otherwise (a def, an assignment, another import, a parameter, an
    except or match name, a star import, a store into a namespace) is a
    plain call, a value: its strings are not read, though the typing form
    would read `NewType`'s supertype (#334 review). In an annotation every
    string is read as main reads it, so this is the alias path only."""
    one = _digest_of_script(tmp_path, "pc1", text.format(v="int"), {"task"})
    two = _digest_of_script(tmp_path, "pc2", text.format(v="str"), {"task"})
    assert one == two


def test_a_second_sweep_in_the_script_is_not_the_firsts_code(tmp_path):
    """Two `@mushin.sweep` functions in one script: the task reads `mushin`
    through its own decorator, which does not make the other sweep its code."""
    text = (
        "import mushin\n\n\n@mushin.sweep\ndef exp_a(a):\n    return {{'v': a}}\n\n\n"
        "@mushin.sweep\ndef exp_b(a):\n    return {{'v': a * {k}}}\n"
    )
    one = _digest_of_script(tmp_path, "two1", text.format(k=1), {"exp_a"})
    two = _digest_of_script(tmp_path, "two2", text.format(k=2), {"exp_a"})
    assert one == two


def test_a_main_guard_inside_a_script_helper_counts(tmp_path):
    """In a driver script `__name__ == "__main__"` holds everywhere, so a
    helper's guarded branch runs: it is code the task runs."""
    text = (
        "def helper(x):\n    if __name__ == '__main__':\n        return x * {k}\n"
        "    return x\n\n\ndef task(a):\n    return helper(a)\n"
    )
    one = _digest_of_script(tmp_path, "mg1", text.format(k=2), {"task"})
    two = _digest_of_script(tmp_path, "mg2", text.format(k=20), {"task"})
    assert one != two


def test_a_script_helpers_annotations_count(tmp_path):
    """An annotation is evaluated where the definition is: what it names is
    code the definition reads (a decorator may act on it)."""
    text = (
        "SCALE = {v}\n\n\ndef helper(x, factor: SCALE = 1):\n    return x\n\n\n"
        "def task(a):\n    return helper(a)\n"
    )
    one = _digest_of_script(tmp_path, "ann1", text.format(v=2), {"task"})
    two = _digest_of_script(tmp_path, "ann2", text.format(v=20), {"task"})
    assert one != two


def test_a_second_stale_episode_after_a_reload_warns_again(project):
    root, exp = project
    _code(exp.W.task)
    _write(root, scale=100)  # edited, not reloaded
    with pytest.warns(UserWarning, match="changed on disk after this process"):
        _code(exp.W.task)
    exp = _reload(exp)
    _code(exp.W.task)  # the new load's baseline
    _write(root, scale=1000)  # edited again, not reloaded
    with pytest.warns(UserWarning, match="changed on disk after this process"):
        _code(exp.W.task)


def test_the_baseline_does_not_keep_a_script_alive(tmp_path):
    """A notebook re-running a script keeps replacing its functions: the
    baseline must not pin the old ones (and their namespace)."""
    import gc
    import weakref

    from mushin._resume import _script_entry

    path = tmp_path / "mushin_t_pin.py"
    ns = _script_ns(path, "BIG = list(range(10))\n\n\ndef task(a):\n    return a\n")
    task = ns.pop("task")
    probe = weakref.ref(task)
    _script_entry(str(path), ns, {"task"}, (task,))
    del task
    gc.collect()
    assert probe() is None


def test_an_edit_that_keeps_size_and_mtime_is_seen(project):
    """A same-size edit within one tick of a coarse file clock (Windows) has
    the same size and modification time: the file's bytes decide."""
    from mushin._resume import _parsed, _script_digest

    root, _ = project
    path = root / "mushin_t_tick.py"
    path.write_text("K = 2\n")
    st = path.stat()
    first = _parsed(path)[0]
    script_first = _script_digest(path, frozenset({"K"}))[0]
    path.write_text("K = 3\n")
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert path.stat().st_mtime_ns == st.st_mtime_ns
    assert _parsed(path)[0] != first
    assert _script_digest(path, frozenset({"K"}))[0] != script_first


# --- the script rule follows what runs (review cases from #270) ----------------
#
# Each text is a driver script whose task is `task`; `{k}` is the edit. An
# EDIT changes what the task computes, so the script's digest must change; a
# NOT_EDIT does not, so it must not (extending a grid, renaming nothing).

SCRIPT_EDITS = {
    "a decorator alias": (
        "MODELS = {{}}\n\n\ndef register(cls):\n    MODELS[cls.__name__] = cls\n"
        "    return cls\n\n\nregister_model = register\n\n\n@register_model\n"
        "class Lin:\n    K = {k}\n\n\ndef task(a):\n    return a * MODELS['Lin'].K\n"
    ),
    "a match capture": (
        "CFG = {{'scale': {k}}}\nmatch CFG:\n    case {{'scale': SCALE}}:\n"
        "        pass\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a value a conditional rebinding may keep": (
        "FAST = False\nSCALE = {k}\nif FAST:\n    SCALE = 5\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
    "a walrus inside a comprehension": (
        "VALS = [(LAST := v) for v in range({k})]\n\n\ndef task(a):\n    return a * LAST\n"
    ),
    "a constant computed from another": (
        "BASE = {k}\nSCALE = BASE * 10\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a value rebound before the task reads it (a function may run between)": (
        "SCALE = {k}\nSCALE = 5\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a value a function computes while the script runs": (
        "BASE = {k}\n\n\ndef scale():\n    return BASE * 10\n\n\nSCALE = scale()\n"
        "BASE = 100\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a value rebound after the run call": (
        "MODE = 'm{k}'\n\n\ndef task(a):\n    return len(MODE) * a\n\n\n"
        "if __name__ == '__main__':\n    first = run(task)\n    MODE = 'slow'\n"
    ),
    "a lambda after a semicolon": (
        "SCALE = {k}\nA = 1; F = lambda a: a * SCALE\n\n\ndef task(a):\n    return F(a)\n"
    ),
    "a helper named like a comprehension": (
        "SCALE = {k}\n\n\ndef genexpr(x):\n    return x * SCALE\n\n\n"
        "def task(a):\n    return genexpr(a)\n"
    ),
    "a star import inside a block, beside a definition it may decorate": (
        "SCALE = {k}\ntry:\n    from mushin_t_no_settings import *\nexcept ImportError:\n"
        "    pass\n\n\n@cached\ndef report():\n    return 1\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
    "a function registered on the function the task calls": (
        "import functools\n\n\n@functools.singledispatch\ndef scale(x):\n    return x\n\n\n"
        "@scale.register(int)\ndef _(x):\n    return x * {k}\n\n\n"
        "def task(a):\n    return scale(a)\n"
    ),
    "a function registered on a class the task reads": (
        "class Registry:\n    items = {{}}\n\n    @classmethod\n    def register(cls, fn):\n"
        "        cls.items[fn.__name__] = fn\n        return fn\n\n\n@Registry.register\n"
        "def lin(x):\n    return x * {k}\n\n\ndef task(a):\n    return Registry.items['lin'](a)\n"
    ),
    "a function registered on an object the task reads": (
        "class Reg:\n    def __init__(self):\n        self.d = {{}}\n\n    def add(self, fn):\n"
        "        self.d[fn.__name__] = fn\n        return fn\n\n\nMODELS = Reg()\n\n\n"
        "@MODELS.add\ndef lin(x):\n    return x * {k}\n\n\n"
        "def task(a):\n    return MODELS.d['lin'](a)\n"
    ),
    "a method named like a comprehension": (
        "SCALE = {k}\n\n\nclass C:\n    def genexpr(self):\n        return SCALE\n\n\n"
        "def task(a):\n    return C().genexpr() * a\n"
    ),
    "a value a walrus in a branch that did not run left as it was": (
        "FLAG = False\nX = {k}\nY = (X := 1) if FLAG else 0\nZ = X * 2\n\n\n"
        "def task(a):\n    return a * Z\n"
    ),
    "an annotation read after the definition": (
        "import typing\n\n\ndef task(a: Hint):\n    return typing.get_type_hints(task)\n\n\n"
        "Hint = {k}\n"
    ),
    "a class body's generator reading the global it shadows": (
        "n = {k}\n\n\nclass W:\n    n = 1\n    t = sum(n for _ in range(2))\n\n\n"
        "def task(a):\n    return a * W.t\n"
    ),
    "a registry a closure keeps": (
        "def make_registry():\n    items = {{}}\n\n    def add(fn):\n"
        "        items[fn.__name__] = fn\n        return fn\n\n    def get(k):\n"
        "        return items[k]\n\n    return add, get\n\n\nadd, get = make_registry()\n\n\n"
        "@add\ndef lin(x):\n    return x * {k}\n\n\ndef task(a):\n    return get('lin')(a)\n"
    ),
    # #277 pinned this as no edit while the task read only `Model.x`; the
    # record cannot tell that task from this one, which reads the hint (#324).
    "a class annotation left as a string, read as a hint": (
        "from __future__ import annotations\n\nimport typing\n\nTensor = {k}\n\n\n"
        "class Model:\n    x: Tensor = 1\n\n\n"
        "def task(a):\n    return typing.get_type_hints(Model)['x']\n"
    ),
    "an annotation a dataclass in the task reads": (
        "import dataclasses\n\nHint = {k}\n\n\ndef task(a):\n    @dataclasses.dataclass\n"
        "    class Row:\n        x: Hint = 0\n\n    return Row\n"
    ),
    "a registry imported from elsewhere that a script decorator fills": (
        "from sys import modules as REG\n\n\ndef register(cls):\n"
        "    REG[cls.__name__] = cls\n    return cls\n\n\n@register\nclass Lin:\n"
        "    K = {k}\n\n\ndef task(a):\n    return a * REG['Lin'].K\n"
    ),
    "a global a lambda default reads beside a local annotation": (
        "Hint = {k}\n\n\ndef task(a):\n    x: Hint = a\n    f = lambda y=Hint: y\n"
        "    return f()\n"
    ),
    "a walrus in a nested definition's default": (
        "if True:\n\n    def helper(x=(SCALE := {k})):\n        return x\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
    "a star capture": (
        "CFG = [1, {k}]\nmatch CFG:\n    case [_, *REST]:\n        pass\n\n\n"
        "def task(a):\n    return a * REST[0]\n"
    ),
    "a mapping rest capture": (
        "CFG = {{'a': 1, 'b': {k}}}\nmatch CFG:\n    case {{'a': _, **REST}}:\n        pass\n\n\n"
        "def task(a):\n    return a * REST['b']\n"
    ),
    "a value set in the main block's else, which a spawned child runs": (
        "SCALE = 2\n\n\ndef task(a):\n    return a * SCALE\n\n\n"
        "if __name__ == '__main__':\n    run(task)\nelse:\n    SCALE = {k}\n"
    ),
    "a decorator aliased from a class attribute": (
        "MODELS = {{}}\n\n\nclass Reg:\n    @staticmethod\n    def add(cls):\n"
        "        MODELS[cls.__name__] = cls\n        return cls\n\n\nregister = Reg.add\n\n\n"
        "@register\nclass Lin:\n    K = {k}\n\n\ndef task(a):\n    return a * MODELS['Lin'].K\n"
    ),
    "a walrus in a lambda default": (
        "F = lambda x=(SCALE := {k}): x\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a global a function in a block declares": (
        "DEVICE = 'cpu'\nif True:\n\n    def setup():\n        global DEVICE\n"
        "        DEVICE = 'cuda:{k}'\n\n\ndef task(a):\n    return len(DEVICE) * a\n"
    ),
    "a global a method of a class in a block declares": (
        "DEVICE = 'cpu'\ntry:\n\n    class Setup:\n        def go(self):\n"
        "            global DEVICE\n            DEVICE = 'cuda:{k}'\n\n    Setup().go()\n"
        "except Exception:\n    pass\n\n\ndef task(a):\n    return len(DEVICE) * a\n"
    ),
    "a global an inner function in a block declares": (
        "X = 0\nif True:\n\n    def outer():\n        def inner():\n            global X\n"
        "            X = {k}\n\n        inner()\n\n    outer()\n\n\ndef task(a):\n    return a * X\n"
    ),
    "a walrus in a lambda default under a block function's global": (
        "X = 0\nif True:\n\n    def setup():\n        global X\n"
        "        f = lambda q=(X := {k}): q\n        return f\n\n    setup()\n\n\n"
        "def task(a):\n    return a * X\n"
    ),
    "a walrus in a nested definition's default under a global": (
        "X = 0\nif True:\n\n    def setup():\n        global X\n\n"
        "        def g(a=(X := {k})):\n            return a\n\n    setup()\n\n\n"
        "def task(a):\n    return a * X\n"
    ),
    "a walrus in a nested class keyword under a global": (
        "X = 0\nif True:\n\n    def setup():\n        global X\n\n"
        "        class C(dict, x=(X := {k})):\n            pass\n\n    setup()\n\n\n"
        "def task(a):\n    return a * X\n"
    ),
    "a capture under a block function's global": (
        "X = 0\nif True:\n\n    def setup(v):\n        global X\n        match v:\n"
        "            case [X]:\n                pass\n\n    setup([{k}])\n\n\n"
        "def task(a):\n    return a * X\n"
    ),
    "an augmented assignment": (
        "SCALE = {k}\nSCALE += 1\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a value read when it was computed": (
        "SCALE = {k}\nFACTOR = SCALE * 2\nSCALE = 100\n\n\n"
        "def task(a):\n    return a * FACTOR\n"
    ),
    "a walrus in an annotation-only subscript target": (
        "SCALE = 1\nA = [0] * 5\nA[(SCALE := {k})]: int\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
}

SCRIPT_NOT_EDITS = {
    "a grid in a main-block try whose handler names what the task's import uses": (
        "try:\n    import mushin_t_no_wandb as wandb\nexcept ImportError as e:\n"
        "    wandb = None\n    print('no wandb:', e)\n\n\ndef task(a):\n    return a if wandb is None else 0\n\n\n"
        "if __name__ == '__main__':\n    try:\n        run(task, a=list(range({k})))\n"
        "    except KeyboardInterrupt as e:\n        print(e)\n"
    ),
    "a block's function that only reads a global it declares": (
        "SCALE = 2\nif True:\n\n    def report():\n        global SCALE\n"
        "        print('scale', SCALE, {k})\n\n    GRID = list(range({k}))\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
    "a decorator alias that rebinds the name it aliases": (
        "def register(fn):\n    return fn\n\n\na = register\nregister = a\n\n\n"
        "@a\ndef other():\n    return {k}\n\n\ndef task(x):\n    return x\n"
    ),
    "a walrus in a lambda body": (
        "F = lambda: (SCALE := {k})\nSCALE = 2\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a loop over the grid beside a registration in its block": (
        "MODELS = {{}}\nGRID = list(range({k}))\n\n\ndef register(cls):\n"
        "    MODELS[cls.__name__] = cls\n    return cls\n\n\nif True:\n\n    @register\n"
        "    class Lin:\n        K = 1\n\n    for g in GRID:\n        print(g)\n\n\n"
        "def task(a):\n    return a * MODELS['Lin'].K\n"
    ),
    "a name a class body's block binds and reads": (
        "lr = [0.1, {k}]\n\n\nclass Cfg:\n    if True:\n        lr = 0.1\n        warm = lr * 10\n\n\n"
        "def task(a):\n    return Cfg.warm * a\n"
    ),
    "a class body's except name named like a global": (
        "err = {k}\n\n\nclass Cfg:\n    try:\n        X = 1 / 0\n"
        "    except ZeroDivisionError as err:\n        X = str(err)\n\n\n"
        "def task(a):\n    return len(Cfg.X) * a\n"
    ),
    "a grid in the block that registers a definition": (
        "MODELS = {{}}\n\n\ndef register(cls):\n    MODELS[cls.__name__] = cls\n    return cls\n\n\n"
        "if True:\n\n    @register\n    class Lin:\n        K = 1\n\n    GRID = list(range({k}))\n\n\n"
        "def task(a):\n    return a * MODELS['Lin'].K\n"
    ),
    "a CLI group whose callback seeds what the task uses": (
        "import click\nimport torch\n\n\ndef set_seed(seed):\n    torch.manual_seed(seed)\n\n\n"
        "def task(lr):\n    return float(torch.tensor(lr))\n\n\n@click.group()\n"
        "def cli():\n    set_seed(0)\n\n\n@cli.command()\ndef sweep():\n"
        "    run(task, lr=list(range({k})))\n"
    ),
    "a class body's loop variable named like a global": (
        "i = {k}\n\n\nclass Table:\n    rows = []\n    for i in range(2):\n"
        "        rows.append(i)\n\n\ndef task(a):\n    return a * len(Table.rows)\n"
    ),
    "a decorator whose wrapper only shares a module with the task": (
        "import math\n\n\ndef _sync():\n    return math.floor(1.0)\n\n\n"
        "def timed(fn):\n    def wrapper(*a):\n        _sync()\n        return fn(*a)\n\n"
        "    return wrapper\n\n\ndef task(a):\n    return math.sqrt(a)\n\n\n"
        "@timed\ndef evaluate():\n    return {k}\n"
    ),
    "a definition decorated in the block that defines its decorator": (
        "SCALE = 2\nif True:\n\n    def timer(fn):\n        return fn\n\n    @timer\n"
        "    def plot():\n        return SCALE + {k}\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    # A decorator's own annotations register nothing, though the task's
    # annotations name `dict` too (#328 review).
    "a decorator whose wrapper's annotation names what the task's does": (
        "from __future__ import annotations\n\n\ndef timer(fn):\n"
        "    def wrapper(*a) -> dict:\n        return fn(*a)\n\n    return wrapper\n\n\n"
        "@timer\ndef plot():\n    return {k}\n\n\n"
        "def task(a) -> dict:\n    return {{'v': a}}\n"
    ),
    "a decorator whose code reads what only the task's annotation names": (
        "from __future__ import annotations\n\nimport collections\n\n\n"
        "def timer(fn):\n    collections.Counter()\n    return fn\n\n\n"
        "@timer\ndef plot():\n    return {k}\n\n\n"
        "class task:\n    def run(self, x: collections.OrderedDict):\n        return x\n"
    ),
    # A `Literal` value is no reference: extending the grid stays no edit
    # (#328 review).
    "a Literal value spelling the run's grid": (
        "from typing import Literal\n\ngrid = [1, {k}]\n\n\n"
        "def task(a, mode: Literal['grid', 'random'] = 'grid'):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a Literal value spelling the run's grid, in a string": (
        "from typing import Literal\n\ngrid = [1, {k}]\n\n\n"
        "def task(a, mode: \"Literal['grid']\" = 'grid'):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "an Annotated note spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n\n\n"
        "def task(a: typing.Annotated[int, 'grid']):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    # Where no hint reader resolves a string, it is a value, though it spells
    # the run's grid (#329, #323).
    "a subscript spelling the run's grid": (
        "cfg = {{'grid': 2}}\ngrid = [1, {k}]\nscale = cfg['grid']\n\n\n"
        "def task(a):\n    return a * scale\n\n\nds = run(a=grid)\n"
    ),
    "a subscript in the task spelling the run's grid": (
        "cfg = {{'grid': 2}}\ngrid = [1, {k}]\n\n\n"
        "def task(a):\n    return a * cfg['grid']\n\n\nds = run(a=grid)\n"
    ),
    "a NewType alias spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nGrid = typing.NewType('grid', int)\n\n\n"
        "def task(a: Grid):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a Literal alias spelling the run's grid": (
        "from typing import Literal\n\ngrid = [1, {k}]\nMode = Literal['grid', 'random']\n\n\n"
        "def task(a, mode: Mode = 'grid'):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an Annotated note naming a value that spells the run's grid": (
        "from typing import Annotated\n\ngrid = [1, {k}]\nMETA = {{'kind': 'grid'}}\n\n\n"
        "def task(a: Annotated[int, META]):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a NamedTuple's names spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n"
        "Row = typing.NamedTuple('grid', [('grid', int)])\n\n\n"
        "def task(a: Row):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a TypedDict's keys spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nRow = typing.TypedDict('grid', {{'grid': int}})\n\n\n"
        "def task(a: Row):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a make_dataclass's names spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\n"
        "Cfg = dataclasses.make_dataclass(\n"
        "    'grid', ['grid', ('lr', float)], namespace={{'kind': 'grid'}}\n)\n\n\n"
        "def task(a: Cfg):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a TypeVar's name spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nV = typing.TypeVar('grid')\n\n\n"
        "def task(a: V):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a TypeVar's name given by keyword spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nV = typing.TypeVar(name='grid')\n\n\n"
        "def task(a: V):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ParamSpec's name spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nP = typing.ParamSpec('grid')\n\n\n"
        "def task(f: typing.Callable[P, int]):\n    return f\n\n\nds = run(a=grid)\n"
    ),
    "a TypeVarTuple's name spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nTs = typing.TypeVarTuple('grid')\n\n\n"
        "def task(*a: typing.Unpack[Ts]):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a NewType's name given by keyword spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nGrid = typing.NewType(name='grid', tp=int)\n\n\n"
        "def task(a: Grid):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ForwardRef's module spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nREF = typing.ForwardRef('int', module='grid')\n\n\n"
        "def task(a: REF):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ForwardRef in an Annotated note spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n\n\n"
        "def task(a: typing.Annotated[int, typing.ForwardRef('grid')]):\n"
        "    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ForwardRef in a return's Annotated note spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n\n\n"
        "def task(a) -> typing.Annotated[int, typing.ForwardRef('grid')]:\n"
        "    return a\n\n\nds = run(a=grid)\n"
    ),
    "a field spec in an Annotated note whose type spells the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nFIELDS = [('x', 'grid')]\n\n\n"
        "def task(a: typing.Annotated[int, typing.NamedTuple('R', FIELDS)]):\n"
        "    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ForwardRef in an alias's Annotated note spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n"
        "Meta = typing.Annotated[int, typing.ForwardRef('grid')]\n\n\n"
        "def task(a: Meta):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a call in an Annotated note naming a value that spells the run's grid": (
        "from typing import Annotated\n\ngrid = [1, {k}]\nDESC = 'grid'\n\n\n"
        "def note(**kw):\n    return kw\n\n\n"
        "def task(a: Annotated[int, note(description=DESC)]):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    # In a type alias's value, a call that is no typing form is a value
    # (#334 review).
    "a call in an alias spelling the run's grid": (
        "grid = [1, {k}]\n\n\ndef kind(name, label=''):\n    return int\n\n\n"
        "Alias = kind('grid', label='grid')\n\n\ndef task(a: Alias):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a call in an alias naming a value that spells the run's grid": (
        "grid = [1, {k}]\nCFG = {{'mode': 'grid'}}\n\n\ndef build(cfg):\n    return int\n\n\n"
        "Alias = build(CFG)\n\n\ndef task(x: Alias):\n    return x\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a builder from a registry in an alias spelling the run's grid": (
        "grid = [1, {k}]\nBUILDERS = {{'grid': lambda: int}}\nmake = BUILDERS['grid']\n"
        "Alias = make()\n\n\ndef task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a namedtuple's field names spelling the run's grid": (
        "import collections\n\nlr = [1, {k}]\n"
        "Result = collections.namedtuple('Result', ['lr', 'loss'])\n\n\n"
        "def task(lr: float) -> Result:\n    return Result(lr, 0.0)\n\n\nds = run(lr=lr)\n"
    ),
    "a namedtuple's field string spelling the run's grid": (
        "import collections\n\nlr = [1, {k}]\n"
        "Result = collections.namedtuple('Result', 'lr, loss')\n\n\n"
        "def task(lr: float) -> Result:\n    return Result(lr, 0.0)\n\n\nds = run(lr=lr)\n"
    ),
    "an Enum's members spelling the run's grid": (
        "import enum\n\ngrid = [1, {k}]\nSearch = enum.Enum('Search', ['grid', 'random'])\n\n\n"
        "def task(a, s: Search = Search.grid):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an annotated class field's default spelling the run's grid": (
        "grid = [1, {k}]\n\n\nclass task:\n    mode: str = 'grid'\n    x: int = 1\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a dataclass field's default spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\n\n\n@dataclasses.dataclass\nclass task:\n"
        "    mode: str = 'grid'\n    x: int = 1\n\n\nds = run(a=grid)\n"
    ),
    "an annotated module name's default spelling the run's grid": (
        "grid = [1, {k}]\nmode: str = 'grid'\n\n\ndef task(a):\n    return a, mode\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a make_dataclass field's default spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\nCfg = dataclasses.make_dataclass(\n"
        "    'Cfg', [('mode', str, dataclasses.field(default='grid'))]\n)\n\n\n"
        "def task(a: Cfg):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    # A function's own assignments are no aliases the record follows; nor is
    # an index or an attribute set (#334 review).
    "a task's local named like an alias its annotation names": (
        "cfg = {{'grid': 2}}\ngrid = [1, {k}]\nUnit = int\n\n\n"
        "def task(a: Unit):\n    Unit = cfg['grid']\n    return a * Unit\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a task's item set under a typed index spelling the run's grid": (
        "lr = [1, {k}]\n\n\ndef task(lr: float, seed: int) -> dict:\n    results = {{}}\n"
        "    results[int(seed)] = {{'lr': lr, 'loss': 0.0}}\n    return results\n\n\n"
        "ds = run(lr=lr, seed=[0, 1])\n"
    ),
    "a class body's item set under a typed index spelling the run's grid": (
        "lr = [1, {k}]\n\n\nclass task:\n    seed: int = 0\n    results = {{}}\n"
        "    results[int(seed)] = {{'name': 'lr'}}\n\n\nds = run(lr=lr)\n"
    ),
    "an attribute set in a counted class body spelling the run's grid": (
        "grid = [1, {k}]\n\n\nclass Config:\n    pass\n\n\nclass task:\n"
        "    x: Config = None\n    Config.search = 'grid'\n\n\nds = run(a=grid)\n"
    ),
    "a dotted annotation's base picked by the run's grid name": (
        "import types\n\ngrid = [1, {k}]\n"
        "NAMESPACES = {{'grid': types.SimpleNamespace(Row=int)}}\nns = NAMESPACES['grid']\n\n\n"
        "def task(x: ns.Row):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a dispatch alias whose key compares to the run's grid": (
        "grid = [1, {k}]\nMODE = 'x'\nAlias = {{True: int, False: float}}[MODE == 'grid']\n\n\n"
        "def task(a: Alias):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    # Of a bound value, only a type expression is read (#334 review).
    "a dispatch dict's keys spelling the run's grid": (
        "import os\n\ngrid = [1, {k}]\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\n"
        "SAMPLERS = {{'grid': GridSampler, 'random': RandomSampler}}\n"
        "Sampler = SAMPLERS[os.environ.get('SAMPLER', 'random')]\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an inline dispatch dict's keys spelling the run's grid": (
        "grid = [1, {k}]\nMODE = 'random'\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\n"
        "Sampler = {{'grid': GridSampler, 'random': RandomSampler}}[MODE]\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a dispatch dict subscripted in an annotation by a value spelling the run's grid": (
        "grid = [1, {k}]\nMODE = 'grid'\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\n"
        "SAMPLERS = {{'grid': GridSampler, 'random': RandomSampler}}\n\n\n"
        "def task(a, s: SAMPLERS[MODE] = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an if-test in an annotation naming a value that spells the run's grid": (
        "grid = [1, {k}]\nMODE = 'grid'\n\n\n"
        "def task(a, s: int if MODE else float = 0):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a NewType given unpacked arguments spelling the run's grid": (
        "import typing\n\nARGS = ('grid', int)\ngrid = [1, {k}]\nNT = typing.NewType(*ARGS)\n\n\n"
        "def task(x: NT):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a type picked from a registry by the run's grid name": (
        "grid = [1, {k}]\nTYPES = {{'grid': int}}\nAlias = TYPES['grid']\n\n\n"
        "def task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a class attribute named like a module alias a method's annotation names": (
        "from __future__ import annotations\n\ngrid = [1, {k}]\nUnit = int\n\n\n"
        "class task:\n    Unit = 'grid'\n\n    def run(self, x: Unit):\n        return x\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a conditional alias whose test indexes by the run's grid": (
        "grid = [1, {k}]\nFLAGS = {{'grid': True}}\nSampler = int if FLAGS['grid'] else float\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a dispatch alias whose compare names a value spelling the run's grid": (
        "grid = [1, {k}]\nSEARCH = 'grid'\nMODE = 'x'\n"
        "Alias = {{True: int, False: float}}[MODE == SEARCH]\n\n\n"
        "def task(a: Alias):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a computed NamedTuple spec in an alias whose field name spells the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nEXTRA = []\n"
        "Row = typing.NamedTuple('Row', [('grid', float)] + EXTRA)\n\n\n"
        "def task(a) -> Row:\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a conditional type argument whose test indexes by the run's grid": (
        "grid = [1, {k}]\nFLAGS = {{'grid': True}}\n"
        "Alias = dict[str, int if FLAGS['grid'] else float]\n\n\n"
        "def task(a: Alias):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a factory call in a type argument spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n\n\ndef make_type(n):\n    return int\n\n\n"
        "Alias = typing.Optional[make_type('grid')]\n\n\ndef task(a: Alias):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a registry lookup nested in a type alias spelling the run's grid": (
        "grid = [1, {k}]\nTYPES = {{'grid': int}}\nAlias = list[TYPES['grid']]\n\n\n"
        "def task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "an Enum member picked by the run's grid name": (
        "import enum\n\ngrid = [1, {k}]\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\nclass Samplers(enum.Enum):\n"
        "    grid = GridSampler\n    random = RandomSampler\n\n\n"
        "Sampler = Samplers['grid'].value\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a dict merged with | spelling the run's grid": (
        "BASE = {{'lr': 0.1}}\nDEFAULTS = BASE | {{'search': 'grid'}}\ngrid = [1, {k}]\n\n\n"
        "def make(d):\n    return int\n\n\ndef task(a: make(DEFAULTS)):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a conditional type argument whose test compares to the run's grid": (
        "grid = [1, {k}]\nMODE = 'x'\nAlias = dict[str, int if MODE == 'grid' else float]\n\n\n"
        "def task(a: Alias):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a function's generic class named like a registry spelling the run's grid": (
        "import typing\n\nV = typing.TypeVar('V')\ngrid = [1, {k}]\nTYPES = {{'grid': int}}\n"
        "Alias = TYPES['grid']\n\n\ndef helper():\n    class TYPES(typing.Generic[V]):\n"
        "        pass\n\n    return TYPES\n\n\ndef task(x: Alias):\n    return x\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a type picked from an imported registry by the run's grid name": (
        "from registry import SAMPLERS\n\ngrid = [1, {k}]\nSampler = SAMPLERS['grid']\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a type picked from a module's registry by the run's grid name": (
        "import registry\n\ngrid = [1, {k}]\nSampler = registry.SAMPLERS['grid']\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an Enum member picked through __members__ by the run's grid name": (
        "import enum\n\ngrid = [1, {k}]\n\n\nclass Samplers(enum.Enum):\n"
        "    grid = int\n    random = float\n\n\n"
        "Sampler = Samplers.__members__['grid'].value\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a task's local type alias named like one its annotation names": (
        "import typing\n\ngrid = [1, {k}]\nUnit = int\n\n\n"
        "def task(a: Unit):\n    Unit = typing.Optional['grid']\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a list concatenated with + spelling the run's grid": (
        "BASE = ['lr']\nDEFAULTS = BASE + ['grid']\ngrid = [1, {k}]\n\n\n"
        "def make(d):\n    return int\n\n\ndef task(a: make(DEFAULTS)):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a conditional value whose branches spell the run's grid": (
        "FAST = True\nMODE = 'grid' if FAST else 'random'\ngrid = [1, {k}]\n\n\n"
        "def make(m):\n    return int\n\n\ndef task(a: make(MODE)):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a class's nested generic class named like a registry spelling the run's grid": (
        "import typing\n\nV = typing.TypeVar('V')\ngrid = [1, {k}]\nTYPES = {{'grid': int}}\n"
        "Alias = TYPES['grid']\n\n\nclass Helper:\n    class TYPES(typing.Generic[V]):\n"
        "        pass\n\n\ndef task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a class-level typing import named like a registry spelling the run's grid": (
        "grid = [1, {k}]\nOptional = {{'grid': int}}\nAlias = Optional['grid']\n\n\n"
        "class Helper:\n    from typing import Optional\n\n\n"
        "def task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a lookup class's member picked by the run's grid name": (
        "grid = [1, {k}]\n\n\nclass GridSampler:\n    pass\n\n\nclass RandomSampler:\n    pass\n\n\n"
        "class Samplers:\n    _by_name = {{'grid': GridSampler, 'random': RandomSampler}}\n\n"
        "    def __class_getitem__(cls, name):\n        return cls._by_name[name]\n\n\n"
        "Sampler = Samplers['grid']\n\n\ndef task(a, s: Sampler = None):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a type picked from a relative typing module's registry by the run's grid name": (
        "from .typing import SAMPLERS\n\ngrid = [1, {k}]\nSampler = SAMPLERS['grid']\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a renamed Literal alias spelling the run's grid": (
        "from typing import Literal as L\n\ngrid = [1, {k}]\nMode = L['grid', 'random']\n\n\n"
        "def task(a, mode: Mode = 'grid'):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a generic singleton's lookup by the run's grid name": (
        "from typing import Generic, TypeVar\n\nT = TypeVar('T')\n\n\n"
        "class Registry(Generic[T]):\n    def __getitem__(self, k):\n        return object\n\n\n"
        "Registry = Registry()\ngrid = [1, {k}]\nSampler = Registry['grid']\n\n\n"
        "def task(x: Sampler):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a decorated generic singleton's lookup by the run's grid name": (
        "from typing import Generic, TypeVar\n\nT = TypeVar('T')\n\n\n"
        "def singleton(cls):\n    return cls()\n\n\n@singleton\n"
        "class Registry(Generic[T]):\n    def __getitem__(self, k):\n        return object\n\n\n"
        "grid = [1, {k}]\nSampler = Registry['grid']\n\n\n"
        "def task(x: Sampler):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a rebound typing name's lookup by the run's grid name": (
        "from typing import Optional\n\nOptional = {{'grid': int}}\ngrid = [1, {k}]\n"
        "Alias = Optional['grid']\n\n\ndef task(x: Alias):\n    return x\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a rebound builtin's lookup by the run's grid name": (
        "list = {{'grid': int}}\ngrid = [1, {k}]\nAlias = list['grid']\n\n\n"
        "def task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a generic lookup class's member picked by the run's grid name": (
        "from typing import Generic, TypeVar\n\nT = TypeVar('T')\ngrid = [1, {k}]\n\n\n"
        "class GridSampler:\n    pass\n\n\nclass Samplers(Generic[T]):\n"
        "    _by_name = {{'grid': GridSampler}}\n\n    def __class_getitem__(cls, name):\n"
        "        return cls._by_name[name]\n\n\nSampler = Samplers['grid']\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a generic class's assigned lookup picked by the run's grid name": (
        "grid = [1, {k}]\n\n\ndef _look(cls, name):\n    return int\n\n\n"
        "class Samplers(dict[str, type]):\n    __class_getitem__ = classmethod(_look)\n\n\n"
        "Sampler = Samplers['grid']\n\n\ndef task(a, s: Sampler = None):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a generic class's metaclass lookup picked by the run's grid name": (
        "from typing import Generic, TypeVar\n\nT = TypeVar('T')\ngrid = [1, {k}]\n\n\n"
        "class Meta(type):\n    def __getitem__(cls, name):\n        return int\n\n\n"
        "class Samplers(Generic[T], metaclass=Meta):\n    pass\n\n\n"
        "Sampler = Samplers['grid']\n\n\ndef task(a, s: Sampler = None):\n    return a\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a union built by a comprehension over keys spelling the run's grid": (
        "from typing import Union\n\ngrid = [1, {k}]\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\n"
        "SAMPLERS = {{'grid': GridSampler, 'random': RandomSampler}}\n"
        "AnySampler = Union[*(SAMPLERS[k] for k in ('grid', 'random'))]\n\n\n"
        "def task(a, s: AnySampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a class body's singleton lookup by the run's grid name": (
        "from typing import Generic, TypeVar\n\nT = TypeVar('T')\ngrid = [1, {k}]\n\n\n"
        "class Registry(Generic[T]):\n    def __getitem__(self, k):\n        return int\n\n\n"
        "class Samplers:\n    Registry = Registry()\n    Default = Registry['grid']\n\n"
        "    def pick(self, s: Default = None):\n        return s\n\n\n"
        "def task(a, s: Samplers = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a class body's rebound typing name's lookup by the run's grid name": (
        "from typing import Optional\n\ngrid = [1, {k}]\n\n\nclass task:\n"
        "    Optional = {{'grid': int}}\n    Alias = Optional['grid']\n    x: Alias = None\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a make_dataclass's module spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\n"
        "Cfg = dataclasses.make_dataclass('Cfg', [('lr', float)], module='grid')\n\n\n"
        "def task(a: Cfg):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a rebound typing module's lookup by the run's grid name": (
        "import typing\n\ngrid = [1, {k}]\n\n\nclass Registry:\n    TYPES = {{'grid': int}}\n\n\n"
        "typing = Registry\nAlias = typing.TYPES['grid']\n\n\n"
        "def task(x: Alias):\n    return x\n\n\nds = run(a=grid)\n"
    ),
    "a class body's rebound typing module's lookup by the run's grid name": (
        "import typing\n\ngrid = [1, {k}]\n\n\nclass Registry:\n    TYPES = {{'grid': int}}\n\n\n"
        "class task:\n    typing = Registry\n    Alias = typing.TYPES['grid']\n"
        "    x: Alias = None\n\n\nds = run(a=grid)\n"
    ),
    "a conditional alias whose test spells the run's grid": (
        "import sys\n\ngrid = [1, {k}]\n\n\nclass GridSampler:\n    pass\n\n\n"
        "class RandomSampler:\n    pass\n\n\n"
        "Sampler = GridSampler if sys.argv[-1] == 'grid' else RandomSampler\n\n\n"
        "def task(a, s: Sampler = None):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a conditional alias whose test names a value that spells the run's grid": (
        "grid = [1, {k}]\nMODE = 'grid'\nAlias = int if MODE else float\n\n\n"
        "def task(a: Alias):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a make_dataclass's names given by the fields keyword spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\n"
        "Cfg = dataclasses.make_dataclass('Cfg', fields=['grid', ('lr', float)])\n\n\n"
        "def task(a: Cfg):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a ForwardRef's module given by place spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nREF = typing.ForwardRef('int', False, 'grid')\n\n\n"
        "def task(a: REF):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "an environment set under a two-part dotted annotation spelling the run's grid": (
        "import os\n\ngrid = [1, {k}]\n\n\n"
        "def task(out: os.PathLike):\n    os.environ['SEARCH'] = 'grid'\n    return out\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a task local named like a dotted annotation's inner name": (
        "import os\n\ncfg = {{'grid': 2}}\ngrid = [1, {k}]\n\n\n"
        "def task(a: os.path.PathLike):\n    path = cfg['grid']\n    return a, path\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a ForwardRef in a local annotation spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\n\n\n"
        "def task(a):\n    y: typing.ForwardRef('grid') = a\n    return y\n\n\n"
        "ds = run(a=grid)\n"
    ),
    # A field spec given through a name keeps its shape: a field's name is
    # not a type (#334 review).
    "a NamedTuple's field names given through a name spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nFIELDS = [('grid', float)]\n"
        "Row = typing.NamedTuple('Row', FIELDS)\n\n\n"
        "def task(a) -> Row:\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a NamedTuple's field names given starred spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nBASE = [('grid', float)]\n"
        "Row = typing.NamedTuple('Row', [*BASE, ('lr', float)])\n\n\n"
        "def task(a) -> Row:\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a TypedDict's keys given through a name spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nSPEC = {{'grid': int}}\n"
        "Row = typing.TypedDict('Row', SPEC)\n\n\n"
        "def task(a: Row):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a TypedDict's keys given spread spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nBASE = {{'grid': int}}\n"
        "Row = typing.TypedDict('Row', {{**BASE, 'lr': float}})\n\n\n"
        "def task(a: Row):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a make_dataclass's names given through a name spelling the run's grid": (
        "import dataclasses\n\ngrid = [1, {k}]\nFIELDS = ['grid', ('lr', float)]\n"
        "Cfg = dataclasses.make_dataclass('Cfg', FIELDS)\n\n\n"
        "def task(a: Cfg):\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a NamedTuple's field names made by a comprehension spelling the run's grid": (
        "import typing\n\ngrid = [1, {k}]\nNAMES = ['grid', 'lr']\n"
        "Row = typing.NamedTuple('Row', [(n, float) for n in NAMES])\n\n\n"
        "def task(a) -> Row:\n    return a\n\n\nds = run(a=grid)\n"
    ),
    "a class attribute spelling the run's grid": (
        "grid = [1, {k}]\n\n\nclass task:\n    label = 'grid'\n    x: int = 1\n\n\n"
        "ds = run(a=grid)\n"
    ),
    "a definition decorated by a function the task calls": (
        "def ident(fn):\n    return fn\n\n\ndef task(a):\n    return ident(a)\n\n\n"
        "@ident\ndef other():\n    return {k}\n"
    ),
    "another definition that only shares the task's decorator": (
        "def timer(fn):\n    return fn\n\n\n@timer\ndef task(a):\n    return a\n\n\n"
        "@timer\ndef other(a):\n    return a * {k}\n"
    ),
    "a run function that sets a global": (
        "DEVICE = 'cpu'\n\n\ndef task(a):\n    return len(DEVICE) * a\n\n\n"
        "def main():\n    global DEVICE\n    DEVICE = 'cpu'\n"
        "    run(task, a=list(range({k})))\n"
    ),
    "a comprehension variable named like a global": (
        "SCALE = 2\nGRID = [SCALE for SCALE in range({k})]\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    ),
    "a helper's local inside a block": (
        "SCALE = 2\nif True:\n\n    def make():\n        SCALE = 3\n        return SCALE\n\n"
        "    GRID = list(range({k}))\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a declaration without a value after the binding": (
        "SCALE = 2\nSCALE: 'v{k}'\n\n\ndef task(a):\n    return a * SCALE\n"
    ),
    "a grid in a run function whose header walrus binds what the task reads": (
        "SCALE = 2\n\n\ndef task(a):\n    return a * SCALE\n\n\n"
        "def main(n=(SCALE := 2)):\n    run(task, a=list(range({k})))\n"
    ),
}


@pytest.mark.parametrize("case", sorted(SCRIPT_EDITS))
def test_a_script_edit_is_seen(tmp_path, case):
    text = SCRIPT_EDITS[case]
    one = _digest_of_script(tmp_path, "se1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "se2", text.format(k=2), {"task"})
    assert one != two


@pytest.mark.parametrize("case", sorted(SCRIPT_NOT_EDITS))
def test_a_script_change_the_task_cannot_see_is_not_an_edit(tmp_path, case):
    text = SCRIPT_NOT_EDITS[case]
    one = _digest_of_script(tmp_path, "sn1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "sn2", text.format(k=2), {"task"})
    assert one == two


# --- a function in a top-level block is read as a top-level one (#323) ----------

# A function defined in a top-level `if`, `try`, `with`, loop or `match` reads
# what a top-level one reads: its body's globals (the symbol table), its
# decorators and defaults, its annotations without its own type parameters.
# Not its parameters or locals, which no read of the module's names reaches.
BLOCK_NOT_EDITS = {
    "a parameter, in an if": (
        "import sys\n\nx = {k}\n\nif sys:\n\n    def task(x):\n        return x\n"
    ),
    "a parameter, in an else": (
        "import sys\n\nx = {k}\n\nif not sys:\n    pass\nelse:\n\n"
        "    def task(x):\n        return x\n"
    ),
    "a parameter, in a try": (
        "x = {k}\n\ntry:\n\n    def task(x):\n        return x\n\n"
        "except Exception:\n    pass\n"
    ),
    "a parameter, in an except": (
        "x = {k}\n\ntry:\n    import mushin_t_missing_module\nexcept ImportError:\n\n"
        "    def task(x):\n        return x\n"
    ),
    "a parameter, in a with": (
        "import contextlib\n\nx = {k}\n\nwith contextlib.suppress(Exception):\n\n"
        "    def task(x):\n        return x\n"
    ),
    "a parameter, in a for": (
        "x = {k}\n\nfor _ in range(1):\n\n    def task(x):\n        return x\n"
    ),
    "a parameter, in a while": (
        "x = {k}\n\nwhile True:\n\n    def task(x):\n        return x\n\n    break\n"
    ),
    "a parameter, in a match case": (
        "import sys\n\nx = {k}\n\nmatch sys.platform:\n    case _:\n\n"
        "        def task(x):\n            return x\n"
    ),
    "a local": (
        "import sys\n\ny = {k}\n\nif sys:\n\n    def task(a):\n        y = a\n"
        "        return y\n"
    ),
    "an async function's parameter": (
        "import sys\n\nx = {k}\n\nif sys:\n\n    async def task(x):\n        return x\n"
    ),
    # The grid named like a helper's parameter, the helper in a block.
    "a helper's parameter named like the grid": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    def helper(lr):\n        return lr\n\n\n"
        "def task(a):\n    return helper(a)\n"
    ),
    # The block's `f` is its own scope, not the top-level `f`'s, which reads
    # `x`: counting the block (for FLAG) does not count what the other reads.
    "another scope of the function's name": (
        "x = {k}\n\n\ndef f():\n    return x\n\n\nimport sys\n\nif sys:\n    FLAG = 1\n\n"
        "    def f():\n        return 0\n\n\ndef task(a):\n    return a * FLAG\n"
    ),
    "a decorated function's parameter": (
        "import sys\n\nx = {k}\n\n\ndef deco(f):\n    return f\n\n\nif sys:\n\n"
        "    @deco\n    @deco\n    def task(x):\n        return x\n"
    ),
    # The main block is flattened into the top-level statements; a block in
    # it is a top-level block.
    "a parameter, in a block in the main block": (
        "import sys\n\nx = {k}\n\nif __name__ == '__main__':\n    if sys:\n\n"
        "        def task(x):\n            return x\n"
    ),
    "an inner function's parameter": (
        "import sys\n\nx = {k}\n\nif sys:\n\n    def task(a):\n"
        "        def inner(x):\n            return x\n\n        return inner(a)\n"
    ),
}

BLOCK_NOT_EDITS_312 = {
    "a generic function's own type parameter, in a try": (
        "T = {k}\n\ntry:\n\n    def task[T](x: T) -> T:\n        return x\n\n"
        "except Exception:\n    pass\n"
    ),
    "a generic function's own type parameter, in an if": (
        "import sys\n\nT = {k}\n\nif sys:\n\n    def task[T](x: T) -> list[T]:\n"
        "        return [x]\n"
    ),
    "a type statement's own type parameter, in an if": (
        "import sys\n\nT = {k}\n\nif sys:\n    type Alias[T] = list[T]\n\n\n"
        "def task(x: Alias):\n    return x\n"
    ),
}

BLOCK_EDITS = {
    "the body's global": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n\n    def task(a):\n"
        "        return a * SCALE\n"
    ),
    "a default": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n\n    def task(a, s=SCALE):\n"
        "        return a * s\n"
    ),
    "a keyword-only default": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n\n    def task(a, *, s=SCALE):\n"
        "        return a * s\n"
    ),
    "a decorator's argument": (
        "import sys\n\nK = {k}\n\n\ndef deco(n):\n    return lambda f: f\n\n\n"
        "if sys:\n\n    @deco(K)\n    def task(a):\n        return a\n"
    ),
    "an annotation": (
        "import sys\n\nT = {k}\n\nif sys:\n\n    def task(a: T):\n        return a\n"
    ),
    "a return annotation": (
        "import sys\n\nT = {k}\n\nif sys:\n\n    def task(a) -> T:\n        return a\n"
    ),
    "a global the function declares": (
        "import sys\n\nx = {k}\n\nif sys:\n\n    def task(a):\n        global x\n"
        "        return x\n"
    ),
    "an inner function's global": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n\n    def task(a):\n"
        "        def inner(b):\n            return b * SCALE\n\n        return inner(a)\n"
    ),
    "the block's own test": (
        "FAST = {k}\n\nif FAST:\n\n    def task(a):\n        return a\n"
    ),
    "a parameter named like a global the body also reads": (
        "import sys\n\nx = {k}\n\nif sys:\n\n    def task(a):\n"
        "        return [x for x in range(a)] + [x]\n"
    ),
    # A class body resolves a name it binds later from the module (`lr = lr`).
    "a class's body in a block": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    class Cfg:\n        lr = lr\n\n\n"
        "def task(a):\n    return a * Cfg.lr\n"
    ),
    "a method's global, in a block": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n\n    class Model:\n"
        "        def f(self, a):\n            return a * SCALE\n\n\n"
        "def task(a):\n    return Model().f(a)\n"
    ),
    "a lambda's global, at the top level": (
        "SCALE = {k}\nscale = lambda a: a * SCALE\n\n\ndef task(a):\n"
        "    return scale(a)\n"
    ),
    # A class body reads a name it binds from the module (LOAD_NAME), which
    # the symbol table calls the class's: such a function is walked whole.
    "a class body's read in a block function": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    def task(a):\n        class C:\n"
        "            lr = lr\n\n        return C.lr\n"
    ),
    "a class body's loop over the name it binds, in a block function": (
        "import sys\n\nlr = [{k}]\n\nif sys:\n\n    def task(a):\n        class C:\n"
        "            for lr in lr:\n                pass\n\n        return C.lr\n"
    ),
    "a class body's read before it binds the name, in a block function": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    def task(a):\n        class C:\n"
        "            y = lr\n            lr = 3\n\n        return C.y\n"
    ),
    "a class body's read in a block function's inner function": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    def task(a):\n"
        "        def make():\n            class C:\n                lr = lr\n\n"
        "            return C\n\n        return make().lr\n"
    ),
    "a statement beside the function in the block": (
        "import sys\n\nSCALE = {k}\n\nif sys:\n    FACTOR = SCALE\n\n"
        "    def task(a):\n        return a * FACTOR\n"
    ),
}

BLOCK_EDITS_312 = {
    # The test runs where the block stands: the module's T.
    "a block's test before a generic function": (
        "T = {k}\n\nif T:\n\n    def task[T](x: T) -> T:\n        return x\n"
    ),
    "a generic function's default": (
        "import sys\n\nT = {k}\n\nif sys:\n\n    def task[U](x: U, d=T) -> U:\n"
        "        return x\n"
    ),
    "a class body's read in a generic block function": (
        "import sys\n\nlr = {k}\n\nif sys:\n\n    def task[T](a: T) -> T:\n"
        "        class C:\n            lr = lr\n\n        return C.lr\n"
    ),
    "a generic function's body reading the module's name": (
        "import sys\n\nK = {k}\n\nif sys:\n\n    def task[T](x: T) -> T:\n"
        "        return x * K\n"
    ),
}


def _block_cases(cases, version=None):
    marks = (
        []
        if version is None
        else [
            pytest.mark.skipif(
                sys.version_info < version, reason="syntax of a later Python"
            )
        ]
    )
    return [pytest.param(name, cases, id=name, marks=marks) for name in sorted(cases)]


@pytest.mark.parametrize(
    ("case", "cases"),
    [*_block_cases(BLOCK_NOT_EDITS), *_block_cases(BLOCK_NOT_EDITS_312, (3, 12))],
)
@pytest.mark.parametrize("future", [False, True], ids=["eager", "future"])
def test_a_block_functions_own_names_are_not_module_reads(
    tmp_path, case, cases, future
):
    text = cases[case]
    if future:
        if "generic function" in case and sys.version_info < (3, 12, 5):
            # As `_OWN_RESOLVES`: before 3.12.5 a hint reader resolves a
            # generic function's text annotation against the module's `T`.
            pytest.skip("the module's T is what 3.12.0-3.12.4 resolve")
        text = "from __future__ import annotations\n\n" + text
    one = _digest_of_script(tmp_path, "bn1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "bn2", text.format(k=2), {"task"})
    assert one == two


@pytest.mark.parametrize(
    ("case", "cases"),
    [*_block_cases(BLOCK_EDITS), *_block_cases(BLOCK_EDITS_312, (3, 12))],
)
@pytest.mark.parametrize("future", [False, True], ids=["eager", "future"])
def test_what_a_block_function_reads_counts(tmp_path, case, cases, future):
    text = cases[case]
    if future:
        text = "from __future__ import annotations\n\n" + text
    one = _digest_of_script(tmp_path, "be1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "be2", text.format(k=2), {"task"})
    assert one != two


# --- a class body's read of a name it binds (#336) --------------------------------

# A class body evaluates a name it binds with LOAD_NAME: the class's namespace,
# then the module's. Until a binding in the body has run, it reads the
# module's value (`lr = lr`, `lr += [3]`). Each EDIT reads the module's value
# at run time (checked by executing each case on 3.11, 3.13 and 3.15); each
# NOT_EDIT reads the class's own.
CLASS_BODY_EDITS = {
    "a top-level class's body": "lr = {k}\n\n\nclass Cfg:\n    lr = lr\n\n\ndef task(a):\n    return Cfg.lr\n",
    "a class in a top-level function": "lr = {k}\n\n\ndef task(a):\n    class C:\n        lr = lr\n\n    return C.lr\n",
    "a class in the main block": "lr = {k}\n\n\ndef task(a):\n    return Cfg.lr\n\n\nif __name__ == '__main__':\n\n    class Cfg:\n        lr = lr\n",
    "an augmented assignment in a block class": "import sys\n\nlr = [{k}]\n\nif sys:\n\n    class Cfg:\n        lr += [3]\n\n\ndef task(a):\n    return Cfg.lr\n",
    "an augmented assignment in a top-level class": "lr = [{k}]\n\n\nclass Cfg:\n    lr += [3]\n\n\ndef task(a):\n    return Cfg.lr\n",
    "a loop over the name it binds": "lr = [{k}]\n\n\nclass Cfg:\n    for lr in lr:\n        pass\n\n\ndef task(a):\n    return Cfg.lr\n",
    "a read before the binding": "lr = {k}\n\n\nclass Cfg:\n    y = lr\n    lr = 3\n\n\ndef task(a):\n    return Cfg.y\n",
    "a method's default before the binding": "lr = {k}\n\n\nclass Cfg:\n    def f(self, x=lr):\n        return x\n\n    lr = 1\n\n\ndef task(a):\n    return Cfg().f()\n",
    "a decorator's argument before the binding": "lr = {k}\n\n\ndef deco(n):\n    def wrap(f):\n        f.n = n\n        return f\n\n    return wrap\n\n\nclass Cfg:\n    @deco(lr)\n    def f(self):\n        return 0\n\n    lr = 1\n\n\ndef task(a):\n    return Cfg.f.n\n",
    "a comprehension's first iterable before the binding": "lr = [{k}]\n\n\nclass Cfg:\n    ys = [y * 2 for y in lr]\n    lr = 1\n\n\ndef task(a):\n    return Cfg.ys\n",
    "a read after a binding that may not run": "import sys\n\nlr = {k}\n\n\nclass Cfg:\n    if not sys:\n        lr = 1\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a read after a del": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    del lr\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a nested class's body": "lr = {k}\n\n\nclass Outer:\n    class Inner:\n        lr = lr\n\n\ndef task(a):\n    return Outer.Inner.lr\n",
    "a tuple target after its read": "lr = {k}\n\n\nclass Cfg:\n    lr, b = lr, 1\n\n\ndef task(a):\n    return Cfg.lr\n",
    "a nested class's base before the binding": "Base = [dict, list][{k} - 1]\n\n\nclass Cfg:\n    class Inner(Base):\n        pass\n\n    Base = 1\n\n\ndef task(a):\n    return Cfg.Inner.__bases__[0].__name__\n",
    "a class in a method": "lr = {k}\n\n\nclass Model:\n    def make(self):\n        class C:\n            lr = lr\n\n        return C.lr\n\n\ndef task(a):\n    return Model().make()\n",
    "a match subject before the binding": "lr = {k}\n\n\nclass Cfg:\n    match lr:\n        case 1:\n            y = 'one'\n        case _:\n            y = 'other'\n    lr = 1\n\n\ndef task(a):\n    return Cfg.y\n",
    "an if test before the binding": "lr = {k}\n\n\nclass Cfg:\n    if lr == 1:\n        y = 'one'\n    else:\n        y = 'other'\n    lr = 1\n\n\ndef task(a):\n    return Cfg.y\n",
    "a read after an annotation without a value": "lr = {k}\n\n\nclass Cfg:\n    lr: int\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    # A name a del or an except handler can unbind reads the module's again,
    # and a comprehension never sees the class's names.
    "a del in a nested block": "import sys\n\nlr = {k}\n\n\nclass Cfg:\n    lr = 1\n    if sys:\n        del lr\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a handler's name, deleted when it ends": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    try:\n        raise ValueError\n    except ValueError as lr:\n        pass\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a del on a loop's earlier pass": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    for i in range(2):\n        y = lr\n        if i == 0:\n            del lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a tuple del": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    b = 2\n    del (lr, b)\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a del in a with block": "import contextlib\n\nlr = {k}\n\n\nclass Cfg:\n    lr = 1\n    with contextlib.nullcontext():\n        del lr\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a del in a match case": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    match 1:\n        case 1:\n            del lr\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a del, then a read in a later block": "import sys\n\nlr = {k}\n\n\nclass Cfg:\n    lr = 1\n    if sys:\n        del lr\n    if sys:\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a comprehension's body after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    ys = [lr for _ in range(2)]\n\n\ndef task(a):\n    return Cfg.ys\n",
    "a comprehension's condition after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    ys = [x for x in range(3) if x < lr]\n\n\ndef task(a):\n    return Cfg.ys\n",
    "a dict comprehension's value after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    d = {{x: lr for x in range(2)}}\n\n\ndef task(a):\n    return Cfg.d\n",
    "a comprehension in a class in a function": "lr = {k}\n\n\ndef task(a):\n    class C:\n        lr = 1\n        ys = [lr for _ in range(2)]\n\n    return C.ys\n",
    # A handler's name another handler or a del inside it can unbind.
    "a second handler of the name inside the first": "lr = {k}\n\n\nclass Cfg:\n    try:\n        raise ValueError\n    except ValueError as lr:\n        try:\n            raise KeyError\n        except KeyError as lr:\n            pass\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a handler's name deleted inside it": "lr = {k}\n\n\nclass Cfg:\n    try:\n        raise ValueError\n    except ValueError as lr:\n        del lr\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    # A class-bound name reads the module's, not an enclosing function's.
    "a class's read of a name it binds, in a function that binds it too": "lr = {k}\n\n\ndef task(a):\n    lr = 5\n\n    class C:\n        lr = lr\n\n    return C.lr\n",
    "a nested comprehension's body after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n    ys = [[lr for _ in range(1)] for _ in range(2)]\n\n\ndef task(a):\n    return Cfg.ys\n",
}
CLASS_BODY_EDITS_312 = {
    "a generic class's body": "lr = {k}\n\n\nclass Cfg[T]:\n    lr = lr\n\n\ndef task(a):\n    return Cfg.lr\n",
}

# A generic class's own table is found, not its type-parameter scope's.
CLASS_BODY_NOT_EDITS_312 = {
    "a generic class's read of an enclosing function's local": "lr = {k}\n\n\ndef task(a):\n    lr = 2\n\n    class C[T]:\n        y = lr\n\n    return C.y\n",
}
CLASS_BODY_NOT_EDITS = {
    "a config class's own constant": "steps = {k}\n\n\nclass Cfg:\n    steps = 100\n    total = steps * 2\n\n\ndef task(a):\n    return Cfg.total\n",
    "a read after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 0.1\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a read after an annotated binding": "lr = {k}\n\n\nclass Cfg:\n    lr: float = 0.1\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a read after a def": "lr = {k}\n\n\nclass Cfg:\n    def lr(self):\n        return 1\n\n    y = lr\n\n\ndef task(a):\n    return Cfg.y.__qualname__\n",
    "a read after an import": "lr = {k}\n\n\nclass Cfg:\n    import math as lr\n\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a read after a binding in the same block": "import sys\n\nsteps = {k}\n\n\nclass Cfg:\n    if sys:\n        steps = 10\n        total = steps * 2\n\n\ndef task(a):\n    return Cfg.total\n",
    "an augmented assignment after a binding": "lr = [{k}]\n\n\nclass Cfg:\n    lr = [1]\n    lr += [3]\n\n\ndef task(a):\n    return Cfg.lr\n",
    "a read after a nested class": "lr = {k}\n\n\nclass Cfg:\n    class lr:\n        pass\n\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    # A free name: the enclosing function's (LOAD_CLASSDEREF), not the
    # module's; only the class table tells it from one the body binds.
    "a read of an enclosing function's local": (
        "lr = {k}\n\n\ndef task(a):\n    lr = 2\n\n    class C:\n        y = lr\n\n"
        "    return C.y\n"
    ),
    "a method default after the binding": "lr = {k}\n\n\nclass Cfg:\n    lr = 1\n\n    def f(self, x=lr):\n        return x\n\n\ndef task(a):\n    return Cfg().f()\n",
    "a read in a block after the binding": "import sys\n\nlr = {k}\n\n\nclass Cfg:\n    lr = 1\n    if sys:\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a loop body's read of its target": "lr = {k}\n\n\nclass Cfg:\n    for lr in [5]:\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a with block's read of its target": "import contextlib\n\nlr = {k}\n\n\nclass Cfg:\n    with contextlib.nullcontext(5) as lr:\n        y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a case's read of its capture": "lr = {k}\n\n\nclass Cfg:\n    match 5:\n        case lr:\n            y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    "a comprehension's own variable before the binding": "lr = {k}\n\n\nclass Cfg:\n    ys = [lr for lr in range(3)]\n    lr = 1\n\n\ndef task(a):\n    return Cfg.ys\n",
    "a lambda's parameter before the binding": "lr = {k}\n\n\nclass Cfg:\n    f = staticmethod(lambda lr: lr)\n    lr = 1\n\n\ndef task(a):\n    return Cfg.f(3)\n",
    "a method's parameter before the binding": "lr = {k}\n\n\nclass Cfg:\n    def f(self, lr):\n        return lr\n\n    lr = 1\n\n\ndef task(a):\n    return Cfg().f(3)\n",
    "a read after a tuple binding": "lr = {k}\n\n\nclass Cfg:\n    lr, b = 1, 2\n    y = lr\n\n\ndef task(a):\n    return Cfg.y\n",
    # Inside the only handler naming it, its name stays bound.
    "a handler's read of its name": "lr = {k}\n\n\nclass Cfg:\n    try:\n        raise ValueError('x')\n    except ValueError as lr:\n        y = str(lr)\n\n\ndef task(a):\n    return Cfg.y\n",
    "a handler's read of its name in a block": "import sys\n\nlr = {k}\n\n\nclass Cfg:\n    try:\n        raise ValueError('x')\n    except ValueError as lr:\n        if sys:\n            y = str(lr)\n\n\ndef task(a):\n    return Cfg.y\n",
    # A decorated class's table is found; a sibling handler cannot unbind.
    "a decorated class's read of an enclosing function's local": "lr = {k}\n\n\ndef deco(c):\n    return c\n\n\ndef task(a):\n    lr = 2\n\n    @deco\n    class C:\n        y = lr\n\n    return C.y\n",
    "two handlers of one name, each reading it": "lr = {k}\n\n\nclass Cfg:\n    try:\n        raise ValueError('a')\n    except ValueError as lr:\n        y = str(lr)\n    try:\n        raise KeyError('b')\n    except KeyError as lr:\n        z = str(lr)\n\n\ndef task(a):\n    return Cfg.y + Cfg.z\n",
}


@pytest.mark.parametrize(
    ("case", "cases"),
    [
        *_block_cases(CLASS_BODY_EDITS),
        *_block_cases(CLASS_BODY_EDITS_312, (3, 12)),
    ],
)
def test_a_class_body_read_of_a_name_it_binds_counts(tmp_path, case, cases):
    text = cases[case]
    one = _digest_of_script(tmp_path, "cb1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "cb2", text.format(k=2), {"task"})
    assert one != two


@pytest.mark.parametrize(
    ("case", "cases"),
    [
        *_block_cases(CLASS_BODY_NOT_EDITS),
        *_block_cases(CLASS_BODY_NOT_EDITS_312, (3, 12)),
    ],
)
def test_a_class_body_read_of_its_own_binding_is_not_a_module_read(
    tmp_path, case, cases
):
    text = cases[case]
    one = _digest_of_script(tmp_path, "cn1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "cn2", text.format(k=2), {"task"})
    assert one == two


def _task_result(text: str, k: int) -> str:
    namespace = {"__name__": "__main__"}
    exec(compile(text.format(k=k), "<case>", "exec"), namespace)
    return repr(namespace["task"](1))


def _premise_cases():
    for cases, version, reads in (
        (CLASS_BODY_EDITS, None, True),
        (CLASS_BODY_EDITS_312, (3, 12), True),
        (CLASS_BODY_NOT_EDITS, None, False),
        (CLASS_BODY_NOT_EDITS_312, (3, 12), False),
    ):
        for param in _block_cases(cases, version):
            yield pytest.param(*param.values, reads, id=param.id, marks=param.marks)


@pytest.mark.parametrize(("case", "cases", "reads_the_module"), list(_premise_cases()))
def test_each_class_body_case_reads_as_the_record_counts(case, cases, reads_the_module):
    """The cases' premise, run: an EDIT's task returns another value when the
    module's name changes, a NOT_EDIT's does not."""
    changed = _task_result(cases[case], 1) != _task_result(cases[case], 2)
    assert changed is reads_the_module


def test_a_task_class_body_read_of_a_name_it_binds_counts(tmp_path):
    text = (
        "lr = {k}\n\n\nclass Task:\n    lr = lr\n\n"
        "    def __call__(self, a):\n        return a * self.lr\n"
    )
    one = _digest_of_script(tmp_path, "ct1", text.format(k=1), {"Task"})
    two = _digest_of_script(tmp_path, "ct2", text.format(k=2), {"Task"})
    assert one != two


def test_each_run_of_an_augmented_assignment_counts(tmp_path):
    """`SCALE += 1` twice and three times are different values: a chain of
    identical statements is not one statement."""
    base = "SCALE = 1\n{incs}\n\ndef task(a):\n    return a * SCALE\n"
    two = _digest_of_script(
        tmp_path, "inc2", base.format(incs="SCALE += 1\n" * 2), {"task"}
    )
    three = _digest_of_script(
        tmp_path, "inc3", base.format(incs="SCALE += 1\n" * 3), {"task"}
    )
    assert two != three


def test_a_future_import_in_a_script_counts(tmp_path):
    """`from __future__ import annotations` changes how every definition in
    the script runs, whatever names the task reads."""
    body = (
        "SCALE = 2\n\n\ndef helper(x: SCALE):\n    return x\n\n\n"
        "def task(a):\n    return helper.__annotations__['x']\n"
    )
    plain = _digest_of_script(tmp_path, "fut1", body, {"task"})
    future = _digest_of_script(
        tmp_path, "fut2", "from __future__ import annotations\n\n" + body, {"task"}
    )
    assert plain != future


def test_moving_a_statement_between_the_main_blocks_branches_is_an_edit(tmp_path):
    """The main block's body runs as `__main__`, its `else` where the script
    is imported (a spawn child): moving an assignment between them is an
    edit, though both count."""
    text = (
        "def task(a):\n    return a * SCALE\n\n\n"
        "if __name__ == '__main__':\n    SCALE = 2\n{moved}else:\n{other}"
    )
    body = _digest_of_script(
        tmp_path,
        "mge1",
        text.format(moved="    SCALE = 20\n", other="    pass\n"),
        {"task"},
    )
    other = _digest_of_script(
        tmp_path, "mge2", text.format(moved="", other="    SCALE = 20\n"), {"task"}
    )
    assert body != other


#: One script holding most constructs the rule reads. Its digest must be the
#: same on every supported Python (records are compared across versions, and
#: a digest that moved with the interpreter would re-run every cell).
CROSS_VERSION_SCRIPT = '''
"""A driver script."""
import functools
import math as m
from collections import OrderedDict

SCALE = 2
NAMES = [n for n in ("a", "b")]
TABLE = {k: v for k, v in zip(NAMES, range(2))}
GEN = sum(x * SCALE for x in range(3))
BASE = 2
SCALED = [BASE * v for v in range(2)]
BASE = 5
FN = lambda s: s * SCALE
Hint = int


class Config:
    LR: float = 0.1
    SCALE = SCALE

    def scaled(self, x: int = 1) -> float:
        return x * self.LR * m.pi


@functools.lru_cache
def helper(x, *, factor: int = SCALE):
    try:
        import json as _json
    except ImportError as err:
        _json = err
    with open(__file__) as f:
        _ = f.read(1)
    return [Config().scaled(x) for _ in range(factor)], OrderedDict(), _json


def task(a):
    global LAST
    LAST = a
    local = Hint(1)
    return helper(a), FN(a), TABLE, GEN, SCALED, local


if __name__ == "__main__":
    GRID = list(range(3))
'''

CROSS_VERSION_DIGEST = "345681fe1888e36b"


def test_a_script_digest_is_the_same_on_every_python(tmp_path):
    digest = _digest_of_script(tmp_path, "xver", CROSS_VERSION_SCRIPT, {"task"})
    assert digest == CROSS_VERSION_DIGEST


def test_an_import_dumps_alike_on_every_python():
    """3.15 gives every import an ``is_lazy`` field (PEP 810), 0 unless the
    import is ``lazy``. Dumped, it would change the digest of every file that
    imports anything, and a sweep resumed on 3.15 would re-run every cell."""
    import ast

    from mushin._resume import _canonical_dump

    tree = ast.parse("import os\nfrom . import a as b\n")
    assert _canonical_dump(tree) == (
        "Module(body=[Import(names=[alias(name='os')]),"
        "ImportFrom(names=[alias(name='a',asname='b')],level=1)])"
    )


def test_a_string_dumps_alike_on_every_python():
    """``repr`` of a string follows the running Python's Unicode database:
    U+1FAEA, assigned in Unicode 17 (3.15), is escaped on 3.11 to 3.14 and
    printed as is on 3.15. The dump must not move with it."""
    import ast

    from mushin._resume import _canonical_dump

    for source, constant in [
        ("x = '\\U0001faea'\n", r"'\U0001faea'"),
        ("x = 'caf\\xe9'\n", r"'caf\xe9'"),
        ("x = 'plain'\n", "'plain'"),
    ]:
        assert _canonical_dump(ast.parse(source)) == (
            "Module(body=[Assign(targets=[Name(id='x',ctx=Store())],"
            f"value=Constant(value={constant}))])"
        )


def _as_python_3_12_4_parses(spec_parts):
    """``f"{x:<spec>}"`` as Python 3.12.0 to 3.12.4 parse it: built here, so
    the test runs on any Python. Those versions end a format spec that holds
    a field with an empty string (3.12.5 dropped it)."""
    import ast

    spec = ast.JoinedStr(values=[*spec_parts, ast.Constant(value="")])
    field = ast.FormattedValue(
        value=ast.Name(id="x", ctx=ast.Load()), conversion=-1, format_spec=spec
    )
    return ast.Module(
        body=[ast.Expr(value=ast.JoinedStr(values=[field]))], type_ignores=[]
    )


def test_a_nested_format_spec_dumps_alike_on_every_python():
    """A file holding ``f"{x:<{w}}"`` dumps (and so digests) alike on Python
    3.12.0 to 3.12.4 as on every other version, so a resume or a
    ``cache_dir`` across them reuses the cells.

    Regression: those patches' extra empty string was dumped, so the digest
    of every project file holding such an f-string differed there, and a
    resume moving from Ubuntu 24.04's Python 3.12.3 to a later 3.12 re-ran
    every cell, warning of an edit no one made."""
    import ast

    from mushin._resume import _canonical_dump

    def field(name):
        return ast.FormattedValue(
            value=ast.Name(id=name, ctx=ast.Load()), conversion=-1
        )

    for source, parts in [
        ('f"{x:<{w}}"\n', [ast.Constant(value="<"), field("w")]),
        ('f"{x:{w}}"\n', [field("w")]),
        ('f"{x:{a}{b}}"\n', [field("a"), field("b")]),
    ]:
        built = _as_python_3_12_4_parses(parts)
        assert _canonical_dump(built) == _canonical_dump(ast.parse(source)), source
    # A spec with no field holds no part on any version, and an empty
    # literal is still a string, so the dump keeps both apart.
    assert _canonical_dump(ast.parse('f"{x:}"\n')) != _canonical_dump(
        ast.parse('f"{x}"\n')
    )
    assert "Constant(value='')" in _canonical_dump(ast.parse('x = ""\n'))


@pytest.mark.skipif(sys.version_info < (3, 15), reason="`lazy import` is 3.15+")
def test_making_an_import_lazy_is_an_edit():
    import ast

    from mushin._resume import _canonical_dump

    for plain in ("import os\n", "from os import path\n"):
        lazy = "lazy " + plain
        assert _canonical_dump(ast.parse(lazy)) != _canonical_dump(ast.parse(plain))
        assert "is_lazy=1" in _canonical_dump(ast.parse(lazy))


# --- follow-ups: parent packages, one record per completed cell, one resolve ---


def _pkg(root, name, files):
    pkg = root / name
    pkg.mkdir()
    for rel, text in files.items():
        (pkg / rel).write_text(textwrap.dedent(text))
    return pkg


def _drop(prefix):
    for name in [n for n in sys.modules if n == prefix or n.startswith(prefix + ".")]:
        sys.modules.pop(name, None)


def test_a_task_modules_parent_package_is_recorded(project):
    """Importing `pkg.train` runs `pkg/__init__.py` first, so it is code the
    task's module runs although the module imports nothing from it."""
    root, _ = project
    pkg = _pkg(
        root,
        "mushin_t_parpkg",
        {
            "__init__.py": "SCALE = 2\n",
            "train.py": "import math\n\n\ndef task(x):\n    return math.floor(x)\n",
        },
    )
    try:
        mod = importlib.import_module("mushin_t_parpkg.train")
        before = project_fingerprints(mod.task)
        assert "mushin_t_parpkg (file)" in before["code"]
        (pkg / "__init__.py").write_text("SCALE = 20\n")
        assert _changed(before, mod.task) == ["mushin_t_parpkg (file)"]
    finally:
        _drop("mushin_t_parpkg")


def test_a_targets_parent_package_is_recorded(project):
    """`_target_: pkg.models.Model`, where `pkg/__init__.py` configures
    `Model` (sets a class attribute): editing the package's init changes the
    record."""
    from mushin._resume import cell_project_record

    root, exp = project
    pkg = _pkg(
        root,
        "mushin_t_tparpkg",
        {
            "__init__.py": "from .models import Model\n\nModel.SCALE = 2\n",
            "models.py": "class Model:\n    SCALE = 1\n",
        },
    )
    cfg = {"m": {"_target_": "mushin_t_tparpkg.models.Model"}}
    try:
        before = cell_project_record("tok-tpar-1", (exp.W.task,), (), cfg)
        assert "mushin_t_tparpkg (file)" in before["code"]
        assert "mushin_t_tparpkg" not in sys.modules  # still found without importing
        (pkg / "__init__.py").write_text(
            "from .models import Model\n\nModel.SCALE = 20\n"
        )
        after = cell_project_record("tok-tpar-2", (exp.W.task,), (), cfg)
        assert changed_project_code(before, after) == ["mushin_t_tparpkg (file)"]
    finally:
        _drop("mushin_t_tparpkg")


def test_a_notebook_objects_parent_package_is_recorded(project):
    """The modules a notebook's objects come from bring their packages too."""
    root, _ = project
    _pkg(
        root,
        "mushin_t_nbpar",
        {
            "__init__.py": "FLAG = True\n",
            "models.py": "class Model:\n    def f(self, x):\n        return x\n",
        },
    )
    try:
        models = importlib.import_module("mushin_t_nbpar.models")
        nb = types.ModuleType("mushin_t_nbpar_ns")
        nb.__dict__["MODEL"] = models.Model()
        exec("def task(a):\n    return MODEL.f(a)\n", nb.__dict__)
        assert "mushin_t_nbpar (file)" in project_fingerprints(nb.task)["code"]
    finally:
        _drop("mushin_t_nbpar")


def test_only_a_completed_status_carries_the_record(project):
    """The record is read back only from completed cells, so the running,
    failed and skipped writes leave it out: a cell writes it once."""
    root, exp = project
    (root / "mushin_t_probe.py").write_text(
        textwrap.dedent("""
            import json
            from pathlib import Path

            from mushin.workflows import MultiRunMetricsWorkflow


            class W(MultiRunMetricsWorkflow):
                @staticmethod
                def task(a):
                    running = json.loads(Path("mushin_cell_status.json").read_text())
                    if a == 2:
                        raise ValueError("this cell fails")
                    return dict(v=float(a), running_has=float("code_deps" in running))
            """)
    )
    sys.modules.pop("mushin_t_probe", None)
    probe = importlib.import_module("mushin_t_probe")

    def statuses(wd):
        out = {}
        for status in wd.rglob(STATUS_FILE):
            d = json.loads(status.read_text())
            out.setdefault(d["status"], []).append(d)
        return out

    try:
        wf = probe.W()
        failing = root / "failing"
        wf.run(a=multirun([1, 2]), working_dir=str(failing), on_error="nan")
        seen = statuses(failing)
        assert {k: len(v) for k, v in seen.items()} == {"completed": 1, "failed": 1}
        assert "code_deps" in seen["completed"][0]
        assert "code_deps" not in seen["failed"][0]
        assert float(wf.to_xarray()["running_has"].sel(a=1)) == 0.0  # nor 'running'
        sampled = root / "sampled"
        probe.W().run(a=multirun([1, 3]), working_dir=str(sampled), sample=1)
        seen = statuses(sampled)
        assert {k: len(v) for k, v in seen.items()} == {"completed": 1, "skipped": 1}
        assert "code_deps" in seen["completed"][0]
        assert "code_deps" not in seen["skipped"][0]
    finally:
        sys.modules.pop("mushin_t_probe", None)


def test_sidecar_records_the_project_code(project):
    root, exp = project
    wd = root / "sweep"
    exp.W().run(a=multirun([1]), working_dir=str(wd))
    (status,) = wd.rglob(STATUS_FILE)
    assert json.loads(status.read_text())["code_deps"] == project_fingerprints(
        exp.W.task
    )


def test_a_cache_hit_and_a_resume_reuse_record_the_code(project):
    """The two other completed writes, a cache hit and a resume's reuse, carry
    the record, so the cell stays guarded on the next resume."""
    root, exp = project
    cache = root / "cache"
    first, second = root / "first", root / "second"
    recorded = project_fingerprints(exp.W.task)

    def record_of(wd):
        (status,) = wd.rglob(STATUS_FILE)
        return json.loads(status.read_text()).get("code_deps")

    exp.W().run(a=multirun([1]), working_dir=str(first), cache_dir=str(cache))
    exp.W().run(a=multirun([1]), working_dir=str(second), cache_dir=str(cache))
    assert record_of(first) == recorded
    assert record_of(second) == recorded  # the cache hit
    exp.W().run(a=multirun([1]), working_dir=str(second), resume=True)
    assert record_of(second) == recorded  # the resume's reuse


def test_a_cell_resolves_its_config_once(project, monkeypatch):
    """The config fingerprint and the `_target_` scan share one resolve of
    the cell's config, and the fingerprint is the one main recorded."""
    import inspect

    from omegaconf import OmegaConf

    from mushin._resume import config_fingerprint

    root, exp = project
    real = OmegaConf.to_container
    calls = []

    def counting(cfg, *args, **kwargs):
        caller = inspect.currentframe().f_back.f_globals.get("__name__", "")
        if kwargs.get("resolve") and caller.startswith("mushin"):
            calls.append(caller)
        return real(cfg, *args, **kwargs)

    seen = []

    class W(exp.W):
        @staticmethod
        def task(a):
            return dict(v=float(a))

    monkeypatch.setattr(OmegaConf, "to_container", staticmethod(counting))
    wd = root / "sweep"
    W().run(a=multirun([1, 2]), working_dir=str(wd))
    monkeypatch.setattr(OmegaConf, "to_container", staticmethod(real))
    assert len(calls) == 2, calls  # one per cell
    for status in wd.rglob(STATUS_FILE):
        d = json.loads(status.read_text())
        cfg = OmegaConf.load(status.parent / ".hydra" / "config.yaml")
        # main's formula, written out, so the hash cannot move with the code.
        mains = hashlib.sha256(
            json.dumps(
                OmegaConf.to_container(cfg, resolve=True), sort_keys=True, default=str
            ).encode()
        ).hexdigest()[:16]
        seen.append(d["config_hash"] == config_fingerprint(cfg) == mains)
    assert seen == [True, True]


def test_a_target_never_replaces_the_runs_digest_of_a_file(project):
    """A package whose `__init__.py` imports the task's module: a `_target_`
    in it, first named after that module was edited mid-run, reaches the
    task's module too. The cell keeps the digest the run took, the code the
    process runs; it does not take the edited file's."""
    from mushin._resume import cell_project_record

    root, _ = project
    pkg = _pkg(
        root,
        "mushin_t_reexp",
        {
            "__init__.py": "from .models import Model\nfrom .train import task\n",
            "models.py": "class Model:\n    pass\n",
            "train.py": "def task(x):\n    return x * 1\n",
        },
    )
    try:
        train = importlib.import_module("mushin_t_reexp.train")
        token = "tok-reexp"
        first = cell_project_record(token, (train.task,), (), None)["code"]
        (pkg / "train.py").write_text("def task(x):\n    return x * 2\n")
        cfg = {"m": {"_target_": "mushin_t_reexp.models.Model"}}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the stale-load warning
            second = cell_project_record(token, (train.task,), (), cfg)["code"]
        key = "mushin_t_reexp.train (file)"
        assert second[key] == first[key]
        assert "mushin_t_reexp.models (file)" in second
    finally:
        _drop("mushin_t_reexp")


def test_a_script_run_as_a_module_records_its_package(project, tmp_path):
    """`python -m pkg.run` runs `pkg/__init__.py` first: the script's own
    package is code its task runs, though it imports nothing from it."""
    from mushin._resume import driver_script_entries

    root, _ = project
    pkg = _pkg(
        root,
        "mushin_t_mpkg",
        {
            "__init__.py": "SCALE = 2\n",
            "run.py": "import math\n\n\ndef task(x):\n    return math.floor(x)\n",
        },
    )
    path = pkg / "run.py"

    def record():
        ns = {
            "__name__": "__main__",
            "__file__": str(path),
            "__package__": "mushin_t_mpkg",
        }
        exec(compile(path.read_bytes(), str(path), "exec"), ns)
        given = driver_script_entries([ns["task"]])
        return project_fingerprints(ns["task"], scripts=given)

    try:
        before = record()
        assert "mushin_t_mpkg (file)" in before["code"]
        (pkg / "__init__.py").write_text("SCALE = 20\n")
        assert changed_project_code(before, record()) == ["mushin_t_mpkg (file)"]
    finally:
        _drop("mushin_t_mpkg")


def test_an_unsampled_cell_takes_no_record(project, monkeypatch):
    """A cell the sample leaves out writes 'skipped' and returns: the record
    it would compare or store is not taken."""
    import mushin._resume as r

    root, exp = project
    real = r.cell_project_record
    taken = []

    def counting(*args, **kwargs):
        taken.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(r, "cell_project_record", counting)
    exp.W().run(a=multirun([1, 2, 3]), working_dir=str(root / "wd"), sample=1)
    assert len(taken) == 1


def test_a_nested_packages_inits_are_each_recorded(project):
    """`_target_: pkg.sub.models.Model` runs `pkg/__init__.py` and then
    `pkg/sub/__init__.py`: each is recorded, and an edit to the inner one is
    seen."""
    from mushin._resume import cell_project_record

    root, exp = project
    pkg = _pkg(root, "mushin_t_nest", {"__init__.py": "A = 1\n"})
    sub = pkg / "sub"
    sub.mkdir()
    (sub / "__init__.py").write_text("B = 1\n")
    (sub / "models.py").write_text("class Model:\n    pass\n")
    cfg = {"m": {"_target_": "mushin_t_nest.sub.models.Model"}}
    try:
        before = cell_project_record("tok-nest-1", (exp.W.task,), (), cfg)
        assert {"mushin_t_nest (file)", "mushin_t_nest.sub (file)"} <= set(
            before["code"]
        )
        (sub / "__init__.py").write_text("B = 2\n")
        after = cell_project_record("tok-nest-2", (exp.W.task,), (), cfg)
        assert changed_project_code(before, after) == ["mushin_t_nest.sub (file)"]
    finally:
        _drop("mushin_t_nest")


def test_a_config_that_cannot_be_resolved_has_no_hash_and_no_targets(monkeypatch):
    from omegaconf import OmegaConf

    from mushin._resume import (
        _config_targets,
        config_fingerprint,
        resolved_config,
        resolved_config_hash,
    )

    monkeypatch.delenv("MUSHIN_T_UNSET_VAR", raising=False)
    cfg = OmegaConf.create(
        {"x": "${oc.env:MUSHIN_T_UNSET_VAR}", "m": {"_target_": "pkg.Model"}}
    )
    resolved = resolved_config(cfg)
    assert config_fingerprint(cfg) is None
    assert resolved_config_hash(resolved) is None
    assert _config_targets(resolved) == []
    assert _config_targets(cfg) == []


BOTH_SCRIPT = """
import sys

from hydra_zen import builds, make_config

from mushin import multirun
from mushin.workflows import MultiRunMetricsWorkflow


class Net:
    def f(self, x):
        return x * {scale}


class W(MultiRunMetricsWorkflow):
    @staticmethod
    def task(net, a):
        with open({calls!r}, "a") as f:
            f.write("x")
        return dict(v=net.f(a))


if __name__ == "__main__":
    W(eval_task_cfg=make_config(net=builds(Net))).run(
        a=multirun([1, 2]), working_dir={wd!r}, resume="resume" in sys.argv
    )
"""


def test_a_target_class_in_the_script_that_defines_the_task_is_covered(tmp_path):
    """The task and a `_target_` class in one driver script: the target's
    entry is the script read for the class, under its own key, beside the
    roots' entry for the same script."""
    calls = tmp_path / "calls.txt"
    script = tmp_path / "both_script.py"

    def write(scale):
        script.write_text(
            BOTH_SCRIPT.format(scale=scale, calls=str(calls), wd=str(tmp_path / "wd"))
        )

    run = _script_runner(tmp_path, script)
    write(1.0)
    run()
    write(5.0)
    err = run("resume")
    assert "code the task reaches (both_script:Net (script))" in err, err
    assert calls.read_text() == "xxxx"


def test_a_class_bodys_own_names_are_not_the_modules(tmp_path):
    """`n = 1` then `m = n + 1` in a class body reads the class's `n`, and a
    method default `b=n` too: the module's `n` is not code the task reads."""
    text = (
        "n = {k}\n\n\nclass W:\n    n = 1\n    m = n + 1\n\n    @staticmethod\n"
        "    def task(a, b=n):\n        return a * b\n"
    )
    one = _digest_of_script(tmp_path, "cl1", text.format(k=3), {"W"})
    two = _digest_of_script(tmp_path, "cl2", text.format(k=4), {"W"})
    assert one == two


def test_removing_a_main_block_override_is_an_edit(tmp_path):
    """`LR = 0.1` set again in the main block is the value the task runs
    with: removing it is an edit, though the same statements remain above."""
    head = "LR = 0.1\nLR = 0.01\n\n\ndef task(a):\n    return a * LR\n\n\n"
    with_override = head + "if __name__ == '__main__':\n    LR = 0.1\n    run(task)\n"
    without = head + "if __name__ == '__main__':\n    run(task)\n"
    one = _digest_of_script(tmp_path, "ov1", with_override, {"task"})
    two = _digest_of_script(tmp_path, "ov2", without, {"task"})
    assert one != two


def test_a_long_unreached_expression_is_read(tmp_path):
    """A generated statement the task never reaches (a long sum) does not
    stop the script from being read."""
    text = (
        "SCALE = 2\nTOTAL = "
        + " + ".join(["1"] * 1500)
        + "\n\n\ndef task(a):\n    return a * SCALE\n"
    )
    assert _digest_of_script(tmp_path, "long", text, {"task"})


def test_a_decorator_that_only_logs_through_a_project_helper_registers_nothing(
    project, tmp_path
):
    """`@timer` calling a project logger does not make what it decorates
    code the task runs."""
    text = (
        f"from {HELPERS} import scale as log\n\n\ndef timer(fn):\n"
        "    def wrapper(*a):\n        log(1)\n        return fn(*a)\n\n    return wrapper\n\n\n"
        "def task(a):\n    return a\n\n\n@timer\ndef other():\n    return {k}\n"
    )
    one = _digest_of_script(tmp_path, "lg1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "lg2", text.format(k=2), {"task"})
    assert one == two


def test_a_walrus_in_a_nested_definitions_annotation_binds(tmp_path):
    """Before 3.14 an annotation runs where its definition is, and a walrus
    in it binds the module's name (3.14 refuses one there)."""
    if sys.version_info >= (3, 14):
        pytest.skip("a named expression is not allowed in an annotation on 3.14")
    text = (
        "if True:\n\n    def helper(x: (SCALE := {k})):\n        return x\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    )
    one = _digest_of_script(tmp_path, "wa1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "wa2", text.format(k=2), {"task"})
    assert one != two


def test_a_walrus_in_a_bare_annotation_binds(tmp_path):
    """Before 3.14 a module annotation runs, and a walrus in it binds the
    module's name, though the annotated name itself is not bound."""
    if sys.version_info >= (3, 14):
        pytest.skip("a named expression is not allowed in an annotation on 3.14")
    text = "x: (SCALE := {k})\n\n\ndef task(a):\n    return a * SCALE\n"
    one = _digest_of_script(tmp_path, "ba1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "ba2", text.format(k=2), {"task"})
    assert one != two


def test_a_decorator_from_a_star_import_inside_a_block_registers(project, tmp_path):
    """`try: from helpers import *`: the `@register` it provides fills the
    `MODELS` the task reads, as with a top-level star import."""
    root, _ = project
    (root / "mushin_t_starreg_blk.py").write_text(
        "MODELS = {}\n\n\ndef register(cls):\n    MODELS[cls.__name__] = cls\n    return cls\n"
    )
    text = (
        "try:\n    from mushin_t_starreg_blk import *\nexcept ImportError:\n    pass\n\n\n"
        "@register\nclass Lin:\n    K = {k}\n\n\ndef task(a):\n    return a * MODELS['Lin'].K\n"
    )
    one = _digest_of_script(tmp_path, "sb1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "sb2", text.format(k=2), {"task"})
    assert one != two


def test_a_walrus_in_a_nested_definitions_return_annotation_binds(tmp_path):
    if sys.version_info >= (3, 14):
        pytest.skip("a named expression is not allowed in an annotation on 3.14")
    text = (
        "if True:\n\n    def helper(x) -> (SCALE := {k}):\n        return x\n\n\n"
        "def task(a):\n    return a * SCALE\n"
    )
    one = _digest_of_script(tmp_path, "wr1", text.format(k=1), {"task"})
    two = _digest_of_script(tmp_path, "wr2", text.format(k=2), {"task"})
    assert one != two


def test_the_main_guards_spelling_is_not_an_edit(tmp_path):
    """`__name__ == "__main__"` and `"__main__" == __name__` are one guard:
    flipping it is not an edit, though its else holds counted code."""
    text = (
        "def task(a):\n    return a * SCALE\n\n\n"
        "if {guard}:\n    pass\nelse:\n    SCALE = 3\n"
    )
    one = _digest_of_script(
        tmp_path, "gs1", text.format(guard="__name__ == '__main__'"), {"task"}
    )
    two = _digest_of_script(
        tmp_path, "gs2", text.format(guard="'__main__' == __name__"), {"task"}
    )
    assert one == two


# --- a module loaded through importlib.util.LazyLoader (#303) -----------------

LAZY_TASK = """
import functools
import importlib.util
import sys


def lazy(name):
    # As lazy_loader.load does: the module's file runs on its first read.
    spec = importlib.util.find_spec(name)
    spec.loader = importlib.util.LazyLoader(spec.loader)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


top = lazy("lzrec_mod")  # a top-level module
pkg = lazy("lzrec")  # a package; its submodule is not imported


def task(a):
    import lzrec.sub
    import lzrec_mod

    return a


def helper(m, a):
    return a


bound = functools.partial(helper, top)
"""


def test_a_record_does_not_import_a_lazy_loader_module(tmp_path):
    """A module loaded through `importlib.util.LazyLoader` runs its file on
    its first attribute read. Taking a script's record runs none: one a
    partial binds (`isinstance` would read its `__class__`), one the task
    imports (its file, its load), and a package whose submodule is looked
    up through it. Each is still recorded by its file."""
    run = "import lazy_ran\nlazy_ran.RAN.append(__name__)\n"
    (tmp_path / "lazy_ran.py").write_text("RAN = []\n")
    (tmp_path / "lzrec").mkdir()
    (tmp_path / "lzrec" / "__init__.py").write_text(run)
    (tmp_path / "lzrec" / "sub.py").write_text("VALUE = 1\n")
    (tmp_path / "lzrec_mod.py").write_text(run + "VALUE = 1\n")
    (tmp_path / "lzrec_task.py").write_text(LAZY_TASK)
    probe = (
        "import json, lazy_ran, lzrec_task; "
        "from mushin._resume import project_fingerprints as p; "
        "keys = [sorted(k for k in p(f)['code'] if k.endswith(' (file)')) "
        "for f in (lzrec_task.bound, lzrec_task.task)]; "
        "print(json.dumps([lazy_ran.RAN, keys]))"
    )
    out = subprocess.run(
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    ).stdout
    ran, keys = json.loads(out.strip().splitlines()[-1])
    assert ran == []
    files = ["lzrec (file)", "lzrec.sub (file)", "lzrec_mod (file)"]
    for record in keys:
        assert set(files) <= set(record)


def test_a_module_whose_class_states_its_file_is_read_as_before(tmp_path, monkeypatch):
    """Only a module whose class hooks every read is read from its own dict:
    one whose class merely states its file is read as it always was."""
    from mushin._resume import _find_file

    file = tmp_path / "mushin_t_classfile.py"
    file.write_text("X = 1\n")

    class FileModule(types.ModuleType):
        __file__ = str(file)

    module = FileModule("mushin_t_classfile")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert _find_file(module.__name__) == str(file)


def test_a_module_whose_class_hooks_reads_otherwise_is_read_as_before(
    tmp_path, monkeypatch
):
    """Only LazyLoader's module is read from its own dict, which
    `module_from_spec` filled. A module whose class hooks every read some
    other way (as `lazy_import`'s does) keeps no file there: it is read as
    it always was, so its file stays in the record."""
    from mushin._resume import _find_file

    file = tmp_path / "mushin_t_hooked.py"
    file.write_text("X = 1\n")
    real = types.ModuleType("mushin_t_hooked")
    real.__file__ = str(file)

    class Hooked(types.ModuleType):
        def __getattribute__(self, name):
            return getattr(real, name)  # loads on first read, in a real one

    module = Hooked("mushin_t_hooked")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    assert _find_file(module.__name__) == str(file)


def test_a_lazy_loader_module_that_has_not_run_is_never_stale(tmp_path, monkeypatch):
    """A LazyLoader module whose file has not run keeps no baseline: an edit
    before its first read is the code that will run, so no "the old code still
    runs" warning, and the module still has not run."""
    import importlib.util

    (tmp_path / "mushin_t_lzstale.py").write_text("VALUE = 1\n")
    (tmp_path / "mushin_t_lzstale_task.py").write_text(
        "def task(a):\n    import mushin_t_lzstale\n\n    return a\n"
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    spec = importlib.util.find_spec("mushin_t_lzstale")
    spec.loader = importlib.util.LazyLoader(spec.loader)
    lazy = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "mushin_t_lzstale", lazy)
    spec.loader.exec_module(lazy)
    task_module = importlib.import_module("mushin_t_lzstale_task")
    monkeypatch.delitem(sys.modules, "mushin_t_lzstale_task")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        before = project_fingerprints(task_module.task)["code"]
        (tmp_path / "mushin_t_lzstale.py").write_text("VALUE = 22\n")
        after = project_fingerprints(task_module.task)["code"]
    assert before["mushin_t_lzstale (file)"] != after["mushin_t_lzstale (file)"]
    assert not [w for w in caught if "changed on disk" in str(w.message)]
    assert type(lazy) is importlib.util._LazyModule  # its file has not run
