"""The top-level import stays light; peripheral subsystems load on first use."""

import ast
import subprocess
import sys
from pathlib import Path

import pytest


def _fresh_import_probe(code: str) -> str:
    """Run `code` in a fresh interpreter and return its stdout."""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def test_import_mushin_does_not_load_benchmark_or_llm():
    out = _fresh_import_probe(
        "import sys, mushin;"
        "print('mushin.benchmark' in sys.modules, 'mushin.llm' in sys.modules)"
    )
    assert out == "False False"


def test_import_mushin_does_not_load_pytorch_lightning():
    # The Lightning integration (and pytorch_lightning, ~1.1s of a cold import)
    # must load only on first use, not on a bare `import mushin`.
    out = _fresh_import_probe(
        "import sys, mushin;"
        "print('pytorch_lightning' in sys.modules, 'mushin.lightning' in sys.modules)"
    )
    assert out == "False False"


def test_import_mushin_does_not_load_eval_dependencies():
    # scipy comes only from the `eval` extra, so a core install does not have
    # it: an eager import anywhere on the `import mushin` path turns the core
    # install's first line into a ModuleNotFoundError. torchmetrics does reach a
    # core install (pytorch-lightning depends on it), so for it this guards
    # import time, like the Lightning check above.
    out = _fresh_import_probe(
        "import sys, mushin;"
        "print('torchmetrics' in sys.modules, 'scipy' in sys.modules)"
    )
    assert out == "False False"


def test_import_mushin_does_not_load_hydra_zen():
    # mushin has its own `zen`, markers and launch, and hydra-zen leaves its
    # dependencies in the next release: a sweep must not need it, and
    # `import hydra_zen` patches Hydra and OmegaConf for the whole process.
    out = _fresh_import_probe("import sys, mushin; print('hydra_zen' in sys.modules)")
    assert out == "False"


def _imports_hydra_zen(node) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] == "hydra_zen" for a in node.names)
    if isinstance(node, ast.ImportFrom):
        return node.level == 0 and (node.module or "").split(".")[0] == "hydra_zen"
    return False


def _run_at_import(body):
    """The statements of ``body`` that run when their module is imported:
    those in a class body or an ``if``/``try``/``with`` too, but not a
    function's, and not an ``if TYPE_CHECKING:`` block's."""
    for node in body:
        yield node
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.unparse(node.test):
            yield from _run_at_import(node.orelse)
            continue
        for field in ("body", "orelse", "finalbody", "handlers"):
            yield from _run_at_import(getattr(node, field, []))


def test_no_module_imports_hydra_zen_when_imported():
    """Every module under src/, not only those `import mushin` loads (the
    Lightning and eval layers load later): one may import hydra_zen inside
    a function, on a path only hydra-zen's own objects take."""
    src = Path(__file__).resolve().parents[1] / "src"
    found = [
        f"{path.relative_to(src)}:{node.lineno}"
        for path in sorted(src.rglob("*.py"))
        for node in _run_at_import(ast.parse(path.read_text(encoding="utf-8")).body)
        if _imports_hydra_zen(node)
    ]
    assert found == []


def test_the_hydra_zen_import_scan_finds_one():
    tree = ast.parse(
        "import hydra_zen\n"
        "from typing import TYPE_CHECKING\n"
        "if TYPE_CHECKING:\n"
        "    from hydra_zen import builds\n"
        "try:\n"
        "    from hydra_zen.errors import HydraZenValidationError\n"
        "except ImportError:\n"
        "    pass\n"
        "class A:\n"
        "    import hydra_zen as hz\n"
        "def f():\n"
        "    from hydra_zen import zen\n"
    )
    lines = [n.lineno for n in _run_at_import(tree.body) if _imports_hydra_zen(n)]
    assert lines == [1, 6, 10]


def test_lightning_names_resolve_lazily():
    out = _fresh_import_probe(
        "import sys, mushin;"
        "obj = mushin.HydraDDP;"
        "print(obj.__name__, 'pytorch_lightning' in sys.modules)"
    )
    assert out == "HydraDDP True"


def test_benchmark_names_resolve_lazily():
    out = _fresh_import_probe(
        "import sys, mushin;"
        "obj = mushin.compare;"
        "print(callable(obj), 'mushin.benchmark' in sys.modules)"
    )
    assert out == "True True"


def test_llm_submodule_resolves_lazily():
    out = _fresh_import_probe(
        "import sys, mushin;"
        "mod = mushin.llm;"
        "print(mod.__name__, 'mushin.llm' in sys.modules)"
    )
    assert out == "mushin.llm True"


def test_unknown_attribute_raises_attribute_error():
    import mushin

    try:
        mushin.does_not_exist  # noqa: B018
    except AttributeError:
        pass
    else:  # pragma: no cover
        raise AssertionError("expected AttributeError")


@pytest.mark.parametrize("name", ["BaseWorkflow", "RobustnessCurve"])
def test_aliases_removed_from_the_top_level(name):
    """Deprecated in 0.4.0, then removed: both live in mushin.workflows."""
    import mushin
    from mushin import workflows

    assert hasattr(workflows, name)
    assert name not in mushin.__all__
    with pytest.raises(AttributeError, match=name):
        getattr(mushin, name)
    with pytest.raises(ImportError, match=name):
        exec(f"from mushin import {name}", {})


def test_import_mushin_does_not_load_torch():
    # torch is ~80% of a cold `import mushin` (~490ms of ~610ms) and the core
    # sweep -> dataset path only needs it at runtime (torch.load); it must not
    # load at import time.
    out = _fresh_import_probe("import sys, mushin; print('torch' in sys.modules)")
    assert out == "False"


def test_eval_available_reflects_the_eval_modules(monkeypatch):
    import importlib.util

    from mushin import _extras

    assert _extras.EVAL_MODULES == ("scipy", "torchmetrics")
    assert _extras.eval_available() is True  # the dev environment has the extra

    real_find_spec = importlib.util.find_spec

    def without_scipy(name, *args, **kwargs):
        return None if name == "scipy" else real_find_spec(name, *args, **kwargs)

    monkeypatch.setattr(importlib.util, "find_spec", without_scipy)
    assert _extras.eval_available() is False


def test_eval_available_does_not_import_the_eval_modules():
    """`import mushin` calls eval_available, so it must not import scipy or
    torchmetrics (and with it torch)."""
    code = (
        "import sys; from mushin._extras import eval_available; eval_available(); "
        "print('torchmetrics' in sys.modules, 'scipy' in sys.modules)"
    )
    assert _fresh_import_probe(code) == "False False"


def test_module_docstring_points_agents_to_the_guide():
    import mushin

    assert mushin.__doc__ and "python -m mushin guide" in mushin.__doc__


def test_all_lists_the_eval_names_when_the_extra_is_installed():
    import mushin

    assert {"compare", "llm", "classification_battery"} <= set(mushin.__all__)
    assert sorted(mushin.__all__) == dir(mushin)


def test_require_eval_raises_the_install_hint(monkeypatch):
    import importlib

    from mushin import _extras

    real_import = importlib.import_module

    def without_scipy(name, *args, **kwargs):
        if name == "scipy":
            raise ModuleNotFoundError("No module named 'scipy'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", without_scipy)
    with pytest.raises(ImportError, match="the install hint") as info:
        _extras.require_eval("the install hint")
    assert isinstance(info.value.__cause__, ModuleNotFoundError)
