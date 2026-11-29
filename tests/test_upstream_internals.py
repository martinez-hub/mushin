# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Where mushin reaches past the public API of Hydra, OmegaConf, hydra-zen
and submitit, and the helpers in `mushin._hydra` that keep it working across
their releases.

`src/mushin/_hydra.py` holds those uses where it can. The few that stay
elsewhere are listed in `ALLOWED`, each with the reason, and the scan below
fails on any use not listed and on a listed one that is gone, so the next
upstream release has one list to check.
"""

from __future__ import annotations

import ast
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path

import pytest
from hydra_zen import make_config, zen

from mushin import MultiRunMetricsWorkflow, _hydra, multirun
from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    YAML_MAX_NESTING,
    check_yaml_nesting,
    forget_config,
    hydra_at_least_14,
    load_yaml,
    not_set,
    resolve_version_base,
    store_config,
    version_base_kwargs,
    zen_resolves,
)

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BOUNDARY = SRC / "mushin" / "_hydra.py"

UPSTREAM = (
    "hydra",
    "omegaconf",
    "hydra_zen",
    "submitit",
    "hydra_plugins.hydra_submitit_launcher",
)

#: Each upstream internal used outside `mushin._hydra`, by file, and why it
#: stays there.
ALLOWED: dict[str, dict[str, str]] = {
    "src/mushin/_hydra_yaml.py": dict.fromkeys(
        (
            "omegaconf._utils",
            "omegaconf._utils.get_value_kind",
            "omegaconf._utils.is_primitive_type_annotation",
        ),
        "The fast hydra.yaml read models OmegaConf 2.2-2.3's own loader and "
        "dumper, built from these, and steps aside where it no longer holds "
        "(tests/test_hydra_yaml_read.py pins the model).",
    ),
    "src/hydra_plugins/mushin_submitit/launcher.py": dict.fromkeys(
        (
            "hydra.core.singleton.Singleton._instances",
            "omegaconf.basecontainer.BaseContainer._resolvers",
        ),
        "Hydra imports the plugin in every app, so it imports nothing of "
        "mushin's; it composes a cell in the driver under the job's Hydra "
        "state and restores the driver's after (tests/test_submitit_launcher.py "
        "pins what it copies from Hydra and the plugin).",
    ),
    "src/mushin/_jobs.py": {
        "submitit.local._local": "The module a submitit_local job's controller "
        "runs, which `show` looks for in the process table to tell whether a "
        "queued launch is still live. Data, not an import.",
    },
}


def _is_upstream(module: str) -> bool:
    return any(module == u or module.startswith(f"{u}.") for u in UPSTREAM)


def _private(dotted: str) -> bool:
    return any(
        part.startswith("_") and not part.startswith("__") for part in dotted.split(".")
    )


def _names_private_module(text: str) -> bool:
    """Whether a string names something in an upstream private module
    (``"hydra._internal.core_plugins..."``, ``"submitit.local._local"``), as
    opposed to a config key ending in one of Hydra's own fields, which are
    spelled ``_name_`` (``"hydra.sweeper._target_"``)."""
    return (
        " " not in text
        and _is_upstream(text)
        and any(
            part.startswith("_") and not part.endswith("_") for part in text.split(".")
        )
    )


def _private_uses(path: Path) -> set[str]:
    """Upstream internals ``path`` reaches: a private module or name it
    imports from upstream, a private attribute of a name it imported from
    upstream, a private attribute it gets by name (``getattr(x, "_name")``),
    and a string naming an upstream private module (a ``_target_``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    origins: dict[str, str] = {}
    found: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if not _is_upstream(node.module):
                continue
            for alias in node.names:
                dotted = f"{node.module}.{alias.name}"
                if _private(dotted):
                    found.add(dotted)
                origins[alias.asname or alias.name] = dotted
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_upstream(alias.name):
                    continue
                if _private(alias.name):
                    found.add(alias.name)
                local = alias.asname or alias.name.split(".")[0]
                origins[local] = alias.asname and alias.name or local
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in origins
            and _private(node.attr)
        ):
            found.add(f"{origins[node.value.id]}.{node.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr", "setattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _private(node.args[1].value)
        ):
            found.add(f"{node.func.id}(..., {node.args[1].value!r})")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _names_private_module(node.value)
        ):
            found.add(node.value)
    return found


def _sources() -> list[Path]:
    return sorted(
        p for p in SRC.rglob("*.py") if p != BOUNDARY and "__pycache__" not in p.parts
    )


def test_upstream_internals_are_used_only_where_listed():
    found = {}
    for path in _sources():
        uses = _private_uses(path)
        # getattr of a private name is listed only when it is an upstream
        # object's; mushin's own (``getattr(self, "_x")``) are many and fine.
        uses = {
            u for u in uses if not u.startswith(("getattr(", "hasattr(", "setattr("))
        }
        if uses:
            found[path.relative_to(ROOT).as_posix()] = uses
    allowed = {f: set(uses) for f, uses in ALLOWED.items()}
    assert found == allowed, (
        "An upstream internal is used outside src/mushin/_hydra.py. Put it "
        "behind a helper there, or list it in ALLOWED with the reason it stays."
    )


def test_the_scan_finds_each_kind_of_use(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            from hydra_zen._launch import _NotSet
            from omegaconf import _utils
            from hydra.core.singleton import Singleton
            import hydra._internal.utils as hu
            from mushin._private import _ours

            Singleton._instances
            Singleton.instance
            target = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"
            controller = "submitit.local._local"
            label = "hydra._internal is private"
            key = "hydra.sweeper._target_"
            """
        )
    )
    assert _private_uses(probe) == {
        "hydra_zen._launch._NotSet",
        "omegaconf._utils",
        "hydra.core.singleton.Singleton._instances",
        "hydra._internal.utils",
        "hydra._internal.core_plugins.basic_sweeper.BasicSweeper",
        "submitit.local._local",
    }


def test_the_boundary_imports_nothing_heavy_at_module_level():
    tree = ast.parse(BOUNDARY.read_text(encoding="utf-8"))
    top = {
        alias.name.split(".")[0]
        for node in tree.body
        if isinstance(node, (ast.Import, ast.ImportFrom))
        for alias in (
            node.names
            if isinstance(node, ast.Import)
            else [ast.alias(name=node.module or "")]
        )
    }
    assert top <= {"__future__", "functools", "os", "typing"}


# --- version_base -----------------------------------------------------------


def test_the_default_version_base_reads_as_1_3_but_is_not_a_callers():
    assert VERSION_BASE_DEFAULT == "1.3"
    assert isinstance(VERSION_BASE_DEFAULT, str)
    assert "1.3" is not VERSION_BASE_DEFAULT  # noqa: F632 - identity is the point


@pytest.mark.parametrize("given", [VERSION_BASE_DEFAULT, None, "1.3", "1.2"])
def test_resolve_version_base(given):
    resolved = resolve_version_base(given)
    if hydra_at_least_14() and (given is VERSION_BASE_DEFAULT or given is None):
        assert resolved is not_set()
        assert version_base_kwargs(given) == {}
    else:
        assert resolved == given
        # what Hydra's own initialize/main receive: a plain str, not the marker
        assert type(resolved) is (type(None) if given is None else str)
        assert version_base_kwargs(given) == {"version_base": resolved}


def test_two_runs_in_one_process_show_no_warning(tmp_path):
    """The default version_base warned on Hydra 1.4 at every run, and a second
    run() in one process re-stored its config under a taken name, which 1.4
    warns of and says 1.5 will refuse. A run shows the user no warning."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(val=float(seed))

    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        for d in ("a", "b"):
            W().run(seed=multirun([0, 1]), working_dir=tmp_path / d)
    shown = [
        f"{w.category.__name__}: {w.message} ({w.filename}:{w.lineno})"
        for w in seen
        if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning))
    ]
    assert shown == []


# --- the ConfigStore --------------------------------------------------------


def test_store_config_replaces_without_a_warning():
    from hydra.core.config_store import ConfigStore

    name = "mushin_test_store_config"
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            store_config(name, {"a": 1})
            store_config(name, {"a": 2})
        node = ConfigStore.instance().load(f"{name}.yaml").node
        assert node.a == 2
    finally:
        forget_config(name)
    assert f"{name}.yaml" not in ConfigStore.instance().repo
    forget_config(name)  # absent: nothing to do


# --- hydra-zen's zen ---------------------------------------------------------


def test_zen_resolves():
    def f(x):
        return x

    assert zen_resolves(zen(f)) is True
    assert zen_resolves(zen(f, resolve_pre_call=False)) is False
    assert zen_resolves(f) is False


# --- reading YAML back --------------------------------------------------------


def test_a_config_holding_a_long_list_reads_back(tmp_path):
    """OmegaConf 2.4.1 refuses a file past 10,000 nodes by default, which a
    sweep's config holding one long fixed list passes; mushin reads its own
    files with a far higher limit."""
    from omegaconf import OmegaConf

    path = tmp_path / "multirun.yaml"
    OmegaConf.save(make_config(ws=list(range(12_000))), path)
    assert len(load_yaml(path).ws) == 12_000


def test_the_users_node_limit_decides(tmp_path, monkeypatch):
    from omegaconf import OmegaConf

    path = tmp_path / "multirun.yaml"
    OmegaConf.save(make_config(ws=list(range(500))), path)
    monkeypatch.setenv("OMEGACONF_MAX_YAML_EXPANDED_NODES", "100")
    if _hydra._load_takes_node_limit():
        with pytest.raises(Exception, match="(?i)node"):
            load_yaml(path)
    else:  # an OmegaConf without the limit reads it, as before
        assert len(load_yaml(path).ws) == 500


def _nested(depth: int) -> str:
    return "a: " + "[" * depth + "]" * depth + "\n"


def test_a_file_nested_too_deep_is_refused(tmp_path):
    path = tmp_path / "deep.yaml"
    path.write_text(_nested(YAML_MAX_NESTING + 1))
    with pytest.raises(RecursionError, match="nested more than"):
        load_yaml(path)
    path.write_text(_nested(50))
    assert load_yaml(path).a is not None


def test_a_file_nested_past_libyamls_limit_raises_rather_than_crashing(tmp_path):
    """OmegaConf 2.4.1 composes YAML in C, which crashes the process (SIGSEGV)
    on a file nested some 30,000 levels deep. Read in a child process, so a
    crash fails this test instead of ending the session."""
    path = tmp_path / "deeper.yaml"
    path.write_text(_nested(60_000))
    code = (
        "import sys\n"
        "from mushin._hydra import load_yaml\n"
        "try:\n"
        "    load_yaml(sys.argv[1])\n"
        "except RecursionError:\n"
        "    print('refused')\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "refused"


def test_the_nesting_check_leaves_bad_yaml_to_the_reader():
    check_yaml_nesting("a: [unclosed", "x.yaml")
    check_yaml_nesting("", "x.yaml")


def test_the_workflows_guide_quotes_the_limits():
    text = (ROOT / "docs" / "guides" / "workflows.md").read_text(encoding="utf-8")
    guide = " ".join(text.split())
    assert f"limit of {_hydra.YAML_READ_NODE_LIMIT:,} nodes" in guide
    assert f"more than {YAML_MAX_NESTING:,} levels deep" in guide
