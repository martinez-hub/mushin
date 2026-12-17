# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Where mushin reaches past the public API of Hydra, OmegaConf, hydra-zen,
submitit, Lightning, torch and the standard library's `logging`, and the
helpers in `mushin._hydra` that keep it working across their releases.

`src/mushin/_hydra.py` holds those uses where it can. The few that stay
elsewhere are listed in `ALLOWED`, each with the reason, and the scan below
fails on any use not listed and on a listed one that is gone, so the next
upstream release has one list to check. Lightning's and torch's stay in
`mushin.lightning`: `_hydra.py` is imported by `import mushin`, which must not
load either.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import importlib
import os
import subprocess
import sys
import textwrap
import types
import warnings
from pathlib import Path

import hypothesis
import pytest
from hydra.experimental.callback import Callback
from hydra_zen import make_config, zen
from hypothesis import strategies as st

from mushin import MultiRunMetricsWorkflow, _hydra, multirun
from mushin._hydra import (
    VERSION_BASE_DEFAULT,
    YAML_MAX_NESTING,
    NotSet,
    YamlReadError,
    check_yaml_nesting,
    forget_config,
    hydra_at_least_14,
    load_yaml,
    resolve_version_base,
    store_config,
    version_base_kwargs,
    yaml_config,
    yaml_data,
    zen_resolves,
)
from mushin._zen import zen as mushin_zen

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
BOUNDARY = SRC / "mushin" / "_hydra.py"

UPSTREAM = (
    "hydra",
    "omegaconf",
    "hydra_zen",
    "submitit",
    "hydra_plugins.hydra_submitit_launcher",
    "pytorch_lightning",
    "lightning_fabric",
)

#: Standard-library modules whose internals count as upstream's. A use is
#: found by what a name resolves to (``logging._handlerList``, through an
#: alias or ``from logging import _lock``), never by the attribute name
#: alone: ``logging``'s classes name their own fields ``_name``, ``_fmt``
#: and the like, which mushin's objects may use for theirs.
STDLIB = ("logging",)

#: Packages scanned by resolution alone too, as ``logging`` is: torch's
#: classes define private fields under names too common to flag off any
#: object (``_timeout``, ``_world``), so a use is found only by what a name
#: resolves to (``distributed_c10d._world``).
BY_RESOLUTION = STDLIB + ("torch",)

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
    "src/hydra_plugins/mushin_submitit/launcher.py": {
        **dict.fromkeys(
            (
                "hydra.core.singleton.Singleton._instances",
                "omegaconf.basecontainer.BaseContainer._resolvers",
            ),
            "Hydra imports the plugin in every app, so it imports nothing of "
            "mushin's; it composes a cell in the driver under the job's Hydra "
            "state and restores the driver's after "
            "(tests/test_submitit_launcher.py pins what it copies from Hydra "
            "and the plugin).",
        ),
        "hydra.core.utils.JobReturn()._return_value": "A JobReturn's value or "
        "stored exception, read and set as Hydra's own launchers do, where a "
        "job's outcome is decided.",
        **dict.fromkeys(
            ("._sub_jobs", "._results_timeout_s", "._process"),
            "submitit's job internals, where the plugin waits on its jobs and "
            "reads why one ended (tests/test_submitit_local.py runs them).",
        ),
        **dict.fromkeys(
            (
                "submitit.AutoExecutor()._executor",
                "submitit.local.local.LocalExecutor._submit_command",
                "submitit.local._local",
            ),
            "A submitit_local job's controller is submitit's, started as "
            "submitit's executor starts it, but by mushin's entry, which makes "
            "the job's log folder before the controller opens its logs there: "
            "the launcher gives the executor it built a subclass whose "
            "`_submit_command` is submitit's copied, only where the code it "
            "copies (read by its source) is the code it was compared with "
            "(tests/test_submitit_launcher.py pins the copy; "
            "tests/test_submitit_local.py runs the race it closes).",
        ),
        "submitit.slurm.slurm.SlurmInfoWatcher._make_command": "The sacct "
        "command submitit's SLURM watcher runs, which asks of the default "
        "cluster alone: the launcher's watcher calls it and adds the jobs' "
        "`--clusters`, or a job sent to another cluster reads UNKNOWN for "
        "good. submitit has no public seam for the command "
        "(tests/test_collect.py runs it against a faked sacct).",
    },
    "src/mushin/lightning/launchers.py": {
        "pytorch_lightning.strategies.launchers.subprocess_script."
        "_SubprocessScriptLauncher": "HydraDDP and HydraFSDP start their child "
        "ranks with a subclass of Lightning's own subprocess launcher, which "
        "they install from `_configure_launcher` as Lightning's strategies "
        "do: Lightning has no public hook for how a strategy starts its "
        "ranks (tests/test_lightning_hydra_ddp.py runs it on two ranks).",
        "lightning_fabric.utilities.distributed._set_num_threads_if_needed": (
            "The base launcher's thread cap, mirrored: each rank's threads "
            "capped. Imported under a guard, so a Lightning that moves it "
            "still imports; the launcher then warns at launch, and "
            "tests/test_lightning_launchers.py fails on it."
        ),
        "self._launcher": "The strategy's launcher, which Lightning's "
        "strategies set in `_configure_launcher`, the hook a strategy "
        "overrides to choose how its ranks start; the reattach mixin sets "
        "its own there (tests/test_lightning_launchers.py fails when DDP's "
        "or FSDP's strategy stops having either).",
        "torch.distributed.distributed_c10d._world": "torch's count of the "
        "process groups a process has named (`_world.group_count`), which "
        "`init_process_group` advances before its rendezvous and does not "
        "give back when the rendezvous fails: read before rank 0's group "
        "forms, and set back when it did not, or the process's next group (a "
        "sweep's next cell) is named apart from its ranks' and never forms. "
        "Reached under a guard that warns where it is gone; torch has no "
        "public way to reset it "
        "(tests/test_regressions_launchers_lightning.py pins the leak, and "
        "fails once torch gives the count back itself).",
        "._main_port": "The port Lightning's `LightningEnvironment` picked "
        "for a stage's process group, which it keeps for the environment's "
        "life with no setter: where another process already holds it, the "
        "stage holds a free one and points the environment there, so its "
        "ranks reach no other process's group. The launcher checks the "
        "environment then gives that port and refuses the stage before any "
        "rank starts where it does not "
        "(tests/test_lightning_launchers.py fails on it too).",
        **dict.fromkeys(
            ("._checkpoint_connector", "._select_ckpt_path"),
            "Lightning's resolution of a stage's `ckpt_path` (\"best\", "
            '"last", none), the one call each stage makes, which the '
            "launcher makes on rank 0 to hand every child rank the checkpoint "
            "rank 0 restores: Lightning has no public one. Reached under a "
            "guard that warns where it is gone "
            "(tests/test_regressions_launchers_lightning.py resolves through "
            "it on the installed Lightning).",
        ),
    },
    "src/mushin/_jobs.py": {
        "submitit.local._local": "The module a submitit_local job's controller "
        "runs, which `show` looks for in the process table to tell whether a "
        "queued launch is still live. Data, not an import.",
    },
}


def _is_upstream(module: str) -> bool:
    return any(
        module == u or module.startswith(f"{u}.") for u in UPSTREAM + BY_RESOLUTION
    )


def _private(dotted: str) -> bool:
    """Whether a dotted name has a private part: ``_name``, but not a dunder
    nor one of Hydra's config fields, spelled ``_name_`` (``_target_``)."""
    return any(
        part.startswith("_") and not part.startswith("__") and not part.endswith("_")
        for part in dotted.replace("()", "").replace("[]", "").split(".")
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


def _defined_private_names(tree: ast.AST, *, set_on_self: bool = True) -> set[str]:
    """The private attribute names a module's classes define: methods and
    class attributes in a class body, and (unless ``set_on_self`` is False)
    attributes set on ``self`` or ``cls``."""
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    targets = [item.name]
                elif isinstance(item, ast.Assign):
                    targets = [t.id for t in item.targets if isinstance(t, ast.Name)]
                elif isinstance(item, ast.AnnAssign) and isinstance(
                    item.target, ast.Name
                ):
                    targets = [item.target.id]
                else:
                    targets = []
                names.update(t for t in targets if _private(t))
        elif (
            set_on_self
            and isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("self", "cls")
            and _private(node.attr)
        ):
            names.add(node.attr)
    return names


def _package_roots(name: str) -> list[Path]:
    try:
        module = importlib.import_module(name)
    except ImportError:
        return []
    return [Path(p) for p in getattr(module, "__path__", [])]


def _defined_in(roots, *, set_on_self: bool = True) -> set[str]:
    names: set[str] = set()
    for root in roots:
        for f in root.rglob("*.py"):
            try:
                tree = ast.parse(f.read_bytes())
            except (SyntaxError, ValueError):
                continue
            names |= _defined_private_names(tree, set_on_self=set_on_self)
    return names


@functools.cache
def _upstream_private_names() -> frozenset[str]:
    return frozenset(_defined_in(r for name in UPSTREAM for r in _package_roots(name)))


@functools.cache
def _foreign_private_names() -> frozenset[str]:
    """Private attribute names that upstream classes define and mushin's do
    not, so ``obj._name`` with such a name, on an object of any type, reads
    an upstream internal (``job_return._return_value``)."""
    return _upstream_private_names() - frozenset(_defined_in([SRC]))


@functools.cache
def _foreign_settable_names() -> frozenset[str]:
    """Private attribute names that upstream classes define and mushin's
    classes do not declare (as a method or class attribute), so a class tied
    to an upstream one (`_upstream_bound`) that sets ``self._name`` sets an
    upstream internal (``self._launcher`` on a Lightning strategy). Its own
    writes are not counted as declaring the name, or the rule would excuse
    itself."""
    return _upstream_private_names() - frozenset(_defined_in([SRC], set_on_self=False))


def _upstream_bound(tree: ast.AST, origins: dict[str, str]) -> list[ast.ClassDef]:
    """A module's classes whose ``self`` is an upstream object: those with an
    upstream base, those with such a class of the module as a base, and the
    mixins listed beside an upstream base (``class HydraDDP(_Mixin,
    DDPStrategy)``), to a fixed point."""
    classes = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    bound: set[str] = set()
    changed = True
    while changed:
        changed = False
        for name, node in classes.items():
            local = [
                b.id for b in node.bases if isinstance(b, ast.Name) and b.id in classes
            ]
            upstream = any(_resolved(b, origins) is not None for b in node.bases)
            if name not in bound and (upstream or bound.intersection(local)):
                bound.add(name)
                changed = True
            if name in bound and not bound.issuperset(local):
                bound.update(local)  # its mixins share its `self`
                changed = True
    return [classes[name] for name in sorted(bound)]


def _origins(tree: ast.AST) -> tuple[dict[str, str], set[str]]:
    """What each local name stands for upstream (``{"OC": "omegaconf.OmegaConf"}``),
    from imports and from plain aliases of such names (``s = Singleton``), and
    the private modules or names imported from upstream."""
    origins: dict[str, str] = {}
    private: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if not _is_upstream(node.module):
                continue
            for alias in node.names:
                dotted = f"{node.module}.{alias.name}"
                if _private(dotted):
                    private.add(dotted)
                origins[alias.asname or alias.name] = dotted
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if not _is_upstream(alias.name):
                    continue
                if _private(alias.name):
                    private.add(alias.name)
                local = alias.asname or alias.name.split(".")[0]
                origins[local] = alias.asname and alias.name or local
    # Aliases, to a fixed point, since an alias can name another alias.
    changed = True
    while changed:
        changed = False
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id not in origins
            ):
                target = _resolved(node.value, origins)
                if target is not None:
                    origins[node.targets[0].id] = target
                    changed = True
    return origins, private


def _resolved(node: ast.AST, origins: dict[str, str]) -> str | None:
    """The upstream dotted path an expression names, through a chain of
    attributes, calls and subscripts back to an imported name
    (``hydra.core.singleton.Singleton``, ``HydraConfig.instance()``), or
    None when its root is not an upstream name."""
    parts: list[str] = []
    while True:
        if isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        elif isinstance(node, ast.Call):
            parts.append("()")
            node = node.func
        elif isinstance(node, ast.Subscript):
            parts.append("[]")
            node = node.value
        else:
            break
    if not isinstance(node, ast.Name) or node.id not in origins:
        return None
    dotted = origins[node.id]
    for part in reversed(parts):
        dotted += part if part in ("()", "[]") else f".{part}"
    return dotted


def _private_uses(
    path: Path,
    foreign: frozenset[str] = frozenset(),
    settable: frozenset[str] = frozenset(),
) -> set[str]:
    """Upstream internals ``path`` reaches: a private module or name it
    imports from upstream; a private attribute of anything that resolves to
    an upstream name (`_resolved`: through attribute chains, calls and local
    aliases); a private attribute named in ``foreign`` (one only upstream
    classes define), read off any other object but ``self``/``cls`` or by
    name (``getattr(job, "_name")``), reported as ``._name``; a private
    attribute named in ``settable`` set on ``self``/``cls`` in a class tied
    to an upstream one (`_upstream_bound`), reported as ``self._name``; and
    a string naming an upstream private module (a ``_target_``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    origins, found = _origins(tree)
    for cls in _upstream_bound(tree, origins):
        for node in ast.walk(cls):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.ctx, (ast.Store, ast.Del))
                and isinstance(node.value, ast.Name)
                and node.value.id in ("self", "cls")
                and node.attr in settable
            ):
                found.add(f"self.{node.attr}")
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and _private(node.attr):
            owner = _resolved(node.value, origins)
            bare = node.value.id if isinstance(node.value, ast.Name) else None
            if owner is not None:
                found.add(f"{owner}.{node.attr}")
            elif bare not in ("self", "cls") and node.attr in foreign:
                found.add(f".{node.attr}")
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in ("getattr", "hasattr", "setattr")
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and isinstance(node.args[1].value, str)
            and _private(node.args[1].value)
        ):
            name = node.args[1].value
            owner = _resolved(node.args[0], origins)
            if owner is not None:
                found.add(f"{owner}.{name}")
            elif name in foreign:
                found.add(f".{name}")
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _names_private_module(node.value)
        ):
            found.add(node.value)
    return found


#: Upstream YAML readers that bypass `_hydra.load_yaml`.
_YAML_READERS = frozenset({"omegaconf.OmegaConf.load", "hydra_zen.load_from_yaml"})


#: What reads the Hydra job a process runs, bypassing `_hydra.job_context`.
_JOB_READERS = frozenset(
    {
        "hydra.core.hydra_config.HydraConfig",
        "hydra.utils.get_original_cwd",
        "hydra.utils.to_absolute_path",
    }
)

#: Files that reach Hydra's ``HydraConfig`` for something other than reading
#: the running job, each with the reason.
_JOB_READS_ALLOWED = {
    "src/hydra_plugins/mushin_submitit/launcher.py": (
        "composes each job's config in the driver, as Hydra's own submitit "
        "launcher does, so it sets HydraConfig to that config while composing "
        "and puts the driver's back; it reads no running job"
    ),
}


def _direct_reads(path: Path, readers: frozenset[str]) -> list[int]:
    """Lines of ``path`` that import or reach one of ``readers``, or an
    attribute of one (``HydraConfig.get``), however spelled (``OmegaConf.load``,
    ``OC.load``, ``omegaconf.OmegaConf.load``, ``from hydra_zen import
    load_from_yaml``, ``reader = OmegaConf; reader.load``)."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    origins, _ = _origins(tree)
    lines = []
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            if any(f"{node.module}.{a.name}" in readers for a in node.names):
                lines.append(node.lineno)
        elif isinstance(node, ast.Attribute):
            dotted = _resolved(node, origins)
            if dotted is not None and any(
                dotted == reader or dotted.startswith(f"{reader}.")
                for reader in readers
            ):
                lines.append(node.lineno)
    return sorted(set(lines))


def _direct_yaml_reads(path: Path) -> list[int]:
    """Lines of ``path`` that import or reach an upstream YAML reader."""
    return _direct_reads(path, _YAML_READERS)


def _sources() -> list[Path]:
    return sorted(
        p for p in SRC.rglob("*.py") if p != BOUNDARY and "__pycache__" not in p.parts
    )


def test_upstream_internals_are_used_only_where_listed():
    found = {}
    foreign = _foreign_private_names()
    settable = _foreign_settable_names()
    for path in _sources():
        uses = _private_uses(path, foreign, settable)
        if uses:
            found[path.relative_to(ROOT).as_posix()] = uses
    allowed = {f: set(uses) for f, uses in ALLOWED.items()}
    assert found == allowed, (
        "An upstream internal is used outside src/mushin/_hydra.py. Put it "
        "behind a helper there, or list it in ALLOWED with the reason it stays."
    )


def test_yaml_is_read_back_through_the_boundary():
    """`load_yaml` sets the node limit OmegaConf 2.4.1 needs for a long list
    and refuses a file nested deep enough to crash its C composer; a direct
    `OmegaConf.load`, or hydra-zen's `load_from_yaml`, gets neither."""
    direct = {
        path.relative_to(ROOT).as_posix(): lines
        for path in _sources()
        if (lines := _direct_yaml_reads(path))
    }
    assert direct == {}


def test_the_yaml_scan_finds_each_spelling(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            import omegaconf
            from omegaconf import OmegaConf
            from omegaconf import OmegaConf as OC
            from hydra_zen import load_from_yaml
            from mushin._hydra import load_yaml

            OmegaConf.load("a")
            OC.load("b")
            omegaconf.OmegaConf.load("c")
            reader = OmegaConf
            reader.load("d")
            load_yaml("e")
            OmegaConf.create({})
            """
        )
    )
    assert _direct_yaml_reads(probe) == [5, 8, 9, 10, 12]


def test_the_running_job_is_read_through_the_boundary():
    """Every read of the Hydra job a process runs (its number, id, group
    choices, mode, directories) goes through `_hydra.job_context`, the one
    place a runner of mushin's own would fill (the Hydra inventory's step 1).
    A direct ``HydraConfig`` read elsewhere would see nothing once that
    runner fills the context instead of Hydra."""
    direct = {
        path.relative_to(ROOT).as_posix()
        for path in _sources()
        if _direct_reads(path, _JOB_READERS)
    }
    assert direct == set(_JOB_READS_ALLOWED), (
        "Read the running Hydra job through mushin._hydra.job_context, or list "
        "the file in _JOB_READS_ALLOWED with the reason it reaches HydraConfig."
    )


def test_the_job_read_scan_finds_each_spelling(tmp_path):
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            import hydra.core.hydra_config
            from hydra.core import hydra_config
            from hydra.core.hydra_config import HydraConfig
            from hydra.utils import get_original_cwd, instantiate
            from mushin._hydra import job_context

            hydra.core.hydra_config.HydraConfig.get()
            hydra_config.HydraConfig.initialized()
            config = HydraConfig
            config.get()
            job_context()
            instantiate({})
            """
        )
    )
    assert _direct_reads(probe, _JOB_READERS) == [4, 5, 8, 9, 11]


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
            job._return_value
            getattr(job, "_sub_jobs", None)
            self._return_value
            getattr(self, "_mine")
            ours._mine
            import hydra
            hydra.core.singleton.Singleton._state
            s = Singleton
            s._aliased
            HydraConfig.instance()._cfg
            getattr(Singleton, "_by_name")
            from hydra.core.hydra_config import HydraConfig
            target = "hydra._internal.core_plugins.basic_sweeper.BasicSweeper"
            controller = "submitit.local._local"
            label = "hydra._internal is private"
            key = "hydra.sweeper._target_"
            """
        )
    )
    assert _private_uses(probe, frozenset({"_return_value", "_sub_jobs"})) == {
        "._return_value",
        "._sub_jobs",
        "hydra.core.singleton.Singleton._state",
        "hydra.core.singleton.Singleton._aliased",
        "hydra.core.hydra_config.HydraConfig.instance()._cfg",
        "hydra.core.singleton.Singleton._by_name",
        "hydra_zen._launch._NotSet",
        "omegaconf._utils",
        "hydra.core.singleton.Singleton._instances",
        "hydra._internal.utils",
        "hydra._internal.core_plugins.basic_sweeper.BasicSweeper",
        "submitit.local._local",
    }


def test_the_scan_finds_a_logging_internal_however_it_is_reached(tmp_path):
    """The stdlib's ``logging`` internals are reached only through
    `mushin._hydra` (`_callers_logging`), as Hydra's are: the scan finds one
    by what the name resolves to, a module, an alias of it or a name
    imported from it, and leaves a private attribute of any other object
    alone, one named like a field of ``logging``'s classes included."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            import logging
            import logging.config
            import logging as lg
            from logging import _lock
            from logging.config import _clearExistingHandlers

            logging._handlerList
            logging.config._handlers
            lg._handlers
            handlers = logging
            handlers._acquireLock()
            getattr(logging, "_levelToName")
            logging.getLogger()._cache
            logging.getLogger("a").handlers
            formatter._fmt
            handler._closed
            self._lock
            name = "logging._StderrHandler"
            """
        )
    )
    assert _private_uses(probe, _foreign_private_names()) == {
        "logging._lock",
        "logging.config._clearExistingHandlers",
        "logging._handlerList",
        "logging.config._handlers",
        "logging._handlers",
        "logging._acquireLock",
        "logging._levelToName",
        "logging.getLogger()._cache",
        "logging._StderrHandler",
    }


def test_the_scan_finds_a_torch_internal_by_resolution_alone(tmp_path):
    """torch joins the scan as ``logging`` does: a private name found by
    what it resolves to (an import, an attribute chain, a ``getattr``), and
    a private attribute read off any other object left alone."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            import torch
            from torch import distributed
            from torch.distributed import distributed_c10d
            from torch.distributed.distributed_c10d import _get_default_group

            distributed_c10d._world.group_count
            getattr(distributed_c10d, "_world", None)
            distributed.distributed_c10d._store_based_barrier
            torch._C
            distributed.is_initialized()
            strategy._timeout
            self._world
            """
        )
    )
    assert _private_uses(probe, _foreign_private_names()) == {
        "torch.distributed.distributed_c10d._world",
        "torch.distributed.distributed_c10d._get_default_group",
        "torch.distributed.distributed_c10d._store_based_barrier",
        "torch._C",
    }
    assert "torch" not in UPSTREAM and _is_upstream("torch.distributed")


def test_logging_is_scanned_by_resolution_alone():
    """``logging`` joins the scan by what names resolve to: the private
    fields only its classes define are not flagged off any object, as
    upstream's are (they would flag a ``_fmt`` or ``_closed`` of mushin's
    own objects)."""
    assert not set(STDLIB) & set(UPSTREAM)
    assert _is_upstream("logging.config")
    assert not _is_upstream("logging_extra")
    own = _defined_in(r for name in STDLIB for r in _package_roots(name))
    only_logging = own - _upstream_private_names()
    assert {"_fmt", "_closed"} <= only_logging
    assert not only_logging & _foreign_private_names()


def test_the_scan_finds_an_upstream_attribute_set_on_self(tmp_path):
    """A class tied to an upstream one (a subclass, a subclass of one, or a
    mixin listed beside one) that sets an upstream-only private attribute on
    ``self`` or ``cls`` sets an upstream internal; a class of mushin's own
    may use the same name for its own attribute."""
    probe = tmp_path / "probe.py"
    probe.write_text(
        textwrap.dedent(
            """
            from hydra.core.singleton import Singleton

            class Mixin:
                def set(self):
                    self._instances = {}
                    self._mine = 1

            class Sub(Mixin, Singleton):
                def go(self):
                    self._state = None

            class SubSub(Sub):
                @classmethod
                def go(cls):
                    del cls._by_name

            class Unrelated:
                def go(self):
                    self._instances = {}
            """
        )
    )
    settable = frozenset({"_instances", "_state", "_by_name"})
    assert _private_uses(probe, frozenset(), settable) == {
        "self._instances",
        "self._state",
        "self._by_name",
    }


def test_the_scan_knows_upstreams_private_attributes():
    """The names the scan looks for off any object come from upstream's own
    classes; if that read came back empty, every such use would pass."""
    foreign = _foreign_private_names()
    assert {"_return_value", "_sub_jobs", "_instances"} <= foreign
    assert "_task_resolves" not in foreign  # mushin's own
    # One mushin sets on a Lightning strategy, and so does not read as
    # foreign, but does not declare: setting it is still flagged.
    assert "_launcher" not in foreign
    assert "_launcher" in _foreign_settable_names()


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
    assert top <= {"__future__", "contextlib", "functools", "os", "threading", "typing"}


# --- version_base -----------------------------------------------------------


def test_the_default_version_base_reads_as_1_3_but_is_not_a_callers():
    import copy
    import pickle

    assert VERSION_BASE_DEFAULT == "1.3"
    assert isinstance(VERSION_BASE_DEFAULT, str)
    # A caller's "1.3" is passed on as given; the default, copied or not, is not.
    assert resolve_version_base("1.3") == "1.3"
    for same in (
        copy.copy(VERSION_BASE_DEFAULT),
        copy.deepcopy(VERSION_BASE_DEFAULT),
        pickle.loads(pickle.dumps(VERSION_BASE_DEFAULT)),
    ):
        assert resolve_version_base(same) == resolve_version_base(VERSION_BASE_DEFAULT)
        assert version_base_kwargs(same) == version_base_kwargs(VERSION_BASE_DEFAULT)


@pytest.mark.parametrize("given", [VERSION_BASE_DEFAULT, None, "1.3", "1.2"])
def test_resolve_version_base(given):
    resolved = resolve_version_base(given)
    if hydra_at_least_14() and (given is VERSION_BASE_DEFAULT or given is None):
        assert resolved is NotSet
        assert version_base_kwargs(given) == {}
    else:
        assert resolved == given
        # what Hydra's own initialize/main receive: a plain str, not the marker
        assert type(resolved) is (type(None) if given is None else str)
        assert version_base_kwargs(given) == {"version_base": resolved}


def test_hydra_zens_marker_is_mushins():
    """``run(version_base=...)`` took hydra-zen's ``_NotSet`` while hydra-zen
    launched the sweep, and is typed to; mushin's own marker means the same,
    and so does hydra-zen's, on every Hydra."""
    from hydra_zen._launch import _NotSet

    for given in (NotSet, _NotSet):
        assert resolve_version_base(given) is NotSet
        assert version_base_kwargs(given) == {}


def test_a_hydra_zen_without_the_marker_leaves_none_alone(monkeypatch):
    """hydra-zen's marker is looked up, not imported; a hydra-zen that no
    longer has it must not turn a caller's None (on Hydra 1.3, "the
    installed Hydra's defaults") into "leave it out"."""
    monkeypatch.setitem(sys.modules, "hydra_zen._launch", types.ModuleType("x"))
    expected = NotSet if hydra_at_least_14() else None
    assert resolve_version_base(None) is expected


def test_version_base_on_hydra_14_whatever_hydra_is_installed(monkeypatch):
    """The Hydra 1.4 rules, run on any Hydra, so the checks that gate a merge
    (on the locked 1.3) cover them: the default, copied or not, and None are
    not passed; a caller's version is."""
    import copy
    import pickle

    monkeypatch.setattr(_hydra, "hydra_at_least_14", lambda: True)
    for default in (
        VERSION_BASE_DEFAULT,
        copy.copy(VERSION_BASE_DEFAULT),
        copy.deepcopy(VERSION_BASE_DEFAULT),
        pickle.loads(pickle.dumps(VERSION_BASE_DEFAULT)),
        None,
    ):
        assert resolve_version_base(default) is NotSet
        assert version_base_kwargs(default) == {}
    assert resolve_version_base("1.3") == "1.3"
    assert version_base_kwargs("1.2") == {"version_base": "1.2"}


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


@pytest.mark.parametrize("takes_replace", [True, False])
def test_store_config_replaces_without_a_warning(takes_replace, monkeypatch):
    """Both routes: ``replace=True`` where Hydra takes it (1.4), and dropping
    the entry first where it does not (1.3)."""
    from hydra.core.config_store import ConfigStore

    if takes_replace and not _hydra._store_takes_replace():
        pytest.skip("this Hydra's ConfigStore.store takes no replace=")
    monkeypatch.setattr(_hydra, "_store_takes_replace", lambda: takes_replace)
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


# --- launch -----------------------------------------------------------------

_LAUNCH_NAME = "mushin_test_launch"


@pytest.fixture
def launch_in(tmp_path, monkeypatch):
    """`_hydra.launch` as run() calls it, sweeping into ``tmp_path``; the
    config it stores is dropped afterwards."""
    monkeypatch.chdir(tmp_path)

    def launch(config, task, *overrides, to_dictconfig=False):
        return _hydra.launch(
            config,
            task,
            overrides=[*overrides, f"hydra.sweep.dir={tmp_path / 's'}"],
            version_base=VERSION_BASE_DEFAULT,
            to_dictconfig=to_dictconfig,
            config_name=_LAUNCH_NAME,
            job_name=_LAUNCH_NAME,
            with_log_configuration=False,
        )

    yield launch
    forget_config(_LAUNCH_NAME)


@pytest.mark.parametrize("to_dictconfig", [False, True])
def test_to_dictconfig_stores_a_dataclass_without_its_types(launch_in, to_dictconfig):
    """As hydra-zen's ``launch`` did: a ``str`` field turns Hydra's 1 back
    into '1', and ``to_dictconfig`` stores the values alone, so 1 stays 1.
    Neither empties the config, so neither warns that it did."""

    @dataclasses.dataclass
    class Config:
        x: str = "0"

    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*cloudpickle")
        (batch,) = launch_in(
            Config, lambda cfg: cfg.x, "x=1,2", to_dictconfig=to_dictconfig
        )
    assert [job.return_value for job in batch] == (
        [1, 2] if to_dictconfig else ["1", "2"]
    )


def test_a_dataclass_config_the_sweep_empties_is_warned_of(launch_in):
    """cloudpickle before 3.0 empties a dataclass defined at run time when it
    unpickles the class in the process that defined it, as the driver does
    with what submitit's jobs send back (cloudpipe/cloudpickle#386). The
    cloudpickle CI installs no longer does, so the task empties it here."""
    Config = dataclasses.make_dataclass("Config", [("x", int, 0)])

    def empty(cfg):
        Config.__dataclass_fields__.clear()

    with pytest.warns(UserWarning, match=r"to_dictconfig=True"):
        launch_in(Config, empty, "x=1")


#: Each Hydra singleton a launch leaves, and what `callers_hydra_state` puts
#: back in it beside the object itself (see its docstring): GlobalHydra's
#: Hydra, HydraConfig's config, VersionBase's version base and JobRuntime's
#: config; the ConfigStore, Plugins and SourcesRegistry keep what Hydra
#: registers in them.
_HYDRA_SINGLETONS = {
    "hydra.core.global_hydra.GlobalHydra",
    "hydra.core.hydra_config.HydraConfig",
    "hydra.version.VersionBase",
    "hydra.core.utils.JobRuntime",
    "hydra.core.config_store.ConfigStore",
    "hydra.core.plugins.Plugins",
    "hydra._internal.sources_registry.SourcesRegistry",
}


@pytest.mark.parametrize("caller", [None, "app"], ids=["no_app", "hydra_app"])
def test_launch_puts_back_the_hydra_state_a_job_replaces(launch_in, caller):
    """A job run in the driver's process may install the driver's Singleton
    state, a deep copy (joblib's in-process job, `execute_job`, does it with
    `Singleton.set_state(Singleton.get_state())`): `launch` puts the caller's
    singletons back, the objects themselves (`Singleton._instances`, the
    table `set_state` replaces), the caller's HydraConfig, VersionBase and
    JobRuntime as it had them, and OmegaConf's resolver table (which
    `set_state` replaces too), and Hydra's `initialize` still restores
    GlobalHydra on its way out, so the next launch can initialize it. Every
    singleton the launch leaves is one `callers_hydra_state` documents: a
    Hydra that adds one fails here, until someone decides what of it is put
    back."""
    from hydra.conf import HydraConf
    from hydra.core.global_hydra import GlobalHydra
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.plugins import Plugins
    from hydra.core.singleton import Singleton
    from hydra.core.utils import JobRuntime
    from hydra.version import VersionBase
    from omegaconf import OmegaConf
    from omegaconf.basecontainer import BaseContainer

    def as_joblib_runs_a_job(cfg):
        Singleton.set_state(Singleton.get_state())
        return cfg.x

    saved = HydraConfig.instance().cfg
    try:
        if caller is None:
            HydraConfig.instance().cfg = None
        else:
            app = OmegaConf.create({"hydra": OmegaConf.structured(HydraConf)})
            app.hydra.job.name = caller
            HydraConfig.instance().set_config(app)
        callers_cfg = HydraConfig.instance().cfg
        Plugins.instance()
        version_base = VersionBase.instance().version_base
        job_runtime = OmegaConf.to_container(JobRuntime.instance().conf)
        before = dict(Singleton._instances)
        resolvers = BaseContainer._resolvers
        for _ in range(2):  # the second finds GlobalHydra as it was
            (batch,) = launch_in({"x": 0}, as_joblib_runs_a_job, "x=1,2")
            assert [job.return_value for job in batch] == [1, 2]
            for cls, instance in before.items():
                assert Singleton._instances[cls] is instance, cls
            assert HydraConfig.instance().cfg is callers_cfg
            assert VersionBase.instance().version_base == version_base
            assert OmegaConf.to_container(JobRuntime.instance().conf) == job_runtime
            assert BaseContainer._resolvers is resolvers
            assert not GlobalHydra.instance().is_initialized()
            left = {f"{c.__module__}.{c.__qualname__}" for c in Singleton._instances}
            assert left <= _HYDRA_SINGLETONS, left - _HYDRA_SINGLETONS
    finally:
        HydraConfig.instance().cfg = saved


# --- the stdlib's logging -----------------------------------------------------

#: What `_hydra._callers_logging` relies on in the stdlib's private
#: `logging`, run in a process of its own: `dictConfig` and `shutdown` act on
#: every handler of the process, pytest's included. It hides three handlers
#: from `dictConfig` as `_callers_logging` hides the caller's (their weak
#: references taken out of `logging._handlerList`, under `logging._lock`),
#: leaves one listed, configures logging, lists one buffer again and leaves
#: another out, and calls `logging.shutdown()`, as the process's exit does.
_LOGGING_CONTRACT = """
import logging, logging.config, logging.handlers, os, sys
from collections.abc import MutableMapping

out = sys.argv[1]


def file_handler(name):
    return logging.FileHandler(os.path.join(out, name), mode="w")


def buffer(name):
    return logging.handlers.MemoryHandler(
        capacity=100, flushLevel=logging.CRITICAL, target=file_handler(name)
    )


def emit(handler, msg):
    handler.handle(logging.makeLogRecord({"msg": msg, "levelno": logging.INFO}))


listed = file_handler("listed.log")
hidden = file_handler("hidden.log")
relisted = buffer("relisted.log")
unlisted = buffer("unlisted.log")
with logging._lock:
    # The handlers by name, which it copies and fills again.
    assert isinstance(logging._handlers, MutableMapping)
    refs = {id(ref()): ref for ref in logging._handlerList}
    hide = (hidden, relisted.target, relisted, unlisted.target, unlisted)
    taken = [refs[id(h)] for h in hide]
    for ref in taken:
        logging._handlerList.remove(ref)
for handler in (listed, hidden):
    emit(handler, "before")
logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
for handler in (listed, hidden):
    emit(handler, "after")
emit(relisted, "buffered")
emit(unlisted, "buffered")
with logging._lock:
    logging._handlerList[:0] = taken[:3]

# The launch's handlers are what its `dictConfig`s made: each is named, and
# so in `logging._handlers` while its configuration lasts. The next one
# closes it and takes it out of that table, but leaves its name on it, and
# leaves it on a logger the new configuration does not name.
logging.getLogger("pkg.sub")
assert isinstance(logging.Logger.manager.loggerDict["pkg"], logging.PlaceHolder)
logging.config.dictConfig(
    {
        "version": 1,
        "disable_existing_loggers": False,
        "handlers": {"made": {"class": "logging.NullHandler"}},
        "loggers": {"pkg": {"handlers": ["made"], "level": "DEBUG"}},
    }
)
pkg = logging.Logger.manager.loggerDict["pkg"]
assert isinstance(pkg, logging.Logger)
(made,) = pkg.handlers
assert made.get_name() == "made" and logging._handlers["made"] is made
logging.config.dictConfig({"version": 1, "disable_existing_loggers": False})
assert "made" not in logging._handlers
assert pkg.handlers == [made] and made.get_name() == "made"
logging.shutdown()
"""


def test_the_stdlib_logging_internals_callers_logging_relies_on(tmp_path):
    """`_hydra._callers_logging` keeps the caller's logging working through
    a launch with the stdlib's private `logging._handlerList` and
    `logging._lock` (no public API does it); this pins what it relies on,
    on every Python CI runs. `with logging._lock` works, the list holds a
    weak reference to each handler made, and `logging._handlers` is a
    mapping; `dictConfig` closes a listed FileHandler opened in mode 'w',
    which then drops its lines (it never reopens: bpo-42378), and leaves
    one taken out of the list writing; `logging.shutdown()`, which the
    process's exit calls, flushes a MemoryHandler listed again into its
    target, and not one left out, which is why `_callers_logging` lists the
    caller's handlers again. And `dictConfig` names each handler it makes,
    listing it in `logging._handlers` under that name; the next one takes
    it out of the table and closes it but leaves its name, and leaves it on
    a logger its own configuration does not name, which is how
    `_callers_logging` tells the launch's handlers. A Python that changes
    any of it fails here before a user's log loses a line."""
    done = subprocess.run(
        [sys.executable, "-I", "-c", _LOGGING_CONTRACT, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr

    def lines(name):
        return (tmp_path / name).read_text(encoding="utf-8").splitlines()

    assert lines("listed.log") == ["before"]
    assert lines("hidden.log") == ["before", "after"]
    assert lines("relisted.log") == ["buffered"]
    assert lines("unlisted.log") == []


class _Where(MultiRunMetricsWorkflow):
    @staticmethod
    def task(x):
        return dict(pid=float(os.getpid()))


def test_hydras_joblib_launcher_runs_no_job_on_a_thread(tmp_path):
    """No hydra-joblib-launcher mushin supports (1.2 on) runs a job on a
    thread of the caller's process: before 1.4 it replaces the ``threading``
    backend with loky, whose jobs run in other processes, and 1.4 refuses
    it. So the jobs that run in the caller's process, whose Hydra state
    `callers_hydra_state` must put back, are joblib's with ``n_jobs=1``, one
    after another on the caller's own thread
    (tests/test_regressions_launchers_misc.py runs them). A release that
    runs jobs on threads fails here; those tests then need it as a case."""
    import importlib.metadata

    from packaging.version import Version

    plugin = Version(importlib.metadata.version("hydra-joblib-launcher"))
    threading = dict(
        launcher="joblib",
        launcher_config={"n_jobs": 2, "backend": "threading"},
        working_dir=str(tmp_path / "s"),
    )
    wf = _Where()
    if plugin >= Version("1.4.0.dev0"):
        with pytest.raises(ValueError, match="Unsupported Joblib backend 'threading'"):
            wf.run(x=multirun([1, 2]), **threading)
    else:
        wf.run(x=multirun([1, 2]), **threading)
        pids = wf.to_xarray()["pid"].values.tolist()
        assert len(pids) == 2
        assert float(os.getpid()) not in pids


def test_run_sweeps_through_hydras_own_multirun(tmp_path):
    """run() launches through Hydra's own multirun on every Hydra, so the
    checks that gate a merge (on the locked 1.3, where hydra-zen's launch
    behaves the same) fail on a change back to a copy of it, which would
    lose what 1.4's multirun adds (the tests below, on the pre-release job)."""
    from hydra._internal.hydra import Hydra

    calls = []
    real = Hydra.multirun

    def spy(self, *args, **kwargs):
        calls.append(kwargs.get("config_name"))
        return real(self, *args, **kwargs)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(val=float(seed))

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(Hydra, "multirun", spy)
        W().run(seed=multirun([0, 1]), working_dir=str(tmp_path / "s"))
    assert calls == ["mushin_workflow"]


@pytest.mark.parametrize("stale", [False, True], ids=["fresh", "stale_hydra_config"])
def test_a_working_dir_resolves_against_the_sweeps_own_config(
    tmp_path, monkeypatch, stale
):
    """run() reads the sweep dir before the launch (to resume, and to refuse
    a second driver on a running sweep), so it resolves a `working_dir`
    once, against the config the launch composes, installed as the
    HydraConfig as Hydra 1.4's multirun installs it, and launches there, on
    every Hydra: `${hydra:job.name}` names the sweep's job, not that of a
    HydraConfig the process still holds (a Hydra app's, or one an earlier
    launch left). `${hydra:runtime.output_dir}`, which only each job's
    config sets (Hydra's resolver reads it as None in the sweep's), is
    refused before anything is written. Hydra 1.3 failed a `${hydra:...}`
    sweep dir in the launch; 1.4's multirun resolves it there, after run()
    has read it."""
    from hydra import compose
    from hydra.core.config_store import ConfigStore
    from hydra.core.hydra_config import HydraConfig

    from mushin._hydra import VERSION_BASE_DEFAULT, forget_config, version_base_kwargs

    monkeypatch.chdir(tmp_path)
    outer = HydraConfig.instance().cfg
    if stale:
        ConfigStore.instance().store(name="mushin_test_stale", node={"a": 1})
        from hydra import initialize

        with initialize(
            config_path=None,
            job_name="an_app",
            **version_base_kwargs(VERSION_BASE_DEFAULT),
        ):
            HydraConfig.instance().set_config(
                compose("mushin_test_stale", return_hydra_config=True)
            )

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(val=float(seed))

    try:
        with pytest.raises(ValueError, match="`hydra.runtime.output_dir`"):
            W().run(seed=multirun([0, 1]), working_dir="${hydra:runtime.output_dir}/s")
        assert list(tmp_path.iterdir()) == []
        wf = W()
        wf.run(seed=multirun([0, 1]), working_dir="${hydra:job.name}/s")
    finally:
        HydraConfig.instance().cfg = outer
        forget_config("mushin_test_stale")
    assert wf.working_dir == tmp_path / "mushin_workflow" / "s"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["mushin_workflow"]


def test_a_working_dir_that_cannot_resolve_is_refused_with_its_reason(
    tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MUSHIN_TEST_UNSET_ROOT", raising=False)

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(val=float(seed))

    with pytest.raises(ValueError, match="cannot be resolved .*MUSHIN_TEST_UNSET_ROOT"):
        W().run(seed=multirun([0]), working_dir="${oc.env:MUSHIN_TEST_UNSET_ROOT}/d")
    assert list(tmp_path.iterdir()) == []


#: The cells `CountsCalls` ran, by seed.
_CALLS: list[int] = []


class CountsCalls(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        _CALLS.append(seed)
        return dict(val=float(seed))


def test_a_resume_reads_an_interpolated_working_dir(tmp_path, monkeypatch):
    """A resume reads the cells of the dir the interpolation names, not of
    its text, which named no dir, so every cell ran again (#410)."""
    monkeypatch.setenv("MUSHIN_TEST_SWEEP_ROOT", str(tmp_path))
    sweep = dict(
        seed=multirun([0, 1, 2]),
        working_dir="${oc.env:MUSHIN_TEST_SWEEP_ROOT}/d",
        resume=True,
    )
    _CALLS.clear()
    CountsCalls().run(**sweep)
    assert sorted(_CALLS) == [0, 1, 2]
    _CALLS.clear()
    wf = CountsCalls()
    wf.run(**sweep)
    assert _CALLS == []
    assert wf.to_xarray().sizes == {"seed": 3}


#: The `on_multirun_end` calls `MultirunEnd` saw, by job name.
_MULTIRUN_ENDS: list[str] = []


class MultirunEnd(Callback):
    """A Hydra callback that notes each sweep's end."""

    def on_multirun_end(self, config, **kwargs):
        _MULTIRUN_ENDS.append(config.hydra.job.name)


@pytest.mark.skipif(
    not hydra_at_least_14(),
    reason="Hydra 1.3's own multirun calls on_multirun_end only on a return",
)
def test_on_multirun_end_runs_when_a_cell_raises(tmp_path):
    """Hydra 1.4's multirun calls ``on_multirun_end`` in a ``finally``, so a
    callback that releases what ``on_multirun_start`` took does so when a
    cell raises (``on_error="raise"``). hydra-zen's ``launch`` skipped it."""
    from hydra.utils import execution_whitelist

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            raise RuntimeError("boom")

    target = f"{__name__}.MultirunEnd"
    _MULTIRUN_ENDS.clear()
    # Hydra 1.4 instantiates `hydra.callbacks` under the active execution
    # whitelist, and deprecates instantiating a target with none.
    with execution_whitelist(target), pytest.raises(RuntimeError, match="boom"):
        W().run(
            seed=multirun([0]),
            working_dir=str(tmp_path / "s"),
            overrides=[f"+hydra.callbacks.end._target_={target}"],
        )
    assert _MULTIRUN_ENDS == ["mushin_workflow"]


@pytest.mark.parametrize(
    "whitelisted",
    [
        pytest.param(
            False,
            marks=pytest.mark.xfail(
                hydra_at_least_14(),
                reason="Hydra 1.4's multirun builds `hydra.callbacks` under the "
                "caller's execution whitelist, and deprecates building one "
                "under none; run() makes none active",
                strict=True,
            ),
        ),
        True,
    ],
)
def test_a_run_with_a_hydra_callback_shows_no_warning(tmp_path, whitelisted):
    """On the basic launcher. Hydra 1.3 has no execution whitelist. Hydra
    1.4's multirun instantiates the callbacks (``Callbacks(cfg)``) under the
    whitelist the caller made active (``hydra.utils.execution_whitelist``),
    as hydra-zen's ``launch`` did, and with none active warns that the
    target is unchecked (an error from Hydra 1.5, and under
    ``HYDRA_DEPRECATION_WARNINGS_AS_ERRORS``). A caller who names the
    callback there sees no warning."""

    class W(MultiRunMetricsWorkflow):
        @staticmethod
        def task(seed):
            return dict(val=float(seed))

    target = f"{__name__}.MultirunEnd"
    allowed = contextlib.nullcontext()
    if whitelisted and hydra_at_least_14():
        from hydra.utils import execution_whitelist

        allowed = execution_whitelist(target)
    with warnings.catch_warnings(record=True) as seen, allowed:
        warnings.simplefilter("always")
        W().run(
            seed=multirun([0, 1]),
            working_dir=str(tmp_path / "s"),
            overrides=[f"+hydra.callbacks.end._target_={target}"],
        )
    shown = [
        f"{w.category.__name__}: {w.message}"
        for w in seen
        if not issubclass(w.category, (DeprecationWarning, PendingDeprecationWarning))
    ]
    assert shown == []


class WhitelistTarget:
    """A target each job of `InstantiatesInItsJob` instantiates."""


class InstantiatesInItsJob(MultiRunMetricsWorkflow):
    @staticmethod
    def task(seed):
        from hydra.utils import instantiate

        # No whitelist passed: the job's active one decides.
        instantiate({"_target_": f"{__name__}.WhitelistTarget"})
        return dict(val=float(seed))


@pytest.mark.skipif(not hydra_at_least_14(), reason="Hydra 1.3 has no whitelist")
@pytest.mark.parametrize("launcher", ["basic", "submitit_local"])
@pytest.mark.parametrize("allowed", ["the module", "the callback alone"])
def test_the_callers_execution_whitelist_reaches_the_driver_and_the_jobs(
    tmp_path, monkeypatch, launcher, allowed
):
    """Hydra 1.4's multirun builds the callbacks in the driver under the
    whitelist the caller made active, and hands that whitelist to the jobs
    (``HydraContext``), as hydra-zen's ``launch`` did. Each job's
    ``run_job`` then applies exactly the one it was handed, so a launch that
    dropped it would leave the jobs none. Whitelisting the callback alone
    lets the driver through and has each job refuse its target, which shows
    the jobs check against the caller's whitelist."""
    from hydra.errors import InstantiationException
    from hydra.utils import execution_whitelist

    kwargs = {}
    if launcher == "submitit_local":
        if sys.platform == "win32":
            pytest.skip("submitit's local executor sends POSIX signals")
        import hydra_plugins.hydra_submitit_launcher  # noqa: F401 - declared: must import, not skip

        # Each job imports this module, the task's, by name from tests/.
        path = [str(Path(__file__).resolve().parent), os.environ.get("PYTHONPATH")]
        monkeypatch.setenv("PYTHONPATH", os.pathsep.join(p for p in path if p))
        kwargs = dict(launcher=launcher, launcher_config={"timeout_min": 1})
    callback = f"{__name__}.MultirunEnd"
    wf = InstantiatesInItsJob()
    with execution_whitelist(
        [f"{__name__}.*"] if allowed == "the module" else [callback]
    ):
        run = functools.partial(
            wf.run,
            seed=multirun([0, 1]),
            working_dir=str(tmp_path / "s"),
            overrides=[f"+hydra.callbacks.end._target_={callback}"],
            **kwargs,
        )
        if allowed == "the module":
            run()
            assert wf.to_xarray()["val"].values.tolist() == [0.0, 1.0]
        else:
            with pytest.raises(InstantiationException, match="WhitelistTarget"):
                run()


# --- zen: mushin's and hydra-zen's -------------------------------------------


@pytest.mark.parametrize("wrapper", [mushin_zen, zen], ids=["mushin", "hydra_zen"])
def test_zen_resolves(wrapper):
    """mushin's `zen` says so through its documented `resolve_pre_call`;
    hydra-zen's, which a caller may pass, through its private `_resolve`."""

    def f(x):
        return x

    assert zen_resolves(wrapper(f)) is True
    assert zen_resolves(wrapper(f, resolve_pre_call=False)) is False
    assert zen_resolves(f) is False


# --- instantiate ----------------------------------------------------------------


class Holds:
    """A target `instantiate` builds."""

    def __init__(self, value):
        self.value = value


@dataclasses.dataclass
class _HoldsConfig:
    _target_: str = f"{__name__}.Holds"
    value: object = None


def test_resolve_in_place_keeps_an_escaped_interpolation_as_text():
    """`_hydra.resolve_in_place`, which `zen` resolves a job's config with,
    leaves each value reading as it read before, an escaped interpolation
    included, whichever node is resolved first; OmegaConf's own resolve
    does not (below)."""
    from omegaconf import OmegaConf

    for cfg in (
        {"base": 1, "b": "\\${base}", "a": "${b}"},
        {"a": "${b}", "b": "\\${base}", "base": 1},
    ):
        expected = OmegaConf.to_container(OmegaConf.create(cfg), resolve=True)
        resolved = OmegaConf.create(cfg)
        _hydra.resolve_in_place(resolved)
        assert OmegaConf.to_container(resolved, resolve=True) == expected
        assert expected["a"] == expected["b"] == "${base}"


#: Where the upstream bug below is described, for the maintainer to file.
_RESOLVE_UNESCAPES = (
    "OmegaConf.resolve writes an escaped interpolation back unescaped, as a "
    "live one, so the config then reads a value where it read text (issue "
    "drafted, not filed). This flips when upstream fixes it: then zen's own "
    "resolve (`_hydra.resolve_in_place`) may give way to it."
)


@pytest.mark.xfail(strict=True, reason=_RESOLVE_UNESCAPES)
def test_omegaconf_resolve_keeps_an_escaped_interpolation_as_text():
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"base": 1, "b": "\\${base}"})
    OmegaConf.resolve(cfg)
    assert cfg.b == "${base}"


def _instantiated_text(**node) -> str:
    """What Hydra's ``instantiate`` (`_hydra.instantiate`) gives for an
    escaped interpolation (``\\${base}``) held by a config's field."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {
            "base": 1,
            "obj": {"_target_": "builtins.str", "object": "\\${base}", **node},
        }
    )
    assert OmegaConf.to_container(cfg, resolve=True)["obj"]["object"] == "${base}"
    return _hydra.instantiate(cfg.obj)


@pytest.mark.xfail(
    not hydra_at_least_14(),
    strict=True,
    reason="Hydra 1.3's instantiate resolves a copy of the config with "
    "OmegaConf.resolve before it builds the object, so the escape becomes the "
    "value (the OmegaConf bug above); Hydra 1.4's resolves eagerly only under "
    "`_isolate_: true` (pinned below).",
)
def test_hydras_instantiate_keeps_an_escaped_interpolation_as_text():
    """What `zen` hands a task from a field that is a config goes through
    Hydra's ``instantiate``: on Hydra 1.3 an escaped interpolation there
    still becomes the value it names, on 1.4 it stays the text."""
    assert _instantiated_text() == "${base}"


@pytest.mark.skipif(
    not hydra_at_least_14(), reason="Hydra 1.3's instantiate has no `_isolate_`"
)
@pytest.mark.xfail(strict=True, reason=_RESOLVE_UNESCAPES)
def test_hydras_isolated_instantiate_keeps_an_escaped_interpolation_as_text():
    """Hydra 1.4's ``instantiate`` under ``_isolate_: true`` resolves the
    copy it builds from with ``OmegaConf.resolve``, so there the escape
    still becomes the value."""
    assert _instantiated_text(_isolate_=True) == "${base}"


def test_hydras_instantiate_gives_the_value_of_an_escape_in_a_node_without_a_target():
    """A field that is a dict or list without ``_target_`` builds no
    object, but ``instantiate`` still rebuilds it from what it reads: on
    Hydra 1.3 the escape's value, on 1.4 its text, which the rebuilt node
    holds as a live interpolation again, so that reading it, as `zen`'s
    ``OmegaConf.to_object`` does, gives the value too. Unlike under
    ``_target_`` (pinned above), the task gets the value on both, as the
    `Zen` docstring and the guide say; should Hydra keep the text here,
    this fails, and they change."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {"base": 1, "c": {"k": "\\${base}"}, "u": [1, {"k": "\\${base}"}]}
    )
    c, u = _hydra.instantiate(cfg.c), _hydra.instantiate(cfg.u)
    assert OmegaConf.to_object(c) == {"k": 1}
    assert OmegaConf.to_object(u) == [1, {"k": 1}]
    held = OmegaConf.to_container(c, resolve=False)["k"]
    assert held == ("${base}" if hydra_at_least_14() else 1)


def test_instantiate_takes_a_dataclass_config_holding_an_object():
    """As hydra-zen's did: Hydra 1.4 refuses an object in a structured config
    unless it allows them (hydra-zen#911)."""
    held = object()
    assert _hydra.instantiate(_HoldsConfig(value=held)).value is held


def test_instantiate_takes_a_plain_container_holding_an_object():
    """A plain list or dict holding a function, a target's argument among
    them, is built on Hydra 1.4 as Hydra 1.3 built it: 1.4 refuses one
    (``UnsupportedValueType``) unless it allows objects, so a task's default
    of a list of functions failed there. A target given as an object is
    still built."""
    from omegaconf import OmegaConf

    def held():
        return None

    assert OmegaConf.to_object(_hydra.instantiate([1, held])) == [1, held]
    assert OmegaConf.to_object(_hydra.instantiate({"a": [held]})) == {"a": [held]}
    target = f"{__name__}.Holds"
    assert _hydra.instantiate({"_target_": target, "value": [held]}).value == [held]
    assert _hydra.instantiate({"_target_": Holds, "value": held}).value is held
    (built, same) = _hydra.instantiate([{"_target_": target, "value": 1}, held])
    assert built.value == 1 and same is held


@dataclasses.dataclass
class _Model:
    """A dataclass a config names as its target."""

    width: int = 1

    @dataclasses.dataclass
    class Part:
        depth: int = 0


def test_instantiate_builds_a_dataclass_target_of_a_plain_container():
    """A dataclass given as a plain container's ``_target_``, at the top or
    nested in a list or dict, or one nested in a class, is built as Hydra
    builds it, from its import path: written into the config as it was, it
    became a structured node, which Hydra refused as no callable."""
    from omegaconf import OmegaConf

    assert _hydra.instantiate({"_target_": _Model, "width": 32}) == _Model(32)
    assert _hydra.instantiate({"_target_": _Model.Part, "depth": 5}) == _Model.Part(5)
    nested = _hydra.instantiate([{"m": {"_target_": _Model, "width": 3}}])
    assert OmegaConf.to_object(nested) == [{"m": _Model(3)}]


def test_instantiate_shows_no_warning_without_a_whitelist():
    """On Hydra 1.4, Hydra warns of each target instantiated under no
    whitelist; the config is the caller's code, as hydra-zen treats it, so
    the checks are off. Hydra 1.3 has none to warn of."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        built = _hydra.instantiate({"_target_": f"{__name__}.Holds", "value": 1})
    assert built.value == 1


@pytest.mark.skipif(not hydra_at_least_14(), reason="Hydra 1.3 has no whitelist")
def test_instantiate_keeps_an_active_whitelist():
    """A whitelist the caller made active decides, as it did for hydra-zen's
    `instantiate`; so does one passed to the call."""
    from hydra.errors import InstantiationException
    from hydra.utils import execution_whitelist

    config = {"_target_": f"{__name__}.Holds", "value": 1}
    with execution_whitelist("collections.*"):
        with pytest.raises(InstantiationException, match="Holds"):
            _hydra.instantiate(config)
    with execution_whitelist(f"{__name__}.Holds"):
        assert _hydra.instantiate(config).value == 1
    with pytest.raises(InstantiationException, match="Holds"):
        _hydra.instantiate(config, _execution_whitelist_=["collections.*"])


@pytest.mark.skipif(not hydra_at_least_14(), reason="Hydra 1.3 has no whitelist")
def test_an_unreadable_whitelist_counts_as_active(monkeypatch):
    """Where Hydra's private read is gone, mushin does not turn the checks
    off: Hydra applies its own default instead."""
    from hydra._internal import execution_policy

    monkeypatch.delattr(execution_policy, "_get_active_execution_whitelist")
    assert _hydra._execution_whitelist_active() is True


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


_YAML_TEXT = st.text(alphabet="abcxyz019 ._-", max_size=8)
_YAML_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.floats(allow_nan=False, allow_infinity=False)
    | _YAML_TEXT,
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(
            st.from_regex(r"[a-z][a-z0-9_]{0,4}", fullmatch=True), inner, max_size=3
        )
    ),
    max_leaves=10,
)


# `given` names a version_base in this module's tests.
@hypothesis.given(
    config=st.dictionaries(
        st.from_regex(r"[a-z][a-z0-9_]{0,4}", fullmatch=True), _YAML_VALUES, max_size=4
    )
)
def test_yaml_data_reads_the_values_omegaconf_builds_its_config_from(config):
    """`yaml_data` parses a file as `OmegaConf.load` does, by OmegaConf's
    own loader (moved and rewritten in OmegaConf 2.4.1): a config's values,
    as the config it builds holds them."""
    from omegaconf import OmegaConf

    text = OmegaConf.to_yaml(OmegaConf.create(config)).encode()
    built = OmegaConf.to_container(yaml_config(text, "w"), resolve=False)
    assert yaml_data(text, "w") == built


@pytest.mark.parametrize(
    "text", ["x: 1e-3\n", "x: [1e5, .5, '1', 0x10, true, null]\n", "{a: {b: [c]}}\n"]
)
def test_yaml_data_reads_hand_written_yaml_as_omegaconf_does(text):
    """OmegaConf's loader reads YAML 1.2's floats (``1e-3``), which PyYAML's
    own reads as text."""
    from omegaconf import OmegaConf

    built = OmegaConf.to_container(yaml_config(text.encode(), "w"), resolve=False)
    assert yaml_data(text.encode(), "w") == built


def test_yaml_data_keeps_keys_equal_only_as_text():
    """Which OmegaConf 2.4.1 builds no config from (2.3 does), and the MCP
    server serves without those keys."""
    text = b"1: a\n'1': b\nn: [{0: c, '0': d}]\n"
    assert yaml_data(text, "w") == {1: "a", "1": "b", "n": [{0: "c", "0": "d"}]}
    if hydra_at_least_14():  # OmegaConf 2.4.1, which hydra-core 1.4 requires
        with pytest.raises(YamlReadError, match="KeyValidationError"):
            yaml_config(text, "w")


def test_yaml_data_reads_under_mushins_node_limit_or_the_users(monkeypatch):
    """As `load_yaml` reads: a long list past OmegaConf 2.4.1's default
    limit, unless the user set one, which then decides."""
    from omegaconf import OmegaConf

    text = OmegaConf.to_yaml(OmegaConf.create({"ws": list(range(12_000))})).encode()
    assert len(yaml_data(text, "w")["ws"]) == 12_000
    monkeypatch.setenv("OMEGACONF_MAX_YAML_EXPANDED_NODES", "100")
    if _hydra._load_takes_node_limit():
        with pytest.raises(YamlReadError, match="(?i)node"):
            yaml_data(text, "w")
    else:  # an OmegaConf without the limit reads it
        assert len(yaml_data(text, "w")["ws"]) == 12_000


@pytest.mark.parametrize(
    "text",
    [
        "just a string\n",
        "",
        "a: " + "[" * (YAML_MAX_NESTING + 1) + "]" * (YAML_MAX_NESTING + 1) + "\n",
        "a: 1\na: 2\n",
    ],
    ids=["scalar", "empty", "too deep", "duplicate key"],
)
def test_yaml_data_refuses_what_yaml_config_refuses(text):
    """No mapping or list at the top, YAML nested deeper than OmegaConf can
    build a config from, and a key given twice, which OmegaConf's loader
    refuses (PyYAML's keeps the last value)."""
    for read in (yaml_config, yaml_data):
        with pytest.raises(YamlReadError):
            read(text.encode(), "w")


def _nested(depth: int) -> str:
    return "a: " + "[" * depth + "]" * depth + "\n"


def test_a_file_nested_too_deep_is_refused(tmp_path):
    path = tmp_path / "deep.yaml"
    path.write_text(_nested(YAML_MAX_NESTING + 1))
    with pytest.raises(YamlReadError, match="nested more than") as refused:
        load_yaml(path)
    assert isinstance(refused.value.__cause__, RecursionError)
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
        "from mushin._hydra import YamlReadError, load_yaml\n"
        "try:\n"
        "    load_yaml(sys.argv[1])\n"
        "except YamlReadError as e:\n"
        "    print(type(e.__cause__).__name__)\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(path)],
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "RecursionError"


def test_the_nesting_check_stops_at_a_second_document():
    """The reader takes one document and refuses a second with its own error,
    before composing it; the check stops there too, so it raises for no
    more than the reader would compose."""
    check_yaml_nesting("a: 1\n---\n" + _nested(YAML_MAX_NESTING + 5), "x.yaml")
    with pytest.raises(RecursionError):
        check_yaml_nesting(_nested(YAML_MAX_NESTING + 5) + "---\na: 1\n", "x.yaml")


def test_the_nesting_check_leaves_bad_yaml_to_the_reader():
    check_yaml_nesting("a: [unclosed", "x.yaml")
    check_yaml_nesting("", "x.yaml")


# --- a job's config, read as its job read it -----------------------------------

#: A job's `hydra.yaml`, as `_hydra_yaml.load_hydra_record` reads one back.
_A_JOBS_RECORD = {
    "hydra": {"job": {"num": 7}, "runtime": {"output_dir": "/the/jobs/dir"}}
}


@pytest.mark.parametrize(
    "text, received",
    [
        ("${hydra:job.num}", 7),
        ("${ hydra : job.num }", 7),
        ("at ${hydra:runtime.output_dir}/x", "at /the/jobs/dir/x"),
        ("${hydra:job.num}-${hydra:job.num}", "7-7"),
        ("${oc.select:missing,${hydra:runtime.output_dir}}", "/the/jobs/dir"),
        ("${hydra:${which}}", 7),
        ("${t.out}", "/the/jobs/dir"),
    ],
)
def test_a_jobs_config_reads_hydra_as_its_job_did(text, received):
    """Each call of Hydra's ``hydra`` resolver in a job's config, as OmegaConf
    parses it (with spaces, nested in another's argument, its argument an
    interpolation, reached through another node), reads the job's own
    record; the config itself is left as written."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {"a": text, "which": "job.num", "t": {"out": "${hydra:runtime.output_dir}"}}
    )
    OmegaConf.set_readonly(cfg, True)
    with _hydra.read_as_job(cfg, _A_JOBS_RECORD) as job:
        assert job.a == received
        assert OmegaConf.is_readonly(job)
    assert OmegaConf.to_container(cfg)["a"] == text


@pytest.mark.parametrize("record", [None, _A_JOBS_RECORD])
def test_a_jobs_config_never_reads_the_process_hydra_config(monkeypatch, record):
    """With no record of the job's HydraConfig, a ``${hydra:...}`` fails to
    resolve, as outside any job, even where the process holds one (a
    `@hydra.main` app's own, #450); with one, it reads the record. The
    process's HydraConfig is neither read nor set aside meanwhile."""
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.utils import setup_globals
    from omegaconf import OmegaConf
    from omegaconf.errors import InterpolationResolutionError

    # Hydra's own `hydra` resolver, as every launch registers it.
    setup_globals()
    the_apps = OmegaConf.create({"hydra": {"job": {"num": 3}}})
    monkeypatch.setattr(HydraConfig.instance(), "cfg", the_apps)
    cfg = OmegaConf.create({"a": "${hydra:job.num}"})
    with _hydra.read_as_job(cfg, record) as job:
        assert HydraConfig.instance().cfg is the_apps
        if record is None:
            with pytest.raises(InterpolationResolutionError, match="not set"):
                _ = job.a
        else:
            assert job.a == 7
    assert cfg.a == 3


@pytest.mark.parametrize("inside_an_app", [False, True])
def test_a_hydra_call_in_the_record_reads_the_record_too(monkeypatch, inside_an_app):
    """A ``${hydra:...}`` the job's record itself holds (``hydra.run.dir:
    ${hydra:runtime.cwd}/runs``) reads that record, as the job's own
    HydraConfig read itself: outside a Hydra app, and inside one, whose own
    HydraConfig is never read.

    Regression (Codex review of #566): only the job's config was renamed,
    so the record's own call read the process's HydraConfig: it failed
    outside an app, and gave the app's directory inside one."""
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.utils import setup_globals
    from omegaconf import OmegaConf

    if inside_an_app:
        setup_globals()
        the_apps = {"hydra": {"runtime": {"cwd": "/the/app"}}}
        monkeypatch.setattr(HydraConfig.instance(), "cfg", OmegaConf.create(the_apps))
    record = {
        "hydra": {
            "runtime": {"cwd": "/the/job"},
            "run": {"dir": "${hydra:runtime.cwd}/runs"},
        }
    }
    cfg = OmegaConf.create({"root_dir": "${hydra:run.dir}"})
    with _hydra.read_as_job(cfg, record) as job:
        assert job.root_dir == "/the/job/runs"
    assert record["hydra"]["run"]["dir"] == "${hydra:runtime.cwd}/runs"


def test_a_hydra_call_in_a_tuple_reads_the_record():
    """A ``${hydra:...}`` in a tuple, nested in a dict or holding a list,
    reads the job's record like any other: on OmegaConf 2.4 a tuple stays
    a TupleConfig, which refuses item assignment, where 2.3 makes it a
    list.

    Regression (Codex review of #566): the renaming walked only dicts and
    lists, so a call in a TupleConfig read the process's HydraConfig."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create(
        {"d": {"t": (1, "${hydra:job.num}")}, "u": ("x", ["${hydra:job.num}"])}
    )
    with _hydra.read_as_job(cfg, _A_JOBS_RECORD) as job:
        assert list(job.d.t) == [1, 7]
        assert list(job.u[1]) == [7]
    written = OmegaConf.to_container(cfg, resolve=False)
    assert list(written["d"]["t"]) == [1, "${hydra:job.num}"]
    assert written["u"][1] == ["${hydra:job.num}"]


def test_a_container_written_out_as_text_reads_as_its_job_wrote_it(monkeypatch):
    """A string that writes out a container holding a ``${hydra:...}``
    (``label: '<${m.paths}>'``) holds the call as the container holds it,
    unresolved: each reader of a job's config outside the job (a swept
    dict the driver or a reload reads, `show`'s, a dir that is not a cell
    of the run) reads it as the job did, with the job's record and without.

    Regression (Codex review of #566): `read_as_job`'s copy names the call
    `_JOB_HYDRA_RESOLVER`, and each such reader read that name, which no
    job's config holds."""
    from hydra.core.hydra_config import HydraConfig
    from hydra.core.utils import setup_globals
    from omegaconf import OmegaConf

    from mushin._show import _dict_as_received
    from mushin.workflows import MultiRunMetricsWorkflow, _node_as_read

    cfg = OmegaConf.create(
        {
            "m": {
                "paths": {"out": "${hydra:job.num}"},
                "seq": ["${ hydra : job.num }", 2],
                "label": "<${m.paths}>",
                "items": ["at ${m.seq}"],
            }
        }
    )
    # The job's own read: Hydra's `hydra` resolver, against its HydraConfig.
    setup_globals()
    monkeypatch.setattr(HydraConfig.instance(), "cfg", OmegaConf.create(_A_JOBS_RECORD))
    received = OmegaConf.to_container(cfg.m, resolve=True)
    assert "${hydra:job.num}" in received["label"]
    assert "${ hydra : job.num }" in received["items"][0]
    monkeypatch.setattr(HydraConfig.instance(), "cfg", None)

    assert _node_as_read(cfg, "m", _A_JOBS_RECORD) == (received, False)
    assert _dict_as_received(cfg, "m", None, _A_JOBS_RECORD) == received
    workflow = MultiRunMetricsWorkflow()
    for name in ("label", "items"):
        read = workflow._unkeyed_value(cfg, f"m.{name}", None, lambda name: None)
        assert read == workflow._sanitize_coordinate_for_xarray(received[name])


@pytest.mark.parametrize("text", ["\\${hydra:job.num}", "${hydra.job}", "plain", 1])
def test_a_config_that_calls_no_hydra_resolver_is_read_as_it_is(text):
    """An escaped ``\\${hydra:...}`` is text, and a ``${hydra.job}`` a key:
    a config that calls no ``hydra`` resolver is read itself, uncopied,
    and registers nothing."""
    from omegaconf import OmegaConf

    cfg = OmegaConf.create({"a": text, "hydra": {"job": 5}})
    with _hydra.read_as_job(cfg, _A_JOBS_RECORD) as job:
        assert job is cfg
        assert not OmegaConf.has_resolver(_hydra._JOB_HYDRA_RESOLVER)


def test_reads_nest_and_clear_their_resolver_when_the_last_ends():
    """A read inside another, in one thread, reads its own record, and the
    outer one reads its own again after it; the resolver the reads call is
    registered while one lasts, and cleared after the last, on an error
    too."""
    from omegaconf import OmegaConf

    other = {"hydra": {"job": {"num": 8}}}
    cfg = OmegaConf.create({"a": "${hydra:job.num}"})
    with _hydra.read_as_job(cfg, _A_JOBS_RECORD) as outer:
        with _hydra.read_as_job(cfg, other) as inner:
            assert (inner.a, outer.a) == (8, 8)
        assert outer.a == 7
        assert OmegaConf.has_resolver(_hydra._JOB_HYDRA_RESOLVER)
    assert not OmegaConf.has_resolver(_hydra._JOB_HYDRA_RESOLVER)
    with pytest.raises(RuntimeError), _hydra.read_as_job(cfg, _A_JOBS_RECORD):
        raise RuntimeError
    assert not OmegaConf.has_resolver(_hydra._JOB_HYDRA_RESOLVER)


def test_a_read_in_one_thread_leaves_another_threads_job_its_own(monkeypatch):
    """While a read holds one job's record in one thread, in the middle of
    resolving its config, another thread's running job reads its own
    context (`job_context`, a ``${hydra:...}``), and a read in that thread
    its own record, as the first read does while the second lasts: what
    the global swap these reads replaced did not (settling H20)."""
    import threading

    from hydra.core.hydra_config import HydraConfig
    from hydra.core.utils import setup_globals
    from omegaconf import OmegaConf

    from mushin._hydra import job_context

    setup_globals()
    held, let_go = threading.Event(), threading.Event()

    def hold():
        held.set()
        let_go.wait(timeout=60)
        return "held"

    OmegaConf.register_new_resolver("mushin_test_hold_read", hold)
    try:
        running = OmegaConf.create({"hydra": {"job": {"num": 3}}})
        monkeypatch.setattr(HydraConfig.instance(), "cfg", running)
        # The reader is held before it reads ``a``.
        cfg = OmegaConf.create(
            {"b": "${mushin_test_hold_read:}", "a": "${hydra:job.num}"}
        )
        read = []

        def reader():
            with _hydra.read_as_job(cfg, _A_JOBS_RECORD) as job:
                read.append(OmegaConf.to_container(job, resolve=True))

        thread = threading.Thread(target=reader)
        thread.start()
        try:
            assert held.wait(timeout=60)
            own = OmegaConf.create({"num": "${hydra:job.num}"})
            seen = (job_context().num, own.num)
            # The reader reads ``a`` while this thread's own read lasts.
            with _hydra.read_as_job(cfg, {"hydra": {"job": {"num": 9}}}) as job:
                let_go.set()
                thread.join(timeout=60)
                seen += (job.a,)
        finally:
            let_go.set()
            thread.join(timeout=60)
    finally:
        OmegaConf.clear_resolver("mushin_test_hold_read")
    assert seen == (3, 3, 9)
    assert read == [{"b": "held", "a": 7}]
