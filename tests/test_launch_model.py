# Copyright 2023, MASSACHUSETTS INSTITUTE OF TECHNOLOGY
# SPDX-License-Identifier: MIT
"""Pins between the TLA+ model of the launch protocol and what it names.

CI's `launch-model` job runs TLC on the model (scripts/check_launch_model.py);
these tests run with the suite and need no Java. They check that the model,
its checker, its README and CI agree, and that each function of mushin's the
model says it stands for still exists, so a rename in the code shows where
the model needs a look. Whether the model still describes what that code does
is for whoever changes it: see specs/launch-protocol/README.md.
"""

from __future__ import annotations

import fnmatch
import importlib
import importlib.util
import re
import sys
from pathlib import Path

import pytest
import yaml

from mushin.workflows import _mushin_launchers_available

ROOT = Path(__file__).resolve().parent.parent
SPEC = ROOT / "specs" / "launch-protocol"
MODEL = (SPEC / "MushinLaunch.tla").read_text(encoding="utf-8")
MC = (SPEC / "MC.tla").read_text(encoding="utf-8")
README = (SPEC / "README.md").read_text(encoding="utf-8")


def _checker():
    spec = importlib.util.spec_from_file_location(
        "check_launch_model", ROOT / "scripts" / "check_launch_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    # Registered before it runs, as an import would: under postponed
    # annotations, `@dataclass` reads the class's module from `sys.modules`
    # (to tell a `ClassVar` string), and before Python 3.15 fails without it.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHECKER = _checker()


def _ci() -> dict:
    return yaml.safe_load(
        (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    )


def _defined(name: str, text: str = MODEL) -> bool:
    return re.search(rf"^{name}(\(.*\))? ==", text, re.MULTILINE) is not None


def test_the_checker_sets_each_of_the_models_fixes():
    """In the model's order. TLC would fail on a fix the checker lacks or
    the model renamed; this names the mismatch without Java."""
    constants = MODEL.split("CONSTANTS", 1)[1].split("ASSUME", 1)[0]
    fixes = re.findall(r"^\s+(Fix\w+)", constants, re.MULTILINE)
    assert tuple(fixes) == CHECKER.FIXES


def test_each_property_checked_is_defined_in_the_model():
    for name in CHECKER.INVARIANTS + CHECKER.ACTION_PROPERTIES:
        assert _defined(name), name
    # Every property the model defines is checked: one added to the model
    # but not to the checker would never run.
    defined = set(
        re.findall(r"^(\w+) ==", MODEL.split("What must hold", 1)[1], re.MULTILINE)
    )
    assert defined == set(CHECKER.PROPERTIES)


def test_each_configuration_names_what_exists():
    names = [c.name for c in CHECKER.CONFIGS]
    assert len(names) == len(set(names))
    for config in CHECKER.CONFIGS:
        assert set(config.off) <= set(CHECKER.FIXES), config.name
        assert set(config.breaks) <= set(CHECKER.PROPERTIES), config.name
        assert _defined(config.batches, MC), config.name
        # A configuration that turns a fix off must find the bug it puts back.
        assert bool(config.off) == bool(config.breaks), config.name


def test_every_fix_is_turned_off_by_some_configuration():
    """Each fix's configuration shows TLC finds the bug without it, so the
    fix is needed, and the model can tell."""
    off = {f for c in CHECKER.CONFIGS for f in c.off}
    assert off == set(CHECKER.FIXES)


def test_the_design_is_checked_in_every_mode_the_model_has():
    designs = [c for c in CHECKER.CONFIGS if not c.off]
    assert {c.cells_per_job for c in designs} == {1, 2}
    assert {c.batches for c in designs} == {"OneLaunch", "TwoLaunches"}
    assert {c.flock for c in designs} == {False, True}
    assert {c.slurm for c in designs} == {False, True}
    # SLURM's packed jobs are the ones that save their cells (#590).
    assert any(c.slurm and c.cells_per_job > 1 for c in designs)


def test_only_slurm_configurations_break_what_only_slurm_can():
    """A local job runs once, and its driver waits for its process: the
    properties about a job SLURM runs again hold in every local
    configuration, so none of those may expect them broken."""
    for config in CHECKER.CONFIGS:
        if not config.slurm:
            assert not set(config.breaks) & set(CHECKER.SLURM_PROPERTIES), config.name
    assert set(CHECKER.SLURM_PROPERTIES) | set(CHECKER.LAUNCH_PROPERTIES) == set(
        CHECKER.PROPERTIES
    )


def test_the_cfg_sets_every_constant():
    config = CHECKER.Config("x", "x", off=("Fix547",), breaks=("OneJobPerCell",))
    text = CHECKER.cfg_text(config, ("OneJobPerCell", "RecordsMoveForward"))
    constants = MODEL.split("CONSTANTS", 1)[1].split("ASSUME", 1)[0]
    for name in re.findall(r"^\s+(\w+)", constants, re.MULTILINE):
        assert re.search(rf"^    {name} (=|<-) ", text, re.MULTILINE), name
    assert "    Fix547 = FALSE" in text and "    Fix504 = TRUE" in text
    # A local configuration has no requeue; a SLURM one, one per job.
    assert "    Slurm = FALSE\n    Requeues = 0\n" in text
    slurm = CHECKER.cfg_text(CHECKER.Config("y", "y", slurm=True), ())
    assert "    Slurm = TRUE\n    Requeues = 1\n" in slurm
    assert "INVARIANTS\n    OneJobPerCell\n" in text
    assert "PROPERTIES\n    RecordsMoveForward\n" in text


def test_the_cfg_refuses_a_fix_the_model_lacks():
    with pytest.raises(ValueError, match="no such fix"):
        CHECKER.cfg_text(CHECKER.Config("x", "x", off=("Fix1",)), ())


@pytest.mark.parametrize(
    "line, broken",
    [
        ("Error: Invariant OneJobPerCell is violated.", ["OneJobPerCell"]),
        (
            "Error: Action property RecordsMoveForward is violated.",
            ["RecordsMoveForward"],
        ),
        ("Model checking completed. No error has been found.", []),
    ],
)
def test_the_checker_reads_tlcs_verdict(line, broken):
    assert CHECKER._BROKEN.findall(line) == broken


_LAUNCHER = "hydra_plugins.mushin_submitit.launcher"

# The code each part of the model stands for (README.md's table). A rename
# here means the model's mapping needs a look.
CITED = [
    ("mushin._jobs", "driving"),
    ("mushin._jobs", "record_sending"),
    ("mushin._jobs", "record_launch"),
    ("mushin._jobs", "forget_launch"),
    ("mushin._jobs", "refuse_live_launches"),
    ("mushin._jobs", "waiting_on"),
    ("mushin._jobs", "ended_locally"),
    ("mushin._show", "_queued"),
    ("mushin.workflows", "_TaskRunner.record_dead_cell"),
    ("mushin._jobs", "slurm_reruns"),
    # The SLURM launcher's, defined only with the `slurm` extra.
    (_LAUNCHER, "_begin_run"),
    (_LAUNCHER, "_rerun_of"),
    (_LAUNCHER, "_await_run"),
    (_LAUNCHER, "_saved_cells"),
    (_LAUNCHER, "_CellGroup"),
]


@pytest.mark.parametrize("module, name", CITED)
def test_the_code_the_model_cites_exists(module, name):
    if module == _LAUNCHER and not _mushin_launchers_available():
        pytest.skip("needs the `slurm` extra")
    obj = importlib.import_module(module)
    for part in name.split("."):
        obj = getattr(obj, part)
    assert callable(obj)
    last = name.rsplit(".", 1)[-1]
    assert last in README, f"README.md does not name {name}"


def test_the_model_names_the_code_it_stands_for():
    header = MODEL.split("EXTENDS", 1)[0]
    for _, name in CITED:
        assert name.rsplit(".", 1)[-1] in header, name


def _section(title: str) -> str:
    return README.split(f"\n## {title}\n", 1)[1].split("\n## ", 1)[0]


def test_the_readme_lists_every_configuration_and_what_it_finds():
    table = _section("The configurations")
    rows = re.findall(r"^\| `([\w-]+)` \| (.+?) \| (.+?) \|$", table, re.MULTILINE)
    assert [r[0] for r in rows] == [c.name for c in CHECKER.CONFIGS]
    for (_, what, expected), config in zip(rows, CHECKER.CONFIGS):
        assert what.replace("`", "") == config.what, config.name
        if not config.breaks:
            assert expected == "every property holds", config.name
        else:
            listed = re.findall(r"`(\w+)`", expected)
            assert expected.startswith("breaks ") and listed == list(config.breaks)


def test_the_readmes_properties_are_the_models():
    listed = re.findall(r"^- `(\w+)`:", _section("What must hold"), re.MULTILINE)
    assert set(listed) == set(CHECKER.INVARIANTS + CHECKER.ACTION_PROPERTIES)


def test_ci_checks_the_model_with_the_pinned_tlc():
    ci = _ci()
    job = ci["jobs"]["launch-model"]
    assert "launch-model" in ci["jobs"]["ci-ok"]["needs"]
    assert job["if"] == "needs.changes.outputs.model == 'true'"
    run = "\n".join(step.get("run", "") for step in job["steps"])
    assert "sha256sum -c" in run
    assert "scripts/check_launch_model.py --jar" in run
    version = job["env"]["TLA2TOOLS_VERSION"]
    assert re.fullmatch(r"[0-9a-f]{64}", job["env"]["TLA2TOOLS_SHA256"])
    # The README's download is the jar CI checks with.
    assert f"/download/{version}/tla2tools.jar" in README


def test_a_change_to_the_model_runs_its_check_and_these_tests():
    (step,) = [s for s in _ci()["jobs"]["changes"]["steps"] if s.get("id") == "filter"]
    filters = yaml.safe_load(step["with"]["filters"])
    for path in [
        "specs/launch-protocol/MushinLaunch.tla",
        "specs/launch-protocol/MC.tla",
        "specs/launch-protocol/README.md",
        "scripts/check_launch_model.py",
    ]:
        for group in ("model", "code"):
            assert any(fnmatch.fnmatchcase(path, g) for g in filters[group]), (
                group,
                path,
            )
